"""Plain PPO: dahlia biped walks from standing, following (vx, vy, w) commands.

    python walk.py --iters 1500                  # train, saves walk.pt
    python walk.py --play                        # watch walk.pt, hold W/S vx, A/D w, Left/Right vy, Space box
"""
import argparse
import copy
import ctypes
import os
import shutil
import time

import mujoco as mj
import mujoco.viewer
import numpy as np
import torch
import torch.nn as nn
from mujoco import rollout

HERE = os.path.dirname(os.path.abspath(__file__))
SIDE = ["hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll"]
JOINTS = [f"{s}_{j}_joint" for s in ("l", "r") for j in SIDE]
TOUCH = ["l_foot_touch", "r_foot_touch"]

# Per leg: hip roll, hip pitch, knee, ankle pitch, ankle roll (rad)
STAND = np.tile([0.0, -0.4, 1.3, -0.9, 0.0], 2)             # crouch; ankle = -(hip + knee): foot flat, COM over foot
MIRROR = np.array([-1.0, 1.0, 1.0, 1.0, -1.0])             # right = MIRROR * left (roll joints flip sign)
SCALE = np.tile([0.1, 0.8, 0.45, 0.65, 0.1], 2)             # target = STAND + SCALE * action (stays in joint limits)
KP, KD, DECIMATION = 40.0, 2.0, 8          # 400 Hz physics, 50 Hz policy (Uno speed)
NOISE = 0.05                               # rad, uniform, on the stand joints
SERVO_LAG = 0.6                            # servo reaches this fraction of the target each policy step
GRAV_NOISE, GYRO_NOISE = 0.02, 0.1         # BNO noise on gravity (unit vec) and gyro (rad/s)
EP_STEPS = 1000                            # 20 s
PLAY_STEPS = 3000                          # 60 s, --play only
FALL_H = 0.5                               # base below 50% stand height = fell

CMD_LO = np.array([-0.2, -0.15, -1.0])     # vx, vy (m/s, heading frame), w (rad/s)
CMD_HI = np.array([0.4, 0.15, 1.0])
CMD_EVERY = 250                            # resample command, policy steps (5 s)
CMD_ZERO = 0.1                             # chance of stand-still command
CMD_MOVING = 0.05                          # any command axis above this counts as moving
KEYS = {0x57: [1, 0, 0], 0x53: [-1, 0, 0],     # W / S: vx (Windows virtual keys, --play)
        0x41: [0, 0, 1], 0x44: [0, 0, -1],     # A / D: w
        0x25: [0, 1, 0], 0x27: [0, -1, 0]}     # left / right arrow: vy
CURRICULUM = [                             # (until iter, which of vx vy w random), after: all
    (1000, [0, 0, 0]),
    (2000, [1, 0, 0]),
    (3000, [0, 1, 0]),
    (4000, [0, 0, 1]),
    (5000, [1, 0, 1]),
]
TRACK_K = 4.0                              # tracking reward: exp(-K err^2)
GAIT_T = 0.5                               # s, gait clock period
GAIT_OFF = np.array([0.0, np.pi])          # left, right phase offset
TOUCH_F = 1.0                              # N, foot touching floor

BOX_ITER = 10000                            # start throwing boxes at this iter
BOX_T0 = 100                               # first throw, policy steps (2 s)
BOX_LIFE = 50                              # throw -> despawn, policy steps (fly, hit, fall)
BOX_GAP = (50, 150)                        # despawn -> next throw, policy steps
BOX_MASS, BOX_SIDE = (0.05, 0.3), (0.04, 0.12)   # kg, m per side
BOX_DIST, BOX_Z = (0.4, 0.8), (0.1, 0.4)  # throw start: m from base, m above floor
BOX_FLY = (0.1, 0.5)                      # s, flight time to target (sets speed)
BOX_AIM = 0.15                             # m, aim jitter around base
BOX_PARK = (10.0, 0.0)                     # xy where box waits (relative to base)

OBS_DIM, ACT_DIM = 21, 10                  # gravity, gyro, prev action, cmd, gait clock: Uno-sized net
HIDDEN = 32
N_ENVS, T = 128, 64                        # 8192 steps per update
GAMMA, LAM, CLIP, EPOCHS, MB, LR = 0.99, 0.95, 0.2, 5, 2048, 2e-4
VIEW_EVERY = 1                             # viewer refresh, in policy steps
UPDATE_THREADS = 4                         # torch threads in ppo_update (collect uses 1)
SAVE_EVERY = 10                            # checkpoint every N iters, plus at exit
STATE = mj.mjtState.mjSTATE_FULLPHYSICS    # [time, qpos, qvel] for this model


def quat_to_mat(q):
    """(N, 4) wxyz quaternions -> (N, 3, 3) rotation matrices."""
    w, x, y, z = q.T
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], axis=1).reshape(-1, 3, 3)


class VecEnv:
    """N robots, stepped together in C threads by mujoco.rollout."""

    def __init__(self, n, rng):
        m = self.m = mj.MjModel.from_xml_path(os.path.join(HERE, "scene.xml"))
        self.act = [m.actuator(j + "_motor").id for j in JOINTS]
        # All motors -> PD servos: force = KP (ctrl - q) - KD qd, clipped to the
        # motor torque limit. Runs every physics step inside rollout.
        m.actuator_forcerange[self.act] = m.actuator_ctrlrange[self.act]
        m.actuator_forcelimited[self.act] = True
        m.actuator_ctrllimited[self.act] = False
        m.actuator_gainprm[self.act, 0] = KP
        m.actuator_biastype[self.act] = mj.mjtBias.mjBIAS_AFFINE
        m.actuator_biasprm[self.act, :3] = [0.0, -KP, -KD]

        self.jq = np.array([m.joint(j).qposadr[0] for j in JOINTS])
        self.jv = np.array([m.joint(j).dofadr[0] for j in JOINTS])
        self.lo, self.hi = m.jnt_range[[m.joint(j).id for j in JOINTS]].T
        self.floor = m.geom("floor").id
        self.touch = [m.sensor(s).adr[0] for s in TOUCH]
        self.d = mj.MjData(m)            # scratch for resets
        self.view_d = mj.MjData(m)       # what the viewer shows (env 0)
        nthread = os.cpu_count()
        self.datas = [mj.MjData(m) for _ in range(nthread)]
        self.pool = rollout.Rollout(nthread=nthread)
        # One model per env: box size / mass differ. models[0] is self.m (viewer shows it).
        self.models = [m] + [copy.deepcopy(m) for _ in range(n - 1)]
        self.box_g, self.box_b = m.geom("box").id, m.body("box").id
        self.box_q = 1 + m.joint("box").qposadr[0]           # index in state row
        self.box_v = 1 + m.nq + m.joint("box").dofadr[0]
        self.boxes = False                                   # throw on / off
        self.throw_t = np.zeros(n, dtype=int)                # next throw, policy step
        self.park_t = np.zeros(n, dtype=int)                 # next despawn, policy step
        self.rng = rng

        self.n = n
        self.S = np.zeros((n, mj.mj_stateSize(m, STATE)))
        self.t = np.zeros(n, dtype=int)
        self.prev = np.zeros((n, ACT_DIM))
        self.applied = np.zeros((n, ACT_DIM))      # servo-lagged action actually sent to the motors
        self.prev_v = np.zeros((n, len(JOINTS)))   # joint vel last policy step
        self.cmd = np.zeros((n, 3))                # vx, vy, w
        self.cmd_mask = np.ones(3)                 # curriculum: 0 = command held at 0
        self.h_stand = self.place(STAND)[1 + 2]    # base z when standing

    def place(self, q):
        """State with joint angles q, the lowest part just above the floor."""
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        d.qpos[self.jq] = q
        mj.mj_kinematics(m, d)
        low = min(mj.mj_geomDistance(m, d, g, self.floor, 2.0, None)
                  for g in range(m.ngeom) if g not in (self.floor, self.box_g))
        d.qpos[2] += 0.002 - low
        s = np.zeros(self.S.shape[1])
        mj.mj_getState(m, d, s, STATE)
        return s

    def reset(self, i):
        q = np.clip(STAND + self.rng.uniform(-NOISE, NOISE, len(STAND)), self.lo, self.hi)
        self.S[i] = self.place(q)
        self.t[i], self.prev[i], self.applied[i], self.prev_v[i] = 0, 0.0, 0.0, 0.0
        self.new_cmd(i)
        self.park(i)
        self.throw_t[i], self.park_t[i] = BOX_T0, -1

    def new_cmd(self, i):
        zero = self.rng.random() < CMD_ZERO
        self.cmd[i] = 0.0 if zero else self.rng.uniform(CMD_LO, CMD_HI) * self.cmd_mask

    def park(self, i):
        """Despawn: box rests far away (follows walking robot)."""
        h = self.models[i].geom_size[self.box_g]
        xy = self.S[i, 1:3] + BOX_PARK
        self.S[i, self.box_q:self.box_q + 7] = [*xy, h[2] + 0.002, 1, 0, 0, 0]
        self.S[i, self.box_v:self.box_v + 6] = 0.0

    def throw(self, i):
        """Spawn new random box for env i, ballistic shot that hits robot base."""
        m, r = self.models[i], self.rng
        h = r.uniform(*BOX_SIDE, 3) / 2                        # half sides
        mass = r.uniform(*BOX_MASS)
        m.geom_size[self.box_g] = h
        m.geom_rbound[self.box_g] = np.linalg.norm(h)
        m.geom_aabb[self.box_g, 3:] = h
        m.body_mass[self.box_b] = mass
        m.body_inertia[self.box_b] = mass / 3 * (h @ h - h ** 2)
        mj.mj_setConst(m, self.d)                              # refresh mass-derived constants

        base, base_v = self.S[i, 1:4], self.S[i, 1 + m.nq:4 + m.nq]
        az, fly = r.uniform(0, 2 * np.pi), r.uniform(*BOX_FLY)
        start = base + r.uniform(*BOX_DIST) * np.array([np.cos(az), np.sin(az), 0.0])
        start[2] = r.uniform(*BOX_Z)
        target = base + fly * base_v + r.uniform(-BOX_AIM, BOX_AIM, 3)   # lead moving robot
        v = (target - start) / fly
        v[2] -= 0.5 * m.opt.gravity[2] * fly                   # exact gravity arc
        self.S[i, self.box_q:self.box_q + 7] = [*start, 1, 0, 0, 0]
        self.S[i, self.box_v:self.box_v + 6] = [*v, 0, 0, 0]
        self.park_t[i] = self.t[i] + BOX_LIFE
        self.throw_t[i] = self.park_t[i] + r.integers(*BOX_GAP)

    def phase(self):
        """Gait clock angle 2 pi t / T, per env."""
        return 2 * np.pi * self.t * DECIMATION * self.m.opt.timestep / GAIT_T

    def qpos_qvel(self):
        nq = self.m.nq
        return self.S[:, 1:1 + nq], self.S[:, 1 + nq:]

    def obs(self):
        """What the Uno sees: BNO gravity + gyro (noisy), last action, command, gait clock."""
        qpos, qvel = self.qpos_qvel()
        R = quat_to_mat(qpos[:, 3:7])
        r = self.rng
        return np.concatenate([
            -R[:, 2] + r.normal(0, GRAV_NOISE, (self.n, 3)),    # gravity in base frame
            qvel[:, 3:6] + r.normal(0, GYRO_NOISE, (self.n, 3)),  # base angular velocity
            self.prev,
            self.cmd,
            np.sin(self.phase())[:, None],             # gait clock
            np.cos(self.phase())[:, None],
        ], axis=1)

    def step(self, a, resample=True):
        a = np.clip(a, -1.0, 1.0)
        self.applied += SERVO_LAG * (a - self.applied)
        ctrl = np.zeros((self.n, 1, self.m.nu))
        ctrl[:, 0, self.act] = STAND + SCALE * self.applied
        if resample:
            for i in np.flatnonzero((self.t > 0) & (self.t % CMD_EVERY == 0)):
                self.new_cmd(i)
        if self.boxes:
            for i in np.flatnonzero(self.t == self.park_t):
                self.park(i)
            for i in np.flatnonzero(self.t >= self.throw_t):
                self.throw(i)
        states, sens = self.pool.rollout(self.models, self.datas, self.S, ctrl, nstep=DECIMATION)
        self.S = states[:, -1].copy()
        qpos, qvel = self.qpos_qvel()
        R = quat_to_mat(qpos[:, 3:7])
        up = R[:, 2, 2]                                       # cos(tilt)
        yaw_rate = np.einsum("nj,nj->n", R[:, 2], qvel[:, 3:6])   # world z spin
        yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])              # heading
        c, s = np.cos(yaw), np.sin(yaw)
        vx = c * qvel[:, 0] + s * qvel[:, 1]                  # heading frame velocity
        vy = -s * qvel[:, 0] + c * qvel[:, 1]
        height = np.minimum(qpos[:, 2] / self.h_stand, 1.0)
        q, v = qpos[:, self.jq], qvel[:, self.jv]
        acc = (v - self.prev_v) / (DECIMATION * self.m.opt.timestep)
        lo, hi = self.m.actuator_forcerange[self.act].T
        tau = np.clip(KP * (ctrl[:, 0, self.act] - q) - KD * v, lo, hi)   # PD force, last physics step

        # Feet contact number: +1 per foot matching gait clock, -1 if not
        contact = sens[:, -1, self.touch] > TOUCH_F          # (S)
        self.t += 1
        stance = np.sin(self.phase()[:, None] + GAIT_OFF) < 0  # reference (C)
        feet = np.sum(np.where(contact == stance, 1.0, -1.0), axis=1)
        moving = np.abs(self.cmd).max(axis=1) > CMD_MOVING

        track = np.exp(-TRACK_K * ((vx - self.cmd[:, 0]) ** 2 + (vy - self.cmd[:, 1]) ** 2))
        turn = np.exp(-TRACK_K * (yaw_rate - self.cmd[:, 2]) ** 2)
        reward = (
            7.5 * track +
            4.0 * turn +
            -0.5 * qvel[:, 2] ** 2 +                          # lin vel z
            -0.06 * np.sum(qvel[:, 3:5] ** 2, axis=1) +       # ang vel xy
            -6.0 * np.sum(R[:, 2, :2] ** 2, axis=1) +         # orientation: gravity xy
            2.0 * np.exp(-10.0 * np.sum(R[:, 2, :2] ** 2, axis=1)) +   # torso upright bonus
            -10.0 * np.abs(self.h_stand - qpos[:, 2]) +       # base height
            -5e-7 * np.sum(acc ** 2, axis=1) +              # joint acceleration
            -0.05 * np.sum((a - self.prev) ** 2, axis=1) +    # action rate
            -2.5e-5 * np.sum(tau ** 2, axis=1) +              # joint torque
            2.5 * feet * moving +                             # feet contact number, only when commanded to move
            -2.0 * np.sum((q[:, :5] - MIRROR * q[:, 5:]) ** 2, axis=1) * ~moving   # left/right symmetry at stand-still
        )
        self.track = track
        self.prev, self.prev_v = a, v
        fell = (up < 0.5) | (height < FALL_H)                # tilted past 60 deg, or collapsed
        return reward, fell, self.t >= EP_STEPS

    def show(self, viewer):
        with viewer.lock():
            mj.mj_setState(self.m, self.view_d, self.S[0], STATE)
            mj.mj_forward(self.m, self.view_d)
        viewer.sync()


class Norm:
    """Running mean / variance of observations."""

    def __init__(self):
        self.n, self.mean, self.var = 1e-4, np.zeros(OBS_DIM), np.ones(OBS_DIM)

    def __call__(self, x, update=True):
        if update:
            n = len(x)
            total = self.n + n
            delta = x.mean(0) - self.mean
            self.mean = self.mean + delta * n / total
            self.var = (self.var * self.n + x.var(0) * n + delta ** 2 * self.n * n / total) / total
            self.n = total
        x = np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -5.0, 5.0)
        return torch.as_tensor(x, dtype=torch.float32)


def mlp(n_out):
    return nn.Sequential(nn.Linear(OBS_DIM, HIDDEN), nn.ReLU(),
                         nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, n_out))


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.pi, self.v = mlp(ACT_DIM), mlp(1)
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), -1.2))   # std 0.3
        with torch.no_grad():
            self.pi[-1].weight *= 0.01   # start near action 0 = stand targets

    def dist(self, o):
        return torch.distributions.Normal(self.pi(o), self.log_std.exp())

    def value(self, o):
        return self.v(o).squeeze(-1)


def collect(env, obs, agent, norm, viewer):
    """T steps in every env. Returns (batch, next obs), or None if the viewer closed."""
    o_buf = torch.zeros(T, N_ENVS, OBS_DIM)
    a_buf = torch.zeros(T, N_ENVS, ACT_DIM)
    lp_buf, v_buf, r_buf, d_buf = (torch.zeros(T, N_ENVS) for _ in range(4))
    stats = {"falls": 0, "timeouts": 0, "ep_steps": [], "track": 0.0}
    start, dt = time.perf_counter(), DECIMATION * env.m.opt.timestep
    for t in range(T):
        o = norm(obs)
        with torch.no_grad():
            dist = agent.dist(o)
            a = dist.sample()
            o_buf[t], a_buf[t] = o, a
            lp_buf[t], v_buf[t] = dist.log_prob(a).sum(-1), agent.value(o)

        r, fell, timeout = env.step(a.numpy())
        obs = env.obs()
        boot = timeout & ~fell   # time limit, not failure: bootstrap
        if boot.any():
            with torch.no_grad():
                r[boot] += GAMMA * agent.value(norm(obs[boot], update=False)).numpy()
        done = fell | timeout
        stats["track"] += env.track.mean() / T
        stats["falls"] += int(fell.sum())
        stats["timeouts"] += int(timeout.sum())
        stats["ep_steps"] += list(env.t[done])
        for i in np.flatnonzero(done):
            env.reset(i)
        if done.any():
            obs = env.obs()
        r_buf[t], d_buf[t] = torch.as_tensor(r), torch.as_tensor(done, dtype=torch.float32)

        if viewer is not None and t % VIEW_EVERY == 0:
            if not viewer.is_running():
                return None
            env.show(viewer)
            wait = start + (t + 1) * dt - time.perf_counter()   # real-time pace
            if wait > 0:
                time.sleep(wait)
    with torch.no_grad():
        v_last = agent.value(norm(obs, update=False))

    adv, last = torch.zeros(T, N_ENVS), 0.0
    for t in reversed(range(T)):
        alive = 1.0 - d_buf[t]
        v_next = v_last if t == T - 1 else v_buf[t + 1]
        last = r_buf[t] + GAMMA * alive * v_next - v_buf[t] + GAMMA * LAM * alive * last
        adv[t] = last
    ret = adv + v_buf
    batch = (o_buf.reshape(-1, OBS_DIM), a_buf.reshape(-1, ACT_DIM),
             lp_buf.flatten(), adv.flatten(), ret.flatten())
    stats["reward"] = r_buf.mean().item()
    return batch, obs, stats


def ppo_update(agent, opt, batch):
    o, a, lp_old, adv, ret = batch
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(o)).split(MB):
            ratio = (agent.dist(o[idx]).log_prob(a[idx]).sum(-1) - lp_old[idx]).exp()
            pi_loss = -torch.min(ratio * adv[idx],
                                 ratio.clamp(1 - CLIP, 1 + CLIP) * adv[idx]).mean()
            v_loss = (agent.value(o[idx]) - ret[idx]).pow(2).mean()
            opt.zero_grad()
            (pi_loss + v_loss).backward()
            nn.utils.clip_grad_norm_(list(agent.pi.parameters()) + [agent.log_std], 0.5)
            nn.utils.clip_grad_norm_(agent.v.parameters(), 0.5)
            opt.step()
    return v_loss.item()


def load(path, agent, norm):
    ck = torch.load(path, weights_only=False)
    agent.load_state_dict(ck["agent"])
    norm.mean, norm.var, norm.n = ck["mean"], ck["var"], ck["n"]


def held_cmd():
    """Command from held keys, CMD_HI / CMD_LO per axis; nothing held = 0. Windows only, any window."""
    down = ctypes.windll.user32.GetAsyncKeyState
    v = sum((np.array(v) for k, v in KEYS.items() if down(k) & 0x8000), np.zeros(3))
    return np.where(v > 0, CMD_HI, -CMD_LO) * v


def play(path):
    """Watch saved policy (mean action), one robot, real time. Keys steer, reset on fall."""
    agent, norm = Agent(), Norm()
    load(path, agent, norm)
    env = VecEnv(1, np.random.default_rng())
    env.boxes = True
    env.reset(0)
    throw = [False]

    def on_key(k):
        if k == 32:                        # space: throw box
            throw[0] = True

    viewer = mujoco.viewer.launch_passive(env.m, env.view_d, key_callback=on_key)
    viewer.cam.distance, viewer.cam.elevation = 5, -35
    dt = DECIMATION * env.m.opt.timestep
    try:
        while viewer.is_running():
            t0 = time.perf_counter()
            if env.view_d.time < env.S[0, 0] - 1e-6:   # viewer Reset button zeroed its time
                env.reset(0)
            env.cmd[0] = cmd = held_cmd()
            env.throw_t[0] = env.t[0] if throw[0] else 1 << 30   # throw only on space
            throw[0] = False
            with torch.no_grad():
                a = agent.pi(norm(env.obs(), update=False)).numpy()
            _, fell, _ = env.step(a, resample=False)
            qpos, qvel = env.qpos_qvel()
            R = quat_to_mat(qpos[:, 3:7])[0]
            yaw = np.arctan2(R[1, 0], R[0, 0])
            with viewer.lock():   # W/S/A/D are also viewer toggles: hold them at default
                viewer.cam.type = mj.mjtCamera.mjCAMERA_TRACKING          # chase cam:
                viewer.cam.trackbodyid = env.m.body("torso").id           # follow torso,
                viewer.cam.azimuth = np.degrees(yaw)                      # sit behind
                viewer.opt.flags[mj.mjtVisFlag.mjVIS_STATIC] = 1          # D: world
                viewer.opt.flags[mj.mjtVisFlag.mjVIS_AUTOCONNECT] = 0     # A
                viewer.user_scn.flags[mj.mjtRndFlag.mjRND_WIREFRAME] = 0  # W
                viewer.user_scn.flags[mj.mjtRndFlag.mjRND_SHADOW] = 1     # S
            if env.t[0] % 5 == 0:   # 10 Hz
                w = R[2] @ qvel[0, 3:6]                            # world z spin
                vx = np.cos(yaw) * qvel[0, 0] + np.sin(yaw) * qvel[0, 1]
                vy = -np.sin(yaw) * qvel[0, 0] + np.cos(yaw) * qvel[0, 1]
                line = (f"cmd vx{cmd[0]:+.1f} vy{cmd[1]:+.1f} w{cmd[2]:+.1f}"
                        f" | vx{vx:+.2f} vy{vy:+.2f} w{w:+.2f} yaw{np.degrees(yaw):+4.0f}"
                        f" up{R[2, 2]:+.2f} h{qpos[0, 2] / env.h_stand:.2f} t{env.t[0]}")
                print("\r" + line[:shutil.get_terminal_size().columns - 1], end="", flush=True)
            if fell[0] or env.t[0] >= PLAY_STEPS:
                env.reset(0)
            env.show(viewer)
            time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        viewer.close()
        env.pool.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=1500)
    p.add_argument("--view_train", action="store_true")
    p.add_argument("--play", action="store_true")
    p.add_argument("--load", help="checkpoint to resume / play (default walk.pt)")
    args = p.parse_args()

    path = os.path.join(HERE, "walk.pt")
    torch.set_num_threads(1)   # tiny batches: extra torch threads only cost time
    if args.play:
        return play(args.load or path)
    torch.manual_seed(0)
    env = VecEnv(N_ENVS, np.random.default_rng(0))
    for i in range(N_ENVS):
        env.reset(i)
    obs = env.obs()
    agent, norm = Agent(), Norm()
    if args.load:
        load(args.load, agent, norm)
    opt = torch.optim.Adam(agent.parameters(), lr=LR)

    viewer = None
    if args.view_train:   # shows env 0
        viewer = mujoco.viewer.launch_passive(env.m, env.view_d)
        viewer.cam.type = mj.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = env.m.body("torso").id
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 5, 135, -35

    def save():   # write then swap: Ctrl+C mid-save can't corrupt walk.pt
        torch.save({"agent": agent.state_dict(), "mean": norm.mean, "var": norm.var,
                    "n": norm.n}, path + ".tmp")
        os.replace(path + ".tmp", path)

    try:
        for it in range(args.iters):
            t0 = time.time()
            env.boxes = it >= BOX_ITER
            mask = next((np.array(m, float) for end, m in CURRICULUM if it < end), np.ones(3))
            if (mask != env.cmd_mask).any():   # new stage: resample every env now
                env.cmd_mask = mask
                for i in range(N_ENVS):
                    env.new_cmd(i)
            out = collect(env, obs, agent, norm, viewer)
            if out is None:
                break
            batch, obs, s = out
            t1 = time.time()
            torch.set_num_threads(UPDATE_THREADS)   # big minibatches: threads help here
            v_loss = ppo_update(agent, opt, batch)
            torch.set_num_threads(1)
            if it % SAVE_EVERY == 0:
                save()
            t2 = time.time()
            ep = np.mean(s["ep_steps"]) * DECIMATION * env.m.opt.timestep if s["ep_steps"] else 0.0
            print(f"it {it:4d} | collect {t1 - t0:4.1f}s update {t2 - t1:4.1f}s"
                  f" | rew {s['reward']:6.3f} | track {s['track']:.2f}"
                  f" | falls {s['falls']:3d} timeouts {s['timeouts']:3d} | ep {ep:4.1f}s"
                  f" | std {agent.log_std.exp().mean().item():.3f} | vloss {v_loss:7.3f}"
                  f" | cmd0 vx{env.cmd[0, 0]:+.2f} vy{env.cmd[0, 1]:+.2f} w{env.cmd[0, 2]:+.2f}",
                  flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        save()   # keep last iters too
        if viewer is not None:
            viewer.close()
        env.pool.close()


if __name__ == "__main__":
    main()
