"""Plain PPO: wheeled biped drives from standing, tracking command (vx, vy, w).

    python drive.py --iters 800 --view_train
    python drive.py --play                 # watch drive.pt, drive with keys (hold)
    python drive.py --play --cmd 0.5 0 0   # fixed command, no keys
    keys: W/S vx, A/D w, left/right arrow vy; let go = stop
"""
import argparse
import ctypes
import os
import sys
import time

import mujoco as mj
import mujoco.viewer
import numpy as np
import torch
import torch.nn as nn
from mujoco import rollout

HERE = os.path.dirname(os.path.abspath(__file__))
LEGS = ["left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee",
        "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee"]
WHEELS = ["left_wheel", "right_wheel"]

# Per leg: hip pitch, hip roll, hip yaw, knee (rad)
STAND = np.tile([-0.572, 0.0, 0.0, 1.0], 2)
SCALE = np.tile([1.1, 0.1, 0.3, 1.8], 2)   # leg target = STAND + SCALE * action
MIRROR = np.array([1.0, -1.0, -1.0, 1.0])  # right leg -> left: roll, yaw flip sign
KP, KD, DECIMATION = 40.0, 2.0, 4          # 400 Hz physics, 100 Hz policy
WHEEL_TAU = 8.0
WHEEL_R, TRACK = 0.08, 0.34                # wheel radius, wheel spacing (m)
NOISE = 0.05                               # rad, uniform, on the stand joints
EP_STEPS = 2000                            # 20 s
PLAY_STEPS = 2000                          # 20 s, --play only
CMD_MAX = np.array([1.0, 0.3, 1.5])        # |vx| m/s, |vy| m/s, |w| rad/s
CMD_EVERY = 500                            # new command every 5 s
CMD_ZERO = 0.1                             # chance of zero command (stand still)
KEYS = {0x57: [1, 0, 0], 0x53: [-1, 0, 0],     # W / S: vx (Windows virtual keys)
        0x41: [0, 0, 1], 0x44: [0, 0, -1],     # A / D: w
        0x25: [0, 1, 0], 0x27: [0, -1, 0]}     # left / right arrow: vy

OBS_DIM, ACT_DIM = 41, 10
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

    def __init__(self, n, seed=0):
        m = self.m = mj.MjModel.from_xml_path(os.path.join(HERE, "scene.xml"))
        self.legs = [m.actuator(j + "_motor").id for j in LEGS]
        self.wheels = [m.actuator(j + "_motor").id for j in WHEELS]
        # Leg motors -> PD servos: force = KP (ctrl - q) - KD qd, clipped to the
        # motor torque limit. Runs every physics step inside rollout.
        m.actuator_forcerange[self.legs] = m.actuator_ctrlrange[self.legs]
        m.actuator_forcelimited[self.legs] = True
        m.actuator_ctrllimited[self.legs] = False
        m.actuator_gainprm[self.legs, 0] = KP
        m.actuator_biastype[self.legs] = mj.mjtBias.mjBIAS_AFFINE
        m.actuator_biasprm[self.legs, :3] = [0.0, -KP, -KD]

        self.leg_q = np.array([m.joint(j).qposadr[0] for j in LEGS])
        self.leg_v = np.array([m.joint(j).dofadr[0] for j in LEGS])
        self.wheel_v = np.array([m.joint(j).dofadr[0] for j in WHEELS])
        self.floor = m.geom("floor").id
        self.touch = [m.sensor(j + "_touch").adr[0] for j in WHEELS]
        self.d = mj.MjData(m)            # scratch for resets
        self.view_d = mj.MjData(m)       # what the viewer shows (env 0)
        nthread = os.cpu_count()
        self.datas = [mj.MjData(m) for _ in range(nthread)]
        self.pool = rollout.Rollout(nthread=nthread)

        self.n = n
        self.rng = np.random.default_rng(seed)
        self.fixed = None                # set to (vx, vy, w) to pin the command
        self.S = np.zeros((n, mj.mj_stateSize(m, STATE)))
        self.t = np.zeros(n, dtype=int)
        self.cmd = np.zeros((n, 3))
        self.prev = np.zeros((n, ACT_DIM))
        self.joint_v = np.concatenate([self.leg_v, self.wheel_v])
        self.prev_v = np.zeros((n, len(self.joint_v)))   # joint vel last policy step
        self.err = 0.0                                   # mean xy speed error, last step
        self.h_stand = self.place(STAND)[1 + 2]          # base z when standing

    def place(self, q):
        """State with leg angles q, the lowest part just above the floor."""
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        d.qpos[self.leg_q] = q
        mj.mj_kinematics(m, d)
        low = min(mj.mj_geomDistance(m, d, g, self.floor, 2.0, None)
                  for g in range(m.ngeom) if g != self.floor)
        d.qpos[2] += 0.002 - low
        s = np.zeros(self.S.shape[1])
        mj.mj_getState(m, d, s, STATE)
        return s

    def sample_cmd(self, idx):
        if self.fixed is not None:
            self.cmd[idx] = self.fixed
            return
        c = self.rng.uniform(-CMD_MAX, CMD_MAX, (len(idx), 3))
        c[self.rng.random(len(idx)) < CMD_ZERO] = 0.0
        self.cmd[idx] = c

    def reset(self, i):
        self.S[i] = self.place(STAND + self.rng.uniform(-NOISE, NOISE, len(STAND)))
        self.t[i], self.prev[i], self.prev_v[i] = 0, 0.0, 0.0
        self.sample_cmd([i])

    def qpos_qvel(self):
        nq = self.m.nq
        return self.S[:, 1:1 + nq], self.S[:, 1 + nq:]

    def obs(self):
        qpos, qvel = self.qpos_qvel()
        R = quat_to_mat(qpos[:, 3:7])
        return np.concatenate([
            -R[:, 2],                                  # gravity in base frame
            np.einsum("nji,nj->ni", R, qvel[:, 0:3]),  # base linear velocity
            qvel[:, 3:6],                              # base angular velocity
            qpos[:, self.leg_q],
            qvel[:, self.leg_v],
            qvel[:, self.wheel_v],
            self.prev,
            qpos[:, 2:3],                              # height
            self.cmd,                                  # (vx, vy, w) command
        ], axis=1)

    def step(self, a):
        a = np.clip(a, -1.0, 1.0)
        ctrl = np.zeros((self.n, 1, self.m.nu))
        ctrl[:, 0, self.legs] = STAND + SCALE * a[:, :8]
        ctrl[:, 0, self.wheels] = WHEEL_TAU * a[:, 8:]
        states, sens = self.pool.rollout(self.m, self.datas, self.S, ctrl, nstep=DECIMATION)
        self.S = states[:, -1].copy()
        touch = sens[:, -1, self.touch] > 0                   # (N, 2) wheel on floor (sim only)

        qpos, qvel = self.qpos_qvel()
        R = quat_to_mat(qpos[:, 3:7])
        g = R[:, 2]                                           # world up in base frame
        yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        vx = c * qvel[:, 0] + s * qvel[:, 1]                  # heading-frame velocity
        vy = -s * qvel[:, 0] + c * qvel[:, 1]
        wz = np.einsum("nj,nj->n", g, qvel[:, 3:6])           # world z spin
        lin_err = (self.cmd[:, 0] - vx) ** 2 + (self.cmd[:, 1] - vy) ** 2
        ang_err = (self.cmd[:, 2] - wz) ** 2

        wl, wr = qvel[:, self.wheel_v].T                      # same axis: equal = straight
        wheel_sym = (wl - wr + self.cmd[:, 2] * TRACK / WHEEL_R) ** 2   # diff the turn needs
        v = qvel[:, self.joint_v]
        acc = (v - self.prev_v) / (DECIMATION * self.m.opt.timestep)
        lo, hi = self.m.actuator_forcerange[self.legs].T
        leg_tau = np.clip(KP * (ctrl[:, 0, self.legs] - qpos[:, self.leg_q])
                          - KD * qvel[:, self.leg_v], lo, hi)   # PD force, last physics step
        tau = np.concatenate([leg_tau, ctrl[:, 0, self.wheels]], axis=1)
        q = qpos[:, self.leg_q]
        sym = np.sum((q[:, :4] - MIRROR * q[:, 4:]) ** 2, axis=1)   # left vs mirrored right
        reward = (
            7.5 * np.exp(-4 * lin_err) +                     # lin. velocity tracking
            4.0 * np.exp(-4 * ang_err) +                     # ang. velocity tracking
            -0.5 * qvel[:, 2] ** 2 +                         # lin. velocity z
            -0.06 * np.sum(qvel[:, 3:5] ** 2, axis=1) +      # ang. velocity xy
            -6.0 * np.sum(g[:, :2] ** 2, axis=1) +           # orientation
            -10.0 * np.abs(self.h_stand - qpos[:, 2]) +      # base height
            -2.5e-7 * np.sum(acc ** 2, axis=1) +             # joint acceleration
            -0.01 * np.sum((a - self.prev) ** 2, axis=1) +   # action rate
            -2.5e-5 * np.sum(tau ** 2, axis=1) +             # joint torque
            -0.01 * wheel_sym +                              # wheel speed symmetry
            -0.5 * sym +                                     # leg joint symmetry
            1.0 * touch.mean(axis=1)                         # wheels on floor (sim only)
        )
        self.err = np.sqrt(lin_err).mean()
        self.prev, self.prev_v = a, v
        self.t += 1
        new = np.flatnonzero(self.t % CMD_EVERY == 0)
        if len(new):
            self.sample_cmd(new)
        fell = g[:, 2] < 0.5                                  # tilted past 60 deg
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
    return nn.Sequential(nn.Linear(OBS_DIM, 256), nn.Tanh(),
                         nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, n_out))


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
    """T steps in every env. Returns (batch, next obs, stats), or None if the viewer closed."""
    o_buf = torch.zeros(T, N_ENVS, OBS_DIM)
    a_buf = torch.zeros(T, N_ENVS, ACT_DIM)
    lp_buf, v_buf, r_buf, d_buf = (torch.zeros(T, N_ENVS) for _ in range(4))
    stats = {"falls": 0, "timeouts": 0, "ep_steps": [], "err": 0.0}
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
        stats["err"] += env.err / T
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


def track_camera(viewer, m):
    viewer.cam.type = mj.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = m.body("base").id
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 5, 135, -35


def load(path, agent, norm):
    ck = torch.load(path, weights_only=False)
    agent.load_state_dict(ck["agent"])
    norm.mean, norm.var, norm.n = ck["mean"], ck["var"], ck.get("n", 1e6)


def held_cmd():
    """Command from held keys, CMD_MAX per axis; nothing held = 0. Windows only, any window."""
    down = ctypes.windll.user32.GetAsyncKeyState
    return CMD_MAX * sum((np.array(v) for k, v in KEYS.items() if down(k) & 0x8000), np.zeros(3))


def play(cmd, path):
    """Watch saved policy (mean action), one robot, real time. Resets on fall / PLAY_STEPS."""
    agent, norm = Agent(), Norm()
    load(path, agent, norm)
    env = VecEnv(1, seed=None)
    env.fixed = np.zeros(3) if cmd is None else cmd
    env.reset(0)
    viewer = mujoco.viewer.launch_passive(env.m, env.view_d)
    viewer.cam.distance, viewer.cam.elevation = 2.5, -20
    dt = DECIMATION * env.m.opt.timestep
    try:
        while viewer.is_running():
            t0 = time.perf_counter()
            if env.view_d.time < env.S[0, 0] - 1e-6:   # viewer Reset button zeroed its time
                env.reset(0)
            if cmd is None:
                env.fixed = env.cmd[0] = held_cmd()
            with torch.no_grad():
                a = agent.pi(norm(env.obs(), update=False)).numpy()
            _, fell, _ = env.step(a)
            qpos, qvel = env.qpos_qvel()
            R = quat_to_mat(qpos[:, 3:7])[0]
            yaw = np.arctan2(R[1, 0], R[0, 0])
            with viewer.lock():   # W/S/A/D are also viewer toggles: hold them at default
                viewer.cam.type = mj.mjtCamera.mjCAMERA_TRACKING          # chase cam:
                viewer.cam.trackbodyid = env.m.body("base").id            # follow base,
                viewer.cam.azimuth = np.degrees(yaw)                      # sit behind
                viewer.opt.flags[mj.mjtVisFlag.mjVIS_STATIC] = 1          # D: world
                viewer.opt.flags[mj.mjtVisFlag.mjVIS_AUTOCONNECT] = 0     # A
                viewer.user_scn.flags[mj.mjtRndFlag.mjRND_WIREFRAME] = 0  # W
                viewer.user_scn.flags[mj.mjtRndFlag.mjRND_SHADOW] = 1     # S
            if env.t[0] % 10 == 0:   # 10 Hz info box, top left
                vx = np.cos(yaw) * qvel[0, 0] + np.sin(yaw) * qvel[0, 1]
                vy = -np.sin(yaw) * qvel[0, 0] + np.cos(yaw) * qvel[0, 1]
                w = R[2] @ qvel[0, 3:6]
                c = env.cmd[0]
                viewer.set_texts((None, mj.mjtGridPos.mjGRID_TOPLEFT,
                                  "\nvx / x\nvy / y\nw / yaw",
                                  f"cmd    actual   pose\n"
                                  f"{c[0]:+.2f}  {vx:+.2f}  {qpos[0, 0]:+6.2f} m\n"
                                  f"{c[1]:+.2f}  {vy:+.2f}  {qpos[0, 1]:+6.2f} m\n"
                                  f"{c[2]:+.2f}  {w:+.2f}  {np.degrees(yaw):+6.0f} deg"))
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
    p.add_argument("--iters", type=int, default=800)
    p.add_argument("--view_train", action="store_true")
    p.add_argument("--play", action="store_true")
    p.add_argument("--cmd", type=float, nargs=3, metavar=("VX", "VY", "W"))
    p.add_argument("--load", help="checkpoint to resume training / play (default drive.pt)")
    args = p.parse_args()
    args.play |= getattr(sys, "frozen", False)   # drive.exe = drive.py --play

    path = os.path.join(HERE, "drive.pt")
    torch.set_num_threads(1)   # tiny batches: extra torch threads only cost time
    if args.play:
        return play(args.cmd, args.load or path)
    torch.manual_seed(0)
    env = VecEnv(N_ENVS, seed=0)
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
        track_camera(viewer, env.m)

    def save():   # write then swap: Ctrl+C mid-save can't corrupt drive.pt
        torch.save({"agent": agent.state_dict(), "mean": norm.mean, "var": norm.var,
                    "n": norm.n}, path + ".tmp")
        os.replace(path + ".tmp", path)

    try:
        for it in range(args.iters):
            t0 = time.time()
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
                  f" | rew {s['reward']:6.3f} | v err {s['err']:.2f} m/s"
                  f" | falls {s['falls']:3d} timeouts {s['timeouts']:3d} | ep {ep:4.1f}s"
                  f" | std {agent.log_std.exp().mean().item():.3f} | vloss {v_loss:7.3f}",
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
