"""Plain PPO: gripper-foot biped starts standing, puts torso on top of static box in front.

    python mount.py --iters 1500 --load rise.pt   # warm start from standing policy
    python mount.py --play                        # watch mount.pt
"""
import argparse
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
SIDE = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "foot_grip"]
JOINTS = [f"{s}_{j}" for s in ("left", "right") for j in SIDE]
GRIP = [5, 11]                             # foot_grip index in JOINTS (heel mirrors it)

# Per leg: hip pitch, hip roll, hip yaw, knee, ankle pitch, foot grip (rad)
STAND = np.tile([-0.572, 0.0, 0.0, 1.0, -0.428, 0.0], 2)     # ankle = -(hip + knee): foot flat
SCALE = np.tile([1.1, 0.1, 0.3, 1.8, 0.9, 0.8], 2)          # target = STAND + SCALE * action
MIRROR = np.array([1.0, -1.0, -1.0, 1.0, 1.0, 1.0])         # right leg -> left: roll, yaw flip sign
KP, KD, DECIMATION = 40.0, 2.0, 4          # 400 Hz physics, 100 Hz policy
NOISE = 0.05                               # rad, uniform, on the stand joints
EP_STEPS = 1000                            # 10 s
PLAY_STEPS = 1000                          # 10 s, --play only
FALL_H = 0.5                               # base below 50% stand height = fell

IN = 0.0254
STAGE = np.array([24, 36, 36]) * IN / 2    # whole counter half sides: x, y, z (m)
MID_HY = 0.37                              # grooved middle box half y: clears hips + legs (shins reach y 0.36); blocks fill rest
STAGE_GAP = 0.35                           # m, base (start) to box near face (scaled feet reach ~0.25)
STAGE_X = STAGE_GAP + STAGE[0]             # box center x (robot faces +x)
TOP = 2 * STAGE[2]                         # box top z
TORSO_R = 0.12                             # torso cylinder radius (scene.xml)
GROOVE_R, GROOVE_D = 0.13, 0.12            # m, half-cylinder groove along y in box top: radius, depth
GROOVE_N = 64                              # boxes that build groove curve
GROOVE_FLOOR = TOP - GROOVE_D              # groove bottom z
GROOVE_X = 0.2 - STAGE[0]                  # groove axis x from counter center: 0.2 m behind near face
GOAL = np.array([STAGE_X + GROOVE_X, 0.0, GROOVE_FLOOR + TORSO_R])   # base pos: torso resting in groove
HOLE = np.array([STAGE_X + GROOVE_X, 0.0, GROOVE_FLOOR + GROOVE_R])  # groove cylinder center (world)

OBS_DIM, ACT_DIM = 46, 12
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


def stage_parts():
    """Counter (no CSG in MuJoCo): middle box minus groove + solid block each side (y).
    Middle = near block + far block + columns under groove curve.
    Returns [(x, y offset from counter center, half x, half y, height)]."""
    hx, cz = STAGE[0], GROOVE_FLOOR + GROOVE_R               # groove axis height
    w = np.sqrt(GROOVE_R ** 2 - (cz - TOP) ** 2)             # groove half width at top
    near, far = (GROOVE_X - w + hx) / 2, (hx - GROOVE_X - w) / 2   # half x of blocks around groove
    parts = [(-hx + near, 0.0, near, MID_HY, TOP), (hx - far, 0.0, far, MID_HY, TOP)]
    dx = w / GROOVE_N                                        # column half width
    for u in np.linspace(-w + dx, w - dx, GROOVE_N):
        parts.append((GROOVE_X + u, 0.0, dx, MID_HY, cz - np.sqrt(GROOVE_R ** 2 - u ** 2)))
    side = (STAGE[1] - MID_HY) / 2                           # side block half y
    parts += [(0.0, s * (MID_HY + side), hx, side, TOP) for s in (-1, 1)]
    return parts


def build_model():
    """scene.xml + static grooved counter in front of robot. Collides like floor."""
    spec = mj.MjSpec.from_file(os.path.join(HERE, "scene.xml"))
    for k, (x, y, hx, hy, h) in enumerate(stage_parts()):
        spec.worldbody.add_geom(name=f"stage{k}", type=mj.mjtGeom.mjGEOM_BOX,
                                size=[hx, hy, h / 2], pos=[STAGE_X + x, y, h / 2],
                                contype=1, conaffinity=30, rgba=[0.55, 0.45, 0.35, 1])
    return spec.compile()


def on_top(qpos):
    """Base above groove bottom, inside box footprint."""
    return ((np.abs(qpos[:, 0] - STAGE_X) < STAGE[0]) & (np.abs(qpos[:, 1]) < STAGE[1])
            & (qpos[:, 2] > GROOVE_FLOOR))


class VecEnv:
    """N robots, stepped together in C threads by mujoco.rollout."""

    def __init__(self, n, rng):
        m = self.m = build_model()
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
        self.mirror_q = np.array([m.joint(JOINTS[g] + "_mirror").qposadr[0] for g in GRIP])
        self.lo, self.hi = m.jnt_range[[m.joint(j).id for j in JOINTS]].T
        self.floor = m.geom("floor").id
        box_b = m.body("box").id                               # throw box: stays parked
        self.robot_g = [g for g in range(m.ngeom) if m.geom_bodyid[g] not in (0, box_b)]
        self.d = mj.MjData(m)            # scratch for resets
        self.view_d = mj.MjData(m)       # what the viewer shows (env 0)
        nthread = os.cpu_count()
        self.datas = [mj.MjData(m) for _ in range(nthread)]
        self.pool = rollout.Rollout(nthread=nthread)
        self.rng = rng

        self.n = n
        self.S = np.zeros((n, mj.mj_stateSize(m, STATE)))
        self.t = np.zeros(n, dtype=int)
        self.prev = np.zeros((n, ACT_DIM))
        self.prev_v = np.zeros((n, len(JOINTS)))   # joint vel last policy step
        self.h_stand = self.place(STAND)[1 + 2]    # base z when standing

    def place(self, q):
        """State with joint angles q, the lowest part just above the floor."""
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        d.qpos[self.jq] = q
        d.qpos[self.mirror_q] = q[GRIP]           # heel matches toe
        mj.mj_kinematics(m, d)
        low = min(mj.mj_geomDistance(m, d, g, self.floor, 2.0, None) for g in self.robot_g)
        d.qpos[2] += 0.002 - low
        s = np.zeros(self.S.shape[1])
        mj.mj_getState(m, d, s, STATE)
        return s

    def reset(self, i):
        q = np.clip(STAND + self.rng.uniform(-NOISE, NOISE, len(STAND)), self.lo, self.hi)
        self.S[i] = self.place(q)
        self.t[i], self.prev[i], self.prev_v[i] = 0, 0.0, 0.0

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
            qpos[:, self.jq],
            qvel[:, self.jv],
            self.prev,
            qpos[:, 2:3],                              # height
        ], axis=1)

    def step(self, a):
        a = np.clip(a, -1.0, 1.0)
        ctrl = np.zeros((self.n, 1, self.m.nu))
        ctrl[:, 0, self.act] = STAND + SCALE * a
        states, _ = self.pool.rollout(self.m, self.datas, self.S, ctrl, nstep=DECIMATION)
        self.S = states[:, -1].copy()
        qpos, qvel = self.qpos_qvel()
        R = quat_to_mat(qpos[:, 3:7])
        up = R[:, 2, 2]                                       # cos(tilt)
        yaw_rate = np.einsum("nj,nj->n", R[:, 2], qvel[:, 3:6])   # world z spin
        yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])              # heading; reset always starts at 0
        height = np.minimum(qpos[:, 2] / self.h_stand, 1.0)
        q, v = qpos[:, self.jq], qvel[:, self.jv]
        pose = np.exp(-np.sum((q - STAND) ** 2, axis=1))
        acc = (v - self.prev_v) / (DECIMATION * self.m.opt.timestep)
        lo, hi = self.m.actuator_forcerange[self.act].T
        tau = np.clip(KP * (ctrl[:, 0, self.act] - q) - KD * v, lo, hi)   # PD force, last physics step
        sym = np.sum((q[:, :6] - MIRROR * q[:, 6:]) ** 2, axis=1)       # left vs mirrored right
        still = np.exp(-np.sum(qvel[:, 0:6] ** 2, axis=1))                 # base not moving (stats only)
        on = on_top(qpos)
        dp = qpos[:, 0:3] - HOLE                             # torso center - hole center
        reward = (                                           # same as rise.py
            # height * up +
            0.5 * pose +
            -0.1 * np.sum(qvel[:, 0:2] ** 2, axis=1) +       # don't slide away
            -0.05 * yaw_rate ** 2 +                          # don't spin (yaw)
            # -0.05 * yaw ** 2 +                               # yaw drift from start heading
            # -0.05 * np.sum(qpos[:, 0:2] ** 2, axis=1) +      # xy drift from start (reset at 0, 0)
            -0.02 * np.sum((a - self.prev) ** 2, axis=1) +   # action rate
            -2.5e-7 * np.sum(acc ** 2, axis=1) +             # joint acceleration
            -2.5e-5 * np.sum(tau ** 2, axis=1) +             # joint torque
            -0.5 * sym +                                     # leg joint symmetry
            -0.75 * dp[:, 0] ** 2 +                           # px: torso to hole x
            -0.5 * dp[:, 1] ** 2 +                           # py: torso to hole y
            -1.0 * dp[:, 2] ** 2                             # pz: torso to hole z
        )
        self.prev, self.prev_v = a, v
        self.t += 1
        fell = qpos[:, 2] < FALL_H * self.h_stand            # collapsed on floor / fell off box
        self.mounted = on & (still > 0.5)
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
    """T steps in every env. Returns (batch, next obs), or None if the viewer closed."""
    o_buf = torch.zeros(T, N_ENVS, OBS_DIM)
    a_buf = torch.zeros(T, N_ENVS, ACT_DIM)
    lp_buf, v_buf, r_buf, d_buf = (torch.zeros(T, N_ENVS) for _ in range(4))
    stats = {"falls": 0, "timeouts": 0, "ep_steps": [], "mount": 0.0}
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
        stats["mount"] += env.mounted.mean() / T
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
    norm.mean, norm.var, norm.n = ck["mean"], ck["var"], ck.get("n", 1e6)


def play(path):
    """Watch saved policy (mean action), one robot, real time. Resets on fall / PLAY_STEPS."""
    agent, norm = Agent(), Norm()
    load(path, agent, norm)
    env = VecEnv(1, np.random.default_rng())
    env.reset(0)
    viewer = mujoco.viewer.launch_passive(env.m, env.view_d)
    viewer.cam.type = mj.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = env.m.body("base").id
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 5, 135, -35
    dt = DECIMATION * env.m.opt.timestep
    try:
        while viewer.is_running():
            t0 = time.perf_counter()
            if env.view_d.time < env.S[0, 0] - 1e-6:   # viewer Reset button zeroed its time
                env.reset(0)
            with torch.no_grad():
                a = agent.pi(norm(env.obs(), update=False)).numpy()
            _, fell, _ = env.step(a)
            if env.t[0] % 10 == 0:   # 10 Hz
                qpos, qvel = env.qpos_qvel()
                R = quat_to_mat(qpos[:, 3:7])[0]
                line = (f"x{qpos[0, 0]:+.2f} y{qpos[0, 1]:+.2f} z{qpos[0, 2]:.2f}"
                        f" goal-z{GOAL[2]:.2f} up{R[2, 2]:+.2f} on{int(on_top(qpos)[0])}"
                        f" mounted{int(env.mounted[0])} t{env.t[0]}")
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
    p.add_argument("--load", help="checkpoint to resume training / play (default mount.pt)")
    args = p.parse_args()

    path = os.path.join(HERE, "mount.pt")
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
        viewer.cam.trackbodyid = env.m.body("base").id
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 5, 135, -35

    def save():   # write then swap: Ctrl+C mid-save can't corrupt mount.pt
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
                  f" | rew {s['reward']:6.3f} | mount {100 * s['mount']:3.0f}%"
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
