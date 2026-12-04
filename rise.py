"""Plain PPO: wheeled biped rises from a fold to standing.

    python rise.py --iters 800 --view_train
    python rise.py --play          # watch rise.pt
"""
import argparse
import os
import shutil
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
FOLD = np.tile([-np.pi / 2, 0.0, 0.0, 2.7], 2)
STAND = np.tile([-0.572, 0.0, 0.0, 1.0], 2)
SCALE = np.tile([1.1, 0.1, 0.3, 1.8], 2)   # leg target = STAND + SCALE * action
MIRROR = np.array([1.0, -1.0, -1.0, 1.0])  # right leg -> left: roll, yaw flip sign
KP, KD, DECIMATION = 40.0, 2.0, 4          # 400 Hz physics, 100 Hz policy
WHEEL_TAU = 8.0
NOISE = 0.05                               # rad, uniform, on the fold joints
EP_STEPS = 2000                             # 20 s
PLAY_STEPS = 2000                         # 20 s, --play only

OBS_DIM, ACT_DIM = 38, 10
N_ENVS, T = 128, 64                        # 16384 steps per update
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

    def __init__(self, n):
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
        self.S = np.zeros((n, mj.mj_stateSize(m, STATE)))
        self.t = np.zeros(n, dtype=int)
        self.prev = np.zeros((n, ACT_DIM))
        self.joint_v = np.concatenate([self.leg_v, self.wheel_v])
        self.prev_v = np.zeros((n, len(self.joint_v)))   # joint vel last policy step
        self.h_stand = self.place(STAND)[1 + 2]   # base z when standing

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

    def reset(self, i, rng):
        self.S[i] = self.place(FOLD + rng.uniform(-NOISE, NOISE, len(FOLD)))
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
            qpos[:, self.leg_q],
            qvel[:, self.leg_v],
            qvel[:, self.wheel_v],
            self.prev,
            qpos[:, 2:3],                              # height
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
        up = R[:, 2, 2]                                       # cos(tilt)
        yaw_rate = np.einsum("nj,nj->n", R[:, 2], qvel[:, 3:6])   # world z spin
        yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])              # heading; reset always starts at 0
        height = np.minimum(qpos[:, 2] / self.h_stand, 1.0)
        pose = np.exp(-np.sum((qpos[:, self.leg_q] - STAND) ** 2, axis=1))
        wheels = touch.mean(axis=1)                           # 0, 0.5 or 1
        wl, wr = qvel[:, self.wheel_v].T                      # same axis: equal = symmetric
        v = qvel[:, self.joint_v]
        acc = (v - self.prev_v) / (DECIMATION * self.m.opt.timestep)
        lo, hi = self.m.actuator_forcerange[self.legs].T
        leg_tau = np.clip(KP * (ctrl[:, 0, self.legs] - qpos[:, self.leg_q])
                          - KD * qvel[:, self.leg_v], lo, hi)   # PD force, last physics step
        tau = np.concatenate([leg_tau, ctrl[:, 0, self.wheels]], axis=1)
        q = qpos[:, self.leg_q]
        sym = np.sum((q[:, :4] - MIRROR * q[:, 4:]) ** 2, axis=1)   # left vs mirrored right
        reward = (
            height * up + 
            0.5 * pose +
            0.3 * wheels +                                   # wheels on floor (sim only)
            -0.1 * np.sum(qvel[:, 0:2] ** 2, axis=1) +       # don't roll away
            -0.05 * yaw_rate ** 2 +                          # don't spin (yaw)
            -0.05 * yaw ** 2 +                               # yaw drift from start heading
            -0.05 * np.sum(qpos[:, 0:2] ** 2, axis=1) +      # xy drift from start (reset at 0, 0)
            -0.01 * (wl - wr) ** 2 +                         # wheels spin together
            -0.01 * np.sum((a - self.prev) ** 2, axis=1) +   # action rate
            -2.5e-7 * np.sum(acc ** 2, axis=1) +             # joint acceleration
            -2.5e-5 * np.sum(tau ** 2, axis=1) +             # joint torque
            -0.5 * sym                                       # leg joint symmetry
        )
        self.prev, self.prev_v = a, v
        self.t += 1
        fell = up < 0.5                                       # tilted past 60 deg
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


def collect(env, obs, agent, norm, rng, viewer):
    """T steps in every env. Returns (batch, next obs), or None if the viewer closed."""
    o_buf = torch.zeros(T, N_ENVS, OBS_DIM)
    a_buf = torch.zeros(T, N_ENVS, ACT_DIM)
    lp_buf, v_buf, r_buf, d_buf = (torch.zeros(T, N_ENVS) for _ in range(4))
    stats = {"falls": 0, "timeouts": 0, "ep_steps": [], "stand": 0.0}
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
        qpos = env.qpos_qvel()[0]
        standing = (qpos[:, 2] > 0.9 * env.h_stand) & (quat_to_mat(qpos[:, 3:7])[:, 2, 2] > 0.95)
        stats["stand"] += standing.mean() / T
        stats["falls"] += int(fell.sum())
        stats["timeouts"] += int(timeout.sum())
        stats["ep_steps"] += list(env.t[done])
        for i in np.flatnonzero(done):
            env.reset(i, rng)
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
    rng = np.random.default_rng()
    env = VecEnv(1)
    env.reset(0, rng)
    viewer = mujoco.viewer.launch_passive(env.m, env.view_d)
    viewer.cam.type = mj.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = env.m.body("base").id
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 5, 135, -35
    dt = DECIMATION * env.m.opt.timestep
    try:
        while viewer.is_running():
            t0 = time.perf_counter()
            if env.view_d.time < env.S[0, 0] - 1e-6:   # viewer Reset button zeroed its time
                env.reset(0, rng)
            with torch.no_grad():
                a = agent.pi(norm(env.obs(), update=False)).numpy()
            _, fell, _ = env.step(a)
            if env.t[0] % 10 == 0:   # 10 Hz
                qpos, qvel = env.qpos_qvel()
                R = quat_to_mat(qpos[:, 3:7])[0]
                w = R[2] @ qvel[0, 3:6]                            # world z spin
                yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))     # heading, deg
                line = (f"x{qpos[0, 0]:+.2f} y{qpos[0, 1]:+.2f} vx{qvel[0, 0]:+.2f}"
                        f" vy{qvel[0, 1]:+.2f} w{w:+.2f} yaw{yaw:+4.0f}")
                print("\r" + line[:shutil.get_terminal_size().columns - 1], end="", flush=True)
            if fell[0] or env.t[0] >= PLAY_STEPS:
                env.reset(0, rng)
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
    p.add_argument("--load", help="checkpoint to resume training / play (default rise.pt)")
    args = p.parse_args()
    args.play |= getattr(sys, "frozen", False)   # rise.exe = rise.py --play

    path = os.path.join(HERE, "rise.pt")
    torch.set_num_threads(1)   # tiny batches: extra torch threads only cost time
    if args.play:
        return play(args.load or path)
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    env = VecEnv(N_ENVS)
    for i in range(N_ENVS):
        env.reset(i, rng)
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

    def save():   # write then swap: Ctrl+C mid-save can't corrupt rise.pt
        torch.save({"agent": agent.state_dict(), "mean": norm.mean, "var": norm.var,
                    "n": norm.n}, path + ".tmp")
        os.replace(path + ".tmp", path)

    try:
        for it in range(args.iters):
            t0 = time.time()
            out = collect(env, obs, agent, norm, rng, viewer)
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
                  f" | rew {s['reward']:6.3f} | stand {100 * s['stand']:3.0f}%"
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
