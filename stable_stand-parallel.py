"""Stand-up controller: vectorized PPO over parallel MuJoCo environments.

Vectorized architecture:

    NUM_ENVS independent MuJoCo simulations, each running the same shared
    policy/value network.

    ROLLOUT_HORIZON = 64 steps per rollout -> NUM_ENVS * 64 samples/update.

A single shared PPO policy consumes batched observations (N, 34) and emits
batched actions (N, 8). Rollouts are stored as [T, N, ...] tensors, advantages
are computed with vectorized GAE over [T, N], and PPO minibatch updates reshape
to (T*N, ...) so the existing clipped-PPO logic carries over.

Usage:

    python stable_stand-parallel.py              # train headless (GPU)
    python stable_stand-parallel.py --view_result --load <ckpt>
    python stable_stand-parallel.py --view_train --iters 500 --load <ckpt>
    python stable_stand-parallel.py --view_test               # 16 robots, single world
    python stable_stand-parallel.py --view_test --view_robots 16

"""

import argparse
import datetime
import math
import os
import sys
import time

import mujoco as mj
import mujoco.viewer
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Device (configurable via CLI --device)
# ---------------------------------------------------------------------------
_device = None


def get_device(device_str: str | None = None):
    """Get torch device, defaulting to CUDA if available, else CPU."""
    global _device
    if _device is not None:
        return _device
    if device_str:
        _device = torch.device(device_str)
    elif torch.cuda.is_available():
        _device = torch.device("cuda")
    else:
        _device = torch.device("cpu")
        print("CUDA not available, falling back to CPU. Training will be slow.")
    if _device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    return _device

SCENE_PATH = "scene.xml"

# ---------------------------------------------------------------------------
# Centralized configuration
# ---------------------------------------------------------------------------
NUM_ENVS = 16          # parallel training environments
ROLLOUT_HORIZON = 64    # steps per rollout (T)
SAMPLES_PER_UPDATE = NUM_ENVS * ROLLOUT_HORIZON
MINIBATCH = 8192        # PPO minibatch size
EPOCHS = 4              # PPO epochs per rollout

VIEW_ENVS = 16          # robots shown in --view_test
ROBOT_SPACING = 3.0     # grid spacing between viewer robots

# Task definition
START_HEIGHT = 0.65          # initial base robot height
CROUCH_HIP_PITCH = 0.70      # initial hip pitch (both legs)
CROUCH_KNEE = -1.5           # initial knee angle (both legs)

FALL_HEIGHT = 0.30           # reset if fall
MAX_TILT_DEG = 60.0          # reset if tilt too much
MAX_ABS_X = 0.5              # reset if drift
EPISODE_SECONDS = 20.0
FALL_PENALTY = 5.0           # terminal reward penalty for falling

LEG_JOINTS = [
    "left_hip_roll", "left_hip_pitch", "left_knee",
    "right_hip_roll", "right_hip_pitch", "right_knee",
]
WHEEL_JOINTS = ["left_wheel", "right_wheel"]

JOINT_CENTERS = np.array([0.0, CROUCH_HIP_PITCH, CROUCH_KNEE,
                          0.0, CROUCH_HIP_PITCH, CROUCH_KNEE], dtype=np.float64)
JOINT_HALF_RANGES = np.array([0.6, 1.2, 1.0, 0.6, 1.2, 1.0], dtype=np.float64)
LEG_KP = 60.0
LEG_KD = 3.0
LEG_TORQUE_LIMIT = 30.0
WHEEL_TORQUE = 30

ACTION_DIM = 8
OBS_DIM = 34

# PPO hyperparameters
GAMMA = 0.995
LAMBDA = 0.95
CLIP_EPS = 0.2
POLICY_LR = 5e-4
VALUE_LR = 1e-3
ENTROPY_COEF = 0.01
MAX_GRAD_NORM = 0.5

# Training success criterion (deterministic eval episodes)
EVAL_SEEDS = (11, 22, 33, 44, 55)
EVAL_EVERY = 5
EVAL_JOINT_NOISE = 0.05
EVAL_VEL_NOISE = 0.2

# Logging / run directory
LOG_BUFFER = []
RUN_DIR = None
SAVE_EVERY = 100

# ---------------------------------------------------------------------------
# Logging / run directory
# ---------------------------------------------------------------------------


def log_print(*args, **kwargs):
    print(*args, **kwargs)
    msg = " ".join(str(a) for a in args)
    LOG_BUFFER.append(msg)


def init_run_dir():
    global RUN_DIR
    now = datetime.datetime.now()
    ts = now.strftime("%m-%d-%H_%M-%S")
    run_name = f"run_stable_stand_{ts}"
    run_dir = os.path.join("weights", run_name)
    os.makedirs(run_dir, exist_ok=True)
    RUN_DIR = run_dir
    return run_dir


def save_run_log(it_cap):
    if RUN_DIR is None:
        return None
    now = datetime.datetime.now()
    ts = now.strftime("%m-%d-%H_%M-%S")
    log_name = f"stable_stand_it{it_cap}_{ts}.txt"
    log_path = os.path.join(RUN_DIR, log_name)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_BUFFER))
    return log_path


def save_run_weights(policy, norm, value_net, it_cap, best_return, success=False):
    if RUN_DIR is None:
        return None
    now = datetime.datetime.now()
    ts = now.strftime("%m-%d-%H_%M-%S")
    wname = f"stable_stand_it{it_cap}_{ts}.pt"
    wpath = os.path.join(RUN_DIR, wname)
    save_checkpoint(wpath, policy, norm,
                    {"iteration": it_cap, "success": success, "best_return": best_return},
                    value_net=value_net)
    return wpath


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------


def joint_qpos_adr(model, name):
    jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise ValueError(f"joint {name!r} not found in {SCENE_PATH}")
    return int(model.jnt_qposadr[jid])


def joint_dof_adr(model, name):
    jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise ValueError(f"joint {name!r} not found in {SCENE_PATH}")
    return int(model.jnt_dofadr[jid])


# Per-robot static info (shared across all env instances since they all use
# the same scene). The addresses are identical for every robot copy, so we
# compute them once from a single model and reuse.
_ROBOT_INFO = None


def robot_info(path=SCENE_PATH):
    """Return static precomputed ids/addresses for the scene (computed once)."""
    global _ROBOT_INFO
    if _ROBOT_INFO is None:
        model = mj.MjModel.from_xml_path(path)
        base_body = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "base")
        leg_qpos = np.array([joint_qpos_adr(model, n) for n in LEG_JOINTS])
        leg_dof = np.array([joint_dof_adr(model, n) for n in LEG_JOINTS])
        wheel_dof = np.array([joint_dof_adr(model, n) for n in WHEEL_JOINTS])
        floor_geom = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "floor")
        wheel_geoms = [
            mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "left_wheel_geom"),
            mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "right_wheel_geom"),
        ]
        total_mass = float(np.sum(model.body_mass))
        force_scale = total_mass * 9.81 / 2.0
        _ROBOT_INFO = {
            "model": model,
            "base_body": base_body,
            "leg_qpos": leg_qpos,
            "leg_dof": leg_dof,
            "wheel_dof": wheel_dof,
            "floor_geom": floor_geom,
            "wheel_geoms": wheel_geoms,
            "total_mass": total_mass,
            "force_scale": force_scale,
            "dt": float(model.opt.timestep),
            "episode_steps": int(round(EPISODE_SECONDS / model.opt.timestep)),
        }
    return _ROBOT_INFO


class RobotEnv:
    """Single MuJoCo simulation instance within a vectorized batch.

    Each instance owns an MjModel/MjData pair plus per-instance episode state,
    previous action, and RNG. All instances share the same policy/value net.
    """

    def __init__(self, env_id, path=SCENE_PATH):
        self.env_id = env_id
        info = robot_info(path)
        self.model = mj.MjModel.from_xml_path(path)
        self.data = mj.MjData(self.model)

        self.base_body = info["base_body"]
        self.leg_qpos = info["leg_qpos"]
        self.leg_dof = info["leg_dof"]
        self.wheel_dof = info["wheel_dof"]
        self.floor_geom = info["floor_geom"]
        self.wheel_geoms = info["wheel_geoms"]
        self.total_mass = info["total_mass"]
        self.force_scale = info["force_scale"]
        self.dt = info["dt"]
        self.episode_steps = info["episode_steps"]

        self.prev_action = np.zeros(ACTION_DIM, dtype=np.float64)
        self.rng = np.random.default_rng()
        self.episode_return = 0.0
        self.episode_steps_count = 0
        self.max_z = 0.0
        self.min_z = 0.0
        self.max_tilt = 0.0
        self.max_x = 0.0
        self.max_lin_vel = 0.0
        self.mean_ctrl_effort = 0.0
        self.ctrl_effort_count = 0

    def reset(self, joint_noise=0.0, vel_noise=0.0):
        """Reset this env to the deep crouch starting pose."""
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        d.qpos[2] = START_HEIGHT
        d.qpos[self.leg_qpos[0]] = 0.0
        d.qpos[self.leg_qpos[1]] = CROUCH_HIP_PITCH
        d.qpos[self.leg_qpos[2]] = CROUCH_KNEE
        d.qpos[self.leg_qpos[3]] = 0.0
        d.qpos[self.leg_qpos[4]] = CROUCH_HIP_PITCH
        d.qpos[self.leg_qpos[5]] = CROUCH_KNEE
        if joint_noise or vel_noise:
            d.qpos[2] += self.rng.uniform(-0.1, 0.1)
            for idx in range(6):
                d.qpos[self.leg_qpos[idx]] += self.rng.uniform(-joint_noise, joint_noise)
            if vel_noise:
                d.qvel[:] += vel_noise * self.rng.standard_normal(self.model.nv)
        mj.mj_forward(m, d)
        self.prev_action = np.zeros(ACTION_DIM, dtype=np.float64)
        self.episode_return = 0.0
        self.episode_steps_count = 0
        self.max_z = float(d.qpos[2])
        self.min_z = float(d.qpos[2])
        self.max_tilt = self.tilt_deg()
        self.max_x = abs(float(d.qpos[0]))
        self.max_lin_vel = 0.0
        self.mean_ctrl_effort = 0.0
        self.ctrl_effort_count = 0

    def gravity_body(self):
        R = np.asarray(self.data.xmat[self.base_body]).reshape(3, 3)
        return R.T @ np.array([0.0, 0.0, -1.0])

    def tilt_deg(self):
        return math.degrees(math.acos(max(-1.0, min(1.0, -self.gravity_body()[2]))))

    def wheel_contact_forces(self):
        """Normal contact force on each wheel, in units of half the weight."""
        d = self.data
        forces = np.zeros(2)
        vec = np.zeros(6)
        for i in range(d.ncon):
            con = d.contact[i]
            pair = {con.geom1, con.geom2}
            for k, wheel in enumerate(self.wheel_geoms):
                if pair == {wheel, self.floor_geom}:
                    mj.mj_contactForce(self.model, d, i, vec)
                    forces[k] += abs(vec[0])
        return forces / self.force_scale

    def observe(self):
        d = self.data
        R = np.asarray(d.xmat[self.base_body]).reshape(3, 3)
        gravity = R.T @ np.array([0.0, 0.0, -1.0])
        lin_vel = R.T @ d.qvel[0:3]
        ang_vel = d.qvel[3:6]
        return np.concatenate([
            gravity,
            lin_vel,
            ang_vel,
            d.qpos[self.leg_qpos],
            d.qvel[self.leg_dof],
            d.qvel[self.wheel_dof],
            self.prev_action,
            [d.qpos[2]],
            self.wheel_contact_forces(),
        ]).astype(np.float64)

    def apply_action(self, action):
        d = self.data
        targets = JOINT_CENTERS + JOINT_HALF_RANGES * action[:6]
        q = d.qpos[self.leg_qpos]
        qd = d.qvel[self.leg_dof]
        d.ctrl[:6] = np.clip(LEG_KP * (targets - q) - LEG_KD * qd,
                             -LEG_TORQUE_LIMIT, LEG_TORQUE_LIMIT)
        d.ctrl[6:] = np.clip(action[6:] * WHEEL_TORQUE, -WHEEL_TORQUE, WHEEL_TORQUE)
        mj.mj_step(self.model, d)
        self.prev_action = action.copy()

    def step_reward(self, action, prev_action):
        d = self.data

        gravity = self.gravity_body()
        tilt = gravity[0]**2 + gravity[1]**2

        vx, vy, vz = map(float, d.qvel[0:3])
        wx, wy, wz = map(float, d.qvel[3:6])

        q = d.qpos[self.leg_qpos]
        left_hip_roll, left_hip_pitch, left_knee = q[0:3]
        right_hip_roll, right_hip_pitch, right_knee = q[3:6]
        left_wheel_vel, right_wheel_vel = d.qvel[6:8]

        wheel_forces = self.wheel_contact_forces()
        wheel_support = (min(1.0, wheel_forces[0]) + min(1.0, wheel_forces[1]))

        leg_motion = float(np.sum(d.qvel[self.leg_dof] ** 2))
        ctrl_effort = float(np.sum(d.ctrl ** 2))

        r_upright = (
            -5.0 * tilt + 3.0 * math.exp(-12.0 * tilt))

        r_motion = (
            -1 * (vx**2 + vy**2)
            -0.15 * vz**2
            -0.5 * (wx**2 + wy**2)
            -2 * wz**2
        )

        symmetry_error = (
            (left_hip_pitch - right_hip_pitch) ** 2 +
            (left_knee - right_knee) ** 2 +
            (left_wheel_vel - right_wheel_vel) ** 2
        )
        r_symmetry = -2 * symmetry_error

        knee_bend = 0.5 * (abs(left_knee) + abs(right_knee))
        r_crouch = 0.30 * tilt * knee_bend

        avg_vel = 0.5 * (left_wheel_vel + right_wheel_vel)
        prev_avg_vel = 0.5 * (prev_action[6] + prev_action[7])

        sync_reward = math.exp(-(left_wheel_vel - right_wheel_vel)**2 / 2.0)
        osc_reward = 2.0 if avg_vel * prev_avg_vel < 0 else -2
        energy_penalty = 0.01 * (left_wheel_vel**2 + right_wheel_vel**2)

        r_wheel = (
            5 * sync_reward
            + 2 * osc_reward
            - energy_penalty
        )

        stable_factor = math.exp(-15.0 * tilt)
        r_leg_motion = -0.00 * stable_factor * leg_motion

        r_ctrl = -1e-5 * ctrl_effort

        r_smooth = -0.01 * float(np.sum((action - prev_action) ** 2))

        reward = (
            1.0 + r_upright + r_motion + r_symmetry + r_crouch + r_wheel
            + r_leg_motion + r_ctrl + r_smooth
        )

        return reward, {
            "upright": r_upright,
            "motion": r_motion,
            "symmetry": r_symmetry,
            "crouch": r_crouch,
            "wheel": r_wheel,
            "leg_motion": r_leg_motion,
            "ctrl": r_ctrl,
            "smooth": r_smooth,
        }

    def terminated(self):
        d = self.data
        return (
            d.qpos[2] < FALL_HEIGHT
            or self.tilt_deg() > MAX_TILT_DEG
            or abs(d.qpos[0]) > MAX_ABS_X
        )


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------


class PolicyNetwork(nn.Module):
    """Tanh-squashed Gaussian policy: observation -> mean of 8 joint commands.

    Action space: [-1, 1]^8
    """

    INIT_LOG_STD = -1.2  # std ~= 0.30

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(OBS_DIM, 64)
        self.fc2 = nn.Linear(64, 64)
        self.mu = nn.Linear(64, ACTION_DIM)
        self.log_std = nn.Parameter(torch.full((ACTION_DIM,), self.INIT_LOG_STD))

    def forward(self, obs):
        x = torch.tanh(self.fc1(obs))
        x = torch.tanh(self.fc2(x))
        return self.mu(x)

    def _tanh_squash(self, raw):
        action = torch.tanh(raw)
        log_prob_correction = torch.log(1.0 - action.pow(2) + 1e-6).sum(-1)
        return action, log_prob_correction

    @torch.no_grad()
    def act(self, obs, deterministic=True):
        mean = self.forward(obs)
        if deterministic:
            return torch.tanh(mean)
        std = torch.exp(self.log_std)
        dist = torch.distributions.Normal(mean, std)
        raw = dist.sample()
        action, _ = self._tanh_squash(raw)
        return action

    def sample(self, obs):
        mean = self.forward(obs)
        std = torch.exp(self.log_std)
        dist = torch.distributions.Normal(mean, std)
        raw = dist.sample()
        log_prob_raw = dist.log_prob(raw).sum(-1)
        action, log_prob_correction = self._tanh_squash(raw)
        log_prob = log_prob_raw - log_prob_correction
        entropy = dist.entropy().sum(-1)
        return action, raw, log_prob, entropy

    def log_prob(self, obs, raw_actions):
        mean = self.forward(obs)
        std = torch.exp(self.log_std)
        dist = torch.distributions.Normal(mean, std)
        log_prob_raw = dist.log_prob(raw_actions).sum(-1)
        action = torch.tanh(raw_actions)
        log_prob_correction = torch.log(1.0 - action.pow(2) + 1e-6).sum(-1)
        return log_prob_raw - log_prob_correction


class ValueNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(OBS_DIM, 64)
        self.fc2 = nn.Linear(64, 64)
        self.out = nn.Linear(64, 1)

    def forward(self, obs):
        x = torch.tanh(self.fc1(obs))
        x = torch.tanh(self.fc2(x))
        return self.out(x).squeeze(-1)


class RunningNorm:
    """Running mean/std for observation normalization (Welford).

    Supports both per-observation updates (eval) and batched vectorized
    updates (training rollout).
    """

    def __init__(self, dim=OBS_DIM):
        self.count = 1e-4
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.zeros(dim, dtype=np.float64)

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        self.count += 1.0
        delta = x - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (x - self.mean)

    def update_batch(self, x_batch):
        """Vectorized Welford update over a (N, D) batch."""
        x_batch = np.asarray(x_batch, dtype=np.float64)
        n = x_batch.shape[0]
        batch_mean = x_batch.mean(axis=0)
        batch_m2 = ((x_batch - batch_mean) ** 2).sum(axis=0)
        # Parallel Welford merge
        total = self.count + n
        delta = batch_mean - self.mean
        self.mean = (self.count * self.mean + n * batch_mean) / total
        self.m2 = (self.m2 + batch_m2 + delta**2 * self.count * n / total)
        self.count = total

    @property
    def std(self):
        return np.sqrt(self.m2 / self.count) + 1e-6

    def normalize(self, x):
        return (x - self.mean) / self.std


# ---------------------------------------------------------------------------
# Vectorized environment batch
# ---------------------------------------------------------------------------


class VectorRobotEnv:
    """N independent MuJoCo simulations sharing one policy."""

    def __init__(self, num_envs=NUM_ENVS, path=SCENE_PATH):
        self.num_envs = num_envs
        self.envs = [RobotEnv(i, path) for i in range(num_envs)]
        self.dt = self.envs[0].dt
        self.episode_steps = self.envs[0].episode_steps
        # Preallocate action buffer for apply step
        self.actions = np.zeros((num_envs, ACTION_DIM), dtype=np.float64)

    def reset(self, env_ids=None, joint_noise=0.0, vel_noise=0.0):
        """Reset given envs (or all). Returns obs array (N, 34)."""
        if env_ids is None:
            env_ids = range(self.num_envs)
        for i in env_ids:
            self.envs[i].reset(joint_noise=joint_noise, vel_noise=vel_noise)
        return self.observe()

    def observe(self):
        """Stack observations from all envs -> (N, 34)."""
        return np.stack([e.observe() for e in self.envs], axis=0).astype(np.float64)

    def step(self, actions):
        """Apply batched actions (N, 8), step each env, return (rewards, dones)."""
        rewards = np.zeros(self.num_envs, dtype=np.float64)
        dones = np.zeros(self.num_envs, dtype=np.bool_)
        for i in range(self.num_envs):
            action = actions[i]
            prev_action = self.envs[i].prev_action
            self.envs[i].apply_action(action)
            reward, _ = self.envs[i].step_reward(action, prev_action)
            rewards[i] = reward
            if self.envs[i].terminated():
                rewards[i] -= FALL_PENALTY
                dones[i] = True
        return rewards, dones

    def reset_env(self, env_id, joint_noise=0.0, vel_noise=0.0):
        """Reset a single env that terminated; keeps others alive."""
        self.envs[env_id].reset(joint_noise=joint_noise, vel_noise=vel_noise)

    def env_obs(self, env_id):
        return self.envs[env_id].observe()


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------


def save_checkpoint(path, policy, norm, metadata, value_net=None):
    torch.save({
        "policy": policy.state_dict(),
        "value_net": value_net.state_dict() if value_net is not None else None,
        "obs_mean": norm.mean.tolist(),
        "obs_m2": norm.m2.tolist(),
        "obs_count": float(norm.count),
        "metadata": metadata,
    }, path)


def save_current_checkpoint(policy, norm, value_net, it, best_return, success=False):
    if RUN_DIR is None:
        return None
    wname = "stable_stand_current_best.pt"
    wpath = os.path.join(RUN_DIR, wname)
    save_checkpoint(wpath, policy, norm,
                    {"iteration": it, "success": success, "best_return": best_return},
                    value_net=value_net)
    return wpath


def load_checkpoint(path, device_str=None):
    dev = get_device(device_str)
    data = torch.load(path, map_location="cpu", weights_only=True)
    policy = PolicyNetwork().to(dev)
    policy.load_state_dict(data["policy"])
    policy.eval()
    value_net = ValueNetwork().to(dev)
    if data.get("value_net") is not None:
        value_net.load_state_dict(data["value_net"])
    value_net.eval()
    norm = RunningNorm()
    norm.count = float(data.get("obs_count", 1.0))
    norm.mean = np.asarray(data["obs_mean"], dtype=np.float64)
    norm.m2 = np.asarray(data["obs_m2"], dtype=np.float64)
    return policy, norm, value_net


# ---------------------------------------------------------------------------
# Vectorized rollout collection
# ---------------------------------------------------------------------------


def collect_rollout(vecenv, policy, value_net, norm, horizon=ROLLOUT_HORIZON,
                    joint_noise=0.03, vel_noise=0.05, device_str=None):
    """Collect a fixed-horizon rollout across all envs.

    Returns GPU tensors of shape [T, N, ...] plus done/truncated masks.
    Per-env resets happen in-place so non-terminated envs keep running.
    """
    T = horizon
    N = vecenv.num_envs
    dev = get_device(device_str)

    obs_buf = torch.zeros(T, N, OBS_DIM, device=dev)
    raw_buf = torch.zeros(T, N, ACTION_DIM, device=dev)
    logprob_buf = torch.zeros(T, N, device=dev)
    entropy_buf = torch.zeros(T, N, device=dev)
    reward_buf = torch.zeros(T, N, device=dev)
    done_buf = torch.zeros(T, N, device=dev)
    value_buf = torch.zeros(T, N, device=dev)

    obs = vecenv.observe()  # (N, 34)
    norm.update_batch(obs)

    policy.eval()
    value_net.eval()
    with torch.no_grad():
        for t in range(T):
            obs_n = norm.normalize(obs)  # (N, 34)
            obs_t = torch.from_numpy(obs_n).float().to(dev)

            action_t, raw_t, log_prob_t, entropy_t = policy.sample(obs_t)
            value_t = value_net(obs_t)
            action = action_t.cpu().numpy()

            rewards, dones = vecenv.step(action)

            obs_buf[t] = obs_t
            raw_buf[t] = raw_t
            logprob_buf[t] = log_prob_t
            entropy_buf[t] = entropy_t
            value_buf[t] = value_t
            reward_buf[t] = torch.from_numpy(rewards).float().to(dev)
            done_buf[t] = torch.from_numpy(dones).float().to(dev)

            # Per-env reset for terminated envs; others continue
            reset_ids = np.nonzero(dones)[0]
            if len(reset_ids):
                for eid in reset_ids:
                    vecenv.reset_env(int(eid), joint_noise=joint_noise, vel_noise=vel_noise)
            # Refresh obs after resets (only reset envs changed)
            obs = vecenv.observe()
            norm.update_batch(obs)

    # Next-value bootstrap: value of obs at t+1 (after step t).
    # For the last timestep, compute the value of the final post-rollout obs.
    next_value_buf = torch.zeros_like(value_buf)
    next_value_buf[:-1] = value_buf[1:]

    # Value of the final observation (post-step state after the last rollout step).
    # For envs that terminated at the last step this value is irrelevant because
    # nonterminal=0 masks it out, but it's needed for non-terminated envs.
    with torch.no_grad():
        final_obs_n = norm.normalize(obs)
        final_obs_t = torch.from_numpy(final_obs_n).float().to(dev)
        next_value_buf[-1] = value_net(final_obs_t)

    # Vectorized GAE over [T, N]
    advantages = torch.zeros(T, N, device=dev)
    last_adv = torch.zeros(N, device=dev)
    boundaries = done_buf  # termination stops GAE
    for t in reversed(range(T)):
        nonterminal = 1.0 - boundaries[t]
        delta = (reward_buf[t] + GAMMA * nonterminal * next_value_buf[t] - value_buf[t])
        last_adv = delta + GAMMA * LAMBDA * nonterminal * last_adv
        advantages[t] = last_adv
    returns = advantages + value_buf

    # Normalize advantages across the whole batch
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    return {
        "obs": obs_buf.reshape(T * N, OBS_DIM),
        "raw_actions": raw_buf.reshape(T * N, ACTION_DIM),
        "log_probs_old": logprob_buf.reshape(T * N),
        "entropies": entropy_buf.reshape(T * N),
        "rewards": reward_buf.reshape(T * N),
        "dones": done_buf.reshape(T * N),
        "values": value_buf.reshape(T * N),
        "advantages": advantages.reshape(T * N),
        "returns": returns.reshape(T * N),
    }


def ppo_update(batch, policy, value_net, policy_opt, value_opt, device_str=None):
    """Perform PPO update on a flat batch of transitions.

    Returns (policy_loss_value, value_loss_value).
    """
    dev = get_device(device_str)
    obs = batch["obs"]
    raw_actions = batch["raw_actions"]
    log_probs_old = batch["log_probs_old"]
    advantages = batch["advantages"]
    returns = batch["returns"]
    entropies = batch["entropies"]

    n = obs.shape[0]
    policy_loss_val = 0.0
    value_loss_val = 0.0

    for _epoch in range(EPOCHS):
        perm = torch.randperm(n, device=dev)
        for start_i in range(0, n, MINIBATCH):
            idx = perm[start_i:start_i + MINIBATCH]

            obs_b = obs[idx].detach()
            raw_b = raw_actions[idx].detach()
            logp_old_b = log_probs_old[idx].detach()
            adv_b = advantages[idx].detach()
            ret_b = returns[idx].detach()

            log_probs = policy.log_prob(obs_b, raw_b)
            entropy = entropies[idx].detach().mean()

            ratio = torch.exp(log_probs - logp_old_b)
            surr1 = ratio * adv_b
            surr2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv_b
            policy_loss = -torch.min(surr1, surr2).mean() - ENTROPY_COEF * entropy

            policy_opt.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD_NORM)
            policy_opt.step()

            value_pred = value_net(obs_b)
            value_loss_unclipped = F.mse_loss(value_pred, ret_b)
            value_loss = value_loss_unclipped

            value_opt.zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(value_net.parameters(), MAX_GRAD_NORM)
            value_opt.step()

            policy_loss_val = policy_loss.item()
            value_loss_val = value_loss.item()

    return policy_loss_val, value_loss_val


# ---------------------------------------------------------------------------
# Evaluation (single robot, deterministic)
# ---------------------------------------------------------------------------


def evaluate_single(robot, policy, norm, joint_noise=0.0, vel_noise=0.0,
                    deterministic=True, device_str=None):
    """Run one deterministic episode on a single RobotEnv, returning eval dict."""
    dev = get_device(device_str)
    robot.reset(joint_noise=joint_noise, vel_noise=vel_noise)
    reward_terms = {
        'base': 0.0, 'upright': 0.0, 'motion': 0.0, 'symmetry': 0.0, 'crouch': 0.0,
        'wheel': 0.0, 'leg_motion': 0.0, 'ctrl': 0.0, 'smooth': 0.0
    }
    prev_action = np.zeros(ACTION_DIM, dtype=np.float64)
    total = 0.0
    steps = 0
    max_z = float(robot.data.qpos[2])
    min_z = float(robot.data.qpos[2])
    max_tilt = robot.tilt_deg()
    max_x = abs(float(robot.data.qpos[0]))
    max_lin_vel = 0.0
    mean_ctrl_effort = 0.0
    ctrl_effort_count = 0

    policy.eval()
    with torch.no_grad():
        for _ in range(robot.episode_steps):
            obs = robot.observe()
            obs_n = norm.normalize(obs)
            obs_t = torch.from_numpy(obs_n).float().unsqueeze(0).to(dev)
            action = policy.act(obs_t, deterministic=deterministic).squeeze(0).cpu().numpy()

            robot.apply_action(action)
            reward, r_terms = robot.step_reward(action, prev_action)
            reward_terms['base'] += 1.0
            for k in reward_terms:
                if k != 'base':
                    reward_terms[k] += r_terms[k]

            done = robot.terminated()
            if done:
                reward -= FALL_PENALTY
            total += reward

            z = float(robot.data.qpos[2])
            max_z = max(max_z, z)
            min_z = min(min_z, z)
            max_tilt = max(max_tilt, robot.tilt_deg())
            max_x = max(max_x, abs(float(robot.data.qpos[0])))
            lin_vel = float(np.linalg.norm(robot.data.qvel[0:3]))
            max_lin_vel = max(max_lin_vel, lin_vel)
            ctrl_effort = float(np.sum(robot.data.ctrl ** 2))
            mean_ctrl_effort += ctrl_effort
            ctrl_effort_count += 1

            prev_action = action
            steps += 1
            if done:
                break

    final = {
        "z": max_z,
        "min_z": min_z,
        "tilt": max_tilt,
        "x": max_x,
        "max_lin_vel": max_lin_vel,
        "mean_ctrl_effort": mean_ctrl_effort / max(ctrl_effort_count, 1),
        "steps": steps,
    }
    return total, steps * robot.dt, final, reward_terms


def evaluate(robot, policy, norm, device_str=None):
    results = []
    for seed in EVAL_SEEDS:
        ret, survived, final, ep_terms = evaluate_single(
            robot, policy, norm,
            joint_noise=EVAL_JOINT_NOISE, vel_noise=EVAL_VEL_NOISE,
            deterministic=True, device_str=device_str)
        results.append((ret, survived, final, ep_terms))
    return results


def is_success(results):
    for _, survived, final, _ in results:
        if survived < EPISODE_SECONDS - 1e-6:
            return False
        if final["tilt"] > 15.0:
            return False
        if abs(final["x"]) > 1.0:
            return False
    return True


# ---------------------------------------------------------------------------
# Eval state tracking (prev/best across eval calls)
# ---------------------------------------------------------------------------

_eval_prev = None
_best_episode_return = -1e18


def _delta_str(curr, prev):
    if prev is None:
        return "    --"
    d = curr - prev
    arrow = "▲" if d > 0 else ("▼" if d < 0 else "–")
    return f"{d:+.2f} {arrow}"


def evaluate_and_check_success(robot, policy, norm, value_net, it, best_return, start_time,
                               device_str=None):
    global _eval_prev, _best_episode_return

    results = evaluate(robot, policy, norm, device_str=device_str)
    n_eval = len(results)

    returns = [r[0] for r in results]
    survived = [r[1] for r in results]
    finals = [r[2] for r in results]
    ep_terms_list = [r[3] for r in results]

    mean_return = float(np.mean(returns))
    best_episode_return = float(np.max(returns))
    if best_episode_return > _best_episode_return:
        _best_episode_return = best_episode_return
    mean_survived = float(np.mean(survived))
    mean_len = float(np.mean([f["steps"] for f in finals]))
    mean_z = float(np.mean([f["z"] for f in finals]))
    mean_min_z = float(np.mean([f["min_z"] for f in finals]))
    mean_tilt = float(np.mean([f["tilt"] for f in finals]))
    mean_x = float(np.mean([f["x"] for f in finals]))
    mean_max_vel = float(np.mean([f["max_lin_vel"] for f in finals]))
    mean_ctrl = float(np.mean([f["mean_ctrl_effort"] for f in finals]))

    n_falls = sum(1 for s in survived if s < EPISODE_SECONDS - 1e-6)

    if mean_return > best_return:
        best_return = mean_return
        save_current_checkpoint(policy, norm, value_net, it, best_return, success=False)

    prev_ret = _eval_prev["mean_return"] if _eval_prev else None
    prev_surv = _eval_prev["mean_survived"] if _eval_prev else None
    ret_delta = _delta_str(mean_return, prev_ret)
    surv_delta = _delta_str(mean_survived, prev_surv)
    log_print(f"Iter {it:3d} | Eval {mean_return:9.0f} {ret_delta} | "
              f"Best {best_return:9.0f} | Survival {mean_survived:5.2f}s {surv_delta}")
    log_print("═" * 77)

    log_print("TRAIN")
    log_print(f"{'Metric':32s} {'Current':>12s} {'Δ Prev':>10s} {'Best':>12s}")
    log_print("─" * 77)

    best_return_disp = best_return if best_return > -1e17 else float("nan")
    log_print(f"{'Mean Return':32s} {mean_return:>12.0f} {_delta_str(mean_return, prev_ret):>10s} "
              f"{best_return_disp:>12.0f}")
    log_print(f"{'Best Episode Return':32s} {best_episode_return:>12.0f} {'    --':>10s} "
              f"{_best_episode_return:>12.0f}")
    prev_mean_len = _eval_prev["mean_len"] if _eval_prev else None
    best_mean_len = _eval_prev.get("best_mean_len", float("nan")) if _eval_prev else float("nan")
    log_print(f"{'Mean Length':32s} {mean_len:>10.0f} stp {_delta_str(mean_len, prev_mean_len):>9s} "
              f"{best_mean_len:>12.0f}")
    log_print(f"{'Episodes / Rollout':32s} {n_eval:>12d}")
    log_print("")

    reward_sum = {
        'base': 0.0, 'upright': 0.0, 'motion': 0.0, 'symmetry': 0.0, 'crouch': 0.0,
        'wheel': 0.0, 'leg_motion': 0.0, 'ctrl': 0.0, 'smooth': 0.0
    }
    total_steps = 0
    for ep_terms in ep_terms_list:
        total_steps += ep_terms['base']
        for k in reward_sum:
            if k != 'base':
                reward_sum[k] += ep_terms[k]

    prev_terms = _eval_prev["reward_terms"] if _eval_prev else None

    def _term_value(term):
        return reward_sum[term] / total_steps if total_steps > 0 else 0.0

    def _term_delta(term):
        if prev_terms is None or total_steps == 0:
            return "    --"
        prev_val = prev_terms.get(term, 0.0)
        prev_steps = prev_terms.get("__steps__", 0)
        prev_val = prev_val / prev_steps if prev_steps > 0 else 0.0
        return _delta_str(_term_value(term), prev_val)

    def _term_contrib(term):
        val = _term_value(term)
        total_abs = sum(abs(_term_value(t)) for t in reward_sum if t != 'base')
        if total_abs == 0:
            return 0.0
        return abs(val) / total_abs * 100.0

    log_print("REWARD BREAKDOWN (avg / step)")
    log_print(f"{'Term':32s} {'Value':>12s} {'Δ Prev':>10s} {'Contribution':>13s}")
    log_print("─" * 77)
    term_order = ['motion', 'symmetry', 'leg_motion', 'upright', 'ctrl', 'smooth', 'wheel']
    for term in term_order:
        val = _term_value(term)
        log_print(f"{term:32s} {val:>12.2f} {_term_delta(term):>10s} {_term_contrib(term):>12.1f}%")
    log_print("")

    log_print("TASK PERFORMANCE")
    log_print(f"{'Metric':32s} {'Current':>12s} {'Δ Prev':>10s} {'Best':>12s}")
    log_print("─" * 77)
    prev_mean_x = _eval_prev["mean_x"] if _eval_prev else None
    prev_max_vel = _eval_prev["mean_max_vel"] if _eval_prev else None
    log_print(f"{'Distance':32s} {abs(mean_x):>10.2f} m {_delta_str(abs(mean_x), prev_mean_x):>9s} "
              f"{_eval_prev.get('best_dist', float('nan')) if _eval_prev else float('nan'):>10.2f} m")
    log_print(f"{'Avg Forward Speed':32s} {mean_max_vel:>10.2f} m/s {_delta_str(mean_max_vel, prev_max_vel):>9s} "
              f"{_eval_prev.get('best_max_vel', float('nan')) if _eval_prev else float('nan'):>10.2f} m/s")
    log_print(f"{'Survival':32s} {mean_survived:>10.2f} s {surv_delta:>10s} "
              f"{_eval_prev.get('best_survived', float('nan')) if _eval_prev else float('nan'):>10.2f} s")
    log_print(f"{'Falls':32s} {n_falls:>12d}")
    log_print("")

    log_print("PHYSICS")
    log_print(f"{'Metric':32s} {'Current':>12s} {'Δ Prev':>10s} {'Best':>12s}")
    log_print("─" * 77)
    prev_mean_z = _eval_prev["mean_z"] if _eval_prev else None
    prev_mean_tilt = _eval_prev["mean_tilt"] if _eval_prev else None
    log_print(f"{'Height (z)':32s} {mean_z:>10.3f} {_delta_str(mean_z, prev_mean_z):>10s} "
              f"{_eval_prev.get('best_z', float('nan')) if _eval_prev else float('nan'):>10.3f}")
    log_print(f"{'Avg Tilt':32s} {mean_tilt:>8.1f}° {_delta_str(mean_tilt, prev_mean_tilt):>9s} "
              f"{_eval_prev.get('best_tilt', float('nan')) if _eval_prev else float('nan'):>10.1f}°")
    max_tilt_eval = max(f["tilt"] for f in finals)
    log_print(f"{'Max Tilt':32s} {max_tilt_eval:>8.1f}°")
    log_print("")

    log_print("ENERGY & CONTROL")
    log_print(f"{'Metric':32s} {'Current':>12s} {'Δ Prev':>10s} {'Best':>12s}")
    log_print("─" * 77)
    ctrl_cost = mean_ctrl
    prev_ctrl = _eval_prev["mean_ctrl"] if _eval_prev else None
    log_print(f"{'Control Cost':32s} {ctrl_cost:>10.2f} {_delta_str(ctrl_cost, prev_ctrl):>10s} "
              f"{_eval_prev.get('best_ctrl', float('nan')) if _eval_prev else float('nan'):>10.2f}")
    log_print("")

    _eval_prev = {
        "mean_return": mean_return,
        "mean_survived": mean_survived,
        "mean_len": mean_len,
        "mean_x": abs(mean_x),
        "mean_max_vel": mean_max_vel,
        "mean_z": mean_z,
        "mean_tilt": mean_tilt,
        "mean_ctrl": mean_ctrl,
        "best_dist": abs(mean_x),
        "best_max_vel": mean_max_vel,
        "best_survived": mean_survived,
        "best_z": mean_z,
        "best_tilt": mean_tilt,
        "best_ctrl": ctrl_cost,
        "best_mean_len": mean_len,
        "reward_terms": {**{k: reward_sum[k] for k in reward_sum}, "__steps__": total_steps},
    }

    if it > 0 and it % SAVE_EVERY == 0:
        save_run_weights(policy, norm, value_net, it, best_return)
        save_run_log(it)

    if is_success(results):
        log_print(f"SUCCESS at iteration {it}: the policy stands for the "
                  f"full {EPISODE_SECONDS:.1f}s episode in all eval runs.")
        save_current_checkpoint(policy, norm, value_net, it, best_return, success=True)
        return True, best_return, results

    return False, best_return, results


# ---------------------------------------------------------------------------
# Training (PPO) - vectorized
# ---------------------------------------------------------------------------


def train(max_iters, checkpoint_path=None, device_str=None):
    dev = get_device(device_str)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    vecenv = VectorRobotEnv(NUM_ENVS)
    # Seed each env RNG differently for diversity
    for i, e in enumerate(vecenv.envs):
        e.rng = np.random.default_rng(i)

    value_net = ValueNetwork().to(dev)
    rng = np.random.default_rng(0)

    if checkpoint_path is not None:
        print(f"Loading checkpoint from {checkpoint_path}...", flush=True)
        policy, norm, value_net = load_checkpoint(checkpoint_path)
        policy.train()
        print("  restored policy, value network, and observation normalization", flush=True)
    else:
        policy = PolicyNetwork().to(dev)
        norm = RunningNorm()

    # torch.compile needs a C++ compiler (TorchInductor) on CPU, so only use it on CUDA
    if dev.type == "cuda":
        try:
            policy = torch.compile(policy)
        except Exception:
            pass
        try:
            value_net = torch.compile(value_net)
        except Exception:
            pass

    policy_opt = torch.optim.Adam(policy.parameters(), lr=POLICY_LR)
    value_opt = torch.optim.Adam(value_net.parameters(), lr=VALUE_LR)

    init_run_dir()
    log_print(f"training PPO (vectorized): device={dev}, envs={NUM_ENVS}, "
              f"horizon={ROLLOUT_HORIZON}, samples/update={SAMPLES_PER_UPDATE}, "
              f"minibatch={MINIBATCH}, epochs={EPOCHS}, max {max_iters} iterations")

    best_return = -1e18
    start = time.time()

    for it in range(max_iters):
        # --- collect a rollout batch -------------------------------------
        batch = collect_rollout(vecenv, policy, value_net, norm,
                                horizon=ROLLOUT_HORIZON, joint_noise=0.03,
                                vel_noise=0.05, device_str=device_str)

        # --- PPO update --------------------------------------------------
        ppo_update(batch, policy, value_net, policy_opt, value_opt,
                   device_str=device_str)

        # --- evaluation / stopping criterion -----------------------------
        # Use a single RobotEnv for evaluation (deterministic, matches original)
        robot = RobotEnv(0)
        if it % EVAL_EVERY == 0:
            success, best_return, _ = evaluate_and_check_success(
                robot, policy, norm, value_net, it, best_return, start,
                device_str=device_str)
            if success:
                save_run_weights(policy, norm, value_net, it, best_return, success=True)
                save_run_log(it)
                return 0

    # Final save when the cap is reached
    save_run_weights(policy, norm, value_net, max_iters, best_return)
    save_run_log(max_iters)
    save_current_checkpoint(policy, norm, value_net, max_iters, best_return)
    log_print(f"stopped after {max_iters} iterations without meeting the success "
              f"criterion; weights and logs are saved in {RUN_DIR}.")
    return 1


# ---------------------------------------------------------------------------
# Viewer utilities
# ---------------------------------------------------------------------------


def configure_viewer_options(viewer):
    opt = viewer.opt
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
    opt.flags[mujoco.mjtVisFlag.mjVIS_COM] = True
    opt.flags[mujoco.mjtVisFlag.mjVIS_BODYBVH] = True


def view_result(checkpoint_path, device_str=None):
    dev = get_device(device_str)
    robot = RobotEnv(0)
    policy, norm, _ = load_checkpoint(checkpoint_path)
    policy.eval()

    with mujoco.viewer.launch_passive(robot.model, robot.data,
                                      show_left_ui=True, show_right_ui=True) as viewer:
        configure_viewer_options(viewer)
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -15
        viewer.cam.distance = 5.0

        episode = 0
        while viewer.is_running():
            episode += 1
            print(f"=== Episode {episode} ===", flush=True)
            robot.reset(joint_noise=0.0, vel_noise=0.0)
            prev_action = np.zeros(ACTION_DIM, dtype=np.float64)
            sim_time = 0.0

            for step in range(robot.episode_steps):
                if not viewer.is_running():
                    break
                step_start = time.perf_counter()
                obs = robot.observe()
                obs_t = torch.from_numpy(norm.normalize(obs)).float().unsqueeze(0).to(dev)
                action = policy.act(obs_t, deterministic=True).squeeze(0).cpu().numpy()
                robot.apply_action(action)
                prev_action = action.copy()
                sim_time += robot.dt
                viewer.sync()

                if step % 250 == 0:
                    print(f"  t={sim_time:4.1f}s  z={robot.data.qpos[2]:.3f}  "
                          f"tilt={robot.tilt_deg():5.1f}  x={robot.data.qpos[0]:6.2f}",
                          flush=True)

                if robot.terminated():
                    print(f"  episode ended at t={sim_time:.2f}s "
                          f"(z={robot.data.qpos[2]:.3f})", flush=True)
                    break

                time.sleep(max(0.0, robot.dt - (time.perf_counter() - step_start)))


class MultiRobotWorld:
    """Composite MuJoCo world: N robot instances in one world, sharing one policy.

    Builds a single MjModel by copying the scene's robot body N times at grid
    positions. Provides reset/observe/apply/step so a viewer loop can drive all
    robots with batched policy inference.

    Observation layout per robot (34 dims, matches RobotEnv.observe):
        gravity(3), lin_vel(3), ang_vel(3), leg_qpos(6), leg_qvel(6),
        wheel_qvel(2), prev_action(8), height(1), wheel_contact(2)
    """

    def __init__(self, view_robots):
        self.n = max(1, min(view_robots, 64))
        grid = int(math.ceil(math.sqrt(self.n)))
        self.cols = grid
        self.rows = grid

        self.base_info = robot_info()
        self.model, self.data = self._build_model()
        self.robot_infos = self._build_robot_infos()
        self.prev_actions = np.zeros((self.n, ACTION_DIM), dtype=np.float64)
        self.contact_vec = np.zeros(6)
        self.reset_all()

    def _build_model(self):
        base_info = self.base_info

        xml_head = """<mujoco model="companion_biped_multi">
  <compiler angle="radian"/>
  <option gravity="0 0 -9.81"/>
  <statistic center="0 0 0.40" extent="20"/>
  <visual>
    <global azimuth="135" elevation="-20" offwidth="1920" offheight="1080"/>
    <headlight ambient="0.4 0.4 0.4" diffuse="0.8 0.8 0.8"/>
  </visual>
  <default>
    <joint damping="1"/>
    <geom contype="2" conaffinity="1"/>
    <motor ctrlrange="-30 30" ctrllimited="true"/>
  </default>
  <actuator>
"""
        for i in range(self.n):
            xml_head += f"""    <motor name="left_hip_roll_motor_{i}" joint="left_hip_roll_{i}"/>
    <motor name="left_hip_pitch_motor_{i}" joint="left_hip_pitch_{i}"/>
    <motor name="left_knee_motor_{i}" joint="left_knee_{i}"/>
    <motor name="right_hip_roll_motor_{i}" joint="right_hip_roll_{i}"/>
    <motor name="right_hip_pitch_motor_{i}" joint="right_hip_pitch_{i}"/>
    <motor name="right_knee_motor_{i}" joint="right_knee_{i}"/>
    <motor name="left_wheel_motor_{i}" joint="left_wheel_{i}" ctrlrange="-30 30" ctrllimited="true"/>
    <motor name="right_wheel_motor_{i}" joint="right_wheel_{i}" ctrlrange="-30 30" ctrllimited="true"/>
"""
        xml_head += """  </actuator>
  <sensor>
    <gyro name="imu_gyro" site="imu_0"/>
  </sensor>
  <worldbody>
    <light pos="0 -1 2" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="40 40 0.1" contype="1" conaffinity="1" rgba="0.25 0.28 0.30 1"/>
"""

        robot_body_tpl = """    <body name="base_{i}" pos="{px} {py} 0.71">
      <freejoint name="freejoint_{i}"/>
      <geom name="base_box_{i}" type="box" size="0.14 0.18 0.10" mass="4" rgba="0.22 0.26 0.30 1"/>
      <site name="imu_{i}" pos="0 0 0" size="0.01" rgba="1 0 0 1"/>
      <body name="left_hip_{i}" pos="0 0.13 -0.07">
        <joint name="left_hip_roll_{i}" type="hinge" axis="1 0 0" range="-0.6 0.6"/>
        <geom name="left_hip_housing_{i}" type="cylinder" size="0.035 0.025" euler="0 1.57079632679 0" mass="0.3" rgba="0.12 0.14 0.16 1"/>
        <body name="left_thigh_{i}">
          <joint name="left_hip_pitch_{i}" type="hinge" axis="0 1 0" range="-1.2 1.2"/>
          <geom name="left_thigh_geom_{i}" type="box" pos="0 0 -0.15" size="0.03 0.035 0.15" mass="0.7" rgba="0.70 0.73 0.75 1"/>
          <body name="left_shin_{i}" pos="0 0 -0.30">
            <joint name="left_knee_{i}" type="hinge" axis="0 1 0" range="-2 0"/>
            <geom name="left_shin_geom_{i}" type="box" pos="0 0 -0.15" size="0.025 0.03 0.15" mass="0.5" rgba="0.70 0.73 0.75 1"/>
            <body name="left_wheel_{i}" pos="0 0 -0.30">
              <joint name="left_wheel_{i}" type="hinge" axis="0 1 0" damping="0.02"/>
              <geom name="left_wheel_geom_{i}" type="cylinder" size="0.08 0.03"
                    euler="1.57079632679 0 0" mass="0.30" rgba="0.08 0.08 0.09 1"/>
            </body>
          </body>
        </body>
      </body>
      <body name="right_hip_{i}" pos="0 -0.13 -0.07">
        <joint name="right_hip_roll_{i}" type="hinge" axis="1 0 0" range="-0.6 0.6"/>
        <geom name="right_hip_housing_{i}" type="cylinder" size="0.035 0.025" euler="0 1.57079632679 0" mass="0.3" rgba="0.12 0.14 0.16 1"/>
        <body name="right_thigh_{i}">
          <joint name="right_hip_pitch_{i}" type="hinge" axis="0 1 0" range="-1.2 1.2"/>
          <geom name="right_thigh_geom_{i}" type="box" pos="0 0 -0.15" size="0.03 0.035 0.15" mass="0.7" rgba="0.70 0.73 0.75 1"/>
          <body name="right_shin_{i}" pos="0 0 -0.30">
            <joint name="right_knee_{i}" type="hinge" axis="0 1 0" range="-2 0"/>
            <geom name="right_shin_geom_{i}" type="box" pos="0 0 -0.15" size="0.025 0.03 0.15" mass="0.5" rgba="0.70 0.73 0.75 1"/>
            <body name="right_wheel_{i}" pos="0 0 -0.30">
              <joint name="right_wheel_{i}" type="hinge" axis="0 1 0" damping="0.02"/>
              <geom name="right_wheel_geom_{i}" type="cylinder" size="0.08 0.03"
                    euler="1.57079632679 0 0" mass="0.30" rgba="0.08 0.08 0.09 1"/>
            </body>
          </body>
        </body>
      </body>
    </body>
"""

        xml_robots = ""
        for i in range(self.n):
            cx = (i % self.cols - (self.cols - 1) / 2.0) * ROBOT_SPACING
            cy = (i // self.cols - (self.rows - 1) / 2.0) * ROBOT_SPACING
            xml_robots += robot_body_tpl.format(i=i, px=cx, py=cy)

        xml_tail = """  </worldbody>
</mujoco>
"""
        xml_str = xml_head + xml_robots + xml_tail
        model = mj.MjModel.from_xml_string(xml_str)
        data = mj.MjData(model)
        return model, data

    def _build_robot_infos(self):
        model = self.model
        robot_infos = []
        for i in range(self.n):
            leg_ids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, f"{j}_{i}") for j in LEG_JOINTS]
            wheel_ids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, f"{j}_{i}") for j in WHEEL_JOINTS]
            leg_qposadr = np.array([int(model.jnt_qposadr[jid]) for jid in leg_ids])
            leg_dofadr = np.array([int(model.jnt_dofadr[jid]) for jid in leg_ids])
            wheel_dofadr = np.array([int(model.jnt_dofadr[jid]) for jid in wheel_ids])
            base_body = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, f"base_{i}")
            wheel_geoms = [
                mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, f"left_wheel_geom_{i}"),
                mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, f"right_wheel_geom_{i}"),
            ]
            floor_geom = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "floor")
            leg_act = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_ACTUATOR,
                                     f"{name}_motor_{i}") for name in LEG_JOINTS]
            wheel_act = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_ACTUATOR,
                                       f"{name}_motor_{i}") for name in WHEEL_JOINTS]
            robot_infos.append({
                "leg_qposadr": leg_qposadr,
                "leg_dofadr": leg_dofadr,
                "wheel_dofadr": wheel_dofadr,
                "base_body": base_body,
                "wheel_geoms": wheel_geoms,
                "floor_geom": floor_geom,
                "leg_act": leg_act,
                "wheel_act": wheel_act,
            })
        return robot_infos

    def reset_all(self):
        mj.mj_resetData(self.model, self.data)
        for i in range(self.n):
            fjid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, f"freejoint_{i}")
            qposadr = int(self.model.jnt_qposadr[fjid])
            cx = (i % self.cols - (self.cols - 1) / 2.0) * ROBOT_SPACING
            cy = (i // self.cols - (self.rows - 1) / 2.0) * ROBOT_SPACING
            self.data.qpos[qposadr] = cx
            self.data.qpos[qposadr + 1] = cy
            self.data.qpos[qposadr + 2] = START_HEIGHT
            self.data.qpos[qposadr + 3] = 1.0
            self.data.qpos[qposadr + 4] = 0.0
            self.data.qpos[qposadr + 5] = 0.0
            self.data.qpos[qposadr + 6] = 0.0
            for j, name in enumerate(LEG_JOINTS):
                jid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, f"{name}_{i}")
                qadr = int(self.model.jnt_qposadr[jid])
                if j == 0 or j == 3:
                    self.data.qpos[qadr] = 0.0
                elif j == 1 or j == 4:
                    self.data.qpos[qadr] = CROUCH_HIP_PITCH
                else:
                    self.data.qpos[qadr] = CROUCH_KNEE
        mj.mj_forward(self.model, self.data)

    def observe_all(self):
        obs_list = []
        for i in range(self.n):
            info = self.robot_infos[i]
            d = self.data
            R = np.asarray(d.xmat[info["base_body"]]).reshape(3, 3)
            gravity = R.T @ np.array([0.0, 0.0, -1.0])
            # Read this robot's own root velocities from its freejoint dof address
            fjid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, f"freejoint_{i}")
            fdofadr = int(self.model.jnt_dofadr[fjid])
            lin_vel = R.T @ d.qvel[fdofadr:fdofadr + 3]
            ang_vel = d.qvel[fdofadr + 3:fdofadr + 6]
            fjid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, f"freejoint_{i}")
            fqadr = int(self.model.jnt_qposadr[fjid])
            height = d.qpos[fqadr + 2]
            obs = np.concatenate([
                gravity,
                lin_vel,
                ang_vel,
                d.qpos[info["leg_qposadr"]],
                d.qvel[info["leg_dofadr"]],
                d.qvel[info["wheel_dofadr"]],
                np.zeros(ACTION_DIM),  # prev action filled below
                [height],
                np.zeros(2),
            ]).astype(np.float64)
            obs_list.append(obs)
        return np.stack(obs_list, axis=0)

    def wheel_contact_forces(self, i):
        info = self.robot_infos[i]
        forces = np.zeros(2)
        for c in range(self.data.ncon):
            con = self.data.contact[c]
            pair = {con.geom1, con.geom2}
            for k, wheel in enumerate(info["wheel_geoms"]):
                if pair == {wheel, info["floor_geom"]}:
                    mj.mj_contactForce(self.model, self.data, c, self.contact_vec)
                    forces[k] += abs(self.contact_vec[0])
        return forces / (self.base_info["total_mass"] * 9.81 / 2.0)

    def apply_actions(self, actions):
        """Apply batched actions (N, 8): PD leg targets + wheel torques."""
        d = self.data
        for i in range(self.n):
            info = self.robot_infos[i]
            targets = JOINT_CENTERS + JOINT_HALF_RANGES * actions[i, :6]
            q = d.qpos[info["leg_qposadr"]]
            qd = d.qvel[info["leg_dofadr"]]
            leg_ctrl = np.clip(LEG_KP * (targets - q) - LEG_KD * qd,
                               -LEG_TORQUE_LIMIT, LEG_TORQUE_LIMIT)
            for k, aid in enumerate(info["leg_act"]):
                d.ctrl[aid] = leg_ctrl[k]
            for k, aid in enumerate(info["wheel_act"]):
                d.ctrl[aid] = np.clip(actions[i, 6 + k] * WHEEL_TORQUE,
                                      -WHEEL_TORQUE, WHEEL_TORQUE)

    def step(self):
        mj.mj_step(self.model, self.data)

    def tilt_deg(self, i):
        info = self.robot_infos[i]
        R = np.asarray(self.data.xmat[info["base_body"]]).reshape(3, 3)
        gravity = R.T @ np.array([0.0, 0.0, -1.0])
        return math.degrees(math.acos(max(-1.0, min(1.0, -gravity[2]))))

    def terminated(self, i):
        """True if robot i has fallen, tilted too far, or drifted off its grid cell."""
        d = self.data
        info = self.robot_infos[i]
        cx = (i % self.cols - (self.cols - 1) / 2.0) * ROBOT_SPACING
        cy = (i // self.cols - (self.rows - 1) / 2.0) * ROBOT_SPACING
        fjid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, f"freejoint_{i}")
        qposadr = int(self.model.jnt_qposadr[fjid])
        z = d.qpos[qposadr + 2]
        dx = abs(d.qpos[qposadr] - cx)
        return (z < FALL_HEIGHT
                or self.tilt_deg(i) > MAX_TILT_DEG
                or dx > MAX_ABS_X)

    def reset_robot(self, i):
        """Reset a single robot to its crouch starting pose at its grid cell."""
        fjid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, f"freejoint_{i}")
        qposadr = int(self.model.jnt_qposadr[fjid])
        cx = (i % self.cols - (self.cols - 1) / 2.0) * ROBOT_SPACING
        cy = (i // self.cols - (self.rows - 1) / 2.0) * ROBOT_SPACING
        self.data.qpos[qposadr] = cx
        self.data.qpos[qposadr + 1] = cy
        self.data.qpos[qposadr + 2] = START_HEIGHT
        self.data.qpos[qposadr + 3] = 1.0
        self.data.qpos[qposadr + 4] = 0.0
        self.data.qpos[qposadr + 5] = 0.0
        self.data.qpos[qposadr + 6] = 0.0
        for j, name in enumerate(LEG_JOINTS):
            jid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, f"{name}_{i}")
            qadr = int(self.model.jnt_qposadr[jid])
            if j == 0 or j == 3:
                self.data.qpos[qadr] = 0.0
            elif j == 1 or j == 4:
                self.data.qpos[qadr] = CROUCH_HIP_PITCH
            else:
                self.data.qpos[qadr] = CROUCH_KNEE
        # zero velocities for this robot's dofs
        for name in LEG_JOINTS + WHEEL_JOINTS:
            jid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, f"{name}_{i}")
            dofadr = int(self.model.jnt_dofadr[jid])
            self.data.qvel[dofadr] = 0.0
        mj.mj_forward(self.model, self.data)


def view_test(view_robots=VIEW_ENVS, checkpoint_path=None, device_str=None):
    """Multi-robot viewer: N robots in a single MuJoCo world, same policy."""
    dev = get_device(device_str)
    world = MultiRobotWorld(view_robots)

    if checkpoint_path is not None:
        policy, norm, _ = load_checkpoint(checkpoint_path, device_str=device_str)
    else:
        policy = PolicyNetwork().to(dev)
        norm = RunningNorm()
    policy.eval()

    with mujoco.viewer.launch_passive(world.model, world.data,
                                      show_left_ui=True, show_right_ui=True) as viewer:
        configure_viewer_options(viewer)
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -20
        viewer.cam.distance = 12.0

        while viewer.is_running():
            if not viewer.is_running():
                break
            step_start = time.perf_counter()

            obs = world.observe_all()
            for i in range(world.n):
                obs[i, 23:31] = world.prev_actions[i]
                info = world.robot_infos[i]
                fjid = mj.mj_name2id(world.model, mj.mjtObj.mjOBJ_JOINT, f"freejoint_{i}")
                qposadr = int(world.model.jnt_qposadr[fjid])
                obs[i, 31] = world.data.qpos[qposadr + 2]
                obs[i, 32:34] = world.wheel_contact_forces(i)

            obs_n = norm.normalize(obs)
            obs_t = torch.from_numpy(obs_n).float().to(dev)
            with torch.no_grad():
                action_t = policy.act(obs_t, deterministic=True)
            actions = action_t.cpu().numpy()

            world.apply_actions(actions)
            world.prev_actions = actions.copy()

            world.step()
            # Reset any robots that fell/tilted so they don't stay stuck
            for i in range(world.n):
                if world.terminated(i):
                    world.reset_robot(i)
            viewer.sync()

            time.sleep(max(0.0, world.model.opt.timestep - (time.perf_counter() - step_start)))


def view_train(max_iters, checkpoint_path=None, device_str=None, view_robots=VIEW_ENVS):
    """Live training view: PPO on vectorized envs, composite multi-robot viz.

    Trains on the vectorized batch (offscreen) and renders N robots in a single
    composite MuJoCo world executing the current policy, so you can watch many
    robots learn at once.
    """
    dev = get_device(device_str)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    vecenv = VectorRobotEnv(NUM_ENVS)
    for i, e in enumerate(vecenv.envs):
        e.rng = np.random.default_rng(i)

    value_net = ValueNetwork().to(dev)
    rng = np.random.default_rng(0)

    if checkpoint_path is not None:
        print(f"Loading checkpoint from {checkpoint_path}...", flush=True)
        policy, norm, value_net = load_checkpoint(checkpoint_path, device_str=device_str)
        policy.train()
    else:
        policy = PolicyNetwork().to(dev)
        norm = RunningNorm()

    # torch.compile needs a C++ compiler (TorchInductor) on CPU, so only use it on CUDA
    if dev.type == "cuda":
        try:
            policy = torch.compile(policy)
        except Exception:
            pass
        try:
            value_net = torch.compile(value_net)
        except Exception:
            pass

    policy_opt = torch.optim.Adam(policy.parameters(), lr=POLICY_LR)
    value_opt = torch.optim.Adam(value_net.parameters(), lr=VALUE_LR)

    init_run_dir()
    log_print(f"training PPO (vectorized, live view): device={dev}, envs={NUM_ENVS}, "
              f"horizon={ROLLOUT_HORIZON}, view_robots={view_robots}")

    best_return = -1e18
    start = time.time()

    world = MultiRobotWorld(view_robots)
    # How many sim steps to run the viewer world per PPO iteration. On CPU a
    # full training iteration is slow, so we step the viz world several times
    # between syncs so the robots actually appear to move.
    VIZ_STEPS_PER_ITER = ROLLOUT_HORIZON

    with mujoco.viewer.launch_passive(world.model, world.data,
                                      show_left_ui=True, show_right_ui=True) as viewer:
        configure_viewer_options(viewer)
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -20
        viewer.cam.distance = 12.0

        for it in range(max_iters):
            if not viewer.is_running():
                break

            # --- training step (offscreen vectorized envs) -----------------
            batch = collect_rollout(vecenv, policy, value_net, norm,
                                    horizon=ROLLOUT_HORIZON, joint_noise=0.03,
                                    vel_noise=0.05, device_str=device_str)
            ppo_update(batch, policy, value_net, policy_opt, value_opt,
                       device_str=device_str)

            # --- visualization: step composite world with current policy ---
            obs = world.observe_all()
            for i in range(world.n):
                obs[i, 23:31] = world.prev_actions[i]
                info = world.robot_infos[i]
                fjid = mj.mj_name2id(world.model, mj.mjtObj.mjOBJ_JOINT,
                                     f"freejoint_{i}")
                qposadr = int(world.model.jnt_qposadr[fjid])
                obs[i, 31] = world.data.qpos[qposadr + 2]
                obs[i, 32:34] = world.wheel_contact_forces(i)

            obs_n = norm.normalize(obs)
            obs_t = torch.from_numpy(obs_n).float().to(dev)
            with torch.no_grad():
                action_t = policy.act(obs_t, deterministic=True)
            actions = action_t.cpu().numpy()

            world.apply_actions(actions)
            world.prev_actions = actions.copy()

            for _ in range(VIZ_STEPS_PER_ITER):
                if not viewer.is_running():
                    break
                step_start = time.perf_counter()
                world.step()
                # Reset any robots that fell/tilted so they don't stay stuck
                for i in range(world.n):
                    if world.terminated(i):
                        world.reset_robot(i)
                viewer.sync()
                time.sleep(max(0.0, world.model.opt.timestep - (time.perf_counter() - step_start)))

            if it % EVAL_EVERY == 0:
                robot = RobotEnv(0)
                success, best_return, _ = evaluate_and_check_success(
                    robot, policy, norm, value_net, it, best_return, start,
                    device_str=device_str)
                if success:
                    save_run_weights(policy, norm, value_net, it, best_return, success=True)
                    save_run_log(it)
                    for _ in range(100):
                        if not viewer.is_running():
                            break
                        viewer.sync()
                        time.sleep(0.05)
                    return 0

    save_run_weights(policy, norm, value_net, max_iters, best_return)
    save_run_log(max_iters)
    save_current_checkpoint(policy, norm, value_net, max_iters, best_return)
    log_print(f"stopped after {max_iters} iterations without meeting the success "
              f"criterion; weights and logs are saved in {RUN_DIR}.")
    return 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view_result", action="store_true",
                        help="replay the trained policy in the MuJoCo viewer")
    parser.add_argument("--view_train", action="store_true",
                        help="watch vectorized training live in the MuJoCo viewer")
    parser.add_argument("--view_test", action="store_true",
                        help="multi-robot viewer: N robots in one world executing the policy")
    parser.add_argument("--view_robots", type=int, default=VIEW_ENVS,
                        help=f"number of robots for --view_test / --view_train (default {VIEW_ENVS})")
    parser.add_argument("--iters", type=int, default=200,
                        help="maximum PPO iterations (default 200)")
    parser.add_argument("--load", type=str, default=None,
                        help="path to an existing .pt checkpoint to resume training from")
    parser.add_argument("--device", type=str, default=None,
                        help="torch device to use: cuda (default if available), cpu, or e.g. cuda:0")
    args = parser.parse_args()

    if args.view_result:
        if args.load is None:
            print("Error: --view_result requires --load <checkpoint_path>")
            return 1
        view_result(args.load, device_str=args.device)
        return 0
    if args.view_test:
        return view_test(view_robots=args.view_robots, checkpoint_path=args.load,
                         device_str=args.device)
    if args.view_train:
        return view_train(args.iters, checkpoint_path=args.load,
                          device_str=args.device, view_robots=args.view_robots)
    return train(args.iters, checkpoint_path=args.load, device_str=args.device)


if __name__ == "__main__":
    sys.exit(main())

