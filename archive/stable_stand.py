"""Stand-up controller: a neural network that raises the wheeled biped.

The robot now rides on two driven wheels instead of point feet (see
`scene.xml` / `robot.urdf`), so the pitch axis -- which was uncontrollable
with point contacts -- can be stabilized by driving the wheels, like a
Segway. That makes standing up from a crouch a well-posed control problem.

`stand.py` starts the robot in a deep crouch and trains a neural network
that

  1. sends target angles to the six leg joints (hip roll/pitch and knee per
     leg), which a low-level PD loop turns into motor torques, and
  2. sends torque commands to the two wheel motors to keep the base upright
     and roughly in place.

Architecture (PyTorch):

    observation (34) -> Linear(34, 64) -> tanh
                     -> Linear(64, 64) -> tanh
                     -> Linear(64, 8)  -> mean of a diagonal Gaussian
    action           -> 8 joint commands (6 leg targets + 2 wheel torques)

A separate value network (34 -> 64 -> 64 -> 1) supplies the baseline for
PPO's advantage estimate. Training uses the standard clipped PPO objective
with GAE, minibatches and several epochs per rollout batch, which is far
more sample-efficient here than the finite-difference search first tried.

Observation (34-d):
    gravity vector in the base frame (3), base linear velocity in the base
    frame (3), base angular velocity (3), leg joint positions (6), leg joint
    velocities (6), wheel angular velocities (2), previous action (8), base
    height (1), wheel contact forces normalised by half the robot's weight
    (2).

The training loop runs until the policy passes the success criterion
(standing for the full episode in every evaluation run) or the iteration
cap is reached, then saves `stable_stand_policy.pt`.

Run it with:

    python stable_stand.py                       # train (headless) until the criterion is met
    python stable_stand.py --view_result         # replay the trained policy in the viewer
    python stable_stand.py --view_train          # watch training live (see failures & resets)
    python stable_stand.py --view_train --iters 500 --load stable_stand_policy.pt  # resume training from a checkpoint
"""

import argparse
import datetime
import math
import os
import shutil
import sys
import time

import mujoco as mj
import mujoco.viewer
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Device abstraction
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SCENE_PATH = "scene.xml"

# ---------------------------------------------------------------------------
# Logging / run directory
# ---------------------------------------------------------------------------

LOG_BUFFER = []        # accumulates all log lines for the current run
RUN_DIR = None         # timestamped run directory under weights/
SAVE_EVERY = 100        # save weights + logs every N iterations


def log_print(*args, **kwargs):
    """Print to stdout and append to the run log buffer."""
    print(*args, **kwargs)
    msg = " ".join(str(a) for a in args)
    LOG_BUFFER.append(msg)


def init_run_dir():
    """Create a timestamped run directory under weights/."""
    global RUN_DIR
    now = datetime.datetime.now()
    month = now.strftime("%b").lower()
    day = now.strftime("%d").lstrip("0")
    hour_12 = now.strftime("%I").lstrip("0")
    minute = now.strftime("%M")
    ampm = now.strftime("%p").lower()
    ts = f"{month}{day}_{hour_12}.{minute}{ampm}"
    run_name = f"run_stable_stand_{ts}"
    run_dir = os.path.join("weights", run_name)
    os.makedirs(run_dir, exist_ok=True)
    RUN_DIR = run_dir
    return run_dir


def save_run_log(it_cap):
    """Save the accumulated log to a .txt file in RUN_DIR."""
    if RUN_DIR is None:
        return None
    now = datetime.datetime.now()
    month = now.strftime("%b").lower()
    day = now.strftime("%d").lstrip("0")
    hour_12 = now.strftime("%I").lstrip("0")
    minute = now.strftime("%M")
    ampm = now.strftime("%p").lower()
    ts = f"{month}{day}_{hour_12}.{minute}{ampm}"
    log_name = f"stable_stand_it{it_cap}_{ts}.txt"
    log_path = os.path.join(RUN_DIR, log_name)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_BUFFER))
    return log_path


def save_run_weights(policy, norm, it_cap, best_return, success=False):
    """Save the best weights to RUN_DIR."""
    if RUN_DIR is None:
        return None
    now = datetime.datetime.now()
    month = now.strftime("%b").lower()
    day = now.strftime("%d").lstrip("0")
    hour_12 = now.strftime("%I").lstrip("0")
    minute = now.strftime("%M")
    ampm = now.strftime("%p").lower()
    ts = f"{month}{day}_{hour_12}.{minute}{ampm}"
    wname = f"stable_stand_it{it_cap}_{ts}.pt"
    wpath = os.path.join(RUN_DIR, wname)
    save_checkpoint(wpath, policy, norm,
                    {"iteration": it_cap, "success": success, "best_return": best_return})
    return wpath

# ---------------------------------------------------------------------------
# Task definition
# ---------------------------------------------------------------------------
START_HEIGHT = 0.65          # initial base robot height
CROUCH_HIP_PITCH = 0.70       # initial hip pitch (both legs)
CROUCH_KNEE = -1.5           # initial knee angle (both legs)

FALL_HEIGHT = 0.30          # reset if fall
MAX_TILT_DEG = 60.0            # reset if tilt too much
MAX_ABS_X = 0.5              # reset if drift
EPISODE_SECONDS = 20            # success if survive for 60 seconds
FALL_PENALTY = 5.0         # terminal reward penalty for falling over (significant relative to episode returns)

LEG_JOINTS = [
    "left_hip_roll", "left_hip_pitch", "left_knee",
    "right_hip_roll", "right_hip_pitch", "right_knee",
]
WHEEL_JOINTS = ["left_wheel", "right_wheel"]

# Action -> leg target mapping: centre + half_range * action.
# The knee centre is -0.9 so a straight knee (angle 0) is action +0.9 rather
# than the saturated +1.0, leaving headroom for the policy to over-extend.
# Joint centers: roll=0, pitch=CROUCH_HIP_PITCH, knee=CROUCH_KNEE (symmetric)
JOINT_CENTERS = np.array([0.0, CROUCH_HIP_PITCH, CROUCH_KNEE, 0.0, CROUCH_HIP_PITCH, CROUCH_KNEE], dtype=np.float64)
JOINT_HALF_RANGES = np.array([0.6, 1.2, 1.0, 0.6, 1.2, 1.0], dtype=np.float64)
LEG_KP = 60.0
LEG_KD = 3.0
LEG_TORQUE_LIMIT = 30.0
WHEEL_TORQUE = 30

ACTION_DIM = 8
OBS_DIM = 34

# PPO hyperparameters.
GAMMA = 0.995
LAMBDA = 0.95
CLIP_EPS = 0.2
POLICY_LR = 5e-4
VALUE_LR = 1e-3
ENTROPY_COEF = 0.01
EPOCHS = 4
MINIBATCH = 512
ROLLOUT_STEPS = 2048
MAX_GRAD_NORM = 0.5
# REWARD_SCALE removed - train on true returns for consistency

# Training success criterion, checked on deterministic evaluation episodes.
EVAL_SEEDS = (11, 22, 33, 44, 55)
EVAL_EVERY = 5
EVAL_JOINT_NOISE = 0.05
EVAL_VEL_NOISE = 0.2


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


class RobotModel:
    """Precomputed ids/addresses for the scene."""

    def __init__(self, path=SCENE_PATH):
        self.model = mj.MjModel.from_xml_path(path)
        self.data = mj.MjData(self.model)
        self.dt = float(self.model.opt.timestep)
        self.episode_steps = int(round(EPISODE_SECONDS / self.dt))

        self.base_body = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "base")
        self.leg_qpos = np.array([joint_qpos_adr(self.model, n) for n in LEG_JOINTS])
        self.leg_dof = np.array([joint_dof_adr(self.model, n) for n in LEG_JOINTS])
        self.wheel_dof = np.array([joint_dof_adr(self.model, n) for n in WHEEL_JOINTS])
        self.floor_geom = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, "floor")
        self.wheel_geoms = [
            mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, "left_wheel_geom"),
            mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, "right_wheel_geom"),
        ]
        self.total_mass = float(np.sum(self.model.body_mass))
        self.force_scale = self.total_mass * 9.81 / 2.0
        self.prev_avg_vel = 0.0

    def reset(self, rng=None, joint_noise=0.0, vel_noise=0.0):
        """Reset the robot to deep crouch starting pose."""
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        d.qpos[2] = START_HEIGHT  # fixed starting height
        # Set all leg joints to starting positions
        d.qpos[self.leg_qpos[0]] = 0.0  # left_hip_roll
        d.qpos[self.leg_qpos[1]] = CROUCH_HIP_PITCH  # left_hip_pitch
        d.qpos[self.leg_qpos[2]] = CROUCH_KNEE  # left_knee
        d.qpos[self.leg_qpos[3]] = 0.0  # right_hip_roll
        d.qpos[self.leg_qpos[4]] = CROUCH_HIP_PITCH  # right_hip_pitch
        d.qpos[self.leg_qpos[5]] = CROUCH_KNEE  # right_knee
        if rng is not None:
            # Apply random height delta: +/- 5cm height variation
            d.qpos[2] += rng.uniform(-0.1, 0.1)

            # Apply joint noise
            for idx in range(6):
                d.qpos[self.leg_qpos[idx]] += rng.uniform(-joint_noise, joint_noise)

            # Apply velocity noise if requested
            if vel_noise:
                d.qvel[:] += vel_noise * rng.standard_normal(self.model.nv)
        mj.mj_forward(m, d)

    def gravity_body(self):
        R = np.asarray(self.data.xmat[self.base_body]).reshape(3, 3)
        return R.T @ np.array([0.0, 0.0, -1.0])

    def tilt_deg(self):
        return math.degrees(math.acos(max(-1.0, min(1.0, -self.gravity_body()[2]))))

    def wheel_contact_forces(self):
        """Normal contact force on each wheel, in units of half the weight."""
        forces = np.zeros(2)
        vec = np.zeros(6)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            pair = {con.geom1, con.geom2}
            for k, wheel in enumerate(self.wheel_geoms):
                if pair == {wheel, self.floor_geom}:
                    mj.mj_contactForce(self.model, self.data, i, vec)
                    forces[k] += abs(vec[0])
        return forces / self.force_scale

    def observe(self, prev_action):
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
            prev_action,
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

    def step_reward(self, action, prev_action):
        d = self.data

        # ------------------------------------------------------------------
        # State
        # ------------------------------------------------------------------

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

        # ------------------------------------------------------------------
        # Rewards
        # ------------------------------------------------------------------

        r_upright = (
            -5.0 * tilt + 3.0 * math.exp(-12.0 * tilt))

        r_motion = (
            -1 * (vx**2 + vy**2)
            -0.15 * vz**2
            -0.5 * (wx**2 + wy**2)
            -2 * wz**2
        )

        symmetry_error = (
            # (left_hip_roll + right_hip_roll) ** 2 +
            (left_hip_pitch - right_hip_pitch) ** 2 +
            (left_knee - right_knee) ** 2 +
            (left_wheel_vel - right_wheel_vel) ** 2
        )
        r_symmetry = -2 * symmetry_error

        knee_bend = 0.5 * (
            abs(left_knee) +
            abs(right_knee)
        )
        r_crouch = 0.30 * tilt * knee_bend

        # State from previous step
        avg_vel = 0.5 * (left_wheel_vel + right_wheel_vel)
        prev_avg_vel = self.prev_avg_vel

        # Encourage synchronized wheels
        sync_reward = math.exp(-(left_wheel_vel - right_wheel_vel)**2 / 2.0)

        # Encourage sign changes (oscillation)
        osc_reward = 2.0 if avg_vel * prev_avg_vel < 0 else -2

        # Damping
        energy_penalty = 0.01 * (left_wheel_vel**2 + right_wheel_vel**2)

        r_wheel = (
            5 * sync_reward
            + 2 * osc_reward
            - energy_penalty
        )

        self.prev_avg_vel = avg_vel

        stable_factor = math.exp(-15.0 * tilt)
        r_leg_motion = -0.00 * stable_factor * leg_motion

        r_ctrl = -1e-5 * ctrl_effort

        r_smooth = -0.01 * float(
            np.sum((action - prev_action) ** 2)
        )

        # ------------------------------------------------------------------
        # Total
        # ------------------------------------------------------------------

        reward = (
            1.0
            + r_upright
            + r_motion
            + r_symmetry
            + r_crouch
            + r_wheel
            + r_leg_motion
            + r_ctrl
            + r_smooth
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

    Uses SAC-style tanh squashing for bounded actions with correct log-prob correction.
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
        """Apply tanh squashing and compute log-prob correction."""
        action = torch.tanh(raw)
        # Log-prob correction for tanh squashing (from SAC paper)
        # log_prob = log_prob_raw - sum(log(1 - tanh^2(raw) + eps))
        log_prob_correction = torch.log(1.0 - action.pow(2) + 1e-6).sum(-1)
        return action, log_prob_correction

    @torch.no_grad()
    def act(self, obs, deterministic=True):
        """Deterministic action only - returns tanh(mean)."""
        mean = self.forward(obs)
        if deterministic:
            return torch.tanh(mean)
        # Stochastic evaluation (not typically used)
        std = torch.exp(self.log_std)
        dist = torch.distributions.Normal(mean, std)
        raw = dist.sample()
        action, _ = self._tanh_squash(raw)
        return action

    def sample(self, obs):
        """Sample action from policy for training - returns (action, raw, log_prob, entropy).

        Uses tanh-squashed Gaussian with correct log-prob:
        log_prob(tanh(u)) = log_prob_normal(u) - sum(log(1 - tanh^2(u) + eps))

        Returns entropy of the unsquashed Gaussian distribution (correct for PPO entropy bonus).
        """
        mean = self.forward(obs)
        std = torch.exp(self.log_std)
        dist = torch.distributions.Normal(mean, std)
        raw = dist.sample()
        log_prob_raw = dist.log_prob(raw).sum(-1)
        action, log_prob_correction = self._tanh_squash(raw)
        log_prob = log_prob_raw - log_prob_correction
        entropy = dist.entropy().sum(-1)  # Correct entropy of the Gaussian
        return action, raw, log_prob, entropy

    def log_prob(self, obs, raw_actions):
        """Compute log-prob of given raw actions (for PPO update)."""
        mean = self.forward(obs)
        std = torch.exp(self.log_std)
        dist = torch.distributions.Normal(mean, std)
        log_prob_raw = dist.log_prob(raw_actions).sum(-1)
        action = torch.tanh(raw_actions)
        log_prob_correction = torch.log(1.0 - action.pow(2) + 1e-6).sum(-1)
        return log_prob_raw - log_prob_correction


class ValueNetwork(nn.Module):
    """Feedforward critic for the PPO advantage baseline."""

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
    """Running mean/std for observation normalization (Welford)."""

    def __init__(self, dim=OBS_DIM):
        self.count = 1e-4
        self.mean = np.zeros(dim)
        self.m2 = np.zeros(dim)

    def update(self, x):
        self.count += 1.0
        delta = x - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (x - self.mean)

    @property
    def std(self):
        return np.sqrt(self.m2 / self.count) + 1e-6

    def normalize(self, x):
        return (x - self.mean) / self.std


# ---------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------

def rollout(robot, policy, norm, rng, joint_noise=0.0, vel_noise=0.0,
            collect=None, update_norm=True, deterministic=False):
    """Run one episode.

    Returns (episode_return, survived_seconds, final_state_dict, reward_terms).
    `reward_terms` is a dict of accumulated reward-term sums for this episode.
    If `collect` is a list, the transition tuples are appended to it.
    """
    robot.reset(rng, joint_noise=joint_noise, vel_noise=vel_noise)
    # step_reward returns a per-step base reward of 1.0 plus the individual
    # reward terms, so track "base" too so the breakdown sums to `total`.
    reward_terms = {
        'base': 0.0, 'upright': 0.0, 'motion': 0.0, 'symmetry': 0.0, 'crouch': 0.0,
        'wheel': 0.0, 'leg_motion': 0.0, 'ctrl': 0.0, 'smooth': 0.0
    }
    prev_action = np.zeros(ACTION_DIM)
    total = 0.0
    steps = 0
    max_z = float(robot.data.qpos[2])
    min_z = float(robot.data.qpos[2])
    max_tilt = robot.tilt_deg()
    max_x = abs(float(robot.data.qpos[0]))
    max_lin_vel = 0.0
    mean_ctrl_effort = 0.0
    ctrl_effort_count = 0

    for _ in range(robot.episode_steps):
        obs = robot.observe(prev_action)
        # Normalize first (using stats before this observation), then update
        obs_t = torch.from_numpy(norm.normalize(obs)).float().unsqueeze(0).to(device)
        if update_norm:
            norm.update(obs)
        if deterministic:
            action_t = policy.act(obs_t, deterministic=True)
            action = action_t.squeeze(0).cpu().numpy()
            raw_t = torch.zeros_like(action_t)  # placeholder for collection
            log_prob_t = torch.zeros(1, device=device)
            entropy_t = torch.zeros(1, device=device)
        else:
            action_t, raw_t, log_prob_t, entropy_t = policy.sample(obs_t)
            action = action_t.squeeze(0).cpu().numpy()

        robot.apply_action(action)
        reward, r_terms = robot.step_reward(action, prev_action)

        # Accumulate reward terms for this episode
        reward_terms['base'] += 1.0
        for k in reward_terms:
            if k != 'base':
                reward_terms[k] += r_terms[k]

        done = robot.terminated()
        truncated = (not done) and (steps + 1 >= robot.episode_steps)
        if done:
            reward -= FALL_PENALTY
        total += reward

        # Track per-episode metrics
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

        if collect is not None:
            next_obs = robot.observe(action)
            next_obs_t = torch.from_numpy(norm.normalize(next_obs)).float().squeeze(0).to(device)
            collect.append((obs_t.squeeze(0), raw_t.squeeze(0),
                            log_prob_t.squeeze(0), entropy_t.squeeze(0),
                            reward, done, truncated, next_obs_t))

        prev_action = action
        steps += 1
        if done or truncated:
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


def evaluate(robot, policy, norm):
    results = []
    for seed in EVAL_SEEDS:
        rng = np.random.default_rng(seed)
        ret, survived, final, ep_terms = rollout(
            robot, policy, norm, rng,
            joint_noise=EVAL_JOINT_NOISE, vel_noise=EVAL_VEL_NOISE,
            update_norm=False, deterministic=True)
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
# Checkpointing
# ---------------------------------------------------------------------------

def save_checkpoint(path, policy, norm, metadata):
    torch.save({
        "policy": policy.state_dict(),
        "obs_mean": norm.mean.tolist(),
        "obs_m2": norm.m2.tolist(),
        "obs_count": float(norm.count),
        "metadata": str(metadata),
    }, path)


def save_current_checkpoint(policy, norm, it, best_return, success=False):
    """Save the current best checkpoint into the run directory.

    Named: stable_stand_current.pt (always overwrites with latest best)
    """
    if RUN_DIR is None:
        return None
    wname = "stable_stand_current_best.pt"
    wpath = os.path.join(RUN_DIR, wname)
    save_checkpoint(wpath, policy, norm,
                    {"iteration": it, "success": success, "best_return": best_return})
    return wpath


def load_checkpoint(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    policy = PolicyNetwork().to(device)
    policy.load_state_dict(data["policy"])
    policy.eval()
    norm = RunningNorm()
    norm.count = float(data.get("obs_count", 1.0))
    norm.mean = np.asarray(data["obs_mean"], dtype=np.float64)
    norm.m2 = np.asarray(data["obs_m2"], dtype=np.float64)
    return policy, norm


# ---------------------------------------------------------------------------
# Helper functions for common code
# ---------------------------------------------------------------------------

def create_robot_and_networks(checkpoint_path=None):
    """Create robot, policy/value networks, optimizers, rng, and norm.

    If checkpoint_path is provided, the policy weights and observation
    normalization statistics are restored from that checkpoint so training
    resumes from an existing policy.
    """
    robot = RobotModel()
    # Initialize robot to proper starting pose (crouch) instead of zeros
    robot.reset(rng=None)
    value_net = ValueNetwork().to(device)
    rng = np.random.default_rng(0)

    if checkpoint_path is not None:
        print(f"Loading checkpoint from {checkpoint_path}...", flush=True)
        policy, norm = load_checkpoint(checkpoint_path)
        policy.train()
        print("  restored policy weights and observation normalization",
              flush=True)
    else:
        policy = PolicyNetwork().to(device)
        norm = RunningNorm()

    policy_opt = torch.optim.Adam(policy.parameters(), lr=POLICY_LR)
    value_opt = torch.optim.Adam(value_net.parameters(), lr=VALUE_LR)
    return robot, policy, value_net, policy_opt, value_opt, rng, norm


def ppo_update(transitions, policy, value_net, policy_opt, value_opt):
    """Perform PPO update on a batch of transitions.

    Returns (policy_loss_value, value_loss_value, advantages, returns).
    """
    obs = torch.stack([t[0] for t in transitions]).to(device)
    raw_actions = torch.stack([t[1] for t in transitions]).to(device)
    log_probs_old = torch.stack([t[2] for t in transitions]).to(device)
    entropies_old = torch.stack([t[3] for t in transitions]).to(device)
    rewards = torch.tensor([t[4] for t in transitions], dtype=torch.float32, device=device)
    dones = torch.tensor([t[5] for t in transitions], dtype=torch.float32, device=device)
    truncated = torch.tensor([t[6] for t in transitions], dtype=torch.float32, device=device)
    next_obs = torch.stack([t[7] for t in transitions]).to(device)

    with torch.no_grad():
        values = value_net(obs)
        next_values = value_net(next_obs)
        # Bootstrap through truncated states, only zero out on actual termination
        next_values = torch.where(dones.bool(), torch.zeros_like(next_values),
                                  next_values)

        # GAE only stops on actual termination, not truncation
        boundaries = dones.float()  # Only actual termination stops GAE
        advantages = torch.zeros_like(rewards)
        last_adv = 0.0
        for t in reversed(range(len(rewards))):
            nonterminal = 1.0 - boundaries[t]
            delta = (rewards[t] + GAMMA * next_values[t]
                     - values[t])
            last_adv = delta + GAMMA * LAMBDA * nonterminal * last_adv
            advantages[t] = last_adv
        returns = advantages + values

    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    n = len(transitions)
    policy_loss_val = 0.0
    value_loss_val = 0.0
    for _epoch in range(EPOCHS):
        perm = torch.randperm(n, device=device)
        for start_i in range(0, n, MINIBATCH):
            idx = perm[start_i:start_i + MINIBATCH]

            # Detach and recompute to avoid graph retention across epochs
            obs_b = obs[idx].detach()
            raw_b = raw_actions[idx].detach()
            logp_old_b = log_probs_old[idx].detach()
            adv_b = advantages[idx].detach()
            ret_b = returns[idx].detach()
            values_b = values[idx].detach()  # For value clipping

            log_probs = policy.log_prob(obs_b, raw_b)
            entropy = entropies_old[idx].detach().mean()  # Use stored correct entropy

            ratio = torch.exp(log_probs - logp_old_b)
            surr1 = ratio * adv_b
            surr2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv_b
            policy_loss = -torch.min(surr1, surr2).mean() - ENTROPY_COEF * entropy

            policy_opt.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD_NORM)
            policy_opt.step()

            value_pred = value_net(obs_b)
            # PPO value clipping: clip the value prediction to avoid large updates
            # v_clipped = old_value + clamp(new_value - old_value, -CLIP_EPS, CLIP_EPS)
            # value_loss = max(MSE(v_clipped, ret), MSE(new_value, ret)).mean()
            value_pred_clipped = values_b + torch.clamp(
                value_pred - values_b, -CLIP_EPS, CLIP_EPS)
            value_loss_unclipped = F.mse_loss(value_pred, ret_b)
            value_loss_clipped = F.mse_loss(value_pred_clipped, ret_b)
            value_loss = torch.max(value_loss_unclipped, value_loss_clipped)

            value_opt.zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(value_net.parameters(), MAX_GRAD_NORM)
            value_opt.step()

            policy_loss_val = policy_loss.item()
            value_loss_val = value_loss.item()

    return policy_loss_val, value_loss_val, advantages, returns


# ---------------------------------------------------------------------------
# Eval state tracking (prev/best across eval calls)
# ---------------------------------------------------------------------------

_eval_prev = None  # will hold dict of previous eval metrics
_best_episode_return = -1e18  # best single episode return seen in eval


def _delta_str(curr, prev):
    """Return a signed delta string with up/down arrow."""
    if prev is None:
        return "    --"
    d = curr - prev
    arrow = "▲" if d > 0 else ("▼" if d < 0 else "–")
    return f"{d:+.2f} {arrow}"


def evaluate_and_check_success(robot, policy, norm, it, best_return, start_time):
    """Run evaluation and check if success criteria are met.

    Returns (is_success, best_return, eval_results).
    """
    global _eval_prev, _best_episode_return

    results = evaluate(robot, policy, norm)
    n_eval = len(results)

    # Aggregate across eval seeds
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

    # Count falls (episodes that terminated early)
    n_falls = sum(1 for s in survived if s < EPISODE_SECONDS - 1e-6)

    if mean_return > best_return:
        best_return = mean_return
        save_current_checkpoint(policy, norm, it, best_return, success=False)

    # ---- Header line ----
    prev_ret = _eval_prev["mean_return"] if _eval_prev else None
    prev_surv = _eval_prev["mean_survived"] if _eval_prev else None
    ret_delta = _delta_str(mean_return, prev_ret)
    surv_delta = _delta_str(mean_survived, prev_surv)
    log_print(f"Iter {it:3d} | Eval {mean_return:9.0f} {ret_delta} | "
          f"Best {best_return:9.0f} | Survival {mean_survived:5.2f}s {surv_delta}")
    log_print("═" * 77)

    # ---- TRAIN table ----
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

    # ---- REWARD BREAKDOWN ----
    # Aggregate reward terms across eval episodes (per-step averages)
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

    # Previous reward terms for delta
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

    # ---- TASK PERFORMANCE ----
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

    # ---- PHYSICS ----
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

    # ---- ENERGY & CONTROL ----
    log_print("ENERGY & CONTROL")
    log_print(f"{'Metric':32s} {'Current':>12s} {'Δ Prev':>10s} {'Best':>12s}")
    log_print("─" * 77)
    ctrl_cost = mean_ctrl
    prev_ctrl = _eval_prev["mean_ctrl"] if _eval_prev else None
    log_print(f"{'Control Cost':32s} {ctrl_cost:>10.2f} {_delta_str(ctrl_cost, prev_ctrl):>10s} "
          f"{_eval_prev.get('best_ctrl', float('nan')) if _eval_prev else float('nan'):>10.2f}")
    log_print("")

    # ---- Save prev state for next eval ----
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

    # ---- Periodic save every SAVE_EVERY iterations ----
    if it > 0 and it % SAVE_EVERY == 0:
        save_run_weights(policy, norm, it, best_return)
        save_run_log(it)

    if is_success(results):
        log_print(f"SUCCESS at iteration {it}: the policy stands for the "
              f"full {EPISODE_SECONDS:.1f}s episode in all eval runs.")
        save_current_checkpoint(policy, norm, it, best_return, success=True)
        return True, best_return, results

    return False, best_return, results


# ---------------------------------------------------------------------------
# Training (PPO)
# ---------------------------------------------------------------------------

def train(max_iters, checkpoint_path=None):
    torch.set_num_threads(max(1, torch.get_num_threads()))
    robot, policy, value_net, policy_opt, value_opt, rng, norm = create_robot_and_networks(checkpoint_path)

    init_run_dir()
    log_print(f"training PPO: rollout={ROLLOUT_STEPS} steps, episode="
          f"{EPISODE_SECONDS:.1f}s, max {max_iters} iterations")

    best_return = -1e18
    start = time.time()

    for it in range(max_iters):
        # --- collect a rollout batch -------------------------------------
        # Fixed starting pose (deep crouch)
        transitions = []
        while len(transitions) < ROLLOUT_STEPS:
            rng_ep = np.random.default_rng(int(rng.integers(1 << 30)))
            rollout(robot, policy, norm, rng_ep,
                    joint_noise=0.03, vel_noise=0.05,
                    collect=transitions)

        transitions = transitions[:ROLLOUT_STEPS]

        # --- PPO update ---------------------------------------------------
        ppo_update(transitions, policy, value_net, policy_opt, value_opt)

        # --- evaluation / stopping criterion ------------------------------
        if it % EVAL_EVERY == 0:
            success, best_return, _ = evaluate_and_check_success(
                robot, policy, norm, it, best_return, start)
            if success:
                save_run_weights(policy, norm, it, best_return, success=True)
                save_run_log(it)
                return 0

    # Final save when the cap is reached
    save_run_weights(policy, norm, max_iters, best_return)
    save_run_log(max_iters)
    save_current_checkpoint(policy, norm, max_iters, best_return)
    log_print(f"stopped after {max_iters} iterations without meeting the success "
          f"criterion; weights and logs are saved in {RUN_DIR}.")
    return 1


# ---------------------------------------------------------------------------
# Viewer replay
# ---------------------------------------------------------------------------

def configure_viewer_options(viewer):
    """Turn on useful MuJoCo viewer visualization options.

    Enables contact force, center of mass, and body tree rendering so the
    viewer shows what matters for debugging the stand-up policy.
    """
    opt = viewer.opt
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
    opt.flags[mujoco.mjtVisFlag.mjVIS_COM] = True
    opt.flags[mujoco.mjtVisFlag.mjVIS_BODYBVH] = True


def view_result(checkpoint_path):
    robot = RobotModel()
    policy, norm = load_checkpoint(checkpoint_path)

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
            robot.reset(rng=None)
            prev_action = np.zeros(ACTION_DIM)
            sim_time = 0.0

            for step in range(robot.episode_steps):
                if not viewer.is_running():
                    break
                step_start = time.perf_counter()
                obs = robot.observe(prev_action)
                obs_t = torch.from_numpy(norm.normalize(obs)).float().unsqueeze(0).to(device)
                action = policy.act(obs_t, deterministic=True).squeeze(0).cpu().numpy()
                robot.apply_action(action)
                prev_action = action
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


def view_train(max_iters, checkpoint_path=None):
    """Run training with live visualization in the viewer."""
    torch.set_num_threads(max(1, torch.get_num_threads()))
    robot, policy, value_net, policy_opt, value_opt, rng, norm = create_robot_and_networks(checkpoint_path)

    init_run_dir()
    log_print(f"training PPO with live view: rollout={ROLLOUT_STEPS} steps, episode="
          f"{EPISODE_SECONDS:.1f}s, max {max_iters} iterations")

    best_return = -1e18
    start = time.time()

    with mujoco.viewer.launch_passive(robot.model, robot.data,
                                      show_left_ui=True, show_right_ui=True) as viewer:
        configure_viewer_options(viewer)
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -15
        viewer.cam.distance = 5.0

        # For continuous visualization, run episodes and sync viewer each step
        # We'll collect transitions in batches but visualize continuously
        for it in range(max_iters):
            if not viewer.is_running():
                break

            # --- collect a rollout batch -------------------------------------
            # Fixed starting pose (deep crouch)
            transitions = []
            while len(transitions) < ROLLOUT_STEPS:
                if not viewer.is_running():
                    return 0
                rng_ep = np.random.default_rng(int(rng.integers(1 << 30)))

                # Manual rollout with viewer sync at each step
                robot.reset(rng_ep, joint_noise=0.03, vel_noise=0.05)
                prev_action = np.zeros(ACTION_DIM)

                steps_this_ep = 0
                for _ in range(robot.episode_steps):
                    if not viewer.is_running():
                        return 0
                    obs = robot.observe(prev_action)
                    obs_t = torch.from_numpy(norm.normalize(obs)).float().unsqueeze(0).to(device)
                    norm.update(obs)
                    action_t, raw_t, log_prob_t, entropy_t = policy.sample(obs_t)
                    action = action_t.squeeze(0).cpu().numpy()

                    robot.apply_action(action)
                    reward, _ = robot.step_reward(action, prev_action)

                    done = robot.terminated()
                    steps_this_ep += 1
                    truncated = (not done) and (steps_this_ep >= robot.episode_steps)
                    if done:
                        reward -= FALL_PENALTY

                    next_obs = robot.observe(action)
                    next_obs_t = torch.from_numpy(norm.normalize(next_obs)).float().squeeze(0).to(device)
                    transitions.append((obs_t.squeeze(0), raw_t.squeeze(0),
                                        log_prob_t.squeeze(0), entropy_t.squeeze(0),
                                        reward, done, truncated, next_obs_t))

                    prev_action = action
                    viewer.sync()
                    if len(transitions) >= ROLLOUT_STEPS:
                        break
                    if done:
                        break

            transitions = transitions[:ROLLOUT_STEPS]

            # --- PPO update (shared with train()) ---
            # Keep viewer responsive during training
            for epoch in range(EPOCHS):
                if epoch % 1 == 0:
                    viewer.sync()

            # Use shared ppo_update function
            ppo_update(transitions, policy, value_net, policy_opt, value_opt)

            # --- evaluation / stopping criterion ------------------------------
            if it % EVAL_EVERY == 0:
                success, best_return, _ = evaluate_and_check_success(
                    robot, policy, norm, it, best_return, start)
                if success:
                    save_run_weights(policy, norm, it, best_return, success=True)
                    save_run_log(it)
                    # Show success in viewer for a bit
                    for _ in range(100):
                        if not viewer.is_running():
                            break
                        viewer.sync()
                        time.sleep(0.05)
                    return 0

    # Final save when the cap is reached
    save_run_weights(policy, norm, max_iters, best_return)
    save_run_log(max_iters)
    save_current_checkpoint(policy, norm, max_iters, best_return)
    log_print(f"stopped after {max_iters} iterations without meeting the success "
          f"criterion; weights and logs are saved in {RUN_DIR}.")
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view_result", action="store_true",
                        help="replay the trained policy in the MuJoCo viewer")
    parser.add_argument("--view_train", action="store_true",
                        help="watch training live in the MuJoCo viewer (see failures & resets)")
    parser.add_argument("--iters", type=int, default=200,
                        help="maximum PPO iterations (default 200)")
    parser.add_argument("--load", type=str, default=None,
                        help="path to an existing .pt checkpoint to resume training from")
    args = parser.parse_args()

    if args.view_result:
        if args.load is None:
            print("Error: --view_result requires --load <checkpoint_path>")
            return 1
        view_result(args.load)
        return 0
    if args.view_train:
        return view_train(args.iters, checkpoint_path=args.load)
    return train(args.iters, checkpoint_path=args.load)


if __name__ == "__main__":
    sys.exit(main())
