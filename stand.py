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
cap is reached, then saves `stand_policy.pt`.

Run it with:

    python stand.py              # train (headless) until the criterion is met
    python stand.py --viewer     # replay the trained policy in the viewer
    python stand.py --view_training  # watch training live (see failures & resets)
"""

import argparse
import math
import sys
import time

import mujoco as mj
import mujoco.viewer
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCENE_PATH = "scene.xml"
CHECKPOINT_PATH = "stand_policy.pt"

# ---------------------------------------------------------------------------
# Task definition
# ---------------------------------------------------------------------------
START_HEIGHT = 0.65          # initial base robot height
CROUCH_HIP_PITCH = 0.70       # initial hip pitch (both legs)
CROUCH_KNEE = -1.5           # initial knee angle (both legs)

FALL_HEIGHT = 0.30
MAX_TILT_DEG = 60.0
MAX_ABS_X = 3.5              # keep episodes on the floor
EPISODE_SECONDS = 60
FALL_PENALTY = 10.0          # terminal reward penalty for falling over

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
WHEEL_TORQUE = 1.0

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
REWARD_SCALE = 0.1

# Training success criterion, checked on deterministic evaluation episodes.
EVAL_SEEDS = (11, 22, 33, 44, 55)
EVAL_EVERY = 5
EVAL_JOINT_NOISE = 0.03
EVAL_VEL_NOISE = 0.1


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
        self.prev_z = 0.0  # Initialize previous height for reward calculation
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

    def reset(self, rng=None, joint_noise=0.0, vel_noise=0.0):
        """Reset the robot.

        `start_fraction` interpolates the initial pose: 0.0 is the deep
        crouch, 1.0 is the fully standing pose. Training samples this so the
        policy first learns to balance at a range of heights instead of
        having to survive an immediate launch out of the crouch.
        """
        m, d = self.model, self.data
        # start_fraction is no longer used - fixed starting pose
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
            # Apply random height delta within hardcoded limits
            d.qpos[2] += rng.uniform(-0.05, 0.05)  # +/- 5cm height variation

            # Apply random joint deltas with per-joint hardcoded limits
            # Order: left_hip_roll, left_hip_pitch, left_knee, right_hip_roll, right_hip_pitch, right_knee
            joint_limits = np.array([0.1, 0.1, 0.2, 0.1, 0.1, 0.2], dtype=np.float64)  # radians
            for idx, limit in enumerate(joint_limits):
                d.qpos[self.leg_qpos[idx]] += rng.uniform(-limit, limit)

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
        gravity = self.gravity_body()
        vx, vy, vz = (float(v) for v in d.qvel[0:3])
        wx, wy, wz = (float(v) for v in d.qvel[3:6])
        reward = 1.0
        # Uprightness
        tilt = gravity[0]**2 + gravity[1]**2
        reward -= 5.0 * tilt
        reward += 3.0 * math.exp(-12.0 * tilt)
        # Low body motion
        reward -= 0.10 * (vx**2 + vy**2)
        reward -= 0.15 * (vz**2)
        reward -= 0.05 * (wx**2 + wy**2)
        reward -= 0.02 * (wz**2)
        # Symmetric leg usage
        q = d.qpos[self.leg_qpos]
        left_hip_roll, left_hip_pitch, left_knee = q[0:3]
        right_hip_roll, right_hip_pitch, right_knee = q[3:6]
        symmetry_error = (
            (left_hip_roll + right_hip_roll)**2 +
            (left_hip_pitch - right_hip_pitch)**2 +
            (left_knee - right_knee)**2
        )
        reward -= 0.25 * symmetry_error
        # Adaptive crouching
        knee_bend = 0.5 * (abs(left_knee) + abs(right_knee))
        reward += 0.30 * tilt * knee_bend
        # Prefer wheel support
        wheel_forces = self.wheel_contact_forces()
        left_contact = min(1.0, wheel_forces[0])
        right_contact = min(1.0, wheel_forces[1])
        wheel_support = left_contact + right_contact
        reward += 3.0 * wheel_support
        if wheel_support > 1.8:
            reward += 2.0
        # Prefer rolling over stepping
        leg_vel = d.qvel[self.leg_dof]
        leg_motion = float(np.sum(leg_vel**2))
        stable_factor = math.exp(-15.0 * tilt)
        reward -= 0.03 * stable_factor * leg_motion
        # Control effort
        reward -= 1e-5 * float(np.sum(d.ctrl**2))
        # Action smoothness
        reward -= 0.01 * float(np.sum((action - prev_action)**2))
        
        return reward
    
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
    """Gaussian policy: observation -> mean of 8 joint commands."""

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

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        mean = self.forward(obs)
        if deterministic:
            return torch.clamp(mean, -1.0, 1.0)
        std = torch.exp(self.log_std)
        dist = torch.distributions.Normal(mean, std)
        raw = dist.sample()
        log_prob = dist.log_prob(raw).sum(-1)
        return torch.clamp(raw, -1.0, 1.0), raw, log_prob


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
            start_fraction=0.0, collect=None, update_norm=True):
    """Run one episode.

    Returns (episode_return, survived_seconds, final_state_dict). If
    `collect` is a list, the (obs, action, log_prob, value, reward, done,
    next_value) transition tuples are appended to it.
    """
    robot.reset(rng, joint_noise=joint_noise, vel_noise=vel_noise)
    prev_action = np.zeros(ACTION_DIM)
    total = 0.0
    steps = 0

    for _ in range(robot.episode_steps):
        obs = robot.observe(prev_action)
        if update_norm:
            norm.update(obs)
        obs_t = torch.from_numpy(norm.normalize(obs)).float().unsqueeze(0)
        action_t, raw_t, log_prob_t = policy.act(obs_t)
        action = action_t.squeeze(0).numpy()

        robot.apply_action(action)
        reward = robot.step_reward(action, prev_action)

        done = robot.terminated()
        truncated = (not done) and (steps + 1 >= robot.episode_steps)
        if done:
            reward -= FALL_PENALTY
        total += reward

        if collect is not None:
            next_obs = robot.observe(action)
            next_obs_t = torch.from_numpy(norm.normalize(next_obs)).float().squeeze(0)
            collect.append((obs_t.squeeze(0), raw_t.squeeze(0),
                            log_prob_t.squeeze(0), action, reward,
                            done, truncated, next_obs_t))

        prev_action = action
        steps += 1
        if done or truncated:
            break

    final = {
        "z": float(robot.data.qpos[2]),
        "tilt": robot.tilt_deg(),
        "x": float(robot.data.qpos[0]),
    }
    return total, steps * robot.dt, final


def evaluate(robot, policy, norm):
    results = []
    for seed in EVAL_SEEDS:
        rng = np.random.default_rng(seed)
        ret, survived, final = rollout(
            robot, policy, norm, rng,
            joint_noise=EVAL_JOINT_NOISE, vel_noise=EVAL_VEL_NOISE,
            update_norm=False)
        results.append((ret, survived, final))
    return results


def is_success(results):
    for _, survived, final in results:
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
        "obs_std": norm.std.tolist(),
        "metadata": str(metadata),
    }, path)


def load_checkpoint(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    policy = PolicyNetwork()
    policy.load_state_dict(data["policy"])
    policy.eval()
    norm = RunningNorm()
    norm.count = 1.0
    norm.mean = np.asarray(data["obs_mean"], dtype=np.float64)
    norm.m2 = np.asarray(data["obs_std"], dtype=np.float64) ** 2
    return policy, norm


# ---------------------------------------------------------------------------
# Training (PPO)
# ---------------------------------------------------------------------------

def train(max_iters):
    torch.set_num_threads(max(1, torch.get_num_threads()))
    robot = RobotModel()
    policy = PolicyNetwork()
    value_net = ValueNetwork()
    policy_opt = torch.optim.Adam(policy.parameters(), lr=POLICY_LR)
    value_opt = torch.optim.Adam(value_net.parameters(), lr=VALUE_LR)

    rng = np.random.default_rng(0)
    norm = RunningNorm()

    best_return = -1e18
    start = time.time()
    print(f"training PPO: rollout={ROLLOUT_STEPS} steps, episode="
          f"{EPISODE_SECONDS:.1f}s, max {max_iters} iterations", flush=True)

    for it in range(max_iters):
        # --- collect a rollout batch -------------------------------------
        # Curriculum: first learn to balance from standing, then gradually
        # introduce crouched starts so the policy also learns to rise.
        if it < 50:
            lo = 1.0
        elif it < 150:
            lo = 0.7
        elif it < 300:
            lo = 0.4
        else:
            lo = 0.0
        transitions = []
        while len(transitions) < ROLLOUT_STEPS:
            rng_ep = np.random.default_rng(int(rng.integers(1 << 30)))
            start_fraction = lo + (1.0 - lo) * float(rng.random())
            _, _, _ = rollout(robot, policy, norm, rng_ep,
                              joint_noise=0.03, vel_noise=0.05,
                              start_fraction=start_fraction,
                              collect=transitions)

        transitions = transitions[:ROLLOUT_STEPS]

        obs = torch.stack([t[0] for t in transitions])
        raw_actions = torch.stack([t[1] for t in transitions])
        log_probs_old = torch.stack([t[2] for t in transitions])
        rewards = torch.tensor([t[4] for t in transitions], dtype=torch.float32)
        dones = torch.tensor([t[5] for t in transitions], dtype=torch.float32)
        truncated = torch.tensor([t[6] for t in transitions], dtype=torch.float32)
        next_obs = torch.stack([t[7] for t in transitions])

        with torch.no_grad():
            values = value_net(obs)
            next_values = value_net(next_obs)
            next_values = torch.where(dones.bool(), torch.zeros_like(next_values),
                                      next_values)

            # GAE. A truncated (time-limit) episode is a boundary for the
            # advantage recursion but still bootstraps from its final state;
            # a true fall is terminal and contributes no bootstrap value.
            boundaries = (dones.bool() | truncated.bool()).float()
            advantages = torch.zeros_like(rewards)
            last_adv = 0.0
            for t in reversed(range(len(rewards))):
                nonterminal = 1.0 - boundaries[t]
                delta = (REWARD_SCALE * rewards[t] + GAMMA * next_values[t]
                         - values[t])
                last_adv = delta + GAMMA * LAMBDA * nonterminal * last_adv
                advantages[t] = last_adv
            returns = advantages + values

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # --- PPO update ---------------------------------------------------
        n = len(transitions)
        for _epoch in range(EPOCHS):
            perm = torch.randperm(n)
            for start_i in range(0, n, MINIBATCH):
                idx = perm[start_i:start_i + MINIBATCH]
                mean = policy(obs[idx])
                std = torch.exp(policy.log_std)
                dist = torch.distributions.Normal(mean, std)
                log_probs = dist.log_prob(raw_actions[idx]).sum(-1)
                entropy = dist.entropy().sum(-1).mean()

                ratio = torch.exp(log_probs - log_probs_old[idx])
                surr1 = ratio * advantages[idx]
                surr2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * advantages[idx]
                policy_loss = -torch.min(surr1, surr2).mean() - ENTROPY_COEF * entropy

                policy_opt.zero_grad()
                policy_loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD_NORM)
                policy_opt.step()

                value_pred = value_net(obs[idx])
                value_loss = F.mse_loss(value_pred, returns[idx])

                value_opt.zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(value_net.parameters(), MAX_GRAD_NORM)
                value_opt.step()

        # --- evaluation / stopping criterion ------------------------------
        if it % EVAL_EVERY == 0:
            results = evaluate(robot, policy, norm)
            mean_return = float(np.mean([r[0] for r in results]))
            mean_survived = float(np.mean([r[1] for r in results]))
            mean_z = float(np.mean([r[2]["z"] for r in results]))
            mean_tilt = float(np.mean([r[2]["tilt"] for r in results]))

            if mean_return > best_return:
                best_return = mean_return
                save_checkpoint(CHECKPOINT_PATH, policy, norm,
                                {"iteration": it, "success": False})

            print(f"it {it:3d}  eval_return={mean_return:8.1f}  "
                  f"survived={mean_survived:4.2f}s  z={mean_z:.3f}  "
                  f"tilt={mean_tilt:5.1f}  best={best_return:8.1f}  "
                  f"elapsed={time.time() - start:5.1f}s", flush=True)

            if is_success(results):
                print(f"SUCCESS at iteration {it}: the policy stands for the "
                      f"full {EPISODE_SECONDS:.1f}s episode in all eval runs.",
                      flush=True)
                save_checkpoint(CHECKPOINT_PATH, policy, norm,
                                {"iteration": it, "success": True})
                return 0

    print(f"stopped after {max_iters} iterations without meeting the success "
          f"criterion; the best policy is saved in {CHECKPOINT_PATH}.", flush=True)
    return 1


# ---------------------------------------------------------------------------
# Viewer replay
# ---------------------------------------------------------------------------

def view_result():
    robot = RobotModel()
    policy, norm = load_checkpoint(CHECKPOINT_PATH)

    with mujoco.viewer.launch_passive(robot.model, robot.data,
                                      show_left_ui=True, show_right_ui=True) as viewer:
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
                obs_t = torch.from_numpy(norm.normalize(obs)).float().unsqueeze(0)
                action = policy.act(obs_t, deterministic=True).squeeze(0).numpy()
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


def view_train(max_iters):
    """Run training with live visualization in the viewer."""
    import torch
    import time

    torch.set_num_threads(max(1, torch.get_num_threads()))
    robot = RobotModel()
    policy = PolicyNetwork()
    value_net = ValueNetwork()
    policy_opt = torch.optim.Adam(policy.parameters(), lr=POLICY_LR)
    value_opt = torch.optim.Adam(value_net.parameters(), lr=VALUE_LR)

    rng = np.random.default_rng(0)
    norm = RunningNorm()

    best_return = -1e18
    start = time.time()
    print(f"training PPO with live view: rollout={ROLLOUT_STEPS} steps, episode="
          f"{EPISODE_SECONDS:.1f}s, max {max_iters} iterations", flush=True)

    with mujoco.viewer.launch_passive(robot.model, robot.data,
                                      show_left_ui=True, show_right_ui=True) as viewer:
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -15
        viewer.cam.distance = 5.0

        # For continuous visualization, run episodes and sync viewer each step
        # We'll collect transitions in batches but visualize continuously
        for it in range(max_iters):
            if not viewer.is_running():
                break

            # --- collect a rollout batch -------------------------------------
            if it < 50:
                lo = 0.85
            elif it < 150:
                lo = 0.60
            elif it < 300:
                lo = 0.30
            else:
                lo = 0.0
            transitions = []
            while len(transitions) < ROLLOUT_STEPS:
                if not viewer.is_running():
                    return 0
                rng_ep = np.random.default_rng(int(rng.integers(1 << 30)))
                start_fraction = lo + (1.0 - lo) * float(rng.random())

                # Manual rollout with viewer sync at each step
                robot.reset(rng_ep, joint_noise=0.03, vel_noise=0.05)
                prev_action = np.zeros(ACTION_DIM)

                for _ in range(robot.episode_steps):
                    if not viewer.is_running():
                        return 0
                    obs = robot.observe(prev_action)
                    norm.update(obs)
                    obs_t = torch.from_numpy(norm.normalize(obs)).float().unsqueeze(0)
                    action_t, raw_t, log_prob_t = policy.act(obs_t)
                    action = action_t.squeeze(0).numpy()

                    robot.apply_action(action)
                    reward = robot.step_reward(action, prev_action)

                    done = robot.terminated()
                    truncated = False  # will be handled at episode end
                    if done:
                        reward -= FALL_PENALTY

                    next_obs = robot.observe(action)
                    next_obs_t = torch.from_numpy(norm.normalize(next_obs)).float().squeeze(0)
                    transitions.append((obs_t.squeeze(0), raw_t.squeeze(0),
                                        log_prob_t.squeeze(0), action, reward,
                                        done, truncated, next_obs_t))

                    prev_action = action
                    viewer.sync()
                    if len(transitions) >= ROLLOUT_STEPS:
                        break
                    if done:
                        break

                # Mark last transition as truncated if it hit time limit
                if transitions and not transitions[-1][5]:  # not done
                    t = transitions[-1]
                    transitions[-1] = (t[0], t[1], t[2], t[3], t[4], t[5], True, t[7])

            transitions = transitions[:ROLLOUT_STEPS]

            # --- PPO update (same as train) ---
            # Keep viewer responsive during training
            obs = torch.stack([t[0] for t in transitions])
            raw_actions = torch.stack([t[1] for t in transitions])
            log_probs_old = torch.stack([t[2] for t in transitions])
            rewards = torch.tensor([t[4] for t in transitions], dtype=torch.float32)
            dones = torch.tensor([t[5] for t in transitions], dtype=torch.float32)
            truncated = torch.tensor([t[6] for t in transitions], dtype=torch.float32)
            next_obs = torch.stack([t[7] for t in transitions])

            with torch.no_grad():
                values = value_net(obs)
                next_values = value_net(next_obs)
                next_values = torch.where(dones.bool(), torch.zeros_like(next_values),
                                          next_values)

                boundaries = (dones.bool() | truncated.bool()).float()
                advantages = torch.zeros_like(rewards)
                last_adv = 0.0
                for t in reversed(range(len(rewards))):
                    nonterminal = 1.0 - boundaries[t]
                    delta = (REWARD_SCALE * rewards[t] + GAMMA * next_values[t]
                             - values[t])
                    last_adv = delta + GAMMA * LAMBDA * nonterminal * last_adv
                    advantages[t] = last_adv
                returns = advantages + values

            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            n = len(transitions)
            for epoch in range(EPOCHS):
                perm = torch.randperm(n)
                for start_i in range(0, n, MINIBATCH):
                    # Keep viewer alive during training
                    if start_i % (MINIBATCH * 2) == 0:
                        viewer.sync()
                    idx = perm[start_i:start_i + MINIBATCH]
                    mean = policy(obs[idx])
                    std = torch.exp(policy.log_std)
                    dist = torch.distributions.Normal(mean, std)
                    log_probs = dist.log_prob(raw_actions[idx]).sum(-1)
                    entropy = dist.entropy().sum(-1).mean()

                    ratio = torch.exp(log_probs - log_probs_old[idx])
                    surr1 = ratio * advantages[idx]
                    surr2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * advantages[idx]
                    policy_loss = -torch.min(surr1, surr2).mean() - ENTROPY_COEF * entropy

                    policy_opt.zero_grad()
                    policy_loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD_NORM)
                    policy_opt.step()

                    value_pred = value_net(obs[idx])
                    value_loss = F.mse_loss(value_pred, returns[idx])

                    value_opt.zero_grad()
                    value_loss.backward()
                    torch.nn.utils.clip_grad_norm_(value_net.parameters(), MAX_GRAD_NORM)
                    value_opt.step()

            # --- evaluation / stopping criterion ------------------------------
            if it % EVAL_EVERY == 0:
                results = evaluate(robot, policy, norm)
                mean_return = float(np.mean([r[0] for r in results]))
                mean_survived = float(np.mean([r[1] for r in results]))
                mean_z = float(np.mean([r[2]["z"] for r in results]))
                mean_tilt = float(np.mean([r[2]["tilt"] for r in results]))

                if mean_return > best_return:
                    best_return = mean_return
                    save_checkpoint(CHECKPOINT_PATH, policy, norm,
                                    {"iteration": it, "success": False})

                print(f"it {it:3d}  eval_return={mean_return:8.1f}  "
                      f"survived={mean_survived:4.2f}s  z={mean_z:.3f}  "
                      f"tilt={mean_tilt:5.1f}  best={best_return:8.1f}  "
                      f"elapsed={time.time() - start:5.1f}s", flush=True)

                if is_success(results):
                    print(f"SUCCESS at iteration {it}: the policy stands for the "
                          f"full {EPISODE_SECONDS:.1f}s episode in all eval runs.",
                          flush=True)
                    save_checkpoint(CHECKPOINT_PATH, policy, norm,
                                    {"iteration": it, "success": True})
                    # Show success in viewer for a bit
                    for _ in range(100):
                        if not viewer.is_running():
                            break
                        viewer.sync()
                        time.sleep(0.05)
                    return 0

    print(f"stopped after {max_iters} iterations without meeting the success "
          f"criterion; the best policy is saved in {CHECKPOINT_PATH}.", flush=True)
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view_result", action="store_true",
                        help="replay the trained policy in the MuJoCo viewer")
    parser.add_argument("--view_train", action="store_true",
                        help="watch training live in the MuJoCo viewer (see failures & resets)")
    parser.add_argument("--iters", type=int, default=500,
                        help="maximum PPO iterations (default 500)")
    args = parser.parse_args()

    if args.view_result:
        view_result()
        return 0
    if args.view_train:
        return view_train(args.iters)
    return train(args.iters)


if __name__ == "__main__":
    sys.exit(main())
