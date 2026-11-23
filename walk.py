"""Walking controller + native MuJoCo viewer, in a single process.

This is the "restart" of the project with the HTML/WebSocket front end
removed: there is no Flask server and no browser involved. The PyTorch PPO
controller policy (previously a separate subprocess, `stepping_control.py`)
and the simulation/viewer loop (previously `stream_control.py`) are merged
into this one file so observations, actions and rewards are exchanged as
plain in-memory objects instead of lines of text over a pipe.

Run it with:

    python walk.py

which opens MuJoCo's standard interactive viewer window
(`mujoco.viewer.launch_passive`) directly on `scene.xml` / `robot.urdf`.

Architecture (unchanged from the archived version -- see `archive/`):

  290-d observation history (10 timesteps x 29-d observation)
    -> Linear(290, 512) -> ELU
    -> Linear(512, 256) -> ELU
    -> GRUCell(256, 128)
    -> Linear(128, 128) -> ELU
    -> Linear(128, 6)
    -> action (6 joint angles)

  combined with a learned per-dimension log_std to form a diagonal
  Gaussian policy pi(a|s) = N(mean, exp(log_std)^2), trained with PPO.

A separate feedforward critic (`ValueNetwork`) estimates the value
baseline used for the advantage. Every time the robot falls (or the
viewer is closed mid-episode) a full PPO update runs over that episode's
collected transitions and the weights are checkpointed to
`policy_checkpoint.pt`, so each new episode continues training from where
the last one left off.
"""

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

SCENE_PATH = "scene.xml"
CHECKPOINT_PATH = "policy_checkpoint.pt"

Z_FALL_THRESHOLD = 0.4
TORQUE_SCALE = 20.0

# Hardcoded velocity command (stand still).
VELOCITY_COMMAND = (0.0, 0.0, 0.0)  # vx_cmd, vy_cmd, yaw_rate_cmd

# Foot phase reference period (50% duty-cycle square wave).
FOOT_PHASE_PERIOD = 1.0

# Reward-function design constants and weights.
BASE_HEIGHT_TARGET = 0.71
TARGET_FOOT_HEIGHT = 0.0
TORQUE_LIMIT = 30.0
HIP_DEFAULT = 0.0

REWARD_WEIGHTS = {
    'lin_velocity_tracking': 7.5, 'ang_velocity_tracking': 4.0,
    'lin_velocity_z': -0.5, 'ang_velocity_xy': -0.06,
    'orientation': -6.0, 'base_height': -10.0,
    'joint_acceleration': -2.5e-7, 'action_rate': -0.01,
    'feet_air_time': 60.0, 'joint_torque': -2.5e-5,
    'feet_contact_force': -0.01, 'feet_distance': -100.0,
    'unbalance_feet_height': -60.0, 'unbalance_feet_air_time': -300.0,
    'collision': -30.0, 'joint_torque_limitation': -0.1,
    'target_feet_height': -6.0, 'feet_position_x': -3.0,
    'hip_position': -1.5, 'feet_contact_number': 2.5,
    'lin_velocity_smooth': -0.05, 'survival': -0.05, 'feet_velocity': -0.5,
}


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


# ---------------------------------------------------------------------------
# Neural network policy (PyTorch) -- this IS the planner.
# ---------------------------------------------------------------------------
#
# Current observation (29-d, one timestep):
#   IMU angular velocity   (3)
#   Gravity vector         (3)
#   Joint positions        (6)
#   Joint velocities       (6)
#   Previous action        (6)
#   Velocity command       (3)   -- vx_cmd, vy_cmd, yaw_rate_cmd
#   Foot phase reference   (2)   -- left, right
#   -----------------------------
#   total                  29
#
# History length = 10  ->  total input = 290
#
# This robot is a simple point-foot biped (rubber-nub feet, no ankle
# actuator) with two hip DOFs (roll + pitch) per leg instead of one, so the
# 6 action outputs map onto this project's actual joints as follows:
#   left_hip  -> left_hip_roll, left_hip_pitch
#   left_knee -> left_knee
#   right_hip -> right_hip_roll, right_hip_pitch
#   right_knee-> right_knee
# (there is no ankle joint in this design).

OBS_DIM = 29
HISTORY_LEN = 10
ACTION_DIM = 6

HIDDEN1 = 512
HIDDEN2 = 256
GRU_HIDDEN = 128
HIDDEN3 = 128
VALUE_HIDDEN1 = 256
VALUE_HIDDEN2 = 128

ACTION_JOINTS = [
    'left_hip_roll', 'left_hip_pitch', 'left_knee_pitch',
    'right_hip_roll', 'right_hip_pitch', 'right_knee_pitch',
]

JOINT_LIMITS = {
    'left_hip_roll': (-0.6, 0.6),
    'left_hip_pitch': (-1.2, 1.2),
    'left_knee_pitch': (-2.0, 0.0),
    'right_hip_roll': (-0.6, 0.6),
    'right_hip_pitch': (-1.2, 1.2),
    'right_knee_pitch': (-2.0, 0.0),
}


def build_observation(imu_gyro, gravity_vector, joint_pos, joint_vel,
                       prev_action, velocity_command, foot_phase):
    """Concatenate named inputs into the fixed 29-d observation vector."""
    return np.concatenate([
        np.asarray(imu_gyro, dtype=np.float32),         # 3
        np.asarray(gravity_vector, dtype=np.float32),   # 3
        np.asarray(joint_pos, dtype=np.float32),        # 6
        np.asarray(joint_vel, dtype=np.float32),        # 6
        np.asarray(prev_action, dtype=np.float32),      # 6
        np.asarray(velocity_command, dtype=np.float32), # 3
        np.asarray(foot_phase, dtype=np.float32),       # 2
    ])


class ObservationHistory:
    """Fixed-length FIFO buffer of the last `HISTORY_LEN` observations."""

    def __init__(self, length=HISTORY_LEN, obs_dim=OBS_DIM):
        self.length = length
        self.obs_dim = obs_dim
        self.buffer = np.zeros((length, obs_dim), dtype=np.float32)

    def reset(self):
        self.buffer[:] = 0.0

    def push(self, obs):
        self.buffer = np.roll(self.buffer, -1, axis=0)
        self.buffer[-1] = obs

    def flatten(self):
        """Oldest-to-newest flattened history, shape (HISTORY_LEN * OBS_DIM,)."""
        return self.buffer.reshape(-1)


class PolicyNetwork(nn.Module):
    """Gaussian policy for PPO -- this is the planner.

    290-d observation history -> Linear+ELU -> Linear+ELU -> GRUCell
        -> Linear+ELU -> Linear -> mean (6,); combined with a learned
        per-dimension log_std to form a diagonal Gaussian action
        distribution N(mean, exp(log_std)^2), as PPO requires a stochastic
        policy to sample actions and compute log-probabilities for the
        clipped surrogate objective.

    Weights are randomly initialized (PyTorch defaults) unless loaded from
    a checkpoint, and are updated via `ppo_update` once per completed
    episode.
    """

    INIT_LOG_STD = -1.2  # std ~= 0.30 rad initial exploration noise

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(HISTORY_LEN * OBS_DIM, HIDDEN1)
        self.fc2 = nn.Linear(HIDDEN1, HIDDEN2)
        self.gru = nn.GRUCell(HIDDEN2, GRU_HIDDEN)
        self.fc3 = nn.Linear(GRU_HIDDEN, HIDDEN3)
        self.fc4 = nn.Linear(HIDDEN3, ACTION_DIM)
        self.log_std = nn.Parameter(torch.full((ACTION_DIM,), self.INIT_LOG_STD))

        self.hidden = torch.zeros(1, GRU_HIDDEN)

    def reset(self):
        """Reset the GRU's recurrent hidden state (call at episode start)."""
        self.hidden = torch.zeros(1, GRU_HIDDEN)

    def forward(self, obs, hidden_in):
        """obs: (B, 290), hidden_in: (B, 128) -> mean (B, 6), hidden_out (B, 128)."""
        x = F.elu(self.fc1(obs))
        x = F.elu(self.fc2(x))
        hidden_out = self.gru(x, hidden_in)
        x = F.elu(self.fc3(hidden_out))
        mean = self.fc4(x)
        return mean, hidden_out

    @torch.no_grad()
    def act(self, obs_np):
        """Rollout-time step: advances self.hidden, samples a stochastic
        action. Returns (raw_action np(6,), log_prob float, hidden_in np(128,))."""
        obs_t = torch.from_numpy(obs_np).unsqueeze(0)
        hidden_in_snapshot = self.hidden.clone()
        mean, hidden_out = self.forward(obs_t, self.hidden)
        self.hidden = hidden_out

        std = torch.exp(self.log_std)
        dist = torch.distributions.Normal(mean.squeeze(0), std)
        raw_action = dist.sample()
        log_prob = dist.log_prob(raw_action).sum()
        return raw_action.numpy(), float(log_prob.item()), hidden_in_snapshot.squeeze(0).numpy()


class ValueNetwork(nn.Module):
    """Feedforward critic (baseline for the advantage estimate).

    Deliberately simpler than the (recurrent) policy network -- a plain
    feedforward MLP over the same 290-d observation history:
    Linear(290,256)->ELU->Linear(256,128)->ELU->Linear(128,1). PPO's
    architecture diagram only specifies the actor; this critic is an
    additional, clearly-separated component required to compute the
    advantage estimate PPO's objective depends on.
    """

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(HISTORY_LEN * OBS_DIM, VALUE_HIDDEN1)
        self.fc2 = nn.Linear(VALUE_HIDDEN1, VALUE_HIDDEN2)
        self.fc3 = nn.Linear(VALUE_HIDDEN2, 1)

    def forward(self, obs):
        x = F.elu(self.fc1(obs))
        x = F.elu(self.fc2(x))
        return self.fc3(x).squeeze(-1)

    @torch.no_grad()
    def value(self, obs_np):
        obs_t = torch.from_numpy(obs_np).unsqueeze(0)
        return float(self.forward(obs_t).item())


# ---------------------------------------------------------------------------
# PPO training (runs once per completed episode)
# ---------------------------------------------------------------------------
GAMMA = 0.99          # discount factor for returns-to-go
CLIP_EPS = 0.2        # PPO clipped-objective epsilon
ENTROPY_COEF = 0.001  # entropy bonus weight (encourages exploration)
POLICY_LR = 3e-4
VALUE_LR = 1e-3
N_EPOCHS = 4          # passes over the episode's data per PPO update
MAX_GRAD_NORM = 1.0   # gradient-norm clipping, for numerical stability
REWARD_CLIP = 50.0    # clip raw per-step reward before using in returns


def compute_returns(rewards, gamma=GAMMA):
    """Discounted return-to-go G_t = r_t + gamma*G_{t+1}, computed backward."""
    returns = torch.zeros_like(rewards)
    running = 0.0
    for i in reversed(range(len(rewards))):
        running = float(rewards[i]) + gamma * running
        returns[i] = running
    return returns


def ppo_update(policy, value_net, policy_opt, value_opt, transitions):
    """Run PPO's full update (advantage -> clipped objective -> gradient
    descent -> weight update) over one completed episode's transitions.

    `transitions` is a list of dicts, one per environment step, each with:
      obs (290,), hidden_in (128,) [policy GRU state entering that step],
      action (6,) [raw sampled, pre-joint-limit-clamp], log_prob_old (float),
      value_old (float), reward (float).

    The whole episode is processed as a single batch per epoch (vectorized
    tensor ops via autograd) rather than looping per-transition in Python,
    which is what makes this fast enough to run once per episode in
    real time.
    """
    n = len(transitions)
    if n == 0:
        return {'episode_return': 0.0, 'policy_loss': 0.0, 'value_loss': 0.0}

    obs = torch.from_numpy(np.stack([t['obs'] for t in transitions]))
    hidden_in = torch.from_numpy(np.stack([t['hidden_in'] for t in transitions]))
    actions = torch.from_numpy(np.stack([t['action'] for t in transitions]))
    old_log_probs = torch.tensor([t['log_prob_old'] for t in transitions], dtype=torch.float32)
    old_values = torch.tensor([t['value_old'] for t in transitions], dtype=torch.float32)
    rewards = torch.clamp(
        torch.tensor([t['reward'] for t in transitions], dtype=torch.float32),
        -REWARD_CLIP, REWARD_CLIP,
    )

    returns = compute_returns(rewards)
    advantages = returns - old_values
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    last_policy_loss = 0.0
    last_value_loss = 0.0

    for _epoch in range(N_EPOCHS):
        # hidden_in is fixed/stored data from rollout (not recomputed through
        # time), so this is a "stored-state" truncated-BPTT update: each
        # transition's GRU step is treated independently given its own
        # stored hidden_in, which is exactly what lets the whole episode be
        # processed as one batched (not sequential) forward/backward pass.
        mean, _ = policy(obs, hidden_in)
        std = torch.exp(policy.log_std)
        dist = torch.distributions.Normal(mean, std)
        new_log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1).mean()

        ratio = torch.exp(new_log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * advantages
        policy_loss = -torch.min(surr1, surr2).mean() - ENTROPY_COEF * entropy

        policy_opt.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD_NORM)
        policy_opt.step()

        values = value_net(obs)
        value_loss = F.mse_loss(values, returns)

        value_opt.zero_grad()
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(value_net.parameters(), MAX_GRAD_NORM)
        value_opt.step()

        last_policy_loss = float(policy_loss.item())
        last_value_loss = float(value_loss.item())

    return {
        'episode_return': float(rewards.sum().item()),
        'policy_loss': last_policy_loss,
        'value_loss': last_value_loss,
    }


def save_checkpoint(path, policy, value_net):
    torch.save({'policy': policy.state_dict(), 'value': value_net.state_dict()}, path)


def load_checkpoint(path, policy, value_net):
    data = torch.load(path, map_location='cpu')
    policy.load_state_dict(data['policy'])
    value_net.load_state_dict(data['value'])


# ---------------------------------------------------------------------------
# MuJoCo simulation helpers (live environment -- feeds the policy real
# observations and reward terms every control step).
# ---------------------------------------------------------------------------

def compute_imu_and_gravity(model, data, imu_site_id, imu_gyro_adr):
    """Return (imu_gyro, gravity_vector) from the live simulation state."""
    if imu_site_id is None or imu_site_id < 0:
        return [0.0, 0.0, 0.0], [0.0, 0.0, -1.0]
    imu_gyro = data.sensordata[imu_gyro_adr:imu_gyro_adr + 3].tolist()
    R = data.site_xmat[imu_site_id].reshape(3, 3)
    gravity_vector = (R.T @ np.array([0.0, 0.0, -1.0])).tolist()
    return imu_gyro, gravity_vector


def compute_foot_phase(t):
    """50% duty-cycle square wave per foot: (left, right) in {0, 1}."""
    phase = (t % FOOT_PHASE_PERIOD) / FOOT_PHASE_PERIOD
    left = 1 if phase < 0.5 else 0
    right = 1 - left
    return left, right


def compute_foot_contacts(model, data, left_id, right_id, floor_id):
    """Return (left_force, right_force, collision_count) from live contacts."""
    left_force = 0.0
    right_force = 0.0
    collisions = 0
    force_vec = np.zeros(6)
    for i in range(data.ncon):
        con = data.contact[i]
        pair = {con.geom1, con.geom2}
        mj.mj_contactForce(model, data, i, force_vec)
        normal_force = abs(force_vec[0])
        if pair == {left_id, floor_id}:
            left_force += normal_force
        elif pair == {right_id, floor_id}:
            right_force += normal_force
        elif floor_id not in pair:
            collisions += 1
    return left_force, right_force, collisions


class RewardTracker:
    """Per-episode running state needed by the reward terms (air time, max
    foot heights, velocity/acceleration history)."""

    def __init__(self, model):
        self.left_foot_geom_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, 'left_foot_nub')
        self.right_foot_geom_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, 'right_foot_nub')
        self.floor_geom_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, 'floor')
        self.total_mass = float(np.sum(model.body_mass))
        self.reset(model, None)

    def reset(self, model, data):
        self.left_air_time = 0.0
        self.right_air_time = 0.0
        self.left_air_time_max = 0.0
        self.right_air_time_max = 0.0
        self.left_foot_height_max = 0.0
        self.right_foot_height_max = 0.0
        self.last_left_force = 0.0
        self.last_right_force = 0.0
        self.last_collision_count = 0
        self.prev_vxy = np.zeros(2)
        self.prev_accel_xy = np.zeros(2)
        self.last_accel_jerk = np.zeros(2)
        self.left_foot_z = 0.0
        self.right_foot_z = 0.0
        self.left_foot_x = 0.0
        self.right_foot_x = 0.0
        if data is not None:
            self.prev_left_foot_pos = data.geom_xpos[self.left_foot_geom_id].copy()
            self.prev_right_foot_pos = data.geom_xpos[self.right_foot_geom_id].copy()
        else:
            self.prev_left_foot_pos = np.zeros(3)
            self.prev_right_foot_pos = np.zeros(3)
        self.last_foot_vel = (np.zeros(3), np.zeros(3))

    def update(self, model, data):
        dt = model.opt.timestep
        left_force, right_force, collisions = compute_foot_contacts(
            model, data, self.left_foot_geom_id, self.right_foot_geom_id, self.floor_geom_id)
        self.last_left_force = left_force
        self.last_right_force = right_force
        self.last_collision_count = collisions

        left_pos = data.geom_xpos[self.left_foot_geom_id].copy()
        right_pos = data.geom_xpos[self.right_foot_geom_id].copy()
        self.left_foot_z, self.right_foot_z = left_pos[2], right_pos[2]
        self.left_foot_x, self.right_foot_x = left_pos[0], right_pos[0]

        self.left_air_time = 0.0 if left_force > 1e-6 else self.left_air_time + dt
        self.right_air_time = 0.0 if right_force > 1e-6 else self.right_air_time + dt
        self.left_air_time_max = max(self.left_air_time_max, self.left_air_time)
        self.right_air_time_max = max(self.right_air_time_max, self.right_air_time)
        self.left_foot_height_max = max(self.left_foot_height_max, left_pos[2])
        self.right_foot_height_max = max(self.right_foot_height_max, right_pos[2])

        vxy = np.array([data.qvel[0], data.qvel[1]])
        accel_xy = (vxy - self.prev_vxy) / dt
        self.last_accel_jerk = accel_xy - self.prev_accel_xy
        self.prev_accel_xy = accel_xy
        self.prev_vxy = vxy

        left_vel = (left_pos - self.prev_left_foot_pos) / dt
        right_vel = (right_pos - self.prev_right_foot_pos) / dt
        self.last_foot_vel = (left_vel, right_vel)
        self.prev_left_foot_pos = left_pos
        self.prev_right_foot_pos = right_pos

    def compute_reward_terms(self, model, data, sim_time, imu_gyro, gravity_vector,
                              prev_action_display, controller_output_display):
        vx, vy, vz = data.qvel[0], data.qvel[1], data.qvel[2]
        wx, wy, wz = data.qvel[3], data.qvel[4], data.qvel[5]
        vx_cmd, vy_cmd, yaw_cmd = VELOCITY_COMMAND

        lin_vel_err = (vx_cmd - vx) ** 2 + (vy_cmd - vy) ** 2
        ang_vel_err = (yaw_cmd - wz) ** 2

        joint_acc = data.qacc[6:12]
        torque = np.asarray(data.ctrl[:6]) if model.nu > 0 else np.zeros(6)
        action_rate = np.array(controller_output_display) - np.array(prev_action_display)

        f_max = self.total_mass * 9.81 / 2.0
        left_pos = data.geom_xpos[self.left_foot_geom_id]
        right_pos = data.geom_xpos[self.right_foot_geom_id]
        feet_dist_sq = float(np.sum((left_pos - right_pos) ** 2))
        hip_angles = np.array([data.qpos[7], data.qpos[8], data.qpos[10], data.qpos[11]])
        contact_count = int(self.last_left_force > 1e-6) + int(self.last_right_force > 1e-6)

        return {
            'lin_velocity_tracking': math.exp(-4.0 * lin_vel_err),
            'ang_velocity_tracking': math.exp(-4.0 * ang_vel_err),
            'lin_velocity_z': vz ** 2,
            'ang_velocity_xy': wx ** 2 + wy ** 2,
            'orientation': gravity_vector[0] ** 2 + gravity_vector[1] ** 2,
            'base_height': abs(BASE_HEIGHT_TARGET - data.qpos[2]),
            'joint_acceleration': float(np.sum(joint_acc ** 2)),
            'action_rate': float(np.sum(action_rate ** 2)),
            'feet_air_time': self.left_air_time + self.right_air_time,
            'joint_torque': float(np.sum(torque ** 2)),
            'feet_contact_force': (self.last_left_force - f_max) ** 2 + (self.last_right_force - f_max) ** 2,
            'feet_distance': feet_dist_sq,
            'unbalance_feet_height': abs(self.left_foot_height_max - self.right_foot_height_max),
            'unbalance_feet_air_time': abs(self.left_air_time_max - self.right_air_time_max),
            'collision': float(self.last_collision_count),
            'joint_torque_limitation': float(np.sum(np.maximum(np.abs(torque) - TORQUE_LIMIT, 0.0))),
            'target_feet_height': abs(TARGET_FOOT_HEIGHT - self.left_foot_z) + abs(TARGET_FOOT_HEIGHT - self.right_foot_z),
            'feet_position_x': abs(self.left_foot_x - self.right_foot_x),
            'hip_position': float(np.sum((hip_angles - HIP_DEFAULT) ** 2)),
            'feet_contact_number': float(contact_count),
            'lin_velocity_smooth': float(np.sum(self.last_accel_jerk ** 2)),
            'survival': sim_time,
            'feet_velocity': float(np.linalg.norm(self.last_foot_vel[0]) + np.linalg.norm(self.last_foot_vel[1])),
        }


def compute_total_reward(reward_terms):
    return float(sum(REWARD_WEIGHTS[k] * v for k, v in reward_terms.items()))


def reset_episode(model, data):
    mj.mj_resetData(model, data)
    data.qpos[0] = 0
    data.qpos[1] = 0
    data.qpos[2] = 0.71
    mj.mj_forward(model, data)


def main():
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    policy = PolicyNetwork()
    value_net = ValueNetwork()
    policy_opt = torch.optim.Adam(policy.parameters(), lr=POLICY_LR)
    value_opt = torch.optim.Adam(value_net.parameters(), lr=VALUE_LR)

    if os.path.exists(CHECKPOINT_PATH):
        try:
            load_checkpoint(CHECKPOINT_PATH, policy, value_net)
            print(f"INFO loaded checkpoint from {CHECKPOINT_PATH}", file=sys.stderr, flush=True)
        except Exception as e:
            print(f"WARNING failed to load checkpoint ({e}); using fresh weights", file=sys.stderr, flush=True)

    model = mj.MjModel.from_xml_path(SCENE_PATH)
    data = mj.MjData(model)

    if model.nu < 6:
        print("Error: scene.xml must define 6 actuators", file=sys.stderr)
        sys.exit(1)

    imu_site_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, 'imu')
    imu_site_id = imu_site_id if imu_site_id >= 0 else None
    gyro_sensor_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SENSOR, 'imu_gyro')
    imu_gyro_adr = int(model.sensor_adr[gyro_sensor_id]) if gyro_sensor_id >= 0 else 0

    tracker = RewardTracker(model)
    history = ObservationHistory()

    episode = 0
    sim_time = 0.0

    with mujoco.viewer.launch_passive(
        model,
        data,
        show_left_ui=True,
        show_right_ui=True,
    ) as viewer:
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -20
        viewer.cam.distance = 4.0

        while viewer.is_running():
            episode += 1
            print(f"=== Episode {episode} ===", flush=True)
            reset_episode(model, data)
            sim_time = 0.0
            tracker.reset(model, data)
            history.reset()
            policy.reset()

            # "Previous action" starts at zero each episode; it is purely
            # internal feedback (the policy's own last output), fed back in
            # as part of the next observation.
            prev_action = np.zeros(ACTION_DIM, dtype=np.float32)
            prev_action_display = [0.0] * 6
            controller_output_display = [0.0] * 6
            reward_prev = 0.0

            episode_buffer = []
            pending = None  # transition awaiting its reward (filled in next step)

            while viewer.is_running():
                # Build a real observation from the current (pre-step)
                # simulation state -- true closed-loop feedback, no
                # sinusoidal/hand-tuned trajectory generator involved.
                imu_gyro, gravity_vector = compute_imu_and_gravity(
                    model, data, imu_site_id, imu_gyro_adr)
                joint_pos = data.qpos[7:13]
                joint_vel = data.qvel[6:12]
                foot_left, foot_right = compute_foot_phase(sim_time)

                # The previous step's action is now resolved: it produced
                # `reward_prev`. Close out its transition before starting
                # a new one, exactly as the old stdin/stdout protocol did.
                if pending is not None:
                    pending['reward'] = reward_prev
                    episode_buffer.append(pending)
                    pending = None

                obs = build_observation(
                    imu_gyro, gravity_vector, joint_pos, joint_vel,
                    prev_action, VELOCITY_COMMAND, (foot_left, foot_right),
                )
                history.push(obs)
                obs_flat = history.flatten()

                raw_action, log_prob, hidden_in_snapshot = policy.act(obs_flat)
                value_old = value_net.value(obs_flat)

                action = np.array([
                    clamp(raw_action[i], *JOINT_LIMITS[name])
                    for i, name in enumerate(ACTION_JOINTS)
                ], dtype=np.float32)

                pending = {
                    'obs': obs_flat,
                    'hidden_in': hidden_in_snapshot,
                    'action': raw_action,
                    'log_prob_old': log_prob,
                    'value_old': value_old,
                    'reward': None,
                }

                prev_action_display = controller_output_display
                controller_output_display = action.tolist()
                prev_action = action

                step_start = time.perf_counter()
                data.ctrl[:6] = action * TORQUE_SCALE
                mj.mj_step(model, data)
                sim_time += model.opt.timestep
                tracker.update(model, data)
                reward_terms = tracker.compute_reward_terms(
                    model, data, sim_time, imu_gyro, gravity_vector,
                    prev_action_display, controller_output_display)
                reward_prev = compute_total_reward(reward_terms)
                viewer.sync()

                # Pace playback to real time.
                time.sleep(max(0, model.opt.timestep - (time.perf_counter() - step_start)))

                if data.qpos[2] < Z_FALL_THRESHOLD:
                    print(f"Base fell below z={Z_FALL_THRESHOLD}, restarting.", flush=True)
                    if pending is not None:
                        pending['reward'] = reward_prev
                        episode_buffer.append(pending)
                        pending = None

                    try:
                        summary = ppo_update(policy, value_net, policy_opt, value_opt, episode_buffer)
                        save_checkpoint(CHECKPOINT_PATH, policy, value_net)
                        print(f"[PPO] episode_return={summary['episode_return']:.4f} "
                              f"policy_loss={summary['policy_loss']:.6f} "
                              f"value_loss={summary['value_loss']:.6f} "
                              f"steps={len(episode_buffer)}", flush=True)
                    except Exception as e:
                        print(f"ERROR PPO update failed: {e}", file=sys.stderr, flush=True)
                    break


if __name__ == "__main__":
    main()
