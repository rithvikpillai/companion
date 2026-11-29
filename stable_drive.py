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

    Actor: observation (174) -> Linear(174, 512) -> ELU
                          -> Linear(512, 256) -> ELU
                          -> Linear(256, 128) -> ELU
                          -> Linear(128, 8)  -> mean of a diagonal Gaussian
    action             -> 8 joint commands (6 leg targets + 2 wheel torques)

    Critic: observation (174) -> Linear(174, 512) -> ELU
                           -> Linear(512, 256) -> ELU
                           -> Linear(256, 128) -> ELU
                           -> Linear(128, 1)  -> value baseline for PPO Training uses the standard clipped PPO objective
with GAE, minibatches and several epochs per rollout batch, which is far
more sample-efficient here than the finite-difference search first tried.

Observation (174-d):
    Current frame (34-d):
        gravity vector in the base frame (3), base linear velocity in the base
        frame (3), base angular velocity (3), commands (3: target v_x, v_y, w_yaw),
        position error for 6 revolute joints (6), all joint velocities (8: 6 leg + 2 wheel),
        previous action (8).
    Historical observations (140-d):
        position errors of 6 revolute joints over last 10 frames (60),
        joint velocities over last 10 frames (80).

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

# Device abstraction
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SCENE_PATH = "scene.xml"
CHECKPOINT_PATH = "drive_policy.pt"

# ---------------------------------------------------------------------------
# Task definition
# ---------------------------------------------------------------------------
START_HEIGHT = 0.65          # initial base robot height
CROUCH_HIP_PITCH = 0.70       # initial hip pitch (both legs)
CROUCH_KNEE = -1.5           # initial knee angle (both legs)
CROUCH_HIP_YAW = 0


FALL_HEIGHT = 0.30
MAX_TILT_DEG = 60.0
MAX_ABS_X = 3.5              # keep episodes on the floor
EPISODE_SECONDS = 60
FALL_PENALTY = 500.0         # terminal reward penalty for falling over (significant relative to episode returns)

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
WHEEL_TORQUE = 10

ACTION_DIM = 8
# New observation space: 34 (current) + 60 (h_pos) + 80 (h_vel) = 174
OBS_DIM = 174
HISTORY_LEN = 10

# New reward hyperparameters
K_DIR = 2.0       # Direction tracking sharpness
K_MAG = 1.0       # Magnitude tracking sharpness
TARGET_Z = 0.65   # Target base height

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

# Reward coefficients (named constants for tuning/maintenance)
# Locomotion reward terms
REWARD_WZ_TRACKING = 0.5       # weight for wz tracking: 0.5 * exp(-4*(wz_cmd - wz)^2)
REWARD_VZ_PENALTY = 2.0        # -2.0 * vz^2
REWARD_ACCEL_PENALTY = 2.5e-7  # -2.5e-7 * ||qdd||^2
REWARD_POWER_PENALTY = 2e-5    # -2e-5 * Σ(|tau|*|qd|)
REWARD_TORQUE_PENALTY = 1e-4   # -1e-4 * ||tau||^2
REWARD_ACTION_RATE_PENALTY = 0.01   # -0.01 * ||a_t - a_(t-1)||^2
REWARD_ACTION_SMOOTH_PENALTY = 0.01 # -0.01 * ||a_t - 2*a_(t-1) + a_(t-2)||^2
REWARD_COLLISION_PENALTY = 1.0      # -1.0 * n_collision
REWARD_JOINT_LIMIT_PENALTY = 2.0    # -2.0 * n_limitation
# r_loco combination: r_lin = 0.5 * dir_reward + 0.5 * r_stable * mag_reward
REWARD_LIN_DIR_WEIGHT = 0.5
REWARD_LIN_MAG_WEIGHT = 0.5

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
        self.model = mj.MjModel.from_xml_path(path)
        self.data = mj.MjData(self.model)
        self.dt = float(self.model.opt.timestep)
        self.episode_steps = int(round(EPISODE_SECONDS / self.dt))

        self.base_body = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "base")
        self.leg_qpos = np.array([joint_qpos_adr(self.model, n) for n in LEG_JOINTS])
        self.leg_dof = np.array([joint_dof_adr(self.model, n) for n in LEG_JOINTS])
        self.wheel_qpos = np.array([joint_qpos_adr(self.model, n) for n in WHEEL_JOINTS])
        self.wheel_dof = np.array([joint_dof_adr(self.model, n) for n in WHEEL_JOINTS])
        self.floor_geom = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, "floor")
        self.wheel_geoms = [
            mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, "left_wheel_geom"),
            mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, "right_wheel_geom"),
        ]
        self.total_mass = float(np.sum(self.model.body_mass))
        self.force_scale = self.total_mass * 9.81 / 2.0

        # Default joint positions (crouch pose) for computing position errors
        self.default_qpos = JOINT_CENTERS.copy()

        # History buffers for position errors and velocities
        self.h_pos = np.zeros((HISTORY_LEN, 6), dtype=np.float64)  # 10 frames × 6 joints
        self.h_vel = np.zeros((HISTORY_LEN, 8), dtype=np.float64)  # 10 frames × 8 joints
        self.history_idx = 0
        self.history_filled = 0

        # Command vector (target v_x, v_y, w_yaw)
        self.command = np.zeros(3, dtype=np.float64)

        # For action smoothness terms (action rate and action smoothness)
        self.prev_action_1 = np.zeros(ACTION_DIM)  # a_{t-1}
        self.prev_action_2 = np.zeros(ACTION_DIM)  # a_{t-2}

        # Joint limits for limitation penalty
        # Need to get joint IDs first, then use jnt_range
        self.leg_joint_ids = np.array([mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, n) for n in LEG_JOINTS])
        self.wheel_joint_ids = np.array([mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, n) for n in WHEEL_JOINTS])
        self.joint_limits_lower = self.model.jnt_range[self.leg_joint_ids, 0]
        self.joint_limits_upper = self.model.jnt_range[self.leg_joint_ids, 1]
        self.wheel_limits_lower = self.model.jnt_range[self.wheel_joint_ids, 0]
        self.wheel_limits_upper = self.model.jnt_range[self.wheel_joint_ids, 1]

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
            d.qpos[2] += rng.uniform(-0.05, 0.05)

            # Apply joint noise
            for idx in range(6):
                d.qpos[self.leg_qpos[idx]] += rng.uniform(-joint_noise, joint_noise)

            # Apply velocity noise if requested
            if vel_noise:
                d.qvel[:] += vel_noise * rng.standard_normal(self.model.nv)
        mj.mj_forward(m, d)

        # Reset history buffers
        self.h_pos.fill(0.0)
        self.h_vel.fill(0.0)
        self.history_idx = 0
        self.history_filled = 0
        # Reset command to zero
        self.command.fill(0.0)
        # Reset action history
        self.prev_action_1.fill(0.0)
        self.prev_action_2.fill(0.0)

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

    def get_com_position(self):
        """Get center of mass position in world frame."""
        # Compute overall CoM from subtree_com weighted by body mass
        return np.sum(self.data.subtree_com * self.model.body_mass[:, np.newaxis], axis=0) / np.sum(self.model.body_mass)

    def get_joint_accelerations(self):
        """Get joint accelerations (qdd) for all actuated joints."""
        # qacc is the acceleration of all DoFs
        # We want leg joints (6) + wheel joints (2) = 8
        leg_acc = self.data.qacc[self.leg_dof]
        wheel_acc = self.data.qacc[self.wheel_dof]
        return np.concatenate([leg_acc, wheel_acc])

    def count_collisions(self):
        """Count non-wheel/floor collisions."""
        collision_count = 0
        wheel_geom_set = set(self.wheel_geoms)
        wheel_geom_set.add(self.floor_geom)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            if con.geom1 not in wheel_geom_set or con.geom2 not in wheel_geom_set:
                collision_count += 1
        return collision_count

    def count_joint_limit_violations(self):
        """Count joint limit violations for actuated joints."""
        violations = 0
        q = self.data.qpos
        # Check leg joints
        for i, idx in enumerate(self.leg_qpos):
            if q[idx] < self.joint_limits_lower[i] + 0.05 or q[idx] > self.joint_limits_upper[i] - 0.05:
                violations += 1
        # Check wheel joints
        for i, idx in enumerate(self.wheel_dof):
            if q[idx] < self.wheel_limits_lower[i] + 0.05 or q[idx] > self.wheel_limits_upper[i] - 0.05:
                violations += 1
        return violations

    def observe(self, prev_action, update_history=True):
        d = self.data
        R = np.asarray(d.xmat[self.base_body]).reshape(3, 3)

        # Gravity projection on body axes (g_proj ∈ R^3)
        gravity = R.T @ np.array([0.0, 0.0, -1.0])

        # Linear velocity in body frame (v_t ∈ R^3)
        lin_vel = R.T @ d.qvel[0:3]

        # Angular velocity (w_t ∈ R^3) - already in body frame
        ang_vel = d.qvel[3:6]

        # Position error for 6 revolute joints (e_t = q_t - q_default)
        leg_qpos = d.qpos[self.leg_qpos]
        pos_error = leg_qpos - self.default_qpos

        # All joint velocities (q_dot ∈ R^8): 6 leg + 2 wheel
        leg_vel = d.qvel[self.leg_dof]
        wheel_vel = d.qvel[self.wheel_dof]
        all_joint_vel = np.concatenate([leg_vel, wheel_vel])

        # Current frame observation (34 dims):
        # gravity (3) + lin_vel (3) + ang_vel (3) + command (3) + pos_error (6) + all_joint_vel (8) + prev_action (8) = 34
        current_obs = np.concatenate([
            gravity,
            lin_vel,
            ang_vel,
            self.command,
            pos_error,
            all_joint_vel,
            prev_action,
        ])

        # Update history buffers (after computing current observation)
        if update_history:
            self.h_pos[self.history_idx] = pos_error
            self.h_vel[self.history_idx] = all_joint_vel
            self.history_idx = (self.history_idx + 1) % HISTORY_LEN
            self.history_filled = min(self.history_filled + 1, HISTORY_LEN)

        # Flatten history (oldest first): h_pos (60) + h_vel (80) = 140
        # We need to order from oldest to newest: t-10, t-9, ..., t-1
        if self.history_filled == HISTORY_LEN:
            # Buffer is full, start from history_idx (oldest)
            h_pos_flat = self.h_pos[self.history_idx:].flatten()
            h_pos_flat = np.concatenate([h_pos_flat, self.h_pos[:self.history_idx].flatten()])
            h_vel_flat = self.h_vel[self.history_idx:].flatten()
            h_vel_flat = np.concatenate([h_vel_flat, self.h_vel[:self.history_idx].flatten()])
        else:
            # Buffer not full yet, pad with zeros at the beginning (oldest)
            h_pos_flat = np.zeros(60, dtype=np.float64)
            h_vel_flat = np.zeros(80, dtype=np.float64)
            if self.history_filled > 0:
                # Fill from the end (most recent)
                start_idx = 60 - self.history_filled * 6
                h_pos_flat[start_idx:] = self.h_pos[:self.history_filled].flatten()
                start_idx = 80 - self.history_filled * 8
                h_vel_flat[start_idx:] = self.h_vel[:self.history_filled].flatten()

        # Full observation: 34 + 140 = 174
        return np.concatenate([current_obs, h_pos_flat, h_vel_flat]).astype(np.float64)

    def apply_action(self, action):
        d = self.data
        targets = JOINT_CENTERS + JOINT_HALF_RANGES * action[:6]
        q = d.qpos[self.leg_qpos]
        qd = d.qvel[self.leg_dof]
        d.ctrl[:6] = np.clip(LEG_KP * (targets - q) - LEG_KD * qd,
                             -LEG_TORQUE_LIMIT, LEG_TORQUE_LIMIT)
        d.ctrl[6:] = np.clip(action[6:] * WHEEL_TORQUE, -WHEEL_TORQUE, WHEEL_TORQUE)
        mj.mj_step(self.model, d)

    def step_reward(self, action):
        d = self.data
        gravity = self.gravity_body()
        vx, vy, vz = (float(v) for v in d.qvel[0:3])
        wx, wy, wz = (float(v) for v in d.qvel[3:6])

        # --- Velocity tracking ---
        v_cmd_x, v_cmd_y = self.command[0], self.command[1]
        v_cmd_xy = np.array([v_cmd_x, v_cmd_y])
        v_xy = np.array([vx, vy])
        r_lin_vel = 7.5 * math.exp(-4.0 * np.sum((v_cmd_xy - v_xy)**2))
        r_ang_vel = 4.0 * math.exp(-4.0 * (self.command[2] - wz)**2)

        # --- Base motion penalties ---
        r_lin_z = -0.5 * (vz**2)
        r_ang_xy = -0.06 * (wx**2 + wy**2)
        r_orientation = -6.0 * (gravity[2]**2)

        # --- Pose / height ---
        com_pos = self.get_com_position()
        r_base_height = -10.0 * abs(TARGET_Z - com_pos[2])

        # Foot heights
        left_wheel_pos = self.data.geom_xpos[self.wheel_geoms[0]][2]
        right_wheel_pos = self.data.geom_xpos[self.wheel_geoms[1]][2]
        r_feet_height = -6.0 * ((TARGET_Z - left_wheel_pos)**2 + (TARGET_Z - right_wheel_pos)**2)

        # --- Smoothness ---
        qdd = self.get_joint_accelerations()
        r_joint_acc = -2.5e-7 * float(np.sum(qdd**2))
        r_action_rate = -0.01 * float(np.sum((action - self.prev_action_1)**2))

        # Linear velocity smoothness
        if not hasattr(self, 'prev_vdot_xy'):
            self.prev_vdot_xy = np.zeros(2)
        # Approximate vdot as change in linear velocity
        vdot_xy = np.array([vx, vy]) - self.prev_vdot_xy
        r_lin_smooth = -0.05 * float(np.sum((vdot_xy - self.prev_vdot_xy)**2))
        self.prev_vdot_xy = np.array([vx, vy])

        # --- Feet rewards ---
        # Air time - using wheel contact forces
        wheel_forces = self.wheel_contact_forces()
        t_air = np.maximum(0.0, 1.0 - wheel_forces)  # air time proxy
        t_min = 0.0
        r_air_time = 60.0 * float(np.sum(np.maximum(t_air, t_min)))

        # Contact force
        f_max = 1.0
        r_contact_force = -0.01 * float(np.sum((wheel_forces - f_max)**2))

        # Contact / no contact
        r_fn = float(np.sum(wheel_forces > 0.1))  # number of feet in contact
        r_contact_no = 2.5 * r_fn

        # Feet velocity
        left_wheel_vel = d.qvel[self.wheel_dof[0]]
        right_wheel_vel = d.qvel[self.wheel_dof[1]]
        r_fv = left_wheel_vel**2 + right_wheel_vel**2
        r_feet_vel = -0.5 * r_fv

        # --- Torque penalties ---
        tau = d.ctrl[:8]  # leg + wheel torques
        r_torque = -2.5e-5 * float(np.sum(tau**2))
        tau_limit = 30.0
        r_tau_limit = -0.1 * float(np.sum(np.maximum(tau - tau_limit, 0.0)))

        # --- Contact / collision ---
        n_collision = self.count_collisions()
        r_collision = -30.0 * n_collision

        # --- Foot symmetry ---
        left_wheel_xy = self.data.geom_xpos[self.wheel_geoms[0]][:2]
        right_wheel_xy = self.data.geom_xpos[self.wheel_geoms[1]][:2]
        r_feet_dist = -100.0 * float(np.sum((left_wheel_xy - right_wheel_xy)**2))
        r_feet_x = -3.0 * abs(left_wheel_xy[0] - right_wheel_xy[0])

        # Unbalanced height / airtime
        r_unbal_height = -60.0 * abs(left_wheel_pos - right_wheel_pos)
        r_unbal_airtime = -300.0 * abs(t_air[0] - t_air[1])

        # --- Hip posture ---
        hip_roll_indices = [0, 3]  # left_hip_roll, right_hip_roll
        hip_pitch_indices = [1, 4]  # left_hip_pitch, right_hip_pitch
        q_hip = d.qpos[self.leg_qpos[hip_roll_indices + hip_pitch_indices]]
        q_default_hip = JOINT_CENTERS[hip_roll_indices + hip_pitch_indices]
        r_hip_pos = -1.5 * float(np.sum((q_hip - q_default_hip)**2))

        # --- Survival ---
        r_survival = -0.05 * (self.history_filled * self.dt if hasattr(self, 'history_filled') else 0.0)

        # Total reward
        reward = (
            r_lin_vel +
            r_ang_vel +
            r_lin_z +
            r_ang_xy +
            r_orientation +
            r_base_height +
            r_joint_acc +
            r_action_rate +
            r_air_time +
            r_torque +
            r_contact_force +
            r_feet_dist +
            r_unbal_height +
            r_unbal_airtime +
            r_collision +
            r_tau_limit +
            r_feet_height +
            r_feet_x +
            r_hip_pos +
            r_contact_no +
            r_lin_smooth +
            r_survival +
            r_feet_vel
        )

        # Update action history for next step
        self.prev_action_2[:] = self.prev_action_1
        self.prev_action_1[:] = action

        return reward, {
            'r_lin_vel': r_lin_vel,
            'r_ang_vel': r_ang_vel,
            'r_lin_z': r_lin_z,
            'r_ang_xy': r_ang_xy,
            'r_orientation': r_orientation,
            'r_base_height': r_base_height,
            'r_feet_height': r_feet_height,
            'r_joint_acc': r_joint_acc,
            'r_action_rate': r_action_rate,
            'r_air_time': r_air_time,
            'r_contact_no': r_contact_no,
            'r_feet_vel': r_feet_vel,
            'r_torque': r_torque,
            'r_tau_limit': r_tau_limit,
            'r_contact_force': r_contact_force,
            'r_collision': r_collision,
            'r_feet_dist': r_feet_dist,
            'r_feet_x': r_feet_x,
            'r_unbal_height': r_unbal_height,
            'r_unbal_airtime': r_unbal_airtime,
            'r_hip_pos': r_hip_pos,
            'r_survival': r_survival,
            'r_lin_smooth': r_lin_smooth,
            'n_collision': n_collision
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

    Architecture: 174 -> 512 -> 256 -> 128 -> 8 (ELU activations)
    """

    INIT_LOG_STD = -1.2  # std ~= 0.30

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(OBS_DIM, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.mu = nn.Linear(128, ACTION_DIM)
        self.log_std = nn.Parameter(torch.full((ACTION_DIM,), self.INIT_LOG_STD))

    def forward(self, obs):
        x = F.elu(self.fc1(obs))
        x = F.elu(self.fc2(x))
        x = F.elu(self.fc3(x))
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
    """Feedforward critic for the PPO advantage baseline.

    Architecture: 174 -> 512 -> 256 -> 128 -> 1 (ELU activations)
    """

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(OBS_DIM, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.out = nn.Linear(128, 1)

    def forward(self, obs):
        x = F.elu(self.fc1(obs))
        x = F.elu(self.fc2(x))
        x = F.elu(self.fc3(x))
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
            collect=None, update_norm=True, print_rewards=False,
            deterministic=False):
    """Run one episode.

    Returns (episode_return, survived_seconds, final_state_dict). If
    `collect` is a list, the (obs, raw_action, log_prob, action, reward, done,
    truncated, next_obs) transition tuples are appended to it.

    Note: raw_action is the pre-tanh sample used for log_prob computation.
    action is the tanh-squashed action sent to the environment.

    If deterministic=True, uses policy.act() for deterministic actions.
    """
    robot.reset(rng, joint_noise=joint_noise, vel_noise=vel_noise)
    # For reward term accumulation when print_rewards=True
    reward_terms_accum = {
        'r_lin_vel': 0.0, 'r_ang_vel': 0.0, 'r_lin_z': 0.0, 'r_ang_xy': 0.0,
        'r_orientation': 0.0, 'r_base_height': 0.0, 'r_feet_height': 0.0,
        'r_joint_acc': 0.0, 'r_action_rate': 0.0, 'r_air_time': 0.0,
        'r_contact_no': 0.0, 'r_feet_vel': 0.0, 'r_torque': 0.0,
        'r_tau_limit': 0.0, 'r_contact_force': 0.0, 'r_collision': 0.0,
        'r_feet_dist': 0.0, 'r_feet_x': 0.0, 'r_unbal_height': 0.0,
        'r_unbal_airtime': 0.0, 'r_hip_pos': 0.0, 'r_survival': 0.0,
        'r_lin_smooth': 0.0, 'n_collision': 0.0
    }
    prev_action = np.zeros(ACTION_DIM)
    total = 0.0
    steps = 0

    for _ in range(robot.episode_steps):
        obs = robot.observe(prev_action)
        # Normalize first (using stats before this observation), then update
        obs_t = torch.from_numpy(norm.normalize(obs)).float().unsqueeze(0).to(device)
        if update_norm:
            norm.update(obs)
        if deterministic:
            action_t = policy.act(obs_t, deterministic=True)
            action = action_t.squeeze(0).cpu().numpy()
            # Deterministic actions don't have meaningful raw_actions/log_probs/entropy
            # Only provide valid values if collecting transitions
            if collect is not None:
                # For deterministic evaluation, we don't have meaningful raw actions
                # Use the action itself as raw (since tanh is deterministic) and compute log_prob
                # This is a design choice - alternatively could raise an error
                raw_t = action_t
                log_prob_t = torch.zeros(1, device=device)
                entropy_t = torch.zeros(1, device=device)
            else:
                raw_t = None
                log_prob_t = None
                entropy_t = None
        else:
            action_t, raw_t, log_prob_t, entropy_t = policy.sample(obs_t)
            action = action_t.squeeze(0).cpu().numpy()

        robot.apply_action(action)
        reward, r_terms = robot.step_reward(action)

        # Accumulate reward terms for final summary
        for k in reward_terms_accum:
            reward_terms_accum[k] += r_terms[k]

        done = robot.terminated()
        truncated = (not done) and (steps + 1 >= robot.episode_steps)
        if done:
            reward -= FALL_PENALTY
        total += reward

        if collect is not None:
            next_obs = robot.observe(action, update_history=False)
            next_obs_t = torch.from_numpy(norm.normalize(next_obs)).float().squeeze(0).to(device)
            collect.append((obs_t.squeeze(0), raw_t.squeeze(0),
                            log_prob_t.squeeze(0), entropy_t.squeeze(0),
                            reward, done, truncated, next_obs_t))

        prev_action = action
        steps += 1
        if done or truncated:
            break

    # Print reward terms summary once at end of episode if requested
    if print_rewards and steps > 0:
        print(f"  [reward] total={total/steps:.3f} (sum={total:.1f}) steps={steps}")
        print(f"    r_lin_vel={reward_terms_accum['r_lin_vel']/steps:.3f} r_ang_vel={reward_terms_accum['r_ang_vel']/steps:.3f} r_lin_z={reward_terms_accum['r_lin_z']/steps:.3f} r_ang_xy={reward_terms_accum['r_ang_xy']/steps:.3f}")
        print(f"    r_orientation={reward_terms_accum['r_orientation']/steps:.3f} r_base_height={reward_terms_accum['r_base_height']/steps:.3f} r_feet_height={reward_terms_accum['r_feet_height']/steps:.3f}")
        print(f"    r_joint_acc={reward_terms_accum['r_joint_acc']/steps:.3f} r_action_rate={reward_terms_accum['r_action_rate']/steps:.3f} r_air_time={reward_terms_accum['r_air_time']/steps:.3f}")
        print(f"    r_contact_no={reward_terms_accum['r_contact_no']/steps:.3f} r_feet_vel={reward_terms_accum['r_feet_vel']/steps:.3f} r_torque={reward_terms_accum['r_torque']/steps:.3f}")
        print(f"    r_tau_limit={reward_terms_accum['r_tau_limit']/steps:.3f} r_contact_force={reward_terms_accum['r_contact_force']/steps:.3f} r_collision={reward_terms_accum['r_collision']/steps:.3f}")
        print(f"    r_feet_dist={reward_terms_accum['r_feet_dist']/steps:.3f} r_feet_x={reward_terms_accum['r_feet_x']/steps:.3f} r_unbal_height={reward_terms_accum['r_unbal_height']/steps:.3f}")
        print(f"    r_unbal_airtime={reward_terms_accum['r_unbal_airtime']/steps:.3f} r_hip_pos={reward_terms_accum['r_hip_pos']/steps:.3f} r_survival={reward_terms_accum['r_survival']/steps:.3f}")
        print(f"    r_lin_smooth={reward_terms_accum['r_lin_smooth']/steps:.3f} n_collision={reward_terms_accum['n_collision']/steps:.3f}")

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
            update_norm=False, print_rewards=False,
            deterministic=True)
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
        "obs_m2": norm.m2.tolist(),
        "obs_count": float(norm.count),
        "metadata": str(metadata),
    }, path)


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

def create_robot_and_networks():
    """Create robot, policy/value networks, optimizers, rng, and norm."""
    robot = RobotModel()
    # Initialize robot to proper starting pose (crouch) instead of zeros
    robot.reset(rng=None)
    policy = PolicyNetwork().to(device)
    value_net = ValueNetwork().to(device)
    policy_opt = torch.optim.Adam(policy.parameters(), lr=POLICY_LR)
    value_opt = torch.optim.Adam(value_net.parameters(), lr=VALUE_LR)
    rng = np.random.default_rng(0)
    norm = RunningNorm()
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
    # truncated = torch.tensor([t[6] for t in transitions], dtype=torch.float32, device=device)  # UNUSED - not used in PPO update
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
            value_pred_clipped = values_b + torch.clamp(value_pred - values_b, -CLIP_EPS, CLIP_EPS)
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


def evaluate_and_check_success(robot, policy, norm, it, best_return, start_time):
    """Run evaluation and check if success criteria are met.

    Returns (is_success, best_return, eval_results).
    """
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
          f"elapsed={time.time() - start_time:5.1f}s", flush=True)

    if is_success(results):
        print(f"SUCCESS at iteration {it}: the policy stands for the "
              f"full {EPISODE_SECONDS:.1f}s episode in all eval runs.",
              flush=True)
        save_checkpoint(CHECKPOINT_PATH, policy, norm,
                        {"iteration": it, "success": True})
        return True, best_return, results

    return False, best_return, results


# ---------------------------------------------------------------------------
# Training (PPO)
# ---------------------------------------------------------------------------

def train(max_iters):
    torch.set_num_threads(max(1, torch.get_num_threads()))
    robot, policy, value_net, policy_opt, value_opt, rng, norm = create_robot_and_networks()

    best_return = -1e18
    start = time.time()
    print(f"training PPO: rollout={ROLLOUT_STEPS} steps, episode="
          f"{EPISODE_SECONDS:.1f}s, max {max_iters} iterations", flush=True)

    for it in range(max_iters):
        # --- collect a rollout batch -------------------------------------
        # Fixed starting pose (deep crouch)
        transitions = []
        while len(transitions) < ROLLOUT_STEPS:
            rng_ep = np.random.default_rng(int(rng.integers(1 << 30)))
            _, _, _ = rollout(robot, policy, norm, rng_ep,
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


def view_train(max_iters):
    """Run training with live visualization in the viewer."""
    torch.set_num_threads(max(1, torch.get_num_threads()))
    robot, policy, value_net, policy_opt, value_opt, rng, norm = create_robot_and_networks()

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
                    reward, _ = robot.step_reward(action)

                    done = robot.terminated()
                    steps_this_ep += 1
                    truncated = (not done) and (steps_this_ep >= robot.episode_steps)
                    if done:
                        reward -= FALL_PENALTY

                    next_obs = robot.observe(action, update_history=False)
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

                # No need to manually mark last transition - truncated is now tracked correctly per-step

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
                success, best_return, _ = evaluate_and_check_success(robot, policy, norm, it, best_return, start)
                if success:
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
    parser.add_argument("--iters", type=int, default=200,
                        help="maximum PPO iterations (default 200)")
    args = parser.parse_args()

    if args.view_result:
        view_result()
        return 0
    if args.view_train:
        return view_train(args.iters)
    return train(args.iters)


if __name__ == "__main__":
    sys.exit(main())
