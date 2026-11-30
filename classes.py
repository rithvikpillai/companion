import math
import mujoco as mj
import numpy as np
import torch
import torch.nn as nn

from functions import joint_qpos_adr, joint_dof_adr
from globals import (
    SCENE_PATH,
    EPISODE_SECONDS,
    LEG_JOINTS,
    WHEEL_JOINTS,
    TARGET_HEIGHT,
    START_HEIGHT,
    CROUCH_HIP_PITCH,
    CROUCH_KNEE,
    JOINT_CENTERS,
    JOINT_HALF_RANGES,
    LEG_KP,
    LEG_KD,
    LEG_TORQUE_LIMIT,
    WHEEL_TORQUE,
    FALL_HEIGHT,
    MAX_TILT_DEG,
    MAX_ABS_X,
    OBS_DIM,
    ACTION_DIM,
    FRICTION_RANGE,
    BASE_XY_RANGE,
    ADDED_MASS_RANGE,
    PUSH_INTERVAL,
    PUSH_VEL,
    NOISE_DOF_POS,
    NOISE_DOF_VEL,
    NOISE_LIN_VEL,
    NOISE_ANG_VEL,
    NOISE_GRAVITY,
    CONTACT_TERMINATION,
)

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
        self.wheel_bodies = [
            mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "left_wheel"),
            mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "right_wheel"),
        ]
        # Get body geoms for contact termination (non-wheel body contacts)
        self.body_geoms = []
        for body_name in ["base", "left_thigh", "left_shin", "right_thigh", "right_shin"]:
            bid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, body_name)
            if bid >= 0:
                # Get all geoms belonging to this body
                for geom_id in range(self.model.ngeom):
                    if self.model.geom_bodyid[geom_id] == bid:
                        self.body_geoms.append(geom_id)

        self.total_mass = float(np.sum(self.model.body_mass))
        self.force_scale = self.total_mass * 9.81 / 2.0
        self.prev_avg_vel = 0.0
        self.target_height = TARGET_HEIGHT
        self.v_xy_cmd = 0
        self.wz_cmd = 0
        self.com_xy_before = self._com_xy()
        self.support_center_xy_before = self._support_center_xy()
        self.pos_target = np.array([0.0, 0.0], dtype=np.float64)
        # Foot phase tracking
        self.T_period = 0.5  # gait period (seconds)
        self.max_foot_height = 0.15  # max foot height (from scene: wheel radius ~0.08 + shin 0.30)
        self.step_count = 0

        # Domain randomization state
        self.next_push_time = 0.0
        self.current_friction = 1.0
        self.base_mass_perturbation = 0.0

        # Store original floor friction for restoration
        self.floor_geom = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, "floor")
        self.original_friction = self.model.geom_friction[self.floor_geom].copy()
        # Original body masses
        self.original_body_mass = self.model.body_mass.copy()

    def reset(self, rng=None, joint_noise=0.0, vel_noise=0.0):
        """Reset the robot to deep crouch starting pose with domain randomization."""
        m, d = self.model, self.data
        mj.mj_resetData(m, d)

        # Domain Randomization: Restore original friction and mass first
        m.geom_friction[self.floor_geom] = self.original_friction.copy()
        m.body_mass[:] = self.original_body_mass.copy()

        # Randomize ground friction coefficient
        if rng is not None:
            self.current_friction = rng.uniform(FRICTION_RANGE[0], FRICTION_RANGE[1])
            m.geom_friction[self.floor_geom, 0] = self.current_friction  # sliding friction
            # Also set torsional and rolling friction proportionally
            m.geom_friction[self.floor_geom, 1] = self.current_friction * 0.005  # torsional
            m.geom_friction[self.floor_geom, 2] = self.current_friction * 0.0001  # rolling

            # Randomize base horizontal position offset
            d.qpos[0] += rng.uniform(-BASE_XY_RANGE, BASE_XY_RANGE)
            d.qpos[1] += rng.uniform(-BASE_XY_RANGE, BASE_XY_RANGE)

            # Randomize added mass perturbation (on base body)
            self.base_mass_perturbation = rng.uniform(ADDED_MASS_RANGE[0], ADDED_MASS_RANGE[1])
            base_body_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "base")
            if base_body_id >= 0:
                m.body_mass[base_body_id] += self.base_mass_perturbation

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
        self.com_xy_before = self._com_xy()
        self.support_center_xy_before = self._support_center_xy()
        self.step_count = 0
        # Reset push timer
        self.next_push_time = 0.0

    def gravity_body(self):
        R = np.asarray(self.data.xmat[self.base_body]).reshape(3, 3)
        return R.T @ np.array([0.0, 0.0, -1.0])

    def _com_xy(self):
        """Total center-of-mass XY position of the whole robot."""
        return np.asarray(self.data.subtree_com[0][:2], dtype=np.float64)

    def _support_center_xy(self):
        """Centroid of floor contact points (support polygon center).

        Falls back to the CoM XY when there are no floor contacts, so the
        CoM-to-support error stays well-defined in the air.
        """
        pts = []
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            pair = {con.geom1, con.geom2}
            if pair == {self.wheel_geoms[0], self.floor_geom} or pair == {
                self.wheel_geoms[1],
                self.floor_geom,
            }:
                pts.append(np.asarray(con.pos[:2], dtype=np.float64))
        if not pts:
            return self._com_xy()
        return np.mean(np.stack(pts), axis=0)

    def _foot_contact_phase(self):
        """Actual phase S_i for each foot: 0 if in contact, 1 if not.

        Uses wheel contact forces to detect contact (same logic as wheel_contact_forces).
        Returns array of shape (2,): [left, right] with 0/1 values.
        """
        forces = self.wheel_contact_forces()
        # Contact if normal force > small threshold
        S = (forces < 0.05).astype(np.float64)
        return S

    def _reference_phase(self, t):
        """Reference phase C_i for each foot at time t.

        C_i = 0 if sin(2πt/T + θ) >= 0 else 1
        θ = 0 for left, π for right (anti-phase)
        """
        phase = 2 * math.pi * t / self.T_period
        C_left = 0.0 if math.sin(phase) >= 0 else 1.0
        C_right = 0.0 if math.sin(phase + math.pi) >= 0 else 1.0
        return np.array([C_left, C_right], dtype=np.float64)

    def _target_foot_height(self, t):
        """Target foot height h_target_feet for each foot at time t.

        h = 0.5 * max(h_max * (1 - cos(4πt/T)), 0) * (1 - C_i)
        """
        base_h = 0.5 * max(self.max_foot_height * (1 - math.cos(4 * math.pi * t / self.T_period)), 0)
        C = self._reference_phase(t)
        # (1 - C_i): height is non-zero only during swing phase (C_i = 1 -> 0, C_i = 0 -> 1)
        return base_h * (1 - C)

    def _foot_heights(self):
        """Current Z position of each wheel body relative to floor."""
        z_left = float(self.data.xpos[self.wheel_bodies[0]][2])
        z_right = float(self.data.xpos[self.wheel_bodies[1]][2])
        return np.array([z_left, z_right], dtype=np.float64)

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
        obs = np.concatenate([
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

        # Add observation noise (if rng available, use it - but we don't have rng here)
        # The noise will be added externally during rollout
        return obs

    def add_observation_noise(self, obs, rng):
        """Add parameterized additive noise to observation: n ~ U(-s, s)"""
        # obs layout: gravity(3), lin_vel(3), ang_vel(3), dof_pos(6), dof_vel(6), wheel_vel(2), prev_action(8), height(1), contact_forces(2) = 34
        noisy_obs = obs.copy()

        # Gravity noise (indices 0-2)
        noisy_obs[0:3] += rng.uniform(-NOISE_GRAVITY, NOISE_GRAVITY, size=3)
        # Linear velocity noise (indices 3-5)
        noisy_obs[3:6] += rng.uniform(-NOISE_LIN_VEL, NOISE_LIN_VEL, size=3)
        # Angular velocity noise (indices 6-8)
        noisy_obs[6:9] += rng.uniform(-NOISE_ANG_VEL, NOISE_ANG_VEL, size=3)
        # Dof pos noise (indices 9-14)
        noisy_obs[9:15] += rng.uniform(-NOISE_DOF_POS, NOISE_DOF_POS, size=6)
        # Dof vel noise (indices 15-20)
        noisy_obs[15:21] += rng.uniform(-NOISE_DOF_VEL, NOISE_DOF_VEL, size=6)
        # Wheel vel noise (indices 21-22) - small noise
        noisy_obs[21:23] += rng.uniform(-0.1, 0.1, size=2)
        # Note: prev_action (23-30), height (30), contact_forces (31-32) - no noise added

        return noisy_obs

    def apply_action(self, action, rng=None):
        d = self.data
        targets = JOINT_CENTERS + JOINT_HALF_RANGES * action[:6]
        q = d.qpos[self.leg_qpos]
        qd = d.qvel[self.leg_dof]
        d.ctrl[:6] = np.clip(LEG_KP * (targets - q) - LEG_KD * qd,
                             -LEG_TORQUE_LIMIT, LEG_TORQUE_LIMIT)
        d.ctrl[6:] = np.clip(action[6:] * WHEEL_TORQUE, -WHEEL_TORQUE, WHEEL_TORQUE)
        mj.mj_step(self.model, d)

        # Domain randomization: Apply random horizontal push every PUSH_INTERVAL seconds
        sim_time = self.step_count * self.dt
        if rng is not None and sim_time >= self.next_push_time:
            # Apply random horizontal velocity impulse to base
            push_angle = rng.uniform(0, 2 * math.pi)
            push_vx = PUSH_VEL * math.cos(push_angle)
            push_vy = PUSH_VEL * math.sin(push_angle)
            d.qvel[0] += push_vx
            d.qvel[1] += push_vy
            self.next_push_time = sim_time + PUSH_INTERVAL

    def step_reward(self, action, prev_action):
        d = self.data
        # Commanded
        v_xy_cmd = self.v_xy_cmd
        wz_cmd = self.wz_cmd
        # Base velocities
        vx, vy, vz = d.qvel[0:3]
        wx, wy, wz = d.qvel[3:6]

        # Combined linear velocity
        v_xy = math.sqrt(vx**2 + vy**2)
        
        # Uprightness from projected gravity
        gravity = self.gravity_body()
        tilt = gravity[0]**2 + gravity[1]**2

        # Height tracking
        h = float(d.qpos[2])
        h_target = self.target_height

        # Joint acceleration
        joint_acc = getattr(d, "qacc", np.zeros_like(d.qvel))
        joint_acc_penalty = np.sum(joint_acc[self.leg_dof] ** 2)

        # Torque penalty
        torque_norm_squared = np.sum(d.ctrl ** 2)
        reward = 1.0

        # Symmetry
        q = d.qpos[self.leg_qpos]
        left_hip_roll, left_hip_pitch, left_knee = q[0:3]
        right_hip_roll, right_hip_pitch, right_knee = q[3:6]
        wlv, wrv = (float(v) for v in d.qvel[self.wheel_dof])

        # Support Polygon Reward
        com_xy_after = self._com_xy()
        support_center_xy_after = self._support_center_xy()

        com_error_before = np.linalg.norm(
            self.com_xy_before - self.support_center_xy_before
        )
        com_error_after = np.linalg.norm(
            com_xy_after - support_center_xy_after
        )

        # Position error from target XY
        x, y = float(d.qpos[0]), float(d.qpos[1])
        x0, y0 = self.pos_target
        pos_error = (x - x0)**2 + (y - y0)**2

        # Foot phase reward (r_fn) and foot height tracking
        t = self.step_count * self.dt
        S = self._foot_contact_phase()        # actual phase (0=contact, 1=swing)
        C = self._reference_phase(t)          # reference phase
        # r_fn = sum_i (1 * (C_i == S_i) + (-1) * (C_i != S_i)) = sum_i (2*(C_i==S_i) - 1)
        r_fn = np.sum(2.0 * (C == S) - 1.0)

        # Foot height tracking: target height during swing, 0 during stance
        h_target_feet = self._target_foot_height(t)
        h_actual = self._foot_heights()
        foot_height_error = np.sum((h_actual - h_target_feet) ** 2)

        # Reward terms
        reward = (
            7.5 * math.exp(-4.0 * (v_xy_cmd**2 + v_xy**2)) +  # xy vel tracking (target = 0)
            4.0 * math.exp(-4.0 * (wz_cmd**2 + wz**2)) +      # yaw rate tracking (target = 0)
            -0.5  * (vz**2) +                                 # z velocity penalty
            -0.06 * (wx**2 + wy**2) +                         # roll/pitch rate penalty
            -6.0 * tilt # + 3.0 * math.exp(-12.0 * tilt) +    # tilt penalty
            -10.0 * abs(h_target - h) +                       # height tracking
            -2.5e-7 * joint_acc_penalty +                     # joint acceleration penalty
            -0.01 * np.sum((action - prev_action)**2) +       # action rate penalty
            # add Feet air time ||max(tair, tmin)|| 60f
            -2.5e-5 * torque_norm_squared +                   # torque penalty
            # add Feet contact force ||ffeet − fmax||2 2 -0.01
            # add Feet distance ||pleft − pright||2 2 -100
            # add Unbalance feet height ||hmax left − hmax right|| -60
            # add Unbalance feet air time ||tmaxleft − tmax right|| -300
            # add Collision ncollisin|| -30
            # add Joint torque limitation max(τ − τlimit, 0) -0.1
            6.0 * foot_height_error +                         # foot height tracking
            # add Feet position (x) ||(p left x − p right x )|| -3.0
            # add Hip Position ||qhip − q default hip || -1.5
            2.5 * r_fn                                    # foot phase reward
            # add Lin. velocity smooth ||v˙ t xy − v˙ t−1 xy || -0.05
            # add Survival tsurvival -0.05
            # add Feet Velocity r fv -0.5

            # Other terms for stationary wheeled biped help
            # 5.0 * math.exp(-10.0 * pos_error)                 # standing position error
            # -0.25 * (left_hip_roll + right_hip_roll)**2 +     # hip roll symmetry
            # -0.25 * (left_hip_pitch - right_hip_pitch)**2 +   # hip symmetry
            # -0.25 * (left_knee - right_knee)**2 +             # knee symmetry
            # -0.1 * (wlv - wrv)**2 +                               # wheel symmetry
            # 2.0 * (com_error_before**2 - com_error_after**2) # CoM to Support Polygon Error   
        )

        # Carry the post-step values forward as the next step's "before" state
        self.com_xy_before = com_xy_after
        self.support_center_xy_before = support_center_xy_after
        self.step_count += 1

        return float(reward)
    
    def terminated(self):
        d = self.data
        # Check for body contact with floor (non-wheel geoms)
        contact_terminated = False
        if CONTACT_TERMINATION:
            for i in range(d.ncon):
                con = d.contact[i]
                geom1, geom2 = con.geom1, con.geom2
                # Check if any body geom (non-wheel) contacts the floor
                if (geom1 in self.body_geoms and geom2 == self.floor_geom) or \
                   (geom2 in self.body_geoms and geom1 == self.floor_geom):
                    contact_terminated = True
                    break

        return (
                # d.qpos[2] < FALL_HEIGHT
                # or self.tilt_deg() > MAX_TILT_DEG
                # or abs(d.qpos[0]) > MAX_ABS_X or
                contact_terminated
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

