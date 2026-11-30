"""Simulation model (RobotModel), policy/value networks, and observation norm."""
import math

import mujoco as mj
import numpy as np
import torch
import torch.nn as nn

from globals import (
    ACTION_DIM,
    ADDED_MASS_RANGE,
    BASE_XY_RANGE,
    BODY_FLOOR_BODIES,
    CONTACT_FORCE_THRESHOLD,
    CONTACT_TERMINATION,
    DRIFT_TERMINATION,
    EPISODE_SECONDS,
    FALL_HEIGHT,
    FOLD_POSE,
    FRICTION_RANGE,
    GAIT_PERIOD,
    HEIGHT_TERMINATION,
    LEG_FLOOR_BODIES,
    LEG_JOINTS,
    LEG_KD,
    LEG_KP,
    LEG_TORQUE_LIMIT,
    MAX_DRIFT,
    MAX_FOOT_HEIGHT,
    MAX_TILT_DEG,
    OBS_DIM,
    OBS_LAYOUT,
    PUSH_INTERVAL,
    PUSH_VEL,
    RESET_POSE_PROBS,
    REWARD_WEIGHTS,
    RISE_LIFTOFF_HOLD,
    RISE_TIMEOUT,
    ROLLING_FRICTION_RATIO,
    SCENE_PATH,
    STAND_POSE,
    START_CLEARANCE,
    TILT_TERMINATION,
    TORSIONAL_FRICTION_RATIO,
    WHEEL_BODIES,
    WHEEL_GEOMS,
    WHEEL_JOINTS,
    WHEEL_TORQUE,
)

_DOWN = np.array([0.0, 0.0, -1.0])


def _obs_noise_slices():
    """(slice, noise half-width) for every OBS_LAYOUT block that gets noise."""
    slices, offset = [], 0
    for _name, size, scale in OBS_LAYOUT:
        if scale > 0:
            slices.append((slice(offset, offset + size), scale))
        offset += size
    return slices


_OBS_NOISE_SLICES = _obs_noise_slices()


# ---------------------------------------------------------------------------
# MuJoCo name lookups
# ---------------------------------------------------------------------------

def _name_id(model, obj_type, name):
    oid = mj.mj_name2id(model, obj_type, name)
    if oid < 0:
        raise ValueError(f"{obj_type.name} {name!r} not found in {SCENE_PATH}")
    return oid


def joint_qpos_adr(model, name):
    return int(model.jnt_qposadr[_name_id(model, mj.mjtObj.mjOBJ_JOINT, name)])


def joint_dof_adr(model, name):
    return int(model.jnt_dofadr[_name_id(model, mj.mjtObj.mjOBJ_JOINT, name)])


# ---------------------------------------------------------------------------
# Robot / simulation
# ---------------------------------------------------------------------------

class RobotModel:
    """MuJoCo scene wrapper: reset, observe, act, reward, terminate.

    Per-step call order is: observe() -> apply_action() -> step_reward()
    -> terminated(). Contacts are scanned once per physics update and cached.
    """

    def __init__(self, path=SCENE_PATH):
        m = self.model = mj.MjModel.from_xml_path(path)
        self.data = mj.MjData(m)
        self.dt = float(m.opt.timestep)
        self.episode_steps = int(round(EPISODE_SECONDS / self.dt))

        def body(n):
            return _name_id(m, mj.mjtObj.mjOBJ_BODY, n)

        def geom(n):
            return _name_id(m, mj.mjtObj.mjOBJ_GEOM, n)

        self.base_body = body("base")
        self.floor_geom = geom("floor")
        self.wheel_geoms = [geom(n) for n in WHEEL_GEOMS]
        self.wheel_bodies = [body(n) for n in WHEEL_BODIES]
        self.leg_qpos = np.array([joint_qpos_adr(m, n) for n in LEG_JOINTS])
        self.leg_dof = np.array([joint_dof_adr(m, n) for n in LEG_JOINTS])
        self.wheel_dof = np.array([joint_dof_adr(m, n) for n in WHEEL_JOINTS])

        def geoms_of(bodies):
            ids = {body(n) for n in bodies}
            return {g for g in range(m.ngeom) if m.geom_bodyid[g] in ids}

        self.body_floor_geoms = geoms_of(BODY_FLOOR_BODIES)
        self.leg_floor_geoms = geoms_of(LEG_FLOOR_BODIES)
        self.robot_geoms = [g for g in range(m.ngeom) if g != self.floor_geom]

        # Leg joints: action a in [-1, 1] -> target a * half-range (0 = straight)
        leg_jnt = [_name_id(m, mj.mjtObj.mjOBJ_JOINT, n) for n in LEG_JOINTS]
        lo, hi = m.jnt_range[leg_jnt, 0], m.jnt_range[leg_jnt, 1]
        if not np.allclose(lo, -hi):
            raise ValueError(f"leg joint ranges in {SCENE_PATH} must be symmetric about 0")
        self.q_half = hi.copy()
        self.poses = {"fold": np.tile(FOLD_POSE, 2), "stand": np.tile(STAND_POSE, 2)}
        for name, q in self.poses.items():
            if np.any(np.abs(q) > self.q_half):
                raise ValueError(f"{name} pose {q} is outside the joint ranges")

        self.force_scale = float(np.sum(m.body_mass)) * 9.81 / 2.0
        self.target_height = self._stand_height()
        self.v_xy_cmd = np.zeros(2)  # commanded base xy velocity (world frame)
        self.wz_cmd = 0.0            # commanded yaw rate
        self.pos_target = np.zeros(2)

        # Originals, restored before each domain-randomized reset
        self.original_friction = m.geom_friction[self.floor_geom].copy()
        self.original_body_mass = m.body_mass.copy()

        self.total_steps = 0  # physics steps since construction (never reset)

        # Per-episode state (set in reset)
        self.step_count = 0
        self.last_step_time = 0.0
        self.next_push_time = 0.0
        self.start_xy = np.zeros(2)
        self.current_friction = float(self.original_friction[0])
        self.base_mass_perturbation = 0.0

        # Rising from the fold (set in reset, updated in apply_action)
        self.reset_pose = "stand"
        self.risen = True
        self.rise_time = None         # s from reset until risen (fold resets only)
        self._lifted_time = 0.0       # how long the body has been off the floor

        # Contact cache (set in _scan_contacts)
        self._wheel_forces = np.zeros(len(self.wheel_geoms))
        self._wheel_contact_pts = []
        self._body_floor = False
        self._leg_floor = False
        self._self_contacts = 0

        self.com_xy_before = np.zeros(2)
        self.support_center_xy_before = np.zeros(2)

    # ---- episode lifecycle -------------------------------------------------

    def reset(self, rng=None, joint_noise=0.0, vel_noise=0.0, pose=None):
        """Reset to a named pose ("fold" or "stand") resting on the floor.

        pose=None samples from RESET_POSE_PROBS when an rng is given, else
        uses "stand". With an rng, domain randomization is applied.
        """
        m, d = self.model, self.data
        if pose is None:
            if rng is None:
                pose = "stand"
            else:
                names = list(RESET_POSE_PROBS)
                pose = names[rng.choice(len(names), p=list(RESET_POSE_PROBS.values()))]
        mj.mj_resetData(m, d)
        m.geom_friction[self.floor_geom] = self.original_friction
        m.body_mass[:] = self.original_body_mass

        if rng is not None:
            mu = rng.uniform(*FRICTION_RANGE)
            self.current_friction = mu
            m.geom_friction[self.floor_geom] = [
                mu, mu * TORSIONAL_FRICTION_RATIO, mu * ROLLING_FRICTION_RATIO]
            d.qpos[0] += rng.uniform(-BASE_XY_RANGE, BASE_XY_RANGE)
            d.qpos[1] += rng.uniform(-BASE_XY_RANGE, BASE_XY_RANGE)
            self.base_mass_perturbation = rng.uniform(*ADDED_MASS_RANGE)
            m.body_mass[self.base_body] += self.base_mass_perturbation

        q = self.poses[pose].copy()
        if rng is not None:
            q += rng.uniform(-joint_noise, joint_noise, size=len(q))
        d.qpos[self.leg_qpos] = np.clip(q, -self.q_half, self.q_half)
        self._place_on_floor(START_CLEARANCE)
        if rng is not None and vel_noise:
            d.qvel[:] += vel_noise * rng.standard_normal(m.nv)

        mj.mj_forward(m, d)
        self._scan_contacts()
        self.start_xy = d.qpos[0:2].copy()
        self.com_xy_before = self._com_xy()
        self.support_center_xy_before = self._support_center_xy()
        self.step_count = 0
        self.last_step_time = 0.0
        self.next_push_time = PUSH_INTERVAL  # first push after one interval
        self.reset_pose = pose
        self.risen = pose != "fold"
        self.rise_time = None
        self._lifted_time = 0.0

    def _lowest_point(self):
        """Signed distance from the floor to the lowest robot geom (m).
        Needs up-to-date kinematics (mj_kinematics or mj_forward)."""
        m, d = self.model, self.data
        return min(mj.mj_geomDistance(m, d, g, self.floor_geom, 2.0, None)
                   for g in self.robot_geoms)

    def _place_on_floor(self, clearance):
        """Shift the base vertically so the lowest robot part sits
        `clearance` above the floor, for the current joint angles."""
        mj.mj_kinematics(self.model, self.data)
        self.data.qpos[2] += clearance - self._lowest_point()
        mj.mj_kinematics(self.model, self.data)

    def _stand_height(self):
        """Base height with STAND_POSE resting on the floor (the target)."""
        d = self.data
        mj.mj_resetData(self.model, d)
        d.qpos[self.leg_qpos] = self.poses["stand"]
        self._place_on_floor(0.0)
        height = float(d.qpos[2])
        mj.mj_resetData(self.model, d)
        return height

    def apply_action(self, action, rng=None):
        """PD leg control + wheel torque, one physics step, optional push."""
        d = self.data
        n_leg = len(self.leg_qpos)
        targets = self.q_half * action[:n_leg]
        q = d.qpos[self.leg_qpos]
        qd = d.qvel[self.leg_dof]
        d.ctrl[:n_leg] = np.clip(LEG_KP * (targets - q) - LEG_KD * qd,
                                 -LEG_TORQUE_LIMIT, LEG_TORQUE_LIMIT)
        d.ctrl[n_leg:] = np.clip(action[n_leg:] * WHEEL_TORQUE,
                                 -WHEEL_TORQUE, WHEEL_TORQUE)
        mj.mj_step(self.model, d)
        self._scan_contacts()

        # Domain randomization: random horizontal push every PUSH_INTERVAL s
        t = self.step_count * self.dt
        if rng is not None and t >= self.next_push_time:
            angle = rng.uniform(0, 2 * math.pi)
            d.qvel[0] += PUSH_VEL * math.cos(angle)
            d.qvel[1] += PUSH_VEL * math.sin(angle)
            self.next_push_time = t + PUSH_INTERVAL

        self.last_step_time = t
        self.step_count += 1
        self.total_steps += 1

        # Rising from the fold: risen once the body stays off the floor
        if not self.risen:
            self._lifted_time = 0.0 if self._body_floor else self._lifted_time + self.dt
            if self._lifted_time >= RISE_LIFTOFF_HOLD:
                self.risen = True
                self.rise_time = self.step_count * self.dt

    def terminated(self):
        d = self.data
        floor_contact = self._leg_floor or (self._body_floor and self.risen)
        rise_timed_out = not self.risen and self.step_count * self.dt >= RISE_TIMEOUT
        return bool(
            (CONTACT_TERMINATION and floor_contact)
            or rise_timed_out
            or (HEIGHT_TERMINATION and d.qpos[2] < FALL_HEIGHT)
            or (TILT_TERMINATION and self.tilt_deg() > MAX_TILT_DEG)
            or (DRIFT_TERMINATION and self.drift() > MAX_DRIFT)
        )

    # ---- sensing -----------------------------------------------------------

    def _scan_contacts(self):
        """Single pass over contacts: wheel normal forces and contact points,
        body/floor and leg/floor contact flags, and self-contact count."""
        m, d = self.model, self.data
        forces = np.zeros(len(self.wheel_geoms))
        pts = []
        body_floor = leg_floor = False
        self_contacts = 0
        vec = np.zeros(6)
        floor = self.floor_geom
        for i in range(d.ncon):
            con = d.contact[i]
            if con.geom1 == floor:
                other = con.geom2
            elif con.geom2 == floor:
                other = con.geom1
            else:
                self_contacts += 1  # robot part touching robot part
                continue
            if other in self.body_floor_geoms:
                body_floor = True
            elif other in self.leg_floor_geoms:
                leg_floor = True
            for k, wheel in enumerate(self.wheel_geoms):
                if other == wheel:
                    mj.mj_contactForce(m, d, i, vec)
                    forces[k] += abs(vec[0])
                    pts.append(np.asarray(con.pos[:2], dtype=np.float64))
        self._wheel_forces = forces / self.force_scale
        self._wheel_contact_pts = pts
        self._body_floor = body_floor
        self._leg_floor = leg_floor
        self._self_contacts = self_contacts

    def _base_rot(self):
        return np.asarray(self.data.xmat[self.base_body]).reshape(3, 3)

    def gravity_body(self):
        """Gravity direction expressed in the base frame."""
        return self._base_rot().T @ _DOWN

    def drift(self):
        """Horizontal distance of the base from its reset position (m)."""
        return float(np.linalg.norm(self.data.qpos[0:2] - self.start_xy))

    def tilt_deg(self):
        return math.degrees(math.acos(max(-1.0, min(1.0, -self.gravity_body()[2]))))

    def wheel_contact_forces(self):
        """Normal contact force on each wheel, in units of half the weight."""
        return self._wheel_forces

    def observe(self, prev_action):
        """Observation vector; block order must match globals.OBS_LAYOUT."""
        d = self.data
        R = self._base_rot()
        return np.concatenate([
            R.T @ _DOWN,             # gravity
            R.T @ d.qvel[0:3],       # lin_vel
            d.qvel[3:6],             # ang_vel
            d.qpos[self.leg_qpos],   # dof_pos
            d.qvel[self.leg_dof],    # dof_vel
            d.qvel[self.wheel_dof],  # wheel_vel
            prev_action,             # prev_action
            [d.qpos[2]],             # height
            self._wheel_forces,      # contact_force
        ]).astype(np.float64)

    def add_observation_noise(self, obs, rng):
        """Additive uniform noise n ~ U(-s, s) per OBS_LAYOUT block."""
        noisy = obs.copy()
        for sl, scale in _OBS_NOISE_SLICES:
            noisy[sl] += rng.uniform(-scale, scale, size=sl.stop - sl.start)
        return noisy

    # ---- reward helpers ----------------------------------------------------

    def _com_xy(self):
        """Whole-robot center-of-mass XY."""
        return np.asarray(self.data.subtree_com[0][:2], dtype=np.float64)

    def _support_center_xy(self):
        """Centroid of wheel/floor contact points (CoM XY if airborne)."""
        if not self._wheel_contact_pts:
            return self._com_xy()
        return np.mean(np.stack(self._wheel_contact_pts), axis=0)

    def _foot_contact_phase(self):
        """Actual phase S_i per wheel: 0 in contact, 1 in swing."""
        return (self._wheel_forces < CONTACT_FORCE_THRESHOLD).astype(np.float64)

    @staticmethod
    def _reference_phase(t):
        """Reference phase C_i: 0 if sin(2*pi*t/T + theta_i) >= 0 else 1,
        with theta = 0 (left), pi (right)."""
        phase = 2 * math.pi * t / GAIT_PERIOD
        return np.array([0.0 if math.sin(phase) >= 0 else 1.0,
                         0.0 if math.sin(phase + math.pi) >= 0 else 1.0])

    @classmethod
    def _target_foot_height(cls, t):
        """h_i = 0.5 * h_max * (1 - cos(4*pi*t/T)) * (1 - C_i)."""
        base_h = 0.5 * (MAX_FOOT_HEIGHT * (1 - math.cos(4 * math.pi * t / GAIT_PERIOD)))
        return base_h * (1 - cls._reference_phase(t))

    def _foot_heights(self):
        return np.array([float(self.data.xpos[b][2]) for b in self.wheel_bodies])

    def _reward_term(self, name, action, prev_action):
        """Unweighted value of one reward term (see globals.REWARD_WEIGHTS)."""
        d = self.data
        if name == "lin_vel_tracking":
            err = self.v_xy_cmd - d.qvel[0:2]
            return math.exp(-4.0 * float(err @ err))
        if name == "yaw_rate_tracking":
            return math.exp(-4.0 * (self.wz_cmd - d.qvel[5]) ** 2)
        if name == "z_vel":
            return d.qvel[2] ** 2
        if name == "roll_pitch_rate":
            return d.qvel[3] ** 2 + d.qvel[4] ** 2
        if name == "tilt":
            g = self.gravity_body()
            return g[0] ** 2 + g[1] ** 2
        if name == "height":
            return abs(self.target_height - float(d.qpos[2]))
        if name == "joint_acc":
            return np.sum(d.qacc[self.leg_dof] ** 2)
        if name == "action_rate":
            return np.sum((action - prev_action) ** 2)
        if name == "torque":
            return np.sum(d.ctrl ** 2)
        if name == "foot_height":
            err = self._foot_heights() - self._target_foot_height(self.last_step_time)
            return np.sum(err ** 2)
        if name == "foot_phase":
            S = self._foot_contact_phase()
            C = self._reference_phase(self.last_step_time)
            return np.sum(2.0 * (C == S) - 1.0)
        if name == "self_collision":
            return float(self._self_contacts)
        if name == "stand_position":
            dx = d.qpos[0:2] - self.pos_target
            return math.exp(-10.0 * float(dx @ dx))
        q = d.qpos[self.leg_qpos]
        if name == "hip_roll_sym":
            return (q[0] + q[3]) ** 2
        if name == "hip_pitch_sym":
            return (q[1] - q[4]) ** 2
        if name == "knee_sym":
            return (q[2] - q[5]) ** 2
        if name == "wheel_sym":
            wl, wr = d.qvel[self.wheel_dof]
            return (wl - wr) ** 2
        if name == "com_support":
            before = np.linalg.norm(self.com_xy_before - self.support_center_xy_before)
            after = np.linalg.norm(self._com_xy() - self._support_center_xy())
            return before ** 2 - after ** 2
        raise KeyError(f"unknown reward term {name!r}")

    def step_reward(self, action, prev_action):
        """Weighted reward for the step just taken.

        Returns (total, terms) where terms maps term name -> weighted value.
        Terms with weight 0 are skipped entirely.
        """
        total = 0.0
        terms = {}
        for name, weight in REWARD_WEIGHTS.items():
            if weight == 0.0:
                continue
            value = weight * self._reward_term(name, action, prev_action)
            terms[name] = value
            total += value

        # Carry post-step CoM/support state forward for the next com_support term
        if REWARD_WEIGHTS.get("com_support", 0.0) != 0.0:
            self.com_xy_before = self._com_xy()
            self.support_center_xy_before = self._support_center_xy()

        return float(total), terms


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------

def _tanh_squash(raw):
    """tanh(raw) and the log-det-Jacobian correction sum(log(1 - tanh^2))."""
    action = torch.tanh(raw)
    correction = torch.log(1.0 - action.pow(2) + 1e-6).sum(-1)
    return action, correction


class PolicyNetwork(nn.Module):
    """Tanh-squashed Gaussian policy over [-1, 1]^ACTION_DIM."""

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

    def _dist(self, obs):
        return torch.distributions.Normal(self.forward(obs), torch.exp(self.log_std))

    @torch.no_grad()
    def act(self, obs):
        """Deterministic action tanh(mean)."""
        return torch.tanh(self.forward(obs))

    def sample(self, obs):
        """Sample for training. Returns (action, raw, log_prob, entropy);
        entropy is that of the unsquashed Gaussian."""
        dist = self._dist(obs)
        raw = dist.sample()
        action, correction = _tanh_squash(raw)
        log_prob = dist.log_prob(raw).sum(-1) - correction
        return action, raw, log_prob, dist.entropy().sum(-1)

    def evaluate(self, obs, raw_actions):
        """(log_prob, entropy) of previously sampled raw (pre-tanh) actions
        under the current parameters; both carry gradients for the update."""
        dist = self._dist(obs)
        _, correction = _tanh_squash(raw_actions)
        log_prob = dist.log_prob(raw_actions).sum(-1) - correction
        return log_prob, dist.entropy().sum(-1)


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
