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
    CMD_OBS_SYMLOG,
    CMD_RESAMPLE_SECONDS,
    CMD_SETTLE_S,
    CMD_TYPE_PROBS,
    CMD_V_MAX_START,
    CMD_VY_MAX_START,
    CMD_W_MAX_START,
    CONTACT_FORCE_THRESHOLD,
    CONTACT_TERMINATION,
    DECIMATION,
    DRIFT_TERMINATION,
    EPISODE_SECONDS,
    EVAL_SCENARIOS,
    EVAL_SEEDS,
    FALL_HEIGHT,
    FOLD_POSE,
    FOLD_TILT_MAX_DEG,
    FRICTION_RANGE,
    HANDOFF_JOINT_ASYM,
    HARD_START_POSE_PROBS,
    HEIGHT_TERMINATION,
    LEG_ACTION_SCALE,
    FOLD_FLOOR_BODIES,
    JOINT_ACC_CAP,
    LEG_FLOOR_BODIES,
    LEG_JOINTS,
    LEG_KD,
    LEG_KP,
    MAX_DRIFT,
    MAX_TILT_DEG,
    OBS_CLIP,
    OBS_DIM,
    OBS_FIXED_SCALE,
    POLICIES,
    POLICY_HIDDEN,
    POLICY_ORDER,
    VALUE_HIDDEN,
    OBS_LAYOUT,
    ONLY_POSITIVE_REWARDS,
    PUSH_INTERVAL_RANGE,
    PUSH_MAX_START,
    PUSH_YAW_KICK,
    REWARD_PHASES,
    REWARD_WEIGHTS,
    RISE_FALL_TILT_DEG,
    RISE_DURATION_S,
    RISE_MIN_RATE,
    RISE_MAX_VZ,
    RISE_LIFTOFF_HOLD,
    RISE_MAX_TILT_DEG,
    RISE_MIN_HEIGHT_FRAC,
    RISE_DEPTH_START,
    RISE_TIMEOUT,
    RISE_TIMEOUT_PENALTY,
    FALL_PENALTY,
    ROLLING_FRICTION_RATIO,
    SCENE_PATH,
    STAND_POSE,
    STAND_POSE_KERNEL,
    STD_SCHEDULE,
    STEP_FREE_TERMS,
    STAND_TILT_MAX_DEG,
    STAND_VEL_MAX,
    START_CLEARANCE,
    STEP_MIN_AIR_TIME,
    TILT_TERMINATION,
    TORSIONAL_FRICTION_RATIO,
    TRACKING_COARSE,
    TRACKING_REL,
    TRACKING_SCALE,
    TRANSITION_HOLD_S,
    TRANSITION_JOINT_TOL,
    TRANSITION_MAX_JOINT_VEL,
    TRANSITION_MAX_SPEED,
    TRANSITION_MAX_TILT_DEG,
    TRANSITION_MAX_TILT_RATE,
    TRANSITION_MAX_YAW_RATE,
    WHEEL_BODIES,
    WHEEL_GEOMS,
    WHEEL_JOINTS,
)

_DOWN = np.array([0.0, 0.0, -1.0])
# Start poses in which the robot stands (risen at once); others rise first
STANDING_POSES = ("stand", "handoff")


# ---------------------------------------------------------------------------
# Policies (globals.POLICIES)
# ---------------------------------------------------------------------------

def policy_spec(name):
    """globals.POLICIES[name] with every default filled in: stages,
    scenarios (EVAL_SCENARIOS entries, in that order), episode_seconds,
    leg_action_scale, reward_weights (all terms), reward_curriculum,
    eval_seeds. Raises KeyError for an unknown policy."""
    if name not in POLICIES:
        raise KeyError(f"unknown policy {name!r}; choose from {', '.join(POLICY_ORDER)}")
    raw = POLICIES[name]
    names = tuple(raw["scenarios"])
    scenarios = [sc for sc in EVAL_SCENARIOS if sc["name"] in names]
    missing = set(names) - {sc["name"] for sc in scenarios}
    if missing:
        raise KeyError(f"policy {name!r}: no evaluation scenario {sorted(missing)}")
    unknown = set(raw.get("reward_weights", {})) - set(REWARD_WEIGHTS)
    if unknown:
        raise KeyError(f"policy {name!r}: unknown reward terms {sorted(unknown)}")
    return {
        "name": name,
        "stages": list(raw["stages"]),
        "scenarios": scenarios,
        "episode_seconds": float(raw.get("episode_seconds", EPISODE_SECONDS)),
        "leg_action_scale": tuple(raw.get("leg_action_scale", LEG_ACTION_SCALE)),
        "reward_weights": {**REWARD_WEIGHTS, **raw.get("reward_weights", {})},
        "reward_curriculum": dict(raw.get("reward_curriculum", {})),
        "eval_seeds": tuple(raw.get("eval_seeds", EVAL_SEEDS)),
    }


def convert_action(action, from_scale, to_scale):
    """Re-express an action for another leg action scale: the same leg joint
    targets (clipped to [-1, 1]), the same wheel torques. Used at a handoff,
    so the next policy sees the previous action in its own units."""
    a = np.array(action, dtype=np.float64)
    n_leg = len(LEG_JOINTS)
    ratio = np.tile(np.asarray(from_scale, dtype=np.float64)
                    / np.asarray(to_scale, dtype=np.float64), 2)
    a[:n_leg] = np.clip(a[:n_leg] * ratio, -1.0, 1.0)
    return a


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
# Left-right mirror symmetry (reflection through the robot's x-z plane)
# ---------------------------------------------------------------------------
# Mirroring swaps left and right and flips every lateral quantity:
#   - y components of vectors (gravity, linear velocity) flip;
#   - angular velocity is a pseudovector, so its x and z components flip;
#   - hip roll (axis x) and hip yaw (axis z) angles flip; hip pitch, knee and
#     wheels (axis y) keep their sign;
#   - the lateral and yaw-rate commands vy and w flip.

_FLIPPED_JOINTS = ("hip_roll", "hip_yaw")


def _joint_mirror(names):
    """(perm, sign) for a list of left_/right_ joint names."""
    perm = [names.index(("right_" + n[5:]) if n.startswith("left_") else ("left_" + n[6:]))
            for n in names]
    sign = [-1.0 if n.split("_", 1)[1] in _FLIPPED_JOINTS else 1.0 for n in names]
    return perm, sign


def _mirror_maps():
    leg_p, leg_s = _joint_mirror(LEG_JOINTS)
    wheel_p, wheel_s = _joint_mirror(WHEEL_JOINTS)
    act_perm = leg_p + [len(LEG_JOINTS) + i for i in wheel_p]
    act_sign = leg_s + wheel_s
    blocks = {
        "command": ([0, 1, 2], [1.0, -1.0, -1.0]),
        "gravity": ([0, 1, 2], [1.0, -1.0, 1.0]),
        "lin_vel": ([0, 1, 2], [1.0, -1.0, 1.0]),
        "ang_vel": ([0, 1, 2], [-1.0, 1.0, -1.0]),
        "dof_pos": (leg_p, leg_s),
        "dof_vel": (leg_p, leg_s),
        "wheel_vel": (wheel_p, wheel_s),
        "prev_action": (act_perm, act_sign),
        "height": ([0], [1.0]),
        "contact_force": (wheel_p, [1.0] * len(wheel_p)),
    }
    obs_perm, obs_sign, offset = [], [], 0
    for name, size, _ in OBS_LAYOUT:
        p, s = blocks[name]
        assert len(p) == size, name
        obs_perm += [offset + i for i in p]
        obs_sign += s
        offset += size
    return (np.array(obs_perm), np.array(obs_sign),
            np.array(act_perm), np.array(act_sign))


MIRROR_OBS_PERM, MIRROR_OBS_SIGN, MIRROR_ACT_PERM, MIRROR_ACT_SIGN = _mirror_maps()


def mirror_obs(obs):
    """Mirror raw (unnormalized) observations [..., OBS_DIM]; numpy or torch."""
    sign = MIRROR_OBS_SIGN if isinstance(obs, np.ndarray) else         torch.as_tensor(MIRROR_OBS_SIGN, dtype=obs.dtype, device=obs.device)
    return obs[..., MIRROR_OBS_PERM] * sign


def mirror_action(action):
    """Mirror actions [..., ACTION_DIM] (or pre-tanh means); numpy or torch."""
    sign = MIRROR_ACT_SIGN if isinstance(action, np.ndarray) else         torch.as_tensor(MIRROR_ACT_SIGN, dtype=action.dtype, device=action.device)
    return action[..., MIRROR_ACT_PERM] * sign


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
# Commands
# ---------------------------------------------------------------------------

class CommandSampler:
    """Samples (vx, vy, w) commands: a command type by CMD_TYPE_PROBS, then
    uniform speeds within the current ranges (+/- v_max, vy_max, w_max),
    which a curriculum widens over training. Shared by all training
    environments."""

    def __init__(self, v_max=CMD_V_MAX_START, w_max=CMD_W_MAX_START,
                 vy_max=CMD_VY_MAX_START):
        self.v_max = v_max
        self.vy_max = vy_max
        self.w_max = w_max
        self.types = list(CMD_TYPE_PROBS)
        self.probs = list(CMD_TYPE_PROBS.values())

    def sample(self, rng):
        kind = self.types[rng.choice(len(self.types), p=self.probs)]
        def u(limit, kinds):
            return rng.uniform(-limit, limit) if kind in kinds else 0.0
        return np.array([u(self.v_max, ("straight", "combined")),
                         u(self.vy_max, ("lateral", "combined")),
                         u(self.w_max, ("turn", "combined"))])


class PushSchedule:
    """Current push strength: each push is a velocity change ~ U(0, max_vel)
    m/s. Shared by all training environments; a curriculum raises it."""

    def __init__(self, max_vel=PUSH_MAX_START):
        self.max_vel = max_vel


def _random_tilt_quat(rng, max_deg):
    """Unit quaternion (w, x, y, z): rotation by U(0, max_deg) about a random
    horizontal axis."""
    angle = math.radians(rng.uniform(0.0, max_deg))
    phi = rng.uniform(0.0, 2 * math.pi)
    s = math.sin(angle / 2)
    return np.array([math.cos(angle / 2), s * math.cos(phi), s * math.sin(phi), 0.0])


# ---------------------------------------------------------------------------
# Robot / simulation
# ---------------------------------------------------------------------------

class RobotModel:
    """MuJoCo scene wrapper: reset, observe, act, reward, terminate.

    Per policy step: observe() -> apply_action() -> step_reward()
    -> terminated(). One policy step is DECIMATION physics steps; contacts
    are scanned after every physics step and aggregated over the policy step.

    Time: `dt` is the physics step, `control_dt` the policy step, `time` the
    simulated seconds since reset, `step_count` policy steps since reset.

    `policy` (a globals.POLICIES name) sets the reward weights, the episode
    length and the leg action scale; use_policy() switches it (a chain
    handing over to the next policy).
    """

    def __init__(self, path=SCENE_PATH, policy=POLICY_ORDER[0]):
        m = self.model = mj.MjModel.from_xml_path(path)
        self.data = mj.MjData(m)
        self.dt = float(m.opt.timestep)
        self.control_dt = self.dt * DECIMATION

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
        self.fold_floor_geoms = geoms_of(FOLD_FLOOR_BODIES)  # body until risen
        self.robot_geoms = [g for g in range(m.ngeom) if g != self.floor_geom]

        # Leg joints: half-ranges from scene.xml (inf for a continuous joint)
        leg_jnt = [_name_id(m, mj.mjtObj.mjOBJ_JOINT, n) for n in LEG_JOINTS]
        lo, hi = m.jnt_range[leg_jnt, 0], m.jnt_range[leg_jnt, 1]
        if not np.allclose(lo, -hi):
            raise ValueError(f"leg joint ranges in {SCENE_PATH} must be symmetric about 0")
        limited = m.jnt_limited[leg_jnt].astype(bool)
        self.q_half = np.where(limited, hi, np.inf)
        self.q_limited = limited
        self.poses = {"fold": np.tile(FOLD_POSE, 2), "stand": np.tile(STAND_POSE, 2)}
        for name, q in self.poses.items():
            if np.any(np.abs(q) > self.q_half):
                raise ValueError(f"{name} pose {q} is outside the joint ranges")
        # Rising: per-joint target rate limits (RISE_DURATION_S)
        self._rise_rate = np.maximum(np.abs(self.poses["stand"] - self.poses["fold"])
                                     / RISE_DURATION_S, RISE_MIN_RATE)
        # Stand transition: per leg joint tolerance around the stand pose
        self.transition_tol = np.tile(np.asarray(TRANSITION_JOINT_TOL, dtype=np.float64), 2)

        # Actuators, found by the joint they drive (not by ctrl order).
        # Torque limits come from each actuator's ctrlrange in scene.xml.
        def actuator_for(joint_name):
            jid = _name_id(m, mj.mjtObj.mjOBJ_JOINT, joint_name)
            acts = [a for a in range(m.nu) if m.actuator_trnid[a, 0] == jid]
            if len(acts) != 1:
                raise ValueError(f"joint {joint_name!r} needs exactly one actuator")
            return acts[0]

        self.leg_act = np.array([actuator_for(n) for n in LEG_JOINTS])
        self.wheel_act = np.array([actuator_for(n) for n in WHEEL_JOINTS])
        self.leg_tau_max = m.actuator_ctrlrange[self.leg_act, 1].copy()
        self.wheel_tau_max = m.actuator_ctrlrange[self.wheel_act, 1].copy()

        self.force_scale = float(np.sum(m.body_mass)) * 9.81 / 2.0
        self.target_height = self._stand_height()
        # Command (vx, vy, w): held at 0 until risen, then sampled/resampled.
        # fixed_cmd, if set, replaces sampling (evaluation scenarios, replay).
        self.command_sampler = CommandSampler()
        self.cmd = np.zeros(3)
        self.fixed_cmd = None
        self.next_cmd_time = 0.0
        self.cmd_log = []             # (time, vx, vy, w) of each command this episode

        # Pushes: random (strength from push_schedule) once risen, or, if
        # fixed_pushes is set, a scripted list of (time s, magnitude m/s).
        self.push_schedule = PushSchedule()
        self.fixed_pushes = None
        self.push_times = []          # times of the pushes applied this episode
        self._fixed_push_idx = 0
        self.hard_starts = False      # tilted starts, HARD_START_POSE_PROBS (curriculum)
        self.reset_pose_probs = {"stand": 1.0}  # training reset mix (curriculum)
        self.pushes_enabled = False   # random pushes once risen (curriculum)
        self.reward_scale = {}        # term -> weight multiplier (curriculum)
        self.rise_depth = RISE_DEPTH_START  # how deep mid starts go (curriculum)

        # Stepping metrics (since risen)
        self.step_events = 0          # wheel lift-offs lasting >= STEP_MIN_AIR_TIME
        self.air_time = 0.0           # s, summed over those lift-offs
        self._wheel_air = np.zeros(len(WHEEL_JOINTS))
        # While rising: s each wheel has been off the ground (bounces shorter
        # than STEP_MIN_AIR_TIME still count as down)
        self._rise_air = np.full(len(WHEEL_JOINTS), STEP_MIN_AIR_TIME)

        # Originals, restored before each domain-randomized reset
        self.original_friction = m.geom_friction[self.floor_geom].copy()
        self.original_body_mass = m.body_mass.copy()

        self.total_steps = 0  # physics steps since construction (never reset)

        # Per-episode state (set in reset)
        self.step_count = 0
        self.time = 0.0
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
        self._body_floor = False
        self._leg_floor = False
        self._self_contacts = 0
        # Aggregated over the substeps of the last policy step
        self._body_floor_any = False
        self._leg_floor_any = False
        self._self_contacts_max = 0

        self._h_prev = 0.0            # base height at the start of the step
        self._rise_gain = 0.0         # rise_progress paid this episode (refunded on failure)
        self._leg_target = np.zeros(len(LEG_JOINTS))  # leg targets applied last step
        self._slewing = False         # leg targets rate-limited (rising; RISE_DURATION_S)
        self._just_risen = False      # risen during the last policy step
        self.cmds_on = True           # commands active (after the post-rise settle)
        self.cmd_start_time = 0.0     # when they became active this episode
        self._settle_until = None     # end of the post-rise settle (CMD_SETTLE_S)
        self._pd_tau_max = np.zeros(len(LEG_JOINTS))  # max |unclipped PD torque| last step
        self._v_xy_prev = np.zeros(2)  # base horizontal velocity at the start of the step
        self._acc_xy = np.zeros(2)     # base horizontal acceleration over the last step
        self._acc_xy_prev = np.zeros(2)
        self._support_err_prev = 0.0   # COM-to-support-line distance at step start

        # Stand transition (globals.TRANSITION_*), updated every policy step
        self._transition_held = 0.0    # s the transition conditions have held
        self.transition_time = None    # s from reset until first reached (and held)
        self._just_transitioned = False
        # The action whose leg targets hold the start pose (prev_action at reset)
        self.start_action = np.zeros(ACTION_DIM)

        self.use_policy(policy)

    def use_policy(self, name):
        """Act for policy `name`: its reward weights, episode length and leg
        action scale. Resets the curriculum reward scales."""
        self.spec = policy_spec(name)
        self.policy_name = name
        self.reward_weights = self.spec["reward_weights"]
        self.episode_steps = int(round(self.spec["episode_seconds"] / self.control_dt))
        # Leg action a in [-1, 1] -> target stand + a * action_scale
        self.leg_action_scale = self.spec["leg_action_scale"]
        self.action_scale = np.tile(np.asarray(self.leg_action_scale, dtype=np.float64), 2)
        self.reward_scale = {}

    # ---- episode lifecycle -------------------------------------------------

    def reset(self, rng=None, joint_noise=0.0, vel_noise=0.0, pose=None):
        """Reset to a pose resting on the floor: "fold", "stand", "mid"
        (partway from stand toward fold, at most rise_depth of the way; half
        the time exactly at rise_depth, else U(rise_depth/2, rise_depth)), or
        "handoff" (with an rng: a state sampled anywhere in the stand
        transition, see _handoff_joints / _handoff_velocities; else the stand).

        pose=None samples from reset_pose_probs (HARD_START_POSE_PROBS when
        hard_starts is on) when an rng is given, else uses "stand". With an
        rng, domain randomization is applied; with hard_starts also a random
        initial tilt, and an initial base velocity for stand starts.
        """
        m, d = self.model, self.data
        if pose is None:
            if rng is None:
                pose = "stand"
            else:
                probs = HARD_START_POSE_PROBS if self.hard_starts else self.reset_pose_probs
                names = list(probs)
                pose = names[rng.choice(len(names), p=list(probs.values()))]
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

        if pose == "mid":
            depth = self.rise_depth
            if rng is not None and rng.random() >= 0.5:
                depth = rng.uniform(0.5 * depth, depth)
            q = self.poses["stand"] + depth * (self.poses["fold"] - self.poses["stand"])
        elif pose == "handoff":
            q = self.poses["stand"] + (self._handoff_joints(rng) if rng is not None else 0.0)
        else:
            q = self.poses[pose].copy()
        if rng is not None and pose != "handoff":
            q += rng.uniform(-joint_noise, joint_noise, size=len(q))
        d.qpos[self.leg_qpos] = np.where(self.q_limited,
                                         np.clip(q, -self.q_half, self.q_half), q)
        if rng is not None and pose == "handoff":
            pitch = math.radians(rng.uniform(-TRANSITION_MAX_TILT_DEG, TRANSITION_MAX_TILT_DEG))
            d.qpos[3:7] = [math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0]
        elif rng is not None and self.hard_starts:
            max_tilt = STAND_TILT_MAX_DEG if pose == "stand" else FOLD_TILT_MAX_DEG
            d.qpos[3:7] = _random_tilt_quat(rng, max_tilt)
        self._place_on_floor(START_CLEARANCE)
        if rng is not None and vel_noise:
            d.qvel[:] += vel_noise * rng.standard_normal(m.nv)
        if rng is not None and pose == "handoff":
            self._handoff_velocities(rng)
        if rng is not None and self.hard_starts and pose == "stand":
            speed, heading = rng.uniform(0, STAND_VEL_MAX), rng.uniform(0, 2 * math.pi)
            d.qvel[0] += speed * math.cos(heading)
            d.qvel[1] += speed * math.sin(heading)

        mj.mj_forward(m, d)
        self._scan_contacts()
        self.start_xy = d.qpos[0:2].copy()
        self.step_count = 0
        self.time = 0.0
        self.last_step_time = 0.0
        self.next_push_time = None    # scheduled once the robot has risen
        self.push_times = []
        self._fixed_push_idx = 0
        self.step_events = 0
        self.air_time = 0.0
        self._wheel_air[:] = 0.0
        self._rise_air[:] = STEP_MIN_AIR_TIME  # down only once a wheel has touched
        self._body_floor_any = self._body_floor
        self._leg_floor_any = self._leg_floor
        self._self_contacts_max = self._self_contacts
        self.reset_pose = pose
        self.risen = pose in STANDING_POSES
        self.rise_time = None
        self._lifted_time = 0.0
        self._just_risen = False
        self._h_prev = float(d.qpos[2])
        self._rise_gain = 0.0
        self._leg_target = d.qpos[self.leg_qpos].copy()   # targets start at the pose
        self.start_action = np.zeros(ACTION_DIM)
        self.start_action[:len(LEG_JOINTS)] = np.clip(
            (self._leg_target - self.poses["stand"]) / self.action_scale, -1.0, 1.0)
        self._slewing = not self.risen
        self._transition_held = 0.0
        self.transition_time = None
        self._just_transitioned = False
        self.cmd = np.zeros(3)
        self.cmd_log = []
        self._pd_tau_max[:] = 0.0
        self._v_xy_prev = d.qvel[0:2].copy()
        self._acc_xy[:] = 0.0
        self._acc_xy_prev[:] = 0.0
        self._support_err_prev = self._support_error()
        self.cmds_on = self.risen     # stand starts drive at once; rises settle first
        self.cmd_start_time = 0.0 if self.risen else None
        self._settle_until = None
        if self.risen:
            self._new_command(rng)
            self.next_push_time = self._next_push(rng)

    def _handoff_joints(self, rng):
        """Leg joint offsets from the stand pose for a handoff start: a
        shared offset U(+-tol) for both legs plus a per-leg part of up to
        HANDOFF_JOINT_ASYM x tol, clipped to the tolerance."""
        tol = np.asarray(TRANSITION_JOINT_TOL, dtype=np.float64)
        shared = np.tile(rng.uniform(-tol, tol), 2)
        own = rng.uniform(-1.0, 1.0, size=2 * len(tol)) * HANDOFF_JOINT_ASYM * self.transition_tol
        return np.clip(shared + own, -self.transition_tol, self.transition_tol)

    def _handoff_velocities(self, rng):
        """Base and leg joint velocities for a handoff start, each uniform
        within its stand-transition limit (wheel velocities keep the reset
        noise)."""
        d = self.data
        speed, heading = rng.uniform(0.0, TRANSITION_MAX_SPEED), rng.uniform(0, 2 * math.pi)
        d.qvel[0:3] = [speed * math.cos(heading), speed * math.sin(heading), 0.0]
        rate, axis = rng.uniform(0.0, TRANSITION_MAX_TILT_RATE), rng.uniform(0, 2 * math.pi)
        d.qvel[3:5] = [rate * math.cos(axis), rate * math.sin(axis)]
        d.qvel[5] = rng.uniform(-TRANSITION_MAX_YAW_RATE, TRANSITION_MAX_YAW_RATE)
        d.qvel[self.leg_dof] = rng.uniform(-TRANSITION_MAX_JOINT_VEL, TRANSITION_MAX_JOINT_VEL,
                                           size=len(self.leg_dof))

    def at_stand_transition(self):
        """Whether the robot is in the stand transition right now
        (globals.TRANSITION_*; it must also hold for TRANSITION_HOLD_S, see
        transition_ready). Uses the last contact scan."""
        d = self.data
        if not self.risen or self._slewing or self._body_floor or self._leg_floor:
            return False
        # Both wheels down: off the ground for less than STEP_MIN_AIR_TIME
        # (tracked once risen), so contact chatter doesn't reset the hold
        if np.any(self._wheel_air >= STEP_MIN_AIR_TIME - 1e-9):
            return False
        if self.tilt_deg() > TRANSITION_MAX_TILT_DEG:
            return False
        if float(np.linalg.norm(d.qvel[0:2])) > TRANSITION_MAX_SPEED:
            return False
        w = d.qvel[3:6]   # free joint: body-frame angular velocity
        if math.hypot(w[0], w[1]) > TRANSITION_MAX_TILT_RATE:
            return False
        if abs(float((self._base_rot() @ w)[2])) > TRANSITION_MAX_YAW_RATE:
            return False
        if np.any(np.abs(d.qpos[self.leg_qpos] - self.poses["stand"])
                  > self.transition_tol + 1e-9):
            return False
        return bool(np.all(np.abs(d.qvel[self.leg_dof]) <= TRANSITION_MAX_JOINT_VEL))

    @property
    def transition_ready(self):
        """In the stand transition, continuously for TRANSITION_HOLD_S: the
        next policy can take over."""
        return self._transition_held >= TRANSITION_HOLD_S - 1e-9

    def _update_transition(self):
        """Per policy step: how long the stand transition has held, and the
        first time it held for TRANSITION_HOLD_S."""
        self._transition_held = (self._transition_held + self.control_dt
                                 if self.at_stand_transition() else 0.0)
        self._just_transitioned = self.transition_ready and self.transition_time is None
        if self._just_transitioned:
            self.transition_time = self.time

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

    def leg_targets(self, leg_action):
        """Joint targets for a leg action in [-1, 1]: a residual around the
        stand pose, clipped to the joint ranges."""
        a = np.clip(leg_action, -1.0, 1.0)
        return np.clip(self.poses["stand"] + self.action_scale * a, -self.q_half, self.q_half)

    def leg_action_for_pose(self, q):
        """The leg action whose targets are joint angles q (inverse of
        leg_targets). Raises ValueError if q is out of the action's reach."""
        a = (np.asarray(q, dtype=np.float64) - self.poses["stand"]) / self.action_scale
        if np.any(np.abs(a) > 1.0 + 1e-9):
            raise ValueError(f"pose {q} is outside the action range "
                             f"(stand +/- {self.action_scale})")
        return np.clip(a, -1.0, 1.0)

    def apply_action(self, action, rng=None):
        """One policy step: hold the leg targets for DECIMATION physics steps
        (PD torque recomputed each step), wheel torque, optional push."""
        d = self.data
        n_leg = len(self.leg_qpos)
        targets = self.leg_targets(action[:n_leg])
        if self._slewing:
            # Rise steadily: targets move at most _rise_rate per joint from the last,
            # until risen and caught up (so they don't jump when the limit ends)
            step = self._rise_rate * self.control_dt
            delta = targets - self._leg_target
            if self.risen and np.all(np.abs(delta) <= step):
                self._slewing = False
            targets = self._leg_target + np.clip(delta, -step, step)
        self._leg_target = targets
        wheel_tau = self.wheel_tau_max * np.clip(action[n_leg:], -1.0, 1.0)
        t0 = self.time
        was_risen = self.risen
        self._h_prev = float(d.qpos[2])
        self._v_xy_prev = d.qvel[0:2].copy()
        self._acc_xy_prev = self._acc_xy.copy()
        self._support_err_prev = self._support_error()
        body_any = leg_any = False
        self_max = 0
        pd_max = np.zeros(n_leg)

        for _ in range(DECIMATION):
            q = d.qpos[self.leg_qpos]
            qd = d.qvel[self.leg_dof]
            tau_pd = LEG_KP * (targets - q) - LEG_KD * qd
            pd_max = np.maximum(pd_max, np.abs(tau_pd))
            d.ctrl[self.leg_act] = np.clip(tau_pd, -self.leg_tau_max, self.leg_tau_max)
            d.ctrl[self.wheel_act] = wheel_tau
            mj.mj_step(self.model, d)
            self._scan_contacts()
            self.time += self.dt
            self.total_steps += 1
            body_any |= self._body_floor
            leg_any |= self._leg_floor
            self_max = max(self_max, self._self_contacts)
            if not self.risen:
                self._update_rise()
            else:
                self._track_wheel_air()

        self._body_floor_any = body_any
        self._leg_floor_any = leg_any
        self._self_contacts_max = self_max
        self._pd_tau_max = pd_max
        self._acc_xy = (d.qvel[0:2] - self._v_xy_prev) / self.control_dt

        # Commands and pushes start when the robot rises
        self._just_risen = self.risen and not was_risen
        if self._just_risen:
            self.next_push_time = self._next_push(rng)
        if not self.cmds_on:
            # Risen and the leg targets free: hold still CMD_SETTLE_S, then drive
            if self.risen and not self._slewing:
                if self._settle_until is None:
                    self._settle_until = self.time + CMD_SETTLE_S
                if self.time >= self._settle_until - 1e-9:
                    self.cmds_on = True
                    self.cmd_start_time = self.time
                    self._new_command(rng)
        elif self.time >= self.next_cmd_time:
            self._new_command(rng)
        self._apply_pushes(rng)
        self._update_transition()

        self.last_step_time = t0
        self.step_count += 1

    def _next_push(self, rng):
        """Time of the next random push (None without an rng, or with
        pushes disabled)."""
        if rng is None or not self.pushes_enabled:
            return None
        return self.time + rng.uniform(*PUSH_INTERVAL_RANGE)

    def _push(self, magnitude, rng):
        """Sudden horizontal base velocity change (random direction with an
        rng, else +x), plus a small random yaw-rate kick."""
        d = self.data
        angle = rng.uniform(0, 2 * math.pi) if rng is not None else 0.0
        d.qvel[0] += magnitude * math.cos(angle)
        d.qvel[1] += magnitude * math.sin(angle)
        if rng is not None and PUSH_YAW_KICK:
            d.qvel[5] += rng.uniform(-PUSH_YAW_KICK, PUSH_YAW_KICK)
        self.push_times.append(self.time)

    def _apply_pushes(self, rng):
        """Scripted pushes (fixed_pushes) or random ones, only once risen."""
        if not self.risen:
            return
        if self.fixed_pushes is not None:
            while (self._fixed_push_idx < len(self.fixed_pushes)
                   and self.time >= self.fixed_pushes[self._fixed_push_idx][0]):
                self._push(self.fixed_pushes[self._fixed_push_idx][1], rng)
                self._fixed_push_idx += 1
            return
        if self.next_push_time is not None and self.time >= self.next_push_time:
            self._push(rng.uniform(0.0, self.push_schedule.max_vel), rng)
            self.next_push_time = self._next_push(rng)

    def _track_wheel_air(self):
        """Per physics step once risen: count wheel lift-offs that last at
        least STEP_MIN_AIR_TIME as stepping events."""
        off = self._wheel_forces < CONTACT_FORCE_THRESHOLD
        for k, is_off in enumerate(off):
            if is_off:
                self._wheel_air[k] += self.dt
            elif self._wheel_air[k] > 0.0:
                if self._wheel_air[k] >= STEP_MIN_AIR_TIME - 1e-9:
                    self.step_events += 1
                    self.air_time += self._wheel_air[k]
                self._wheel_air[k] = 0.0

    def _update_rise(self):
        """Per physics step while folded: count how long the risen conditions
        (body off the floor, both wheels down, high enough, upright) have held
        continuously; risen once that reaches RISE_LIFTOFF_HOLD. A wheel is
        down unless it has been off the ground for STEP_MIN_AIR_TIME, so
        contact chatter (bouncing under exploration noise) doesn't reset it."""
        touching = self._wheel_forces >= CONTACT_FORCE_THRESHOLD
        self._rise_air = np.where(touching, 0.0, self._rise_air + self.dt)
        standing_up = (
            not self._body_floor
            and bool(np.all(self._rise_air < STEP_MIN_AIR_TIME - 1e-9))
            and self.data.qpos[2] >= RISE_MIN_HEIGHT_FRAC * self.target_height
            and self.tilt_deg() < RISE_MAX_TILT_DEG
        )
        self._lifted_time = self._lifted_time + self.dt if standing_up else 0.0
        if self._lifted_time >= RISE_LIFTOFF_HOLD - 1e-9:
            self.risen = True
            self.rise_time = self.time

    def terminal_penalty(self):
        """Penalty for an early termination: a crash costs more than not
        rising in time."""
        timed_out = not self.risen and self.time >= RISE_TIMEOUT - 1e-9
        crashed = self.terminated(include_timeout=False)
        return FALL_PENALTY if crashed or not timed_out else RISE_TIMEOUT_PENALTY

    def terminated(self, include_timeout=True):
        d = self.data
        floor_contact = self._leg_floor_any or (self._body_floor_any and self.risen)
        rise_timed_out = not self.risen and self.time >= RISE_TIMEOUT - 1e-9
        fell_over = not self.risen and self.tilt_deg() > RISE_FALL_TILT_DEG
        return bool(
            (CONTACT_TERMINATION and floor_contact)
            or fell_over
            or (include_timeout and rise_timed_out)
            or (HEIGHT_TERMINATION and d.qpos[2] < FALL_HEIGHT)
            or (TILT_TERMINATION and self.tilt_deg() > MAX_TILT_DEG)
            or (DRIFT_TERMINATION and self.drift() > MAX_DRIFT)
        )

    # ---- sensing -----------------------------------------------------------

    def _scan_contacts(self):
        """Single pass over contacts: wheel normal forces, body/floor and
        leg/floor contact flags, and self-contact count."""
        m, d = self.model, self.data
        forces = np.zeros(len(self.wheel_geoms))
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
            if other in self.body_floor_geoms or (
                    not self.risen and other in self.fold_floor_geoms):
                body_floor = True
            elif other in self.leg_floor_geoms:
                leg_floor = True
            for k, wheel in enumerate(self.wheel_geoms):
                if other == wheel:
                    mj.mj_contactForce(m, d, i, vec)
                    forces[k] += abs(vec[0])
        self._wheel_forces = forces / self.force_scale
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
            _symlog(self.cmd),       # command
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

    # ---- commands and tracking --------------------------------------------

    def _new_command(self, rng):
        """Pick the command for the next CMD_RESAMPLE_SECONDS: the fixed
        command if one is set, a sampled one with an rng, else 0."""
        if self.fixed_cmd is not None:
            self.cmd = np.asarray(self.fixed_cmd, dtype=np.float64).copy()
        elif rng is not None:
            self.cmd = self.command_sampler.sample(rng)
        else:
            self.cmd = np.zeros(3)
        self.next_cmd_time = self.time + CMD_RESAMPLE_SECONDS
        self.cmd_log.append((self.time, *map(float, self.cmd)))

    def heading_velocity(self):
        """(forward, lateral) base velocity in the heading frame (the world
        frame rotated by the base's yaw), and the world-frame yaw rate."""
        d = self.data
        R = self._base_rot()
        fwd = R[0:2, 0]
        norm = float(np.linalg.norm(fwd))
        h = fwd / norm if norm > 1e-6 else np.array([1.0, 0.0])
        v = d.qvel[0:2]  # free joint: world-frame linear velocity
        v_fwd = float(v @ h)
        v_lat = float(v @ np.array([-h[1], h[0]]))
        wz = float((R @ d.qvel[3:6])[2])  # free joint: body-frame angular velocity
        return v_fwd, v_lat, wz

    def tracking_errors(self):
        """|v_cmd_xy - v_xy| (heading frame) and |w_cmd - w_z| for the
        current command."""
        v_fwd, v_lat, wz = self.heading_velocity()
        return (math.hypot(self.cmd[0] - v_fwd, self.cmd[1] - v_lat),
                abs(self.cmd[2] - wz))

    # ---- reward --------------------------------------------------------------

    def _term_active(self, name):
        phase = REWARD_PHASES.get(name, "always")
        if phase == "always":
            return True
        if phase == "risen":
            return self.risen
        if phase == "rising":
            return not self.risen
        if phase == "stand_cmd":
            return self.risen and not np.any(self.cmd)
        if phase == "zero_cmd":
            return not np.any(self.cmd)
        raise KeyError(f"unknown reward phase {phase!r} for {name!r}")

    def _support_error(self):
        """Horizontal distance (m) of the robot's COM from the line through
        the two wheel centers (the support line between the wheel contacts)."""
        d = self.data
        com = d.subtree_com[self.base_body][0:2]
        p0 = d.xpos[self.wheel_bodies[0]][0:2]
        p1 = d.xpos[self.wheel_bodies[1]][0:2]
        line = p1 - p0
        length = float(np.linalg.norm(line))
        if length < 1e-9:
            return float(np.linalg.norm(com - p0))
        rel = com - p0
        return abs(float(line[0] * rel[1] - line[1] * rel[0])) / length

    def _reward_term(self, name, action, prev_action):
        """Unweighted value of one reward term (see globals.REWARD_WEIGHTS)."""
        d = self.data
        if name in ("lin_vel_coarse", "ang_vel_coarse"):
            v_fwd, v_lat, wz = self.heading_velocity()
            if name == "lin_vel_coarse":
                err2 = (self.cmd[0] - v_fwd) ** 2 + (self.cmd[1] - v_lat) ** 2
            else:
                err2 = (self.cmd[2] - wz) ** 2
            return math.exp(-err2 / TRACKING_COARSE ** 2)
        if name in ("lin_vel_tracking", "ang_vel_tracking"):
            v_fwd, v_lat, wz = self.heading_velocity()
            if name == "lin_vel_tracking":  # heading frame
                err2 = (self.cmd[0] - v_fwd) ** 2 + (self.cmd[1] - v_lat) ** 2
                mag = math.hypot(self.cmd[0], self.cmd[1])
            else:
                err2 = (self.cmd[2] - wz) ** 2
                mag = abs(self.cmd[2])
            # Kernel width grows with speed (relative tolerance at 10 m/s)
            sigma2 = 1.0 / TRACKING_SCALE + (TRACKING_REL * mag) ** 2
            return math.exp(-err2 / sigma2)
        if name == "survival":
            return 1.0
        if name == "stand_upright":
            return self._reward_term("orientation", action, prev_action)
        if name == "stand_still":
            return float(np.linalg.norm(d.qvel[0:2]))
        if name == "rise_progress":
            ht = self.target_height
            gain = min(float(d.qpos[2]), ht) - min(self._h_prev, ht)
            return min(gain, RISE_MAX_VZ * self.control_dt) / ht
        if name == "rise_vz":
            return max(0.0, abs(float(d.qvel[2])) - RISE_MAX_VZ) ** 2
        if name == "rise_bonus":
            return 1.0 if self._just_risen else 0.0
        if name == "handoff_bonus":   # reached by rising (not from a standing start)
            return 1.0 if self._just_transitioned and self.rise_time is not None else 0.0
        if name == "stand_pose":
            err = (d.qpos[self.leg_qpos] - self.poses["stand"]) / self.transition_tol
            return math.exp(-float(np.mean(err ** 2)) / STAND_POSE_KERNEL)
        if name == "z_vel":
            return d.qvel[2] ** 2
        if name == "ang_vel_xy":  # free joint: body-frame angular velocity
            return d.qvel[3] ** 2 + d.qvel[4] ** 2
        if name == "orientation":
            g = self.gravity_body()
            return g[0] ** 2 + g[1] ** 2
        if name == "base_height":
            return abs(self.target_height - float(d.qpos[2]))
        if name == "joint_acc":
            # Legs only: the wheels must accelerate hard to balance and drive
            return min(float(np.sum(d.qacc[self.leg_dof] ** 2)), JOINT_ACC_CAP)
        if name == "action_rate":
            return np.sum((action - prev_action) ** 2)
        if name == "joint_torque":
            return (np.sum(d.ctrl[self.leg_act] ** 2)
                    + np.sum(d.ctrl[self.wheel_act] ** 2))
        if name == "collision":
            return float(self._self_contacts_max)
        if name == "torque_limit":
            return np.sum(np.maximum(self._pd_tau_max - self.leg_tau_max, 0.0))
        if name == "lin_vel_smooth":
            return float(np.linalg.norm(self._acc_xy - self._acc_xy_prev))
        if name == "wheel_symmetry":
            w = d.qvel[self.wheel_dof]
            return (w[0] - w[1]) ** 2
        if name == "com_support":
            return self._support_err_prev ** 2 - self._support_error() ** 2
        raise KeyError(f"unknown reward term {name!r}")

    def step_reward(self, action, prev_action):
        """Weighted reward for the step just taken.

        Rate terms contribute weight * term * control_dt, and their sum is
        clipped at >= 0 when ONLY_POSITIVE_REWARDS is set. STEP_FREE_TERMS
        (potential differences and one-off events) contribute weight * term,
        unscaled and after the clip, so they mean the same at any control rate.

        Returns (total, terms) where terms maps term name -> weighted value;
        a clip shows up as the extra term "positive_clip", so the terms always
        add up to the total. Terms with weight 0, or outside their phase
        (REWARD_PHASES), are skipped. The weights are the policy's
        (reward_weights, see use_policy).
        """
        total = 0.0
        events = 0.0   # STEP_FREE_TERMS: added after the clip
        terms = {}
        for name, weight in self.reward_weights.items():
            if weight == 0.0 or not self._term_active(name):
                continue
            weight *= self.reward_scale.get(name, 1.0)
            value = weight * self._reward_term(name, action, prev_action)
            if name in STEP_FREE_TERMS:
                events += value
                if name == "rise_progress":
                    self._rise_gain += value
            else:
                value *= self.control_dt
                total += value
            terms[name] = value
        if ONLY_POSITIVE_REWARDS and total < 0.0:
            terms["positive_clip"] = -total   # so the terms add up to the reward
            total = 0.0
        if self._rise_gain and not self.risen and self.terminated():
            # Failed to rise (crash or timeout): take back the rise progress
            terms["rise_refund"] = -self._rise_gain
            events -= self._rise_gain
            self._rise_gain = 0.0
        return float(total + events), terms


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------

def _symlog(c):
    """Command encoding for the observation (globals.CMD_OBS_SYMLOG). Odd,
    so the left-right mirror still just flips signs."""
    return np.sign(c) * np.log1p(np.abs(c) / CMD_OBS_SYMLOG)


def _mlp(n_in, hidden):
    """tanh MLP trunk: n_in -> hidden[0] -> ... -> hidden[-1]."""
    layers = []
    for n_out in hidden:
        layers += [nn.Linear(n_in, n_out), nn.Tanh()]
        n_in = n_out
    return nn.Sequential(*layers)


def _tanh_squash(raw):
    """tanh(raw) and the log-det-Jacobian correction sum(log(1 - tanh^2))."""
    action = torch.tanh(raw)
    correction = torch.log(1.0 - action.pow(2) + 1e-6).sum(-1)
    return action, correction


class PolicyNetwork(nn.Module):
    """Tanh-squashed Gaussian policy over [-1, 1]^ACTION_DIM."""

    # The std is not learned: training sets it every iteration from
    # globals.STD_SCHEDULE (set_std), so INIT_LOG_STD only matters for a fresh
    # policy used outside training (e.g. bench.py).
    INIT_LOG_STD = -1.2   # std 0.3: the wide leg action ranges make larger noise violent
    # Safety cap, at the schedule's highest value so the schedule always takes
    # effect (a fixed 0.25 silently clipped its 0.3 start). Also bounds a
    # checkpoint saved with a larger std. (A learned std was pushed to 0.5, and
    # the policy learned to balance only with that noise.)
    MAX_STD = max(STD_SCHEDULE[0], STD_SCHEDULE[1])

    def __init__(self):
        super().__init__()
        self.body = _mlp(OBS_DIM, POLICY_HIDDEN)
        self.mu = nn.Linear(POLICY_HIDDEN[-1], ACTION_DIM)
        # Not trained: set each iteration from globals.STD_SCHEDULE (set_std)
        self.log_std = nn.Parameter(torch.full((ACTION_DIM,), self.INIT_LOG_STD),
                                    requires_grad=False)

    def forward(self, obs):
        return self.mu(self.body(obs))

    def _dist(self, obs):
        return torch.distributions.Normal(self.forward(obs), self.std())

    def std(self):
        """Action std, capped at MAX_STD. (When the std was learned, the
        entropy bonus grew it without bound: to 1.7 in 1000 iterations.)"""
        return torch.exp(self.log_std.clamp(max=math.log(self.MAX_STD)))

    @torch.no_grad()
    def set_std(self, std):
        """Set the action std (all actions), capped at MAX_STD."""
        self.log_std.fill_(math.log(min(std, self.MAX_STD)))

    @torch.no_grad()
    def project_std(self):
        """Clamp the parameter itself to the cap (after each optimizer step).
        Clamping only in std() would zero its gradient above the cap and
        freeze the std there."""
        self.log_std.clamp_(max=math.log(self.MAX_STD))

    @torch.no_grad()
    def rescale_leg_actions(self, from_scale, to_scale):
        """Warm start across leg action scales (per leg joint, globals
        "leg_action_scale"): scale the mean head's leg outputs by
        from / to, so the leg joint targets stay about the same (exact for
        small actions, where tanh is linear)."""
        ratio = torch.as_tensor(np.tile(np.asarray(from_scale, dtype=np.float64)
                                        / np.asarray(to_scale, dtype=np.float64), 2),
                                dtype=self.mu.weight.dtype)
        n_leg = len(ratio)
        self.mu.weight[:n_leg] *= ratio.unsqueeze(1)
        self.mu.bias[:n_leg] *= ratio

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
        self.body = _mlp(OBS_DIM, VALUE_HIDDEN)
        self.out = nn.Linear(VALUE_HIDDEN[-1], 1)

    def forward(self, obs):
        return self.out(self.body(obs)).squeeze(-1)


def _fixed_obs_scale():
    """Per observation entry: the fixed scale from OBS_FIXED_SCALE, or nan
    where running statistics are used."""
    scale, offset = np.full(OBS_DIM, np.nan), 0
    for name, size, _ in OBS_LAYOUT:
        if name in OBS_FIXED_SCALE:
            scale[offset:offset + size] = OBS_FIXED_SCALE[name]
        offset += size
    return scale


class RunningNorm:
    """Running mean/std for observation normalization (Welford).

    For the full observation (dim == OBS_DIM), the OBS_FIXED_SCALE blocks
    (the commands) are normalized as x / scale instead: the statistics are
    still tracked, but `center` and `std` report 0 and the fixed scale there.
    """

    def __init__(self, dim=OBS_DIM):
        self.count = 1e-4
        self.mean = np.zeros(dim)
        self.m2 = np.zeros(dim)
        self._fixed = _fixed_obs_scale() if dim == OBS_DIM else np.full(dim, np.nan)
        self._is_fixed = ~np.isnan(self._fixed)

    def update(self, x):
        self.count += 1.0
        delta = x - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (x - self.mean)

    def update_batch(self, x):
        """Merge a batch x[N, dim] (Chan et al.'s parallel Welford update);
        equivalent to N calls to update()."""
        x = np.asarray(x, dtype=np.float64)
        n_b = x.shape[0]
        mean_b = x.mean(axis=0)
        m2_b = ((x - mean_b) ** 2).sum(axis=0)
        total = self.count + n_b
        delta = mean_b - self.mean
        self.mean = self.mean + delta * (n_b / total)
        self.m2 = self.m2 + m2_b + delta ** 2 * (self.count * n_b / total)
        self.count = total

    @property
    def center(self):
        """The mean subtracted by normalize()."""
        return np.where(self._is_fixed, 0.0, self.mean)

    @property
    def std(self):
        """The scale divided by normalize()."""
        return np.where(self._is_fixed, self._fixed, np.sqrt(self.m2 / self.count) + 1e-6)

    def normalize(self, x):
        return np.clip((x - self.center) / self.std, -OBS_CLIP, OBS_CLIP)
