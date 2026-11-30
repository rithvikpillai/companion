"""Static configuration for the wheeled-biped PPO trainer.

Constants only: nothing in this module is mutated at runtime. Per-run state
(run directory, log lines) lives in `functions.RunLogger`.
"""

# ---------------------------------------------------------------------------
# Task definition
# ---------------------------------------------------------------------------
SCENE_PATH = "scene.xml"
WEIGHTS_DIR = "weights"

# Reset poses: per-leg (hip_roll, hip_pitch, knee) in rad, applied to both
# legs. All joint ranges are symmetric about 0, and 0 = straight leg.
FOLD_POSE = (0.0, -2.5, 2.5)   # transport fold: body + both wheels on the floor
STAND_POSE = (0.0, -0.5, 1.0)  # nominal stance; the target height is derived from it
RESET_POSE_PROBS = {"fold": 0.3, "stand": 0.7}  # training reset mix
START_CLEARANCE = 0.002        # lowest robot part starts this far above the floor (m)

# Rising from the fold: body/floor contact is allowed until the body has been
# off the floor for RISE_LIFTOFF_HOLD seconds; not rising by RISE_TIMEOUT ends
# the episode.
RISE_LIFTOFF_HOLD = 0.2        # s the risen conditions must hold continuously
RISE_TIMEOUT = 5.0             # s
RISE_MIN_HEIGHT_FRAC = 0.7     # risen needs base height >= this x target height
RISE_MAX_TILT_DEG = 30.0       # ... and tilt below this, with both wheels down

# Reset noise applied to training episodes
TRAIN_JOINT_NOISE = 0.03     # uniform +/- on leg joint angles (rad)
TRAIN_VEL_NOISE = 0.05       # gaussian std on all qvel

# Reset noise applied to evaluation episodes
EVAL_JOINT_NOISE = 0.05
EVAL_VEL_NOISE = 0.2

# Episode
EPISODE_SECONDS = 20         # episode time limit (s)
FALL_PENALTY = 20.0          # terminal penalty when an episode terminates early

# Termination conditions
CONTACT_TERMINATION = True   # terminate on leg/floor contact, or body/floor after rising
HEIGHT_TERMINATION = False   # terminate when base z < FALL_HEIGHT
TILT_TERMINATION = False     # terminate when tilt > MAX_TILT_DEG
DRIFT_TERMINATION = False    # terminate when drift from start > MAX_DRIFT
FALL_HEIGHT = 0.30
MAX_TILT_DEG = 60.0
MAX_DRIFT = 0.5


# ---------------------------------------------------------------------------
# Robot set-up
# ---------------------------------------------------------------------------
LEG_JOINTS = [
    "left_hip_roll", "left_hip_pitch", "left_knee",
    "right_hip_roll", "right_hip_pitch", "right_knee",
]
WHEEL_JOINTS = ["left_wheel", "right_wheel"]
WHEEL_GEOMS = ["left_wheel_geom", "right_wheel_geom"]
WHEEL_BODIES = ["left_wheel", "right_wheel"]
# Floor contact by these bodies ends the episode (BODY_FLOOR_BODIES only once
# the robot has risen from the fold; LEG_FLOOR_BODIES always).
BODY_FLOOR_BODIES = ["base"]
LEG_FLOOR_BODIES = ["left_hip", "left_thigh", "left_shin",
                    "right_hip", "right_thigh", "right_shin"]

# Leg action a in [-1, 1] maps to the joint target a * (joint half-range), with
# the half-ranges read from scene.xml: a = 0 is straight, a = +-1 a joint limit.
LEG_KP = 40.0
LEG_KD = 2.0
# Torque limits are read from each actuator's ctrlrange in scene.xml.

# Control: the policy acts every DECIMATION physics steps (2 ms each), so it
# runs at 1 / (0.002 * 4) = 125 Hz. Joint targets are held; PD torques are
# recomputed every physics step.
DECIMATION = 4

CONTACT_FORCE_THRESHOLD = 0.05  # wheel "in contact" if normalized force >= this

# ---------------------------------------------------------------------------
# Commands: (v, w) = forward speed (m/s) and yaw rate (rad/s), held at (0, 0)
# until the robot has risen, then resampled every CMD_RESAMPLE_SECONDS.
# ---------------------------------------------------------------------------
CMD_RESAMPLE_SECONDS = 10.0      # parameters.md "Resampling time"
CMD_TYPE_PROBS = {"stand": 0.25, "straight": 0.25, "turn": 0.15, "combined": 0.35}
CMD_V_MAX_START = 0.3            # curriculum start ranges, +/-
CMD_W_MAX_START = 0.3
CMD_V_MAX_LIMIT = 1.0            # curriculum end ranges (parameters.md)
CMD_W_MAX_LIMIT = 1.0
CMD_CURRICULUM_STEP = 0.1        # range change per evaluation

# ---------------------------------------------------------------------------
# Observation noise (from parameters.md)
# ---------------------------------------------------------------------------
NOISE_DOF_POS = 0.01         # joint position sensing noise (rad)
NOISE_DOF_VEL = 1.5          # joint velocity sensing noise (rad/s)
NOISE_WHEEL_VEL = 0.1        # wheel velocity sensing noise (rad/s)
NOISE_LIN_VEL = 0.1          # base linear velocity noise (m/s)
NOISE_ANG_VEL = 0.2          # base angular velocity noise (rad/s)
NOISE_GRAVITY = 0.05         # projected gravity noise

# ---------------------------------------------------------------------------
# Network sizes
# ---------------------------------------------------------------------------
ACTION_DIM = len(LEG_JOINTS) + len(WHEEL_JOINTS)

# Observation vector layout, in order: (name, size, uniform noise half-width).
# RobotModel.observe() must concatenate the pieces in exactly this order.
OBS_LAYOUT = [
    ("command",       2,                 0.0),   # [v_cmd, w_cmd]: given, not measured
    ("gravity",       3,                 NOISE_GRAVITY),
    ("lin_vel",       3,                 NOISE_LIN_VEL),
    ("ang_vel",       3,                 NOISE_ANG_VEL),
    ("dof_pos",       len(LEG_JOINTS),   NOISE_DOF_POS),
    ("dof_vel",       len(LEG_JOINTS),   NOISE_DOF_VEL),
    ("wheel_vel",     len(WHEEL_JOINTS), NOISE_WHEEL_VEL),
    ("prev_action",   ACTION_DIM,        0.0),
    ("height",        1,                 0.0),
    ("contact_force", len(WHEEL_JOINTS), 0.0),
]
OBS_DIM = sum(size for _, size, _ in OBS_LAYOUT)

# ---------------------------------------------------------------------------
# Reward weights. A weight of 0 disables the term (it is not computed).
# See RobotModel.step_reward for each term's definition.
# ---------------------------------------------------------------------------
REWARD_WEIGHTS = {
    "lin_vel_tracking":  1.0,     # exp(-((v_cmd - v_fwd) / sigma)^2), heading frame
    "yaw_rate_tracking": 0.5,     # exp(-((w_cmd - w_z) / sigma)^2)
    "rise_progress":    20.0,     # max(0, h_t - h_{t-1}) / h_target
    "rise_bonus":       10.0,     # 1 on the step the robot first counts as risen
    "lateral_vel":      -1.0,     # v_lat^2 (wheels shouldn't slide sideways)
    "z_vel":            -0.5,     # v_z^2
    "roll_pitch_rate":  -0.05,    # w_x^2 + w_y^2
    "tilt":             -2.0,     # g_x^2 + g_y^2 of projected gravity
    "height":           -2.0,     # (h - h_target)^2
    "stand_still":      -0.01,    # |wheel vel|^2 + |leg vel|^2 + |q - q_stand|^2
    "action_rate":      -0.01,    # |a_t - a_{t-1}|^2
    "torque":           -0.01,    # |tau / tau_max|^2
    "joint_limit":      -1.0,     # sum max(0, |q| - margin * q_half)
    "self_collision":   -1.0,     # number of contacts between robot parts
}

# When each term applies (default "always"):
#   "risen"     only after the robot has risen from the fold
#   "rising"    only while still folded / getting up
#   "stand_cmd" only when risen and the command is (0, 0)
REWARD_PHASES = {
    "lin_vel_tracking": "risen",
    "yaw_rate_tracking": "risen",
    "rise_progress": "rising",
    "z_vel": "risen",
    "height": "risen",
    "stand_still": "stand_cmd",
}
TRACKING_SIGMA = 0.25            # tracking kernel width (m/s, rad/s)
JOINT_LIMIT_MARGIN = 0.9         # joint_limit penalty starts at this x half-range

# ---------------------------------------------------------------------------
# PPO hyperparameters
# ---------------------------------------------------------------------------
GAMMA = 0.995
LAMBDA = 0.95
CLIP_EPS = 0.2
POLICY_LR = 5e-4
VALUE_LR = 0.001
ENTROPY_COEF = 0.01
EPOCHS = 5
MINIBATCH = 512
ROLLOUT_STEPS = 2048         # transitions per update, summed over environments
N_ENVS = 16                  # environments stepped together (ROLLOUT_STEPS / N_ENVS per env)
MAX_GRAD_NORM = 0.5

# Evaluation / saving
EVAL_SEEDS = (42, 43, 44)    # every scenario runs once per seed
EVAL_EVERY = 10              # evaluate every N iterations

# Evaluation scenarios. Every episode must also survive the full episode.
# "cmd" and "push" are targets, capped at the current curriculum levels (so
# early evaluations test what training has reached). Pass conditions:
#   rise_within    rise from the fold within this many seconds
#   max_speed      mean horizontal speed (m/s) once settled
#   max_mean_tilt  mean tilt (deg) once risen
#   max_v_err      mean |v_cmd - v_fwd| (m/s) once settled
#   max_w_err      mean |w_cmd - w_z| (rad/s) once settled
#   settle_within  after each push, speed drops below settle_speed within (s)
# "Settled" = at least TRACK_SETTLE_S after the command started (rising).
_PUSHES = (5.0, 10.0, 15.0)
EVAL_SCENARIOS = [
    {"name": "rise", "pose": "fold", "cmd": (0.0, 0.0),
     "rise_within": 3.0, "max_speed": 0.05},
    {"name": "rise_drive", "pose": "fold", "cmd": (0.5, 0.0),
     "rise_within": 3.0, "max_v_err": 0.1},
    {"name": "stand", "pose": "stand", "cmd": (0.0, 0.0),
     "max_speed": 0.05, "max_mean_tilt": 5.0},
    {"name": "drive", "pose": "stand", "cmd": (0.5, 0.0), "max_v_err": 0.1},
    {"name": "turn", "pose": "stand", "cmd": (0.0, 0.5), "max_w_err": 0.1},
    {"name": "drive_turn", "pose": "stand", "cmd": (0.5, 0.5),
     "max_v_err": 0.1, "max_w_err": 0.1},
    {"name": "push_stand", "pose": "stand", "cmd": (0.0, 0.0), "push": 1.0,
     "push_times": _PUSHES, "settle_speed": 0.1, "settle_within": 2.0},
    {"name": "push_drive", "pose": "stand", "cmd": (0.5, 0.0), "push": 1.0,
     "push_times": _PUSHES, "max_v_err": 0.2},
]
TRACK_SETTLE_S = 1.0         # tracking is judged from this long after the command starts
SUCCESS_STREAK = 2           # all scenarios must pass this many evaluations in a row,
SUCCESS_MIN_PUSH = 1.0       # ... with pushes trained up to at least this (m/s)
                             # ... and the command ranges at their limits
SAVE_EVERY = 100             # save weights + log snapshot every N iterations

# ---------------------------------------------------------------------------
# Domain randomization
# ---------------------------------------------------------------------------
FRICTION_RANGE = (0.5, 1.25)   # ground sliding friction range
TORSIONAL_FRICTION_RATIO = 0.005
ROLLING_FRICTION_RATIO = 0.0001
BASE_XY_RANGE = 1.0            # base horizontal start offset, +/- (m)
ADDED_MASS_RANGE = (-1.0, 1.0) # payload mass perturbation on base (kg)
# Pushes: sudden horizontal velocity changes, only after the robot has risen.
PUSH_INTERVAL_RANGE = (2.0, 5.0)  # s between pushes, uniform
PUSH_MAX_START = 0.3           # push magnitude ~ U(0, PUSH_MAX) m/s; curriculum start
PUSH_MAX_LIMIT = 1.5           # curriculum ceiling (m/s)
PUSH_MAX_FLOOR = 0.3           # curriculum floor (m/s)
PUSH_CURRICULUM_STEP = 0.1     # m/s per evaluation
PUSH_PASS_RATE = 0.8           # raise PUSH_MAX if push survival >= this
PUSH_FAIL_RATE = 0.5           # lower it if push survival < this
PUSH_YAW_KICK = 0.2            # random yaw-rate kick with each push, +/- rad/s

# Harder starting states, switched on once PUSH_MAX reaches HARD_START_PUSH
HARD_START_PUSH = 1.0
HARD_START_POSE_PROBS = {"fold": 0.3, "mid": 0.1, "stand": 0.6}  # mid: between fold and stand
FOLD_TILT_MAX_DEG = 5.0        # random initial body tilt for fold / mid starts
STAND_TILT_MAX_DEG = 10.0      # ... and for stand starts
STAND_VEL_MAX = 0.5            # random initial horizontal base speed for stand starts (m/s)

# Stepping metric: a wheel counts as having stepped when it stays off the
# ground (normalized force < CONTACT_FORCE_THRESHOLD) for at least this long.
STEP_MIN_AIR_TIME = 0.05       # s
