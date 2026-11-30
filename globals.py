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

# Success criterion (checked on every eval episode)
SUCCESS_MAX_TILT_DEG = 15.0
SUCCESS_MAX_DRIFT = 1.0      # horizontal distance from start position (m)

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

# Gait reference (foot phase / swing height reward terms)
GAIT_PERIOD = 0.5            # gait period T (s)
MAX_FOOT_HEIGHT = 0.15       # peak swing height h_max (m)
CONTACT_FORCE_THRESHOLD = 0.05  # wheel "in contact" if normalized force >= this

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
    "lin_vel_tracking":  7.5,     # exp(-4 |v_cmd - v_xy|^2)
    "yaw_rate_tracking": 4.0,     # exp(-4 (wz_cmd - wz)^2)
    "z_vel":            -0.5,     # vz^2
    "roll_pitch_rate":  -0.06,    # wx^2 + wy^2
    "tilt":             -6.0,     # gx^2 + gy^2 of projected gravity
    "height":           -10.0,    # |h_target - h|
    "joint_acc":        -2.5e-7,  # sum(qacc_legs^2)
    "action_rate":      -0.01,    # sum((a - a_prev)^2)
    "torque":           -2.5e-5,  # sum(ctrl^2)
    "foot_height":      -6.0,     # sum((h_feet - h_target_feet)^2)
    "foot_phase":        2.5,     # sum_i (+1 if C_i == S_i else -1)
    "self_collision":   -1.0,     # number of contacts between robot parts
    # Disabled terms for a stationary wheeled biped
    "stand_position":    0.0,     # exp(-10 |p_xy - p_target|^2)
    "hip_roll_sym":      0.0,     # (q_lhr + q_rhr)^2
    "hip_pitch_sym":     0.0,     # (q_lhp - q_rhp)^2
    "knee_sym":          0.0,     # (q_lk - q_rk)^2
    "wheel_sym":         0.0,     # (w_l - w_r)^2
    "com_support":       0.0,     # |com - support|^2 before - after
}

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
EVAL_SEEDS = (42,)
EVAL_POSES = ("fold", "stand")  # every seed is evaluated from each pose
EVAL_EVERY = 10              # evaluate every N iterations
SAVE_EVERY = 100             # save weights + log snapshot every N iterations

# ---------------------------------------------------------------------------
# Domain randomization
# ---------------------------------------------------------------------------
FRICTION_RANGE = (0.5, 1.25)   # ground sliding friction range
TORSIONAL_FRICTION_RATIO = 0.005
ROLLING_FRICTION_RATIO = 0.0001
BASE_XY_RANGE = 1.0            # base horizontal start offset, +/- (m)
ADDED_MASS_RANGE = (-1.0, 1.0) # payload mass perturbation on base (kg)
PUSH_INTERVAL = 15.0           # random horizontal push every N seconds
PUSH_VEL = 0.5                 # push velocity magnitude (m/s)
