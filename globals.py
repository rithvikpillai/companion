import numpy as np

LOG_BUFFER = []        # accumulates all log lines for the current run
RUN_DIR = None         # timestamped run directory under weights/
SAVE_EVERY = 100        # save weights + logs every N iterations

# ---------------------------------------------------------------------------
# Task definition
# ---------------------------------------------------------------------------
SCENE_PATH = "scene.xml"

# Initialization Criteria
START_HEIGHT = 0.65          # initial base robot height
CROUCH_HIP_PITCH = 0.70       # initial hip pitch (both legs)
CROUCH_KNEE = -1.5           # initial knee angle (both legs)

# Termination Criteria
FALL_HEIGHT = 0.30          # reset if fall
MAX_TILT_DEG = 60.0            # reset if tilt too much
MAX_ABS_X = 0.5              # reset if drift
EPISODE_SECONDS = 20            # success if survive for 60 seconds
FALL_PENALTY = 20.0         # terminal reward penalty for falling over (significant relative to episode returns)

# Robot Targets
TARGET_HEIGHT = 0.71        # target base height (matches scene.xml base pos)

# Robot Set Up
LEG_JOINTS = [
    "left_hip_roll", "left_hip_pitch", "left_knee",
    "right_hip_roll", "right_hip_pitch", "right_knee",
]
WHEEL_JOINTS = ["left_wheel", "right_wheel"]
JOINT_CENTERS = np.array([0.0, CROUCH_HIP_PITCH, CROUCH_KNEE, 0.0, CROUCH_HIP_PITCH, CROUCH_KNEE], dtype=np.float64)
JOINT_HALF_RANGES = np.array([0.6, 1.2, 1.0, 0.6, 1.2, 1.0], dtype=np.float64)
LEG_KP = 40.0
LEG_KD = 2.0
LEG_TORQUE_LIMIT = 30.0
WHEEL_TORQUE = 30
EVAL_JOINT_NOISE = 0.05
EVAL_VEL_NOISE = 0.2

# Network Sizes
ACTION_DIM = 8
OBS_DIM = 34

# PPO hyperparameters.
GAMMA = 0.995
LAMBDA = 0.95
CLIP_EPS = 0.2
POLICY_LR = 5e-4
VALUE_LR = 0.001
ENTROPY_COEF = 0.01
EPOCHS = 5
MINIBATCH = 512
ROLLOUT_STEPS = 2048
MAX_GRAD_NORM = 0.5
EVAL_SEEDS = (42, )
EVAL_EVERY = 10
LOG_EVERY = 1          # print the concise debug line every N rollout iterations

# Domain Randomization
FRICTION_RANGE = (0.5, 1.25)           # ground friction coefficient range
BASE_XY_RANGE = 1.0                    # base horizontal position offset range (±m)
ADDED_MASS_RANGE = (-1.0, 1.0)         # payload mass perturbation (kg)
PUSH_INTERVAL = 15.0                   # random horizontal push every N seconds
PUSH_VEL = 0.5                         # push velocity magnitude (m/s)

# Observation Noise (from parameters.md)
NOISE_DOF_POS = 0.01                   # joint position sensing noise (rad)
NOISE_DOF_VEL = 1.5                    # joint velocity sensing noise (rad/s)
NOISE_LIN_VEL = 0.1                    # base linear velocity noise (m/s)
NOISE_ANG_VEL = 0.2                    # base angular velocity noise (rad/s)
NOISE_GRAVITY = 0.05                   # gravity vector noise (m/s^2)

# Termination
CONTACT_TERMINATION = True             # terminate on body contact (not wheels)