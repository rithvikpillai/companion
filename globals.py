"""Static configuration for the wheeled-biped PPO trainer.

Constants only: nothing in this module is mutated at runtime. Per-run state
(run directory, log lines) lives in `functions.RunLogger`.

The robot is controlled by several policies, each trained on its own and
chained at stable transition points (see POLICIES at the end of the file):

    fold --[rise-stand]--> stand transition --[stand-drive-turn]--> driving
"""

# ---------------------------------------------------------------------------
# Task definition
# ---------------------------------------------------------------------------
SCENE_PATH = "scene.xml"
WEIGHTS_DIR = "weights"          # runs go to WEIGHTS_DIR/<policy>/run_<time>/

import math

# Reset poses: per-leg (hip_pitch, hip_roll, hip_yaw, knee) in rad, applied
# to both legs (LEG_JOINTS order). All joint ranges are symmetric about 0, and
# 0 = straight leg. In the fold each thigh points forward (hip pitch -90 deg)
# and the shin (outside the thigh) folds back under it, so the robot sits on
# its wheels, which rest against the hip roll motors (internal contact). The
# torso is ~0.17 m off the floor; nothing else touches it.
FOLD_POSE = (-math.pi / 2, 0.0, 0.0, 2.7)   # sitting fold
# Nominal stance; the target height is derived from it. Hip pitch is solved so
# the COM sits over the wheel axle with the torso upright (with -0.5 it was
# 2.9 cm ahead, so balancing needed a ~7-11 deg lean and the stand scenario's
# 5 deg tilt limit could never pass).
STAND_POSE = (-0.572, 0.0, 0.0, 1.0)
# Training reset mixes are set per curriculum stage (CMD_STAGES "poses").
# "mid" starts are partway from stand to fold, as deep as the rise curriculum
# allows: depth 0 = stand, 1 = full fold. The depth grows as training episodes
# from mid starts rise; evaluation always starts from the full fold.
RISE_DEPTH_START = 0.2
RISE_DEPTH_STEP = 0.1          # per evaluation
RISE_DEPTH_FLOOR = 0.2
RISE_DEPTH_PASS_RATE = 0.8     # deepen if this fraction of mid starts rose
RISE_DEPTH_FAIL_RATE = 0.4     # back off if below this
RISE_DEPTH_MIN_EPISODES = 10   # need this many mid-start episodes to decide
START_CLEARANCE = 0.002        # lowest robot part starts this far above the floor (m)

# Rising from the fold: body/floor contact is allowed until the body has been
# off the floor for RISE_LIFTOFF_HOLD seconds; not rising by RISE_TIMEOUT ends
# the episode.
RISE_LIFTOFF_HOLD = 0.2        # s the risen conditions must hold continuously
RISE_TIMEOUT = 5.0             # s
RISE_MIN_HEIGHT_FRAC = 0.7     # risen needs base height >= this x target height
RISE_MAX_TILT_DEG = 30.0       # ... and tilt below this, with both wheels down
RISE_MAX_VZ = 0.2              # m/s: a steady rise (fold -> stand, ~0.4 m, in ~2 s). rise_progress
                               # pays at most this rate, rise_vz penalizes faster
RISE_DURATION_S = 2.0          # from a fold or mid start, each leg joint target moves at
RISE_MIN_RATE = 0.3            # most |stand - fold| / RISE_DURATION_S rad/s (at least
                               # RISE_MIN_RATE) until risen and caught up with the policy's
                               # targets: hip and knee unfold together, in ~2 s. (One rate
                               # for all joints finished the hip first, pitching the body
                               # 35 deg forward; the rise_vz penalty alone didn't slow the
                               # 0.55 s burst.)
RISE_FALL_TILT_DEG = 60.0      # tipping past this before rising is a crash (the
                               # fold rests on its knees at ~33 deg)

# Reset noise applied to training episodes
TRAIN_JOINT_NOISE = 0.05     # uniform +/- on leg joint angles (rad); = eval, so the
TRAIN_VEL_NOISE = 0.2        # gaussian std on all qvel     ... policy trains on what it's judged on

# Reset noise applied to evaluation episodes
EVAL_JOINT_NOISE = 0.05
EVAL_VEL_NOISE = 0.2

# Episode
EPISODE_SECONDS = 20         # default episode time limit (s); POLICIES can override it
# Terminal penalties are in return units: per-step rewards are weight * control_dt
# (see REWARD_WEIGHTS), so a full second of perfect tracking earns ~sum(weights).
FALL_PENALTY = 2.0           # terminal penalty for a crash (contact, tilt, height, drift)
RISE_TIMEOUT_PENALTY = 0.5   # terminal penalty for not rising in time: less than a
                             # crash, so crashing early is never the cheaper way out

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
# Kinematic chain per leg: hip pitch (in the torso cylinder) ->
# hip roll -> hip yaw -> knee -> wheel. The model is generated by
# tools/generate_model.py.
LEG_JOINTS = [
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee",
]
WHEEL_JOINTS = ["left_wheel", "right_wheel"]
WHEEL_GEOMS = ["left_wheel_geom", "right_wheel_geom"]
WHEEL_BODIES = ["left_wheel", "right_wheel"]
# Floor contact by these bodies ends the episode (BODY_FLOOR_BODIES only once
# the robot has risen from the fold; LEG_FLOOR_BODIES always).
# The hip roll motors (on the hip pitch links) sit beside the torso, just above
# the floor in the fold, so they count as body.
BODY_FLOOR_BODIES = ["base", "left_hip_pitch_link", "right_hip_pitch_link"]
LEG_FLOOR_BODIES = ["left_hip_roll_link", "left_thigh", "left_shin",
                    "right_hip_roll_link", "right_thigh", "right_shin"]
# ... except these, which count as body until risen: the fold tips forward
# onto the knees (thighs) and rests there, on wheels + knees, and the shins can
# brush the floor while unfolding (ending the episode on that made full-fold
# rises flip between 10/15 and 0/15 passes).
FOLD_FLOOR_BODIES = ["left_thigh", "right_thigh", "left_shin", "right_shin"]

# Leg action a in [-1, 1] is a residual around STAND_POSE:
#   target = clip(STAND_POSE + a * LEG_ACTION_SCALE, joint range)
# so a = 0 holds the nominal stance, and exploration noise moves the joints by
# fractions of a radian rather than across their whole range. Per leg joint,
# (hip_pitch, hip_roll, hip_yaw, knee) in rad; applied to both legs.
# Hip pitch and knee reach the fold (deltas ~1.0 and ~1.7 rad from stand);
# hip yaw reaches +-94 deg, so the wheels can be steered sideways for lateral
# driving. Hip roll gets only +-0.1 rad: at +-0.25 the policy rolled both hips
# inward while driving, hitting the hip yaw motors on the torso and falling.
LEG_ACTION_SCALE = (1.1, 0.1, 1.65, 1.8)   # default; POLICIES can override it
LEG_KP = 40.0
LEG_KD = 2.0
# Torque limits are read from each actuator's ctrlrange in scene.xml.

# Control: the policy acts every DECIMATION physics steps (2.5 ms each, set in
# tools/generate_model.py), so it runs at 1 / (0.0025 * 4) = 100 Hz. Joint
# targets are held; PD torques are recomputed every physics step.
DECIMATION = 4

CONTACT_FORCE_THRESHOLD = 0.05  # wheel "in contact" if normalized force >= this

# ---------------------------------------------------------------------------
# Commands: (vx, vy, w) = forward and lateral speed (m/s, heading frame, +y =
# left) and yaw rate (rad/s), held at 0 until the robot has risen, then
# resampled every CMD_RESAMPLE_SECONDS.
# ---------------------------------------------------------------------------
CMD_SETTLE_S = 1.0               # after a rise (risen and the leg rate limit released),
                                 # the command stays 0 this long before driving starts:
                                 # sampled right at "risen", the policy learned to
                                 # accelerate while still coming up, and fell
CMD_RESAMPLE_SECONDS = 10.0      # a new command is drawn this often
# Kinds: stand (0), straight (vx), lateral (vy), turn (w), combined (all three)
CMD_TYPE_PROBS = {"stand": 0.2, "straight": 0.2, "lateral": 0.15, "turn": 0.1,
                  "combined": 0.35}
CMD_V_MAX_START = 0.3            # curriculum start ranges, +/-
CMD_VY_MAX_START = 0.3
CMD_W_MAX_START = 0.3
CMD_V_MAX_LIMIT = 3.0            # curriculum end ranges (forward capped at 3 m/s for now:
                                 # no run held more than ~1.8; raise toward 10 later)
CMD_VY_MAX_LIMIT = 3.0
CMD_W_MAX_LIMIT = 4.0
CMD_STEPS = {"v": 0.5, "vy": 0.25, "w": 0.25}   # range change per evaluation

# Curriculum stages are set per policy (POLICIES "stages", run by
# train.CommandCurriculum). Each stage sets the training reset mix ("poses"),
# command mix ("types", over the CMD_TYPE_PROBS kinds), whether random pushes
# and hard starts are on, and the evaluation scenarios that must pass
# ("scenarios", None = all of the policy's; "monitor" ones are run and logged
# but don't gate). "grow" is what the stage widens:
#   - "v" / "vy" / "w": a command range. It starts at CMD_*_MAX_START; ranges
#     grown by earlier stages stay at their limits, ranges not grown yet are 0.
#     It widens by CMD_STEPS after each evaluation in which all the stage's
#     scenarios pass, and narrows after CMD_NARROW_AFTER failures in a row
#     (never below the start);
#   - "rise": the depth of mid starts (RiseCurriculum), up to the full fold;
#   - "push": the push strength (PushCurriculum), up to SUCCESS_MIN_PUSH;
#   - once it is at its limit (None = nothing to grow), the next stage starts
#     after CMD_STAGE_STREAK passing evaluations in a row.
CMD_STAGE_STREAK = 2             # passes in a row at a stage's limit to move on
CMD_NARROW_AFTER = 3             # failures in a row that narrow a command range (at 2,
                                 # drive flip-flopped between +-0.3 and +-0.8 m/s)

# ---------------------------------------------------------------------------
# Observation noise: uniform half-widths, added in training only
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
# Hidden layer widths (tanh). At 64x64 one policy couldn't hold rising,
# standing and driving at once: training any one of them wore the others down.
POLICY_HIDDEN = (256, 128)
VALUE_HIDDEN = (256, 128)
ACTION_DIM = len(LEG_JOINTS) + len(WHEEL_JOINTS)

# Observation vector layout, in order: (name, size, uniform noise half-width).
# RobotModel.observe() must concatenate the pieces in exactly this order.
OBS_LAYOUT = [
    ("command",       3,                 0.0),   # [vx_cmd, vy_cmd, w_cmd]: given, not measured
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
# See RobotModel.step_reward for each term's definition. Rate terms are
# multiplied by control_dt, so their weights are per second and returns stay
# O(10) whatever the control rate (an unnormalized critic can't fit O(1000)).
# STEP_FREE_TERMS (potential differences, one-off events) are not scaled and
# are added after the clip, so their weights are in return units.
# Noise-driven penalties (joint_acc, torque_limit, lin_vel_smooth) are off or
# small for now: under exploration noise they made every step alive cost more
# than falling. Bring them back once the robot stands.
# ---------------------------------------------------------------------------
ONLY_POSITIVE_REWARDS = True     # clip the rate terms' sum at >= 0 each step, so
                                 # staying alive never costs reward
STEP_FREE_TERMS = frozenset({"com_support", "rise_progress", "rise_bonus", "handoff_bonus"})
# Defaults for every policy; POLICIES "reward_weights" override single terms.
REWARD_WEIGHTS = {
    "lin_vel_tracking":  7.5,     # exp(-|v_cmd_xy - v_xy|^2 / sigma^2), heading frame
    "ang_vel_tracking":  4.0,     # exp(-(w_cmd - w_z)^2 / sigma^2), same kernel
    "lin_vel_coarse":    2.5,     # exp(-|v_cmd_xy - v_xy|^2 / TRACKING_COARSE^2): the narrow
    "ang_vel_coarse":    1.5,     # kernel pays ~0 beyond ~0.5 m/s off, so after a widen
                                  # there was no gradient toward the new top speed
    "z_vel":            -0.5,     # v_z^2
    "ang_vel_xy":       -0.06,    # w_x^2 + w_y^2 (base frame)
    "orientation":     -20.0,     # g_x^2 + g_y^2 of projected gravity, always: driving
                                  # needs some lean (at -80 it wouldn't lean to accelerate)
    "stand_upright":   -60.0,     # the same with a zero command, so standing gets -80 in
                                  # all (-20 let it stand 7-10 deg tilted)
    "base_height":     -10.0,     # |h_target - h|
    "joint_acc":        -5e-5,    # min(sum qdd^2 over leg joints, JOINT_ACC_CAP), once
                                  # risen; ramped by REWARD_CURRICULUM (the standing
                                  # hip yaw swing is ~1e4, so -0.1/s at first, -0.5/s
                                  # at the end)
    "action_rate":      -0.1,     # |a_t - a_{t-1}|^2 (-0.01 let knee targets jitter,
                                  # bouncing the wheels off the floor)
    "joint_torque":     -2.5e-5,  # sum tau^2 (N m), legs + wheels
    "collision":       -30.0,     # contacts between robot parts (max over substeps)
    "torque_limit":     -0.01,    # sum max(|tau_pd| - tau_max, 0), PD torque before clipping
    "lin_vel_smooth":    0,       # |a_xy,t - a_xy,t-1|, a = base horizontal acceleration (was -0.05)
    "survival":          1.0,     # 1 per second alive (control_dt per step)
    "rise_vz":         -20.0,     # max(0, |v_z| - RISE_MAX_VZ)^2 while rising (it jumped
                                  # up at 2.2 m/s and tipped over in the air)
    "stand_still":      -5.0,     # |v_xy| (linear) with a zero command. Squared (-2 v^2)
                                  # it cost only 0.005/s at 0.05 m/s, so standing crept at
                                  # 0.05-0.065 m/s against the 0.05 pass limit; linear it
                                  # costs 0.25/s there, with the same pull at any speed
    "wheel_symmetry":    0,     # (w_left - w_right)^2, wheel speeds (rad/s)
    "com_support":       2.0,     # e_before^2 - e_after^2, e = horizontal COM distance
                                  # from the support line between the wheel contacts
    "rise_progress":    20.0,     # height gained while rising / h_target, counting height
                                  # only up to h_target and at most RISE_MAX_VZ; refunded
                                  # if the episode ends before rising (jumping up and
                                  # tipping over at the top used to keep it)
    "rise_bonus":       10.0,     # 1 on the step the robot first counts as risen
    "stand_pose":        0.0,     # exp(-e^2 / STAND_POSE_KERNEL), e^2 = mean over leg joints of
                                  # ((q - q_stand) / TRANSITION_JOINT_TOL)^2, with a zero
                                  # command: pulls the stance into the stand transition (set
                                  # per policy). A bounded reward, not a penalty: as an
                                  # unbounded penalty (-5 e^2) it reached -40/s, more than all
                                  # the positive terms, so the >= 0 clip zeroed every step once
                                  # risen. Standing still was then worth nothing (the robot
                                  # drove off at 5-9 m/s), and staying folded paid more than
                                  # rising (it learned to sit until the rise timeout).
    "handoff_bonus":     0.0,     # 1 on the step the robot first reaches the stand
                                  # transition after rising from a fold / mid start
}

# When each term applies (default "always"):
#   "risen"     only after the robot has risen from the fold
#   "rising"    only while still folded / getting up
#   "stand_cmd" only when risen and the command is 0
#   "zero_cmd"  whenever the command is 0 (rising included)
# Tracking applies while rising too: the command is 0 then, so it rewards
# staying upright and still (falling over earns nothing after the clip).
# Collisions are allowed in the fold (the wheels rest on the hip roll motors).
REWARD_PHASES = {
    "collision": "risen",
    "rise_progress": "rising",
    "rise_vz": "rising",
    "joint_acc": "risen",        # rising from the fold is explosive by nature
    "stand_still": "stand_cmd",
    "stand_upright": "zero_cmd",  # rising too (the rise needs it to stay upright)
    "stand_pose": "stand_cmd",
}
# Terms whose weight grows with the curriculum: (scale at the first stage,
# scale at the last), linear in the stage index; set per policy (POLICIES
# "reward_curriculum"). joint_acc starts low so hip yaw can still help balance
# early on, and damps that motion by the end.
JOINT_ACC_CAP = 3e4              # per-step cap on the joint_acc term: impacts (falls,
                                 # pushes) spike it far above any steady motion
TRACKING_SCALE = 16.0            # tracking kernel exp(-TRACKING_SCALE * err^2), i.e. a
                                 # 0.25 m/s (rad/s) width. At 4.0 a 0.15 m/s error still
                                 # earned 91% of the reward, against a 0.1 pass limit.
STAND_POSE_KERNEL = 4.0          # stand_pose: 0.78 at the transition's joint tolerances,
                                 # 0.37 at twice them, 0.1 at three times (still a pull)
TRACKING_COARSE = 1.0            # m/s (rad/s): width of the coarse tracking kernels
TRACKING_REL = 0.05              # ... widened at speed: sigma^2 = 1/TRACKING_SCALE
                                 # + (TRACKING_REL * |cmd|)^2

# ---------------------------------------------------------------------------
# PPO hyperparameters
# ---------------------------------------------------------------------------
# At 100 Hz: discount horizon 1 / (1 - GAMMA) = 1 s, GAE horizon ~0.2 s.
GAMMA = 0.99
LAMBDA = 0.95
CLIP_EPS = 0.2
# Action std follows a fixed schedule (not learned), restarted at each
# curriculum stage (a resumed run starts at the floor): linear from the first to the second value
# over the third (iterations), then held. Learned, PPO pushed it to its cap and
# the policy learned to balance only with noise; decayed once to 0.05 for the
# whole run, later stages had too little exploration to learn driving.
# With a floor of 0.15 (and 0.08 before it) the drive stage collapsed back to
# +-0.3 m/s as the std decayed: run_dec3_10.59am progressed to 1.8 m/s at std
# 0.25 and regressed from 400 iterations on, as the std fell to 0.15.
STD_SCHEDULE = (0.3, 0.25, 300)
TARGET_KL = 0.02             # stop an update's policy epochs once the policy moved this far
POLICY_LR = 2e-4             # 5e-4 swung the policy between standing and falling
VALUE_LR = 0.001
ENTROPY_COEF = 0.0           # the std is scheduled, not learned (when it was learned,
                             # any bonus held it at the cap)
SYMMETRY_COEF = 0.5          # weight of the left-right mirror loss on the policy mean
EPOCHS = 5
MINIBATCH = 2048
ROLLOUT_STEPS = 8192         # transitions per update, summed over environments (4096
                             # let a few bad episodes swing the whole policy)
                             # (256 steps = 2.56 s per environment at 100 Hz)
OBS_CLIP = 5.0               # normalized observations are clipped to +/- this
# Blocks normalized by a fixed scale (mean 0) instead of running statistics.
# Commands need this: in the stand stage they are always 0, so a running std
# collapses to ~0 and the first drive/turn commands would all clip to +/-5.
# The command is observed as symlog(c) = sign(c) * log(1 + |c| / CMD_OBS_SYMLOG),
# so low speeds stay distinct while 10 m/s still fits (0.3 -> 0.47, 1 -> 1.10,
# 10 -> 3.04 m/s). Divided by the limits instead, a 0.3 m/s command was 0.03:
# the policy couldn't tell it from 0 and never learned to drive.
CMD_OBS_SYMLOG = 0.5
OBS_FIXED_SCALE = {"command": (1.0, 1.0, 1.0)}
N_ENVS = 32                  # environments stepped together (ROLLOUT_STEPS / N_ENVS per env)
MAX_GRAD_NORM = 0.5

# Evaluation / saving
EVAL_SEEDS = (42, 43, 44)    # every scenario runs once per seed (POLICIES can override)
EVAL_EVERY = 10              # evaluate every N iterations

# Evaluation scenarios, shared by all policies: each policy lists the ones it
# is judged on (POLICIES "scenarios"). Every episode must also survive the
# full episode.
# "cmd" (vx, vy, w) and "push" are targets, capped at the current curriculum
# levels (so early evaluations test what training has reached). Command
# targets are the range limits, so after the cap each evaluation tests the
# edge of the range currently being trained. Each stage runs only its own
# scenarios (POLICIES "stages"). "handoff" starts are sampled anywhere in the
# stand transition (see below), where the rise-stand policy hands over.
# Pass conditions:
#   rise_within    rise from the fold within this many seconds
#   transition_within  reach (and hold) the stand transition within this many s
#   max_speed      mean horizontal speed (m/s) once settled
#   max_mean_tilt  mean tilt (deg) once risen
#   max_v_err      mean |v_cmd_xy - v_xy| (m/s) once settled, relaxed to
#                  EVAL_V_ERR_REL * |v_cmd| at speed
#   max_w_err      mean |w_cmd - w_z| (rad/s) once settled, relaxed likewise
#   settle_within  after each push, speed drops below settle_speed within (s)
# "Settled" = at least TRACK_SETTLE_S after the command started (rising).
_PUSHES = (5.0, 10.0, 15.0)
_V, _VY, _W = CMD_V_MAX_LIMIT, CMD_VY_MAX_LIMIT, CMD_W_MAX_LIMIT
EVAL_SCENARIOS = [
    # rise-stand: from the full fold, rise, then reach the stand transition (the
    # handoff to stand-drive-turn) and keep standing still
    {"name": "rise", "pose": "fold", "cmd": (0.0, 0.0, 0.0),
     "rise_within": 4.0, "transition_within": 5.0, "max_speed": 0.05},
    # stand-drive-turn: from anywhere in the stand transition
    {"name": "stand", "pose": "handoff", "cmd": (0.0, 0.0, 0.0),
     "max_speed": 0.05, "max_mean_tilt": 5.0},
    # max_w_err: driving straight must stay straight (without it, drive passed
    # while yawing at 0.2-0.4 rad/s)
    {"name": "drive", "pose": "handoff", "cmd": (_V, 0.0, 0.0), "max_v_err": 0.15,
     "max_w_err": 0.15},
    {"name": "strafe", "pose": "handoff", "cmd": (0.0, _VY, 0.0), "max_v_err": 0.1},
    {"name": "turn", "pose": "handoff", "cmd": (0.0, 0.0, _W), "max_w_err": 0.1},
    {"name": "drive_turn", "pose": "handoff", "cmd": (_V, 0.0, _W),
     "max_v_err": 0.1, "max_w_err": 0.1},
    {"name": "omni", "pose": "handoff", "cmd": (_V, _VY, _W),
     "max_v_err": 0.15, "max_w_err": 0.15},
    # Pushes: not used by any policy yet (a later stage or policy)
    {"name": "push_stand", "pose": "stand", "cmd": (0.0, 0.0, 0.0), "push": 1.5,
     "push_times": _PUSHES, "settle_speed": 0.1, "settle_within": 2.0},
    {"name": "push_drive", "pose": "stand", "cmd": (2.0, 0.0, 0.0), "push": 1.5,
     "push_times": _PUSHES, "max_v_err": 0.2},
]
EVAL_V_ERR_REL = 0.05
TRACK_SETTLE_S = 1.0         # tracking is judged from this long after the command starts
SUCCESS_STREAK = 2           # all scenarios must pass this many evaluations in a row,
SUCCESS_MIN_PUSH = 1.5       # ... with pushes trained up to at least this (m/s)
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
# Random pushes are switched on by the curriculum (CMD_STAGES "pushes").
PUSH_INTERVAL_RANGE = (2.0, 5.0)  # s between pushes, uniform
PUSH_MAX_START = 0.3           # push magnitude ~ U(0, PUSH_MAX) m/s; curriculum start
PUSH_MAX_LIMIT = 2.5           # curriculum ceiling (m/s)
PUSH_MAX_FLOOR = 0.3           # curriculum floor (m/s)
PUSH_CURRICULUM_STEP = 0.1     # m/s per evaluation
PUSH_PASS_RATE = 0.8           # raise PUSH_MAX if push survival >= this
PUSH_FAIL_RATE = 0.5           # lower it if push survival < this
PUSH_YAW_KICK = 0.2            # random yaw-rate kick with each push, +/- rad/s

# Harder starting states, switched on by the curriculum (CMD_STAGES
# "hard_starts") once PUSH_MAX reaches HARD_START_PUSH
HARD_START_PUSH = 1.0
HARD_START_POSE_PROBS = {"mid": 0.4, "stand": 0.6}
FOLD_TILT_MAX_DEG = 5.0        # random initial body tilt for fold / mid starts
STAND_TILT_MAX_DEG = 10.0      # ... and for stand starts
STAND_VEL_MAX = 0.5            # random initial horizontal base speed for stand starts (m/s)

# Stepping metric: a wheel counts as having stepped when it stays off the
# ground (normalized force < CONTACT_FORCE_THRESHOLD) for at least this long.
STEP_MIN_AIR_TIME = 0.05       # s

# ---------------------------------------------------------------------------
# Stand transition: the stable state where rise-stand hands over to
# stand-drive-turn
# ---------------------------------------------------------------------------
# A box in state space that both policies agree on. rise-stand is trained and
# judged on reaching it (and holding it for TRANSITION_HOLD_S); stand-drive-turn
# is trained and judged from "handoff" starts sampled anywhere inside it. So
# the handoff works by construction, without training the policies together.
# The robot is at the transition when, all at once:
#   - it has risen, both wheels are down, nothing else touches the floor, and
#     the rise rate limit is released (the policy has full control);
#   - tilt <= TRANSITION_MAX_TILT_DEG;
#   - horizontal speed <= TRANSITION_MAX_SPEED, |yaw rate| <= TRANSITION_MAX_YAW_RATE,
#     |roll / pitch rate| <= TRANSITION_MAX_TILT_RATE;
#   - every leg joint is within TRANSITION_JOINT_TOL of STAND_POSE and moving
#     slower than TRANSITION_MAX_JOINT_VEL.
TRANSITION_HOLD_S = 0.5          # s the conditions must hold continuously
TRANSITION_MAX_TILT_DEG = 5.0
TRANSITION_MAX_SPEED = 0.1       # m/s
TRANSITION_MAX_YAW_RATE = 0.2    # rad/s
TRANSITION_MAX_TILT_RATE = 0.3   # rad/s, |(w_x, w_y)| in the base frame
TRANSITION_JOINT_TOL = (0.15, 0.05, 0.1, 0.15)   # rad per leg joint (hip pitch, roll,
                                                 # yaw, knee) around STAND_POSE
TRANSITION_MAX_JOINT_VEL = 1.0   # rad/s, every leg joint
# Handoff starts (stand-drive-turn training and evaluation) sample every
# quantity above uniformly within its limit. The joint offset is shared by
# both legs plus a per-leg part of up to this fraction of the tolerance (a
# large left/right difference would leave one wheel in the air), and the tilt
# is pitch only (a roll would lift a wheel).
HANDOFF_JOINT_ASYM = 0.25

# ---------------------------------------------------------------------------
# Policies, in chain order. Each is trained on its own:
#   python train.py --policy <name>
# Per policy:
#   stages             curriculum stages (CMD_STAGES format above)
#   scenarios          EVAL_SCENARIOS names it is judged on
#   episode_seconds    episode time limit
#   leg_action_scale   leg action -> joint target scale (see LEG_ACTION_SCALE)
#   reward_weights     overrides of single REWARD_WEIGHTS terms
#   reward_curriculum  REWARD_CURRICULUM-style weight ramps over its stages
#   eval_seeds         seeds every scenario runs with
# ---------------------------------------------------------------------------
POLICIES = {
    # Rise from the fold and stand still in the stand transition. Mid starts
    # deepen to the full fold (RiseCurriculum); stand starts teach balancing.
    "rise-stand": {
        "stages": [
            {"name": "rise", "grow": "rise", "poses": {"mid": 0.6, "stand": 0.4},
             "types": {"stand": 1.0}, "scenarios": ("rise",)},
            {"name": "hold", "grow": None, "poses": {"mid": 0.8, "stand": 0.2},
             "types": {"stand": 1.0}, "scenarios": ("rise",)},
        ],
        "scenarios": ("rise",),
        # Rise (~1.5-2 s) + reaching the transition + several seconds standing
        "episode_seconds": 10.0,
        # Hip yaw only +-0.3 rad: rising and standing don't steer, and the full
        # +-1.65 made exploration swing the wheels by ~0.5 rad
        "leg_action_scale": (1.1, 0.1, 0.3, 1.8),
        "reward_weights": {"stand_pose": 4.0, "handoff_bonus": 10.0},
        "reward_curriculum": {"joint_acc": (0.2, 0.36)},
        "eval_seeds": (42, 43, 44, 45, 46, 47),   # one cheap scenario: more seeds
    },
    # From anywhere in the stand transition: stand, drive forward / backward,
    # strafe, turn and combine them, following (vx, vy, w).
    "stand-drive-turn": {
        "stages": [
            {"name": "stand", "grow": None, "poses": {"handoff": 1.0},
             "types": {"stand": 1.0}, "scenarios": ("stand",)},
            {"name": "drive", "grow": "v", "poses": {"handoff": 1.0},
             "types": {"stand": 0.25, "straight": 0.75},
             "scenarios": ("stand", "drive")},
            {"name": "lateral", "grow": "vy", "poses": {"handoff": 1.0},
             "types": {"stand": 0.2, "straight": 0.3, "lateral": 0.5},
             "scenarios": ("stand", "drive", "strafe")},
            {"name": "turn", "grow": "w", "poses": {"handoff": 1.0},
             "types": CMD_TYPE_PROBS, "scenarios": None},
        ],
        "scenarios": ("stand", "drive", "strafe", "turn", "drive_turn", "omni"),
        "episode_seconds": 20.0,
        "leg_action_scale": LEG_ACTION_SCALE,
        # stand_pose lighter than in rise-stand: with a zero command it brings
        # the stance back toward the transition without fighting the balance
        "reward_weights": {"stand_pose": 1.5},
        "reward_curriculum": {"joint_acc": (0.36, 1.0)},
        "eval_seeds": EVAL_SEEDS,
    },
}
POLICY_ORDER = tuple(POLICIES)   # chain order
