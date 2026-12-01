# Implementation Plan: One Policy for Rise, Stand, Drive and Push Recovery

**Goal:** one command-conditioned PPO policy that, on flat ground:
1. rises from the **folded transport pose**, in which the body and both wheels rest on the floor;
2. stands still when commanded $(v, \omega) = (0, 0)$;
3. drives and turns to follow non-zero $(v, \omega)$ commands;
4. steps to recover from pushes too large to absorb by rolling.

**Out of scope for now:** rough terrain, getting up after a full fall, GPU simulation.

**Status:** Steps 0–5 are implemented on branch `one-policy`. The legs have since been redesigned to the humanoid-style 4-joint layout (README §1); 62 unit tests pass.

| Step | Commit |
|---|---|
| Step 0 | `fa05800`, `219007d`, `d3a1ed9` |
| Step 1 | `a9eceb3` |
| Step 2 | `bca13e0` |
| Step 3 | `038565f` |
| Step 4 | `93aa525` |
| Step 5 | `e09648a` |

**Not done:**
- The multi-process environments from §2.1 (the optional second version).
- The training exit checks. A 400-iteration run (about 820k steps) doesn't rise or balance yet: from the fold, the policy ends episodes early on purpose, because that costs the same −20 as the rise timeout. See README §5–6. **Next:** rebalance the termination penalties, add a reward for staying alive after rising, and run a much longer training.

The work is in steps, done in order. Each step is a set of small commits that can each be tested or A/B'd on its own. Every step ends with an exit check that has to pass before the next step starts.

---

## Open decisions

| Decision | Status | How this plan handles it |
|---|---|---|
| Motor torque limits | Not defined yet | `scene.xml` is the only place limits are set; the code reads them from the model (§1.2). Placeholders (30 N·m legs, 3 N·m wheels) are used until the motors are chosen. |
| Joint action mapping | **Resolved** (Step 0) | Leg target = $a \cdot q_{\text{half}}$, with half-ranges read from `scene.xml`. Every range is symmetric, so a = 0 means a straight leg and ±1 reaches each joint limit. |
| Control rate | Proposed: 125 Hz (decimation 4) | Configurable (§1.4). |
| Reset mix | Fold 0.3 / stand 0.7 | `RESET_POSE_PROBS` in `globals.py`; tune it once rising is learned. |

---

## Step 0: Robot model revision (done)

**Commits:**

| Commit | Change |
|---|---|
| `fa05800` | `scene.xml` revised |
| `219007d` | URDF brought in line with the scene; model tests added |
| `d3a1ed9` | Fold pose and rise logic in code |

**Model (`scene.xml`, matched by `robot.urdf`):**
- **Hips:** mounted 5 mm outside the body's side faces, at (0, ±0.22, +0.04) m.
- **Wheels:** mounted outboard of the shins, giving a 0.56 m track.
- **Joint ranges:** symmetric about 0 (= straight).

  | Joint | Range |
  |---|---|
  | Hip roll | ±0.6 rad |
  | Hip pitch | ±2.6 rad |
  | Knee | ±2.6 rad |

- **Collision groups:** floor = 1, body = 2, legs = 4. The body and legs collide with each other; legs don't collide with each other.
- **Default pose:** valid (legs straight, wheels on the floor).
- **Physics:** the `implicitfast` integrator, and a placeholder joint armature of 0.005.
- **URDF:** the wheel inertia is fixed (it was 8× too small, on the wrong axis).

**Code:**
- **Named poses:** `FOLD_POSE` = (0, −2.5, +2.5) per leg, which puts the body and both wheels exactly on the floor, and `STAND_POSE` = (0, −0.5, +1.0). Training resets pick between them using `RESET_POSE_PROBS`.
- **Start height:** `RobotModel._place_on_floor()` sets the base height so the lowest part sits `START_CLEARANCE` (2 mm) above the floor, for whatever pose was sampled. This replaces the fixed start height, which could put the wheels inside the floor.
- **Action mapping:** leg actions map to $a \cdot q_{\text{half}}$ (`RobotModel.q_half`).
- **Target height:** derived from `STAND_POSE` by forward kinematics (0.567 m).
- **Rise state:**
  - a fold reset starts with `risen = False`;
  - it becomes `True` once the body has been off the floor for `RISE_LIFTOFF_HOLD` (0.2 s), which also sets `rise_time`.
- **Termination:**
  - a hip, thigh or shin touching the floor always ends the episode;
  - the body touching the floor ends it only after the robot has risen;
  - not rising within `RISE_TIMEOUT` (5 s) also ends it.
- **Self-collision:** a `self_collision` reward term at −1.0 per contact between robot parts. Self-contacts don't end the episode.
- **Evaluation and replay:** evaluation runs every seed from each of `EVAL_POSES` = ("fold", "stand"), and the log and `debug.csv` report the rise rate and rise time. `view_result` has a `--pose fold|stand` option.
- **Tests:** `tests/test_model.py` has 25 tests:
  - the joint ranges are symmetric;
  - the URDF matches the MJCF;
  - the fold rests on the body and wheels only, and the stand on the wheels only;
  - the action mapping;
  - 100 randomized resets;
  - holding the fold until the timeout;
  - holding the stand.

**What the 20-iteration smoke test showed, which feeds into later steps:**
1. **Rise detection is too lenient.** An untrained policy (actions near 0, so straight legs) flings the body upward, and that counts as "risen" (100% in 0.25 s). Fixed by §1.3.
2. **The reward doesn't pay the policy to rise.** By iteration 10 it stays folded until the timeout (rise rate 0%). Its per-step penalties add up while it sits: −10 per metre of height error over 5 s gives an eval return of −6149. Fixed by the rise terms and reward balance in §3.3.

Checkpoints from before `d3a1ed9` are incompatible, because the joint meanings and the dynamics changed.

---

## Step 1: Actuator limits, rise detection and decimation

### 1.2 Actuator limits read from the model

*Problem (still present):* the code scales wheel commands to ±30 N·m (`WHEEL_TORQUE = 30`), but `scene.xml` clamps them to ±3 N·m. The wheel torque therefore saturates at |a| = 0.1, and 90% of the action range has no effect.

*Change:*
1. Look up the actuator for each joint by name (for example, `left_knee` drives `left_knee_motor`) instead of assuming the order of `ctrl`.
2. Read each actuator's limit from `model.actuator_ctrlrange`.
3. Scale each action to its own actuator's full range.
4. Remove `LEG_TORQUE_LIMIT` and `WHEEL_TORQUE` from `globals.py`, so `scene.xml` is the single source of truth.

*Placeholders until the motors are chosen:* legs ±30 N·m, wheels ±3 N·m. Even at 3 N·m the wheels give about 1 g of acceleration, which is more than the traction available at μ = 0.5.

*When the motors are chosen:*
1. Update `ctrlrange` in `scene.xml` to the **continuous torque at the joint, after gearing**.
2. Optionally add a torque–speed limit (the available torque falling with joint speed) in `apply_action`.
3. Retrain. Policies don't transfer across a change in actuator limits.

*Test (`tests/test_physics.py`):*
- Every leg and wheel joint has exactly one actuator.
- Action +1 or −1 produces exactly that actuator's `ctrlrange` limit.

### 1.3 Stricter rise detection

*Problem:* `risen` only requires the body to be off the floor for 0.2 s, so a robot launched into the air counts as having risen.

*Change (`RobotModel.apply_action`):* `risen` becomes `True` only once **all** of the following have held together for `RISE_LIFTOFF_HOLD`:
- the body is off the floor;
- both wheels are touching the ground (normalized force above `CONTACT_FORCE_THRESHOLD`);
- the base height is at least `RISE_MIN_HEIGHT_FRAC` × target height;
- tilt is below `RISE_MAX_TILT_DEG`.

*Config:* `RISE_MIN_HEIGHT_FRAC = 0.7`, `RISE_MAX_TILT_DEG = 30.0`.

*Test:*
- An all-zero-action episode from the fold, which straightens the legs and flings the body up, never counts as risen.
- A scripted, slow fold-to-stand joint trajectory, with the wheels held, does count as risen.

### 1.4 Decimation: policy at 125 Hz, physics at 500 Hz

*Change (`RobotModel.apply_action`):*
- Hold the policy's joint targets for `DECIMATION` (4) physics substeps, **recomputing the PD torque at every substep** from the current $q$ and $\dot q$.
- Check contacts at **every substep**:
  - termination is the OR over all substeps, so a brief contact can't be missed;
  - for rise detection, the body counts as off the floor only if it touched the floor on **none** of the substeps, and `_lifted_time` goes up by the physics `dt` on each qualifying substep;
  - `self_collision` uses the maximum self-contact count over the substeps.

*Affected code and config:*
- `episode_steps` becomes `EPISODE_SECONDS / (dt · DECIMATION)`.
- Push timing, `RISE_TIMEOUT` and `rise_time` stay based on physics time.
- Reward is computed once per policy step, after the substeps.

*Discount factor:* the discount applies per policy step, so at 125 Hz γ = 0.995 means a horizon of about 1.6 s, against 0.4 s at 500 Hz. Keep 0.995 to start, and treat it as something to tune later (the reference value is 0.99).

*Config:* `DECIMATION = 4`.

*Test:*
- One policy step advances the simulation by exactly 4 × `dt`.
- A contact on any substep terminates the episode.
- The fold-hold test still times out at exactly `RISE_TIMEOUT`.
- Throughput benchmark (`bench.py`, see the shared tools section): record policy steps per second and simulated seconds per wall-clock second, before and after.

### Step 1 exit checks
- [ ] `tests/test_model.py` and `tests/test_physics.py` pass with decimation on.
- [ ] Zero-action episodes from the fold never count as risen.
- [ ] `bench.py` shows the decimation speedup, and the result is recorded.
- [ ] A 100-iteration run: the episodes that start standing last noticeably longer than in the README baseline, where every episode ended after about 0.3 s.

---

## Step 2: Several environments per batch

**Why:** most of the cost per step today is Python and torch call overhead, not physics. Running the policy once on a batch of observations from N environments amortizes that overhead. Target: **10–30× throughput**, an estimate to confirm with the benchmark.

### 2.1 `VecEnv` (new, in `classes.py` or a new `vec_env.py`)
- Holds `N_ENVS` `RobotModel` instances. Each has its own random generator, derived from the run seed and the environment's index. Each environment **samples its own reset pose and keeps its own rise state**.
- Interface:
  - `reset_all() -> obs[N, OBS_DIM]`
  - `step(actions[N, ACTION_DIM]) -> obs, rewards[N], dones[N], truncated[N], infos`
- Environments that finish reset automatically. When that happens, `infos` carries:
  - the final observation, so a truncated episode can still bootstrap from its value;
  - the episode's pose, rise time and return.
- First version: step the environments one after another, in one process. Optional second version: worker processes, one per core, built only if the benchmark shows physics is now the bottleneck.

### 2.2 Rollout storage and GAE
- `RolloutCollector` stores time-major tensors of shape `[T, N]`, where `T = ROLLOUT_STEPS / N_ENVS`.
- `compute_gae` runs over the time axis, vectorized across environments, keeping the same done/truncation rules as before.
- `pop_finished()` returns (pose, return, seconds, rise time) for each episode. The log then reports training rise rates and episode lengths **separately for fold and stand starts**.
- Start with `N_ENVS = 16` and `T = 128`, which gives 2048 transitions per batch, as now.

### 2.3 Observation normalization with batches
- Add `RunningNorm.update_batch(x[N, D])`, which merges a whole batch into the running statistics using Chan's parallel form of Welford's algorithm.
- Test: the result must match N calls to `update()` to within floating-point tolerance.

### 2.4 Viewer and evaluation
- `--view_train` shows environment 0.
- Evaluation keeps its own separate `RobotModel`, unchanged.

### Step 2 exit checks
- [ ] The `RunningNorm` batch test and the `[T, N]` GAE test pass (`tests/test_training.py`).
- [ ] `bench.py` shows at least a 5× gain in throughput.
- [ ] With the same total number of environment steps, the learning curve matches step 1 within seed noise.

---

## Step 3: Commands and the reward redesign

**Why:**
- For one policy to stand at zero and drive otherwise, the command has to be part of its input.
- The fixed gait reward trains constant stepping, which works against stepping only when it's needed.
- The smoke test in Step 0 showed the current reward doesn't pay the policy to rise.

### 3.1 `CommandSampler`
- Samples `(v_cmd, w_cmd)` and resamples every `CMD_RESAMPLE_SECONDS` (10 s, from `parameters.md`).
- **The command is held at (0, 0) until the robot has risen.** The sampler starts at the moment it rises, so the robot is never asked to drive while folded.
- Command types, configurable:

| Type | Probability | Command |
|---|---|---|
| Stand | 0.25 | (0, 0) |
| Straight | 0.25 | (v, 0) |
| Turn in place | 0.15 | (0, ω) |
| Combined | 0.35 | (v, ω) |

- Ranges start at `CMD_V_MAX = 0.3` m/s and `CMD_W_MAX = 0.3` rad/s and grow with a curriculum (§3.4) up to 1.0 m/s and 1.0 rad/s.

### 3.2 Observation
- Add `("command", 2, 0.0)` at the front of `OBS_LAYOUT`, which gives `OBS_DIM = 36`. There's no noise on it, because the command is given, not measured.
- Checkpoints store a fingerprint. It covers the observation layout, the action mapping and a hash of `scene.xml`. `load_checkpoint` fails with a clear message if it doesn't match.

### 3.3 Reward redesign (`REWARD_WEIGHTS`)

**Design rules:**
- A good episode should score **positive**. The main terms are bounded exp(…) tracking terms, and the penalties are kept small.
- The Step 0 smoke test shows why. With the old height penalty (−10 per metre of height error), just sitting folded for 5 s scored −6149, which drowns out any payoff for rising.

All tracking is in the **heading frame**: the world frame rotated by the base's yaw. Starting weights are typical values, to be tuned.

| Term | Definition | When | Initial weight |
|---|---|---|---|
| Forward speed tracking | $\exp(-(v_{\text{cmd}} - v_{\text{fwd}})^2 / 0.25^2)$ | risen | +1.0 |
| Yaw-rate tracking | $\exp(-(\omega_{\text{cmd}} - \omega_z)^2 / 0.25^2)$ | risen | +0.5 |
| Rise progress | $\max(0,\ h_t - h_{t-1}) / h_{\text{target}}$, so only upward motion is rewarded | not yet risen | +20.0 |
| Rise bonus | 1, once, on the step the robot first counts as risen | first step risen | +10.0 |
| Sideways velocity | $v_{\text{lat}}^2$ | always | −1.0 |
| Vertical velocity | $v_z^2$ | risen | −0.5 |
| Roll/pitch rate | $\omega_x^2 + \omega_y^2$ | always | −0.05 |
| Tilt | $g_x^2 + g_y^2$ | always | −2.0 |
| Height | $(h - h_{\text{target}})^2$ | risen | −2.0 |
| Stand still | $\lVert\dot q_{\text{wheel}}\rVert^2 + \lVert\dot q_{\text{leg}}\rVert^2 + \lVert q - q_{\text{stand}}\rVert^2$ | risen and command = (0, 0) | −0.01 |
| Action rate | $\lVert a_t - a_{t-1}\rVert^2$ | always | −0.01 |
| Torque | $\lVert\tau / \tau_{\max}\rVert^2$, normalized so it stays meaningful when motor limits change | always | −0.01 |
| Joint-limit proximity | $\sum_j \max(0,\ \lvert q_j\rvert - 0.9\, q_{\text{half},j})$ | always | −1.0 |
| Self-collision | number of contacts between robot parts (already implemented) | always | −1.0 |

A crash costs `FALL_PENALTY` (20); timing out before rising costs only `RISE_TIMEOUT_PENALTY` (5). `survival` (+0.2, always) and `alive` (+0.5, once risen) are paid per step.

**Removed:**
- `foot_phase` and `foot_height`, with their helpers and the `GAIT_PERIOD` and `MAX_FOOT_HEIGHT` settings;
- the zero-weight terms (stand position, the symmetry terms, CoM support).

There is **no** penalty on lifting a wheel.

### 3.4 Command curriculum
After each evaluation:
- If the drive and turn scenarios (§5) pass, increase `CMD_V_MAX` and `CMD_W_MAX` by 0.1, up to 1.0.
- If they fail twice in a row, decrease both by 0.1, down to 0.3.

Log the current ranges with each evaluation.

### Step 3 exit checks
- [ ] Unit tests pass for:
  - the command sampler: type probabilities, ranges, resample timing, and holding (0, 0) until risen;
  - the heading-frame velocities;
  - the rise terms: `rise_progress` is never negative, and `rise_bonus` fires exactly once.
- [ ] An old checkpoint is rejected with the clear fingerprint message.
- [ ] Trained policy, with no pushes yet:
  - from the fold, it rises in at least 90% of evaluation episodes, within 3 s;
  - it stands at (0, 0) with mean speed below 0.05 m/s;
  - it tracks v = 0.5 m/s and ω = 0.5 rad/s with mean error below 0.1;
  - it survives 20 s in all of these.

---

## Step 4: Push curriculum (where stepping should emerge)

**Why:** stepping only pays off once pushes are too strong to absorb by rolling. Today a 0.5 m/s push arrives once every 15 s, so it never forces a step.

### 4.1 `PushSchedule`
- Pushes arrive at random intervals of $\mathcal{U}(2, 5)$ s, **only after the robot has risen**. The folded robot is never pushed.
- Each push is a sudden change in horizontal velocity of $\mathcal{U}(0, \text{PUSH\_MAX})$, in a random direction.
- Optionally add a small random yaw-rate kick.

### 4.2 Push-strength curriculum
After each evaluation:
- If push-recovery survival is at least 80%, increase `PUSH_MAX` by 0.1 m/s, up to 1.5.
- If it is below 50%, decrease it by 0.1, down to 0.3.

Start at 0.3 m/s.

### 4.3 Harder starting states (later in the curriculum)
- **Fold resets** with a small random body tilt (up to 5°) and more joint noise.
- **Resets partway between fold and stand**: the joints at a random point between `FOLD_POSE` and `STAND_POSE`, placed with `_place_on_floor`.
- **Stand resets** with an initial tilt of up to 10° and an initial base velocity of up to 0.5 m/s.

### 4.4 Measuring stepping
- **Stepping events:** count a wheel's normalized contact force staying below `CONTACT_FORCE_THRESHOLD` for at least 0.05 s, after the robot has risen.
- **Air time:** total time each wheel spends off the ground.
- Log both per evaluation scenario, and add them to `debug.csv` and the plots.

### 4.5 Fallbacks if stepping doesn't emerge
Try these in order, and add one only when the previous one hasn't helped:
1. Give the policy a history of the last 3–5 observations.
2. Use bigger networks, such as [256, 128] or [512, 256, 128].
3. Add a swing reward that applies only during recovery, when tilt or CoM error is above a threshold.

### Step 4 exit checks
- [ ] Unit tests pass for push timing and magnitude distributions, including no pushes before the robot has risen.
- [ ] At least 80% survival in the push-recovery scenario at `PUSH_MAX` ≥ 1.0 m/s.
- [ ] Stepping events show up in push recovery, and are confirmed by watching `--view_result`.
- [ ] The step-3 rise and tracking results still hold, with no regression.

---

## Step 5: Scenario-based evaluation and success criteria

**Why:** the current success check requires the robot to stay near its start position, which a driving robot by definition doesn't do. It also treats every episode the same, rather than checking each capability.

### 5.1 Scenarios
Add an `EVAL_SCENARIOS` list in `globals.py`; it replaces `EVAL_POSES`. Each scenario has:
- a name and a start `pose`;
- a fixed command (applied once the robot has risen);
- pushes on or off, with a magnitude;
- a set of seeds and pass thresholds.

| Scenario | Pose | Command | Pushes | Pass if (every seed) |
|---|---|---|---|---|
| rise | fold | (0, 0) | none | rises within 3 s, then survives and stands with mean speed < 0.05 m/s |
| rise_drive | fold | (0.5, 0) once risen | none | rises within 3 s, then mean $\lvert v_{\text{err}}\rvert$ < 0.1 m/s |
| stand | stand | (0, 0) | none | survives; mean speed < 0.05 m/s; mean tilt < 5° |
| drive | stand | (0.5, 0) | none | survives; mean $\lvert v_{\text{err}}\rvert$ < 0.1 m/s |
| turn | stand | (0, 0.5) | none | survives; mean $\lvert\omega_{\text{err}}\rvert$ < 0.1 rad/s |
| drive_turn | stand | (0.5, 0.5) | none | both of the above |
| push_stand | stand | (0, 0) | 1.0 m/s at t = 5, 10, 15 s | survives; speed < 0.1 m/s within 2 s of each push |
| push_drive | stand | (0.5, 0) | 1.0 m/s at t = 5, 10, 15 s | survives; mean $\lvert v_{\text{err}}\rvert$ < 0.2 m/s |

Use 3 seeds per scenario. The thresholds are starting points to tune.

### 5.2 Per-episode metrics
Extend `EpisodeStats`, which already has `pose` and `rise_time`, with:
- mean speed error and mean yaw-rate error, measured after the robot has risen;
- mean tilt and max tilt;
- settling time after each push;
- stepping-event count;
- the reward terms per step.

### 5.3 Logging and stopping
- Each evaluation logs one row per scenario (pass/fail plus its key metrics) and writes `eval_scenarios.csv`.
- The stopping rule: every scenario passes in **2 evaluations in a row**, with the curricula at their maximum ranges.
- `is_success` is replaced by this scenario check.

### Step 5 exit checks
- [ ] Unit tests pass for the metrics: a scripted, known trajectory produces the expected errors, rise time and settling times.
- [ ] One end-to-end run reports per-scenario results.
- [ ] README §3.3, §4.3 and §5 are rewritten to match.

---

## Shared tools

- **`tests/`:** pytest, run with `python -m pytest tests`.
  - `tests/test_model.py` exists already, with 25 tests (model, poses, rise and termination).
  - New: `tests/test_physics.py` (actuators, decimation, rise detection) and `tests/test_training.py` (command sampler, GAE, `RunningNorm`, vectorized environments, push schedule).
- **`bench.py`** (new, Step 1): reports policy steps per second and simulated seconds per wall-clock second for a fixed policy, so steps 1 and 2 have measured speedups.
- **Training A/B:** every change that alters behavior gets its own commit, and is compared against the previous commit on the same seeds and iteration budget. The metrics are eval return, training episode length by pose, rise rate, and the scenario pass rates.
- **Checkpoints:** runs from before `d3a1ed9` are incompatible. Archive the old `weights/` runs; they aren't comparable.

## Pending docs
- **README is out of date for the new model:**
  - §2.1: hip position, track width, joint ranges, collision groups;
  - §2.2: the a·half-range mapping;
  - §3.3: rise-aware termination;
  - §3.4: start placement from the pose;
  - §6: remove the start-height and joint-target items, which are fixed;
  - abstract and §1: "crouch" should become "fold".

  This update was started and interrupted, and isn't committed yet.

## To fill in once the motors are chosen
- [ ] The continuous and peak torque at each joint, after gearing. Goes in `ctrlrange` in `scene.xml`.
- [ ] The maximum speed and torque–speed curve of each joint. Goes into an optional speed-dependent torque limit in `apply_action`.
- [ ] Motor and gearbox inertia (rotor inertia reflected through the gearing). Replaces the placeholder `armature` (0.005) in `scene.xml`.
- [ ] Measured joint friction and damping. Goes into `damping` and `frictionloss` in `scene.xml`.
- [ ] Control latency on the real hardware. Add an action delay to the domain randomization.
- [ ] Leg layout is now humanoid-style (hip pitch → roll → yaw → knee, shin on the outside of the thigh, wheel on the inside of the shin), generated by `tools/generate_model.py`. Confirm its `PARAMS` against the CAD: link offsets, motor sizes, masses, and the ±2.9 / ±0.6 / ±0.8 / ±2.9 rad joint stops.
- [ ] Confirm that `FOLD_POSE` (hip pitch −2.7459, knee +2.6; thighs up beside the torso, shins folded down outside them, wheels tucked inside next to the torso) is the real transport pose.
- [ ] Retrain from scratch after updating all of these.
