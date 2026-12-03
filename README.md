# companion: chained policies that rise, stand, drive, strafe and turn a wheeled biped

This repository trains **several small neural-network policies** for a 7.6 kg wheeled biped simulated in MuJoCo [3], and **chains them at stable transition points**. Each leg has four actuated joints (hip pitch, hip roll, hip yaw, knee) and ends in a driven wheel.

```mermaid
flowchart LR
    F(["fold<br/>(sitting)"]) -->|"rise-stand"| T(["stand transition<br/>(stable, still, upright)"])
    T -->|"stand-drive-turn"| D(["drive / strafe / turn<br/>following (vx, vy, ω)"])
```

| # | Policy | Starts from | Ends in / does |
|---|---|---|---|
| 1 | `rise-stand` | the folded sitting pose | rises and holds the **stand transition** |
| 2 | `stand-drive-turn` | **anywhere in the stand transition** | drives forward and backward, strafes, turns and combines them, following $(v_x, v_y, \omega)$; stands still on a zero command |

Each policy is trained **on its own** with Proximal Policy Optimization (PPO) [1] and Generalized Advantage Estimation (GAE) [2], with domain randomization, a small curriculum and fixed evaluation scenarios. The **stand transition** is a region of state space both policies agree on (§3): rise-stand is trained and judged on reaching it, and stand-drive-turn is trained and judged from starts sampled anywhere inside it. So the handoff works by construction, without training the two together.

**Why several policies.** One command-conditioned policy that had to rise, stand, drive, strafe, turn and recover from pushes (the previous design, on the `one-policy` branch) was too compute-intensive: after about 20 runs it rose and stood reliably, but driving regressed and the lateral, turning and push stages were never reached (§13.2). A narrow policy trains on a narrow state distribution, has fewer scenarios to pass, and can be warm-started from the previous policy in the chain.

**Status (December 3, 2026).** The multi-policy trainer is implemented and tested. `rise-stand` is in its first training run; `stand-drive-turn` hasn't been trained yet. See [§13](#13-status-and-results).

---

## Contents

1. [Quick start](#1-quick-start)
2. [Repository layout](#2-repository-layout)
3. [Policies and the stand transition](#3-policies-and-the-stand-transition)
4. [Robot](#4-robot)
5. [Observations, actions and networks](#5-observations-actions-and-networks)
6. [Episodes: resets, rising, commands, termination](#6-episodes-resets-rising-commands-termination)
7. [Reward](#7-reward)
8. [PPO](#8-ppo)
9. [Domain randomization and handoff starts](#9-domain-randomization-and-handoff-starts)
10. [Curricula](#10-curricula)
11. [Evaluation](#11-evaluation)
12. [Run outputs, checkpoints and the chain](#12-run-outputs-checkpoints-and-the-chain)
13. [Status and results](#13-status-and-results)
14. [Code reference](#14-code-reference)
15. [Tests](#15-tests)

---

## 1. Quick start

Requirements are in [requirements.txt](requirements.txt) (NumPy, MuJoCo 4.0.1, PyTorch 2.15, matplotlib, pytest). Use a Python ≥ 3.10 virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The usual order is: train rise-stand, warm start stand-drive-turn from it, then check and play the chain.

| Task | Command |
|---|---|
| 1. Train rise-stand | `python train.py --policy rise-stand --iters 800` |
| 2. Train stand-drive-turn, warm started from rise-stand | `python train.py --policy stand-drive-turn --iters 1500 --init weights\rise-stand\run_...\training_current_best.pt` |
| Train stand-drive-turn from scratch | `python train.py --policy stand-drive-turn --iters 1500` |
| Resume a run (networks, optimizers, normalizer, curriculum) | `python train.py --policy P --iters N --load weights\P\run_...\training_current_best.pt` |
| Train while watching environment 0 | add `--view_train` |
| Replay one checkpoint | `python train.py --view_result --load CKPT [--pose fold\|stand\|handoff] [--cmd 1.0 0 0]` |
| Check the chain end to end, headless | `python chain.py [--seeds 10] [--frac 0.5]` |
| Drive the chain with the keyboard | `python play.py` (newest compatible best checkpoint of each policy) |
| Throughput benchmark | `python bench.py --policy P` |
| Unit tests | `python -m pytest tests` |
| Regenerate the robot model | `python tools/generate_model.py` |

`--iters` defaults to 200 and `--seed` to 0. Training stops early when the policy meets its success criterion (§11.3). Training runs on the CPU on purpose: each step is one small batch of 32 observations, so a GPU only adds copies.

---

## 2. Repository layout

| Path | Contents |
|---|---|
| [globals.py](globals.py) | **All configuration**: poses, rise settings, termination, action scales, commands, observation layout and noise, network sizes, reward weights and phases, PPO hyperparameters, evaluation scenarios, domain randomization, the **stand transition** (`TRANSITION_*`) and the **policy table** (`POLICIES`) |
| [classes.py](classes.py) | `policy_spec`, `RobotModel` (MuJoCo wrapper: reset, act, observe, reward, terminate, stand-transition detection), `CommandSampler`, `PushSchedule`, `PolicyNetwork`, `ValueNetwork`, `RunningNorm`, mirror-symmetry maps, `convert_action` |
| [train.py](train.py) | Rollout collection, PPO update, the curricula, evaluation, logging, the training loop and the command line, for one policy at a time |
| [chain.py](chain.py) | `PolicyChain` (runs the policies in order and hands over at the stand transition), checkpoint discovery, and a headless end-to-end check |
| [functions.py](functions.py) | Checkpoint save/load with a per-policy compatibility fingerprint; `RunLogger` (run folder, log, snapshots) |
| [play.py](play.py) | Keyboard teleoperation of the chain in the MuJoCo viewer |
| [bench.py](bench.py) | Collection and update throughput |
| [tools/generate_model.py](tools/generate_model.py) | Generates [scene.xml](scene.xml) and [robot.urdf](robot.urdf) from one `PARAMS` table |
| [tests/](tests/) | 117 unit tests (§15) |
| `weights/<policy>/run_<date>_<time>/` | One folder per training run (§12) |
| [archive/](archive/) | Earlier work, not used by the current trainer: standalone stand / drive / spin controllers and their runs, and (`archive/weights/`) every run of the single-policy trainer |

---

## 3. Policies and the stand transition

### 3.1 The policy table

Everything that differs between policies is one entry of `POLICIES` in [globals.py](globals.py). `classes.policy_spec(name)` fills in the defaults.

| Key | rise-stand | stand-drive-turn |
|---|---|---|
| `stages` (§10) | rise → hold | stand → drive → lateral → turn |
| `scenarios` (§11) | rise | stand, drive, strafe, turn, drive_turn, omni |
| `episode_seconds` | 10 | 20 |
| `leg_action_scale` (hip pitch, roll, yaw, knee) | (1.1, 0.1, **0.3**, 1.8) | (1.1, 0.1, 1.65, 1.8) |
| `reward_weights` (overrides, §7) | `stand_pose` +4, `handoff_bonus` +10 | `stand_pose` +1.5 |
| `reward_curriculum` | `joint_acc` 0.2 → 0.36 | `joint_acc` 0.36 → 1.0 |
| `eval_seeds` | 42 – 47 (6) | 42 – 44 (3) |

Both policies share the observation layout, the network sizes, the robot model and the control rate. So a checkpoint of one can warm start the other (`--init`, §12.3).

**Why rise-stand's hip yaw is ±0.3 rad.** Rising and standing don't steer. With stand-drive-turn's ±1.65 rad, the exploration noise alone (std 0.25–0.3) swung the wheels by about ±0.5 rad, and the stand transition allows only ±0.1 rad of hip yaw. Hip pitch and knee keep the reach they need to unfold from the fold.

### 3.2 The stand transition

The robot is **at the stand transition** when all of the following hold at once (`RobotModel.at_stand_transition`, constants `TRANSITION_*`):

| Condition | Limit |
|---|---|
| Risen, both wheels down*, nothing else on the floor | — |
| The rise rate limit is released (the policy has full control, §6.2) | — |
| Tilt | ≤ 5° |
| Horizontal base speed | ≤ 0.1 m/s |
| Yaw rate | ≤ 0.2 rad/s |
| Roll / pitch rate, $\lVert(\omega_x, \omega_y)\rVert$ in the base frame | ≤ 0.3 rad/s |
| Each leg joint vs. `STAND_POSE` (hip pitch, roll, yaw, knee) | within ±(0.15, 0.05, 0.1, 0.15) rad |
| Each leg joint speed | ≤ 1.0 rad/s |

\*A wheel counts as down unless it has been off the ground for 0.05 s, so contact chatter doesn't reset the hold.

It is **reached** (`transition_ready`, `transition_time`) once these have held continuously for **0.5 s** (`TRANSITION_HOLD_S`). The check runs after every policy step.

The joint tolerances are what make this a *transition point* and not just "standing": they pin down the posture, so whatever stance rise-stand settles into is one stand-drive-turn has trained from.

### 3.3 How each side honours it

- **rise-stand** must reach it. Its evaluation scenario requires reaching it within 5 s of the fold start (§11). The `stand_pose` reward pulls the stance toward `STAND_POSE` (1 there, 0.78 at the edge of the joint tolerances). `handoff_bonus` pays +10 once when a rise first reaches it. Training episodes continue after it, so the robot learns to stay there.
- **stand-drive-turn** must handle any state in it. Every training and evaluation episode starts from a **handoff start** (§9.2): a state sampled uniformly within each limit above. It also keeps a light `stand_pose` term on a zero command, which brings the stance back toward the transition when it stops (useful for a later policy that would start from standing again).

### 3.4 The handoff (`chain.PolicyChain`)

Each control step, while rise-stand is in control: if the stand transition has been reached and a stand-drive-turn policy is loaded, the chain hands over:

1. The robot switches to stand-drive-turn's action mapping (`RobotModel.use_policy`).
2. The previous action, which stand-drive-turn observes, is re-expressed in its units (`convert_action`): same leg joint targets, same wheel torques. Hip yaw goes from ±0.3 to ±1.65 rad full scale.
3. The command starts at once, as in stand-drive-turn's training, where commands begin at t = 0.

Before the handoff the command is always 0. Without a stand-drive-turn checkpoint, the chain keeps rise-stand in control and the robot just stands.

---

## 4. Robot

### 4.1 Model

The robot is **generated** by [tools/generate_model.py](tools/generate_model.py), which writes both `scene.xml` (MJCF, loaded by the trainer) and `robot.urdf`. To change the robot, edit `PARAMS` and re-run the script; don't edit the two files by hand. [tests/test_model.py](tests/test_model.py) checks that both files match the generator and agree with each other.

Changing `scene.xml` changes the checkpoint fingerprint (§12.3), so policies trained on the old model can no longer be loaded.

**Kinematic chain per leg:**

```mermaid
flowchart LR
    T["torso cylinder<br/>(axis y, both hip pitch joints)"] -->|"hip pitch (y)"| R["hip roll motor<br/>(outboard)"]
    R -->|"hip roll (x)"| Y["hip yaw motor"]
    Y -->|"hip yaw (z)"| TH["thigh + knee motor"]
    TH -->|"knee (y)"| SH["shin<br/>(outside the thigh)"]
    SH -->|"wheel (y)"| W["wheel<br/>(inside the shin)"]
```

The shin sits beside the thigh (outboard), not in line with it, so the knee folds far without the links colliding. The wheel sits on the inside of the shin.

| Part | Geometry | Mass (kg) |
|---|---|---|
| Torso | cylinder r = 0.09 m, 0.24 m long, axis y | 4.0 |
| Hip roll motor (×2) | cylinder r = 0.05 m | 0.25 |
| Hip yaw motor (×2) | cylinder r = 0.04 m | 0.15 |
| Thigh + knee motor (×2) | box, hip pitch axis → knee 0.30 m | 0.45 + 0.15 |
| Shin (×2) | box, 0.30 m | 0.5 |
| Wheel (×2) | cylinder r = 0.08 m, 0.06 m wide | 0.3 |
| **Total** | | **7.6** |

**Lateral layout** at the stand pose (distance from the centreline): hip pitch joint 0.12 m, thigh plane 0.175 m, shin plane 0.23 m, wheel plane 0.17 m. **Track 0.34 m.**

| Joint (per leg) | Axis | Range (rad) | Torque limit* |
|---|---|---|---|
| Hip pitch | y | ±2.9 | 30 N·m |
| Hip roll | x | ±0.6 | 30 N·m |
| Hip yaw | z | ±1.65 (±94.5°, so the wheels can be steered sideways) | 25 N·m |
| Knee | y | ±2.9 | 30 N·m |
| Wheel | y | continuous | 8 N·m |

\*Placeholders until the motors are chosen. The code reads them from each actuator's `ctrlrange` in `scene.xml`.

- Every leg joint range is symmetric about 0, and **0 means a straight leg**.
- Joint damping is 1 N·m·s/rad (0.005 on the wheels), armature 0.005.
- Integrator `implicitfast`, physics step 2.5 ms.
- **Collision groups:** floor, torso, upper leg (hip motors, thigh, knee motor), wheel and shin all collide with the floor and the torso. Wheels and shins also collide with upper-leg parts and with each other. Upper-leg parts don't collide with each other, nor do two shins or two wheels. MuJoCo skips every directly joined parent-child pair.

### 4.2 Poses

Poses are per leg (hip pitch, hip roll, hip yaw, knee) in radians and apply to both legs.

| Pose | Joints | Description |
|---|---|---|
| `FOLD_POSE` | (−π/2, 0, 0, 2.7) | Sitting fold. The thighs point forward, the shins fold back under them, and the robot sits on its wheels, which rest against the hip roll motors. The torso bottom is about 0.17 m off the floor (base at 0.255 m). The fold can tip forward onto the knees (about 33°). |
| `STAND_POSE` | (−0.572, 0, 0, 1.0) | Nominal stance and the centre of the stand transition. Hip pitch is solved so the COM sits over the wheel axle with the torso upright. Base at **0.650 m, the target height**. |
| `mid` | `stand + depth × (fold − stand)` | rise-stand training starts partway down, with `depth` set by the rise curriculum (§10.2). |
| `handoff` | sampled in the stand transition | stand-drive-turn's starts (§9.2). Without an rng it is the stand. |

At every reset the robot is placed with its lowest part 2 mm above the floor (`START_CLEARANCE`).

### 4.3 Actuation and control rate

The policy outputs $a \in [-1, 1]^{10}$ at **100 Hz**: one policy step is held for `DECIMATION` = 4 physics steps of 2.5 ms.

**Legs** (components 1–8) are joint targets, a **residual around `STAND_POSE`**:

$$q^{\text{target}} = \operatorname{clip}\big(q^{\text{stand}} + a \cdot s,\ \pm q^{\text{half}}\big), \qquad \tau = \operatorname{clip}\big(K_p (q^{\text{target}} - q) - K_d \dot q,\ \pm \tau^{\max}\big)$$

- $a = 0$ holds the stance. The PD torque is recomputed every physics step, with $K_p$ = 40 N·m/rad and $K_d$ = 2 N·m·s/rad.
- $s$ is the policy's `leg_action_scale` (§3.1).
  - Hip pitch and knee reach the fold in both policies.
  - Hip yaw reaches ±94° in stand-drive-turn, so the wheels can be turned sideways for strafing, and ±17° in rise-stand.
  - Hip roll is limited to ±0.1 rad: at ±0.25 the one-policy trainer rolled both hips inward while driving, hit the hip yaw motors on the torso and fell.

**Wheels** (components 9–10) are torques: $\tau = a \cdot \tau^{\max}_{\text{wheel}}$.

**While rising** the leg targets are rate-limited (§6.2).

---

## 5. Observations, actions and networks

### 5.1 Observation (43 numbers)

The same for both policies, in the order of `OBS_LAYOUT` ([globals.py](globals.py)). In training, uniform noise $\mathcal U(-s, s)$ is added to the blocks that have a noise value. Evaluation, replay and the chain use clean observations, except the noisy evaluation (§11.4).

| Block | Dim | Noise s | Notes |
|---|---|---|---|
| Command $(v_x, v_y, \omega)$ | 3 | — | encoded as symlog: $\operatorname{sign}(c)\ln(1 + \lvert c\rvert/0.5)$ (0.3 → 0.47, 1 → 1.10, 10 → 3.04). Always 0 for rise-stand |
| Gravity direction, body frame | 3 | 0.05 | |
| Base linear velocity, body frame | 3 | 0.1 m/s | |
| Base angular velocity, body frame | 3 | 0.2 rad/s | |
| Leg joint positions | 8 | 0.01 rad | |
| Leg joint velocities | 8 | 1.5 rad/s | |
| Wheel velocities | 2 | 0.1 rad/s | |
| Previous action | 10 | — | at reset: the action whose leg targets hold the start pose (`RobotModel.start_action`), wheels 0 |
| Base height | 1 | — | |
| Wheel normal contact force ÷ half the body weight | 2 | — | |

**Normalization (`RunningNorm`):**
- Running mean and variance (Welford, batched with Chan et al.'s parallel form), updated during collection, frozen during evaluation and replay, and saved in every checkpoint. Each policy has its own.
- Normalized values are clipped to ±5 (`OBS_CLIP`).
- The **command block uses a fixed scale of 1 instead of running statistics** (`OBS_FIXED_SCALE`). In stand stages commands are always 0, so a running std would collapse and the first non-zero command would clip to ±5.

### 5.2 Networks

```mermaid
flowchart LR
    O["observation (43)"] --> N["RunningNorm"]
    N --> P["Linear 43→256, tanh<br/>Linear 256→128, tanh<br/>Linear 128→10 = μ"]
    P --> G["Gaussian N(μ, σ²)<br/>σ from STD_SCHEDULE"]
    G --> T["tanh"] --> A["action ∈ [-1,1]^10"]
    N --> V["Linear 43→256, tanh<br/>Linear 256→128, tanh<br/>Linear 128→1"] --> VAL["value V(o)"]
```

- **Policy (`PolicyNetwork`):** tanh-squashed Gaussian [4]. A raw sample $u \sim \mathcal N(\mu, \sigma^2)$ becomes $a = \tanh u$. The log-probability includes the correction $-\sum \log(1 - \tanh^2 u)$. Evaluation, replay and the chain act deterministically with $a = \tanh \mu$.
- **Value (`ValueNetwork`):** a separate MLP with the same hidden sizes (`POLICY_HIDDEN` = `VALUE_HIDDEN` = (256, 128)).
- Both policies use the same sizes so one can warm start the other. Each could be smaller now that it learns less; that is a later trade-off against warm starting.

### 5.3 Exploration noise (action std)

The std is **not learned**. It follows `STD_SCHEDULE = (0.3, 0.25, 300)`: it falls linearly from 0.3 to 0.25 over 300 iterations, then holds.
- The schedule **restarts at every curriculum stage change**, so each new skill is learned with more exploration.
- A **resumed** run (`--load`) starts at the floor (0.25). A **warm-started** run (`--init`) starts the schedule from the top, since its curriculum is new.
- **The floor stays high on purpose.** In the one-policy trainer, floors of 0.08 and then 0.15 made the drive stage collapse back to ±0.3 m/s as the std decayed (§13.2).
- `PolicyNetwork.MAX_STD` is set to the schedule's highest value. It is only a safety bound, for example on a checkpoint saved with a larger std.

### 5.4 Symmetry loss

The robot is left-right symmetric, so the policy should be too. The policy loss adds

$$0.5 \cdot \big\lVert \mu(\text{mirror}(o)) - \text{mirror}(\mu(o)) \big\rVert^2 \quad (\texttt{SYMMETRY\_COEF})$$

Mirroring swaps left and right legs and wheels and flips:
- hip roll and hip yaw;
- the y components of gravity and linear velocity;
- the x and z components of angular velocity;
- the $v_y$ and $\omega$ commands.

The maps are `mirror_obs` and `mirror_action` in [classes.py](classes.py). Observations are un-normalized, mirrored and re-normalized, because the normalizer's mean isn't itself symmetric.

---

## 6. Episodes: resets, rising, commands, termination

### 6.1 Episode and reset

| | rise-stand | stand-drive-turn |
|---|---|---|
| Length | **10 s** (1,000 steps): a rise takes about 1.5–2 s, then reaching the transition and several seconds of standing | **20 s** (2,000 steps) |
| Starts | `mid` and `stand`, mixed by stage (§10.1) | `handoff` only |

Reaching the limit is a **truncation**: GAE still bootstraps from the critic's value of the last state. 32 environments run at once and each resets independently when its episode ends.

Reset noise for `fold`, `mid` and `stand` starts: joint angles $\mathcal U(\pm 0.05)$ rad, all velocities $\mathcal N(0, 0.2^2)$. Handoff starts use their own bounded sampling instead (§9.2). Training and evaluation use the same noise, so each policy trains on what it is judged on.

### 6.2 Rising (rise-stand)

A `fold` or `mid` start begins with `risen = False`; `stand` and `handoff` starts are risen immediately.

**Rate-limited leg targets.** Until the robot has risen *and* the policy's targets have caught up, each leg target moves at most $\lvert q^{\text{stand}} - q^{\text{fold}}\rvert / 2\ \text{s}$ per second (at least 0.3 rad/s):

| Joint | Rate limit (rad/s) |
|---|---|
| Hip pitch | 0.50 |
| Knee | 0.85 |
| Hip roll, hip yaw | 0.30 |

Hip and knee therefore unfold together in about 2 s. With a single rate for all joints, the hip finished first and pitched the body 35° forward.

**Risen** means all of these held together for 0.2 s (`RISE_LIFTOFF_HOLD`), checked every physics step:
- no body part on the floor (torso, hip roll motors, and until risen also thighs and shins);
- both wheels down (a wheel counts as down unless it has been off the ground for 0.05 s, so contact chatter doesn't reset the timer);
- base height ≥ 0.7 × 0.650 m;
- tilt < 30°.

Risen is a weaker condition than the stand transition (§3.2), which comes after it.

### 6.3 Commands

- **rise-stand:** the command is always (0, 0, 0).
- **stand-drive-turn:** commands begin at t = 0 and a new one is drawn every **10 s** (`CMD_RESAMPLE_SECONDS`).
- (A `fold` or `mid` start holds the command at 0 until it has risen, the rate limit is released and another **1 s** (`CMD_SETTLE_S`) has passed. That only matters for zero-command rise-stand, and for replaying a policy from the fold.)

`CommandSampler` first picks a command **type** from the current stage's mix, then draws each component the type uses uniformly within the current range:

| Type | Command |
|---|---|
| stand | (0, 0, 0) |
| straight | ($v_x$, 0, 0) |
| lateral | (0, $v_y$, 0) |
| turn | (0, 0, $\omega$) |
| combined | ($v_x$, $v_y$, $\omega$) |

The full mix (stand-drive-turn's turn stage) is stand 0.2, straight 0.2, lateral 0.15, turn 0.1, combined 0.35. The ranges are set by the curriculum (§10). Linear tracking is in the **heading frame**: the world frame rotated by the base's yaw.

### 6.4 Termination

The episode ends early when any of the following happens (checked on every physics substep):

| Condition | When |
|---|---|
| Floor contact by a leg part (the link carrying the hip yaw motor; also thighs and shins once risen) | always |
| Floor contact by the body (torso, hip roll motors) | after rising |
| Tilt > 60° | before rising |
| Not risen within 5 s | fold and `mid` starts |

Height, tilt and drift terminations exist but are off (`HEIGHT_TERMINATION`, `TILT_TERMINATION`, `DRIFT_TERMINATION`).

**Terminal penalty** (return units): −2.0 for a crash (`FALL_PENALTY`) and −0.5 for a rise timeout (`RISE_TIMEOUT_PENALTY`). The timeout costs less, so crashing early is never the cheaper way out.

---

## 7. Reward

### 7.1 Structure

$$r_t = \max\Big(0,\ \Delta t \sum_{i\in\text{rate}} k_i w_i \phi_i\Big) + \sum_{i\in\text{step-free}} w_i \phi_i \;-\; \text{rise refund} \;-\; \text{terminal penalty}$$

- **Rate terms** are multiplied by $\Delta t$ = 0.01 s, so their weights are **per second**. A second of perfect tracking earns about 16.5.
- **The rate-term sum is clipped at ≥ 0** (`ONLY_POSITIVE_REWARDS`), so staying alive never costs reward. The log shows the amount added back as `positive_clip`.
- **Step-free terms** (`com_support`, `rise_progress`, `rise_bonus`, `handoff_bonus`) are potential differences or one-off events. They are unscaled, in return units, and added after the clip.
- **Rise refund:** if a fold or mid episode ends before rising, all `rise_progress` paid in that episode is taken back. Jumping up and tipping over at the top used to keep it.
- $k_i$ is a curriculum scale (the policy's `reward_curriculum`). Only `joint_acc` has one, linear in the stage index (§3.1).
- The weights are `REWARD_WEIGHTS` with the policy's overrides (§3.1). A term with weight 0 isn't computed, and a term outside its phase is skipped.

### 7.2 Terms

Tracking kernel: $\exp(-e^2/\sigma^2)$ with $\sigma^2 = 1/16 + (0.05\,\lvert\text{cmd}\rvert)^2$ (`TRACKING_SCALE`, `TRACKING_REL`), so the width is 0.25 m/s at low speed and grows at high speed. The coarse kernel has $\sigma$ = 1.0 (`TRACKING_COARSE`).

| Term | $\phi$ | Phase | rise-stand | stand-drive-turn |
|---|---|---|---|---|
| `lin_vel_tracking` | $\exp(-\lVert v^{\text{cmd}}_{xy} - v_{xy}\rVert^2/\sigma^2)$, heading frame | always | +7.5 | +7.5 |
| `ang_vel_tracking` | $\exp(-(\omega^{\text{cmd}} - \omega_z)^2/\sigma^2)$ | always | +4.0 | +4.0 |
| `lin_vel_coarse` | same error, wide kernel: after a range widen, the narrow kernel gave no gradient toward the new top speed | always | +2.5 | +2.5 |
| `ang_vel_coarse` | same error, wide kernel | always | +1.5 | +1.5 |
| `survival` | 1 | always | +1.0 | +1.0 |
| `com_support` (step-free) | $e_{t-1}^2 - e_t^2$, $e$ = horizontal COM distance from the line through the wheel centres | always | +2.0 | +2.0 |
| `rise_progress` (step-free) | height gained this step, counted only up to the target height and at most 0.2 m/s, ÷ target height | rising | +20.0 | (never rising) |
| `rise_bonus` (step-free) | 1 on the step the robot first counts as risen | always (fires once) | +10.0 | (never rising) |
| `handoff_bonus` (step-free) | 1 on the step a rise first reaches the stand transition (§3.2); not for standing starts | always (fires once) | **+10.0** | 0 |
| `stand_pose` | $\exp(-e^2/4)$, $e^2$ = mean over leg joints of $((q - q^{\text{stand}}) / \text{tol})^2$: 1 at the stand pose, 0.78 at the transition's joint tolerances, 0.1 at three times them (`STAND_POSE_KERNEL`) | stand_cmd | **+4.0** | **+1.5** |
| `z_vel` | $v_z^2$ | always | −0.5 | −0.5 |
| `ang_vel_xy` | $\omega_x^2 + \omega_y^2$ | always | −0.06 | −0.06 |
| `orientation` | $g_x^2 + g_y^2$ (projected gravity) | always | −20 | −20 |
| `stand_upright` | same as `orientation` | zero_cmd | −60 | −60 |
| `base_height` | $\lvert h_{\text{target}} - h\rvert$ | always | −10 | −10 |
| `joint_acc` | $\min(\sum \ddot q_{\text{leg}}^2,\ 3\times10^4)$ | risen | −5×10⁻⁵ × $k$ | −5×10⁻⁵ × $k$ |
| `action_rate` | $\lVert a_t - a_{t-1}\rVert^2$ | always | −0.1 | −0.1 |
| `joint_torque` | $\sum \tau^2$, legs and wheels | always | −2.5×10⁻⁵ | −2.5×10⁻⁵ |
| `collision` | self-contacts (max over substeps) | risen | −30 | −30 |
| `torque_limit` | $\sum \max(0, \lvert\tau_{\text{PD}}\rvert - \tau^{\max})$, before clipping | always | −0.01 | −0.01 |
| `rise_vz` | $\max(0, \lvert v_z\rvert - 0.2)^2$ | rising | −20 | (never rising) |
| `stand_still` | $\lVert v_{xy}\rVert$ (linear: squared, it cost almost nothing at the 0.05 m/s pass limit) | stand_cmd | −5.0 | −5.0 |
| `lin_vel_smooth`, `wheel_symmetry` | — | — | 0 (off) | 0 (off) |

Phases (`REWARD_PHASES`): **always**; **risen** (after rising); **rising** (before); **stand_cmd** (risen and command 0); **zero_cmd** (command 0, rising included).

Some design notes:
- Tracking is paid while rising too. The command is 0 then, so it rewards staying upright and still.
- `orientation` is light (−20) because driving needs some lean. The extra `stand_upright` term makes it −80 on a zero command; −20 alone let the robot stand 7–10° tilted.
- `stand_pose` is a bounded **reward**, not a penalty. As $-5e^2$ it reached −40/s in the first rise-stand runs, more than all the positive terms together, so the ≥ 0 clip zeroed every step once risen. Standing still was then worth nothing and the robot drove off at 5–9 m/s; and since sitting folded still paid about 13/s, it later learned to stay folded until the rise timeout. Under the clip, no penalty should be able to outweigh the positive terms (about 16.5/s).
- `stand_pose` is lighter in stand-drive-turn so it doesn't fight balancing; it is only active on a zero command, so driving and strafing can use the full hip yaw.
- Nothing penalizes lifting a wheel, so stepping can emerge if it helps. Evaluation counts stepping events (§11).

---

## 8. PPO

| Setting | Value |
|---|---|
| Environments | 32 (`N_ENVS`), stepped together with one batched policy call per step |
| Transitions per update | 8,192 (`ROLLOUT_STEPS`) = 256 steps (2.56 s) per environment; episodes carry over between updates |
| γ / λ | 0.99 / 0.95 (discount horizon 1 s at 100 Hz) |
| Clip ε | 0.2 |
| Epochs / minibatch | 5 / 2,048 |
| Learning rate (Adam), policy / value | 2×10⁻⁴ / 1×10⁻³ (5×10⁻⁴ swung the policy between standing and falling) |
| KL early stop | the policy stops updating for this batch once the approximate KL on a minibatch exceeds 0.02 (`TARGET_KL`); the critic keeps training for all epochs |
| Entropy coefficient | 0 (the std is scheduled, §5.3) |
| Symmetry coefficient | 0.5 |
| Max gradient norm | 0.5 |

- **Advantages:** GAE along each environment's time series. The recursion stops at every episode end. The next state's value is zeroed only on termination, not on truncation. Advantages are normalized per batch.
- **Critic loss:** plain MSE to the GAE returns, without value clipping (ε = 0.2 is far too tight for unnormalized returns).
- **Diagnostics:** each update reports the critic's explained variance $1 - \operatorname{Var}(R - V)/\operatorname{Var}(R)$, measured before the update.

---

## 9. Domain randomization and handoff starts

### 9.1 Domain randomization

Applied at every randomized reset (training and evaluation, both policies):

| Parameter | Distribution |
|---|---|
| Floor sliding friction μ | $\mathcal U(0.5, 1.25)$; torsional 0.005 μ, rolling 0.0001 μ |
| Payload on the torso | $\mathcal U(-1, 1)$ kg |
| Start position x, y | $\mathcal U(-1, 1)$ m |

### 9.2 Handoff starts

A `handoff` start (stand-drive-turn, training and evaluation) samples a state **anywhere in the stand transition** (§3.2), each quantity uniform within its limit:

| Quantity | Sample |
|---|---|
| Leg joints | `STAND_POSE` + a shared offset $\mathcal U(\pm\text{tol})$ for both legs + a per-leg part of up to 25% of tol (`HANDOFF_JOINT_ASYM`), clipped to ±tol. A large left/right difference would leave one wheel in the air |
| Tilt | pitch only, $\mathcal U(\pm 5°)$. A roll would lift a wheel |
| Horizontal speed | $\mathcal U(0, 0.1)$ m/s in a random direction |
| Roll / pitch rate | $\mathcal U(0, 0.3)$ rad/s about a random horizontal axis |
| Yaw rate | $\mathcal U(\pm 0.2)$ rad/s |
| Leg joint speeds | $\mathcal U(\pm 1.0)$ rad/s each |
| Wheel speeds | the usual reset noise $\mathcal N(0, 0.2^2)$ |

Every handoff start passes `at_stand_transition()` (tested), so stand-drive-turn trains on exactly the states rise-stand may hand it, edges included.

### 9.3 Pushes and hard starts (not used yet)

The trainer still supports the one-policy trainer's random pushes, push curriculum (`PushCurriculum`), push evaluation scenarios and hard starts (tilted, moving stand starts). No stage of either policy switches them on yet: push recovery is a candidate for a later stage of stand-drive-turn, or a policy of its own.

---

## 10. Curricula

Each policy has its own staged curriculum (`stages` in `POLICIES`), run by `train.CommandCurriculum` after each evaluation (every 10 iterations). rise-stand also runs the rise-depth curriculum.

### 10.1 Stages

Each stage sets:
- the training reset mix (`poses`);
- the command type mix (`types`);
- whether random pushes and hard starts are on;
- the evaluation scenarios that **gate** it (`scenarios`; `None` means all of the policy's);
- scenarios that are only **monitored** (`monitor`: run and logged, not gating; none at the moment);
- what it grows (`grow`).

**rise-stand:**

| # | Stage | Reset mix | Commands | Grows | Gated by |
|---|---|---|---|---|---|
| 1 | rise | 60% mid, 40% stand | 0 | rise depth → 1.0 (full fold) | rise |
| 2 | hold | 80% mid, 20% stand (at full depth) | 0 | — | rise |

**stand-drive-turn:**

| # | Stage | Reset mix | Command types | Grows | Gated by |
|---|---|---|---|---|---|
| 1 | stand | handoff | stand | — | stand |
| 2 | drive | handoff | 25% stand, 75% straight | $v_x$: ±0.3 → ±3.0 m/s, steps of 0.5 | stand, drive |
| 3 | lateral | handoff | 20% stand, 30% straight, 50% lateral | $v_y$: ±0.3 → ±3.0 m/s, steps of 0.25 | stand, drive, strafe |
| 4 | turn | handoff | full mix (§6.3) | $\omega$: ±0.3 → ±4.0 rad/s, steps of 0.25 | stand, drive, strafe, turn, drive_turn, omni |

**Rules:**
- **Ranges.** When a stage starts, ranges grown by earlier stages are at their limits, the stage's own range is at its start (±0.3), and ranges not grown yet are 0. The drive stage therefore drives straight only, and the lateral stage adds strafing.
- **Widen.** After each evaluation in which **all of the stage's gating scenarios pass**, the stage's range widens by one step.
- **Narrow.** After **3 failing evaluations in a row** (`CMD_NARROW_AFTER`), it narrows by one step, never below its start. A stage is never demoted.
- **Advance.** Once the stage's quantity is at its limit, **2 passing evaluations in a row** (`CMD_STAGE_STREAK`) start the next stage. The rise stage waits for the rise depth to reach 1.0.
- **Reward scale.** The `joint_acc` weight scale is set from the stage index (§3.1).
- **Std.** The exploration std schedule restarts at each stage change (§5.3).
- **Saving.** The curriculum state (stage, ranges, rise depth, push strength) is saved in every checkpoint and restored by `--load`.

```mermaid
flowchart LR
    E["evaluation (every 10 iterations)"] --> P{"stage's gating<br/>scenarios all pass?"}
    P -- no --> F["fail streak +1<br/>3 in a row → narrow range"]
    P -- yes --> L{"stage at its limit?"}
    L -- no --> W["widen range<br/>(rise depth grows on its own)"]
    L -- yes --> S["pass streak +1<br/>2 in a row → next stage<br/>(std schedule restarts)"]
```

### 10.2 Rise-depth curriculum (`RiseCurriculum`, rise-stand only)

`mid` starts go `depth` of the way from stand to fold: half the time exactly at `depth`, otherwise $\mathcal U(\text{depth}/2, \text{depth})$. After each evaluation it looks at the mid-start **training** episodes finished since the last evaluation (at least 10 are needed to decide):
- at least 80% rose: depth **+0.1**, up to 1.0 (the full fold);
- fewer than 40% rose: depth **−0.1**, down to 0.2.

It starts at 0.2. It is driven by rising, not by reaching the stand transition. The evaluation, which always starts from the full fold, checks the transition.

---

## 11. Evaluation

### 11.1 When and how

Every 10 iterations, the **current stage's gating and monitored scenarios** run once per seed of the policy (`eval_seeds`) on separate evaluation robots, so training episodes in progress aren't disturbed.
- All episodes step in lockstep with one batched, **deterministic** policy call per step: $a = \tanh\mu$, clean observations, frozen normalizer.
- Each episode is seeded by its seed, so its friction, payload, start offset and start state (including a handoff start) are **the same at every evaluation**. A seed that is consistently worse has consistently harder conditions.
- Commands are fixed per scenario (no resampling).

### 11.2 Scenarios (`EVAL_SCENARIOS`)

Every episode must also **survive the full episode** (10 s for rise-stand, 20 s for stand-drive-turn).

| Scenario | Policy | Start | Command target $(v_x, v_y, \omega)$ | Pass if |
|---|---|---|---|---|
| rise | rise-stand | **fold** | (0, 0, 0) | risen within 4 s; **stand transition reached within 5 s**; then mean speed < 0.05 m/s |
| stand | stand-drive-turn | handoff | (0, 0, 0) | mean speed < 0.05 m/s; mean tilt < 5° |
| drive | stand-drive-turn | handoff | (3.0, 0, 0) | mean speed error < 0.15 m/s; mean yaw-rate error < 0.15 rad/s |
| strafe | stand-drive-turn | handoff | (0, 3.0, 0) | mean speed error < 0.1 m/s |
| turn | stand-drive-turn | handoff | (0, 0, 4.0) | mean yaw-rate error < 0.1 rad/s |
| drive_turn | stand-drive-turn | handoff | (3.0, 0, 4.0) | speed error < 0.1 m/s and yaw-rate error < 0.1 rad/s |
| omni | stand-drive-turn | handoff | (3.0, 3.0, 4.0) | speed error < 0.15 m/s and yaw-rate error < 0.15 rad/s |
| push_stand, push_drive | (none yet) | stand | (0, 0, 0) / (2.0, 0, 0) | see §9.3 |

How these are measured:
- **Capped targets.** Command and push targets are **capped at the current curriculum levels**. The targets are the range limits, so after the cap each evaluation tests the **edge of the range currently being trained**. For example, in the drive stage at ±1.8 m/s, the drive scenario commands 1.8 m/s.
- **Settled window.** Speed and tracking errors are averaged from 1 s after the command starts (`TRACK_SETTLE_S`). After a rise, the command starts only after the rate-limit release and the 1 s settle. Tilt is averaged from the moment the robot has risen.
- **Relaxed limits.** Speed-error limits are relaxed to 5% of the commanded speed when that is larger (`EVAL_V_ERR_REL`). At 3 m/s the drive limit is therefore still 0.15 m/s, while the turn limit at 4 rad/s becomes 0.2 rad/s.
- **Errors.** Speed error is $\lVert v^{\text{cmd}}_{xy} - v_{xy}\rVert$ in the heading frame. Yaw-rate error is $\lvert \omega^{\text{cmd}} - \omega_z\rvert$.
- **Stepping.** Each episode also records stepping events: a wheel off the ground for at least 0.05 s.

### 11.3 What the evaluation decides

- **Curriculum.** Only the deterministic result of the **gating** scenarios drives the curriculum.
- **Best checkpoint.** `training_current_best.pt` is replaced when a new evaluation ranks higher by, in order:
  1. whether it passed its stage;
  2. the curriculum level it passed (stage, then the sum of ranges, rise depth and push strength);
  3. the fraction of scenarios passed;
  4. mean return.

  A failing evaluation never displaces a passing one.
- **Stopping rule.** Training stops with success when the curriculum is in its final stage at its limit (for rise-stand also at rise depth 1.0) and **every gating scenario passes in 2 evaluations in a row** (`SUCCESS_STREAK`). Otherwise it runs until `--iters`.

### 11.4 Noisy evaluation

Right after each evaluation, the **same scenarios** run again with the training-time policy: sampled actions at the current std, plus observation noise. It is **logged only**: it doesn't gate the curriculum, choose the best checkpoint, or go into `eval_scenarios.csv`.

What it tells you:
- **Noisy survives as long as the deterministic eval, but fails the tight speed limits.** That's expected at a std of about 0.2, because the sampled jitter makes the robot creep over 0.05 m/s.
- **Noisy passes where the deterministic eval fails.** The policy relies on the exploration noise: the mean action alone is a different, worse controller.
- **Noisy survives much less.** The policy is fragile to the noise it trains with.

---

## 12. Run outputs, checkpoints and the chain

### 12.1 Files

Each run writes to `weights/<policy>/run_<mon><day>_<h>.<mm><am|pm>/` (with `_2`, `_3`, … if the name exists):

| File | Contents |
|---|---|
| `training_current_best.pt` | Best checkpoint so far (§11.3) |
| `t<N>_<time>.pt` | Snapshot every 100 iterations (`SAVE_EVERY`) and at the end |
| `it<N>_<time>.txt` | The full training log up to iteration N, written with each snapshot |
| `debug.csv` | One row per evaluation (columns below) |
| `eval_scenarios.csv` | One row per evaluation episode (columns below) |
| `debug_plots.png` | Return, reward, survival, time per evaluation and SimSpeed, written when the run ends |

**`debug.csv`:** `It`, `Eval` (mean return), `Best`, `Reward` (per step), `Survival` (s), `Elapsed`, `Delta` (s since the previous evaluation), `SimSpeed` (simulated ÷ wall-clock seconds, training plus evaluation), `TrainEpLen`, `TrainEps`, `RiseRate`, `RiseTime`, `TrainRiseRate`, `HandoffRate`, `HandoffTime` (fold-start eval episodes that reached the stand transition, and when), `TrainHandoffRate`.

**`eval_scenarios.csv`:** `It`, `Scenario`, `Seed`, `Passed`, `Survived`, `RiseTime`, `HandoffTime`, `MeanSpeed`, `MeanVErr`, `MeanWErr`, `MeanTilt`, `MaxSettle` (worst push settle time), `StepEvents`, `CmdV`, `CmdVy`, `CmdW` (after capping), `Push`.

### 12.2 Log lines

Each evaluation prints a block like this (rise-stand):

```
=== Iter  120  |   1450.2s elapsed (+120.3s, sim  8.9x) ====================
  eval     return    61.20 (best 61.20)   reward/step +0.0612   survived 10.00s / 10s
           rise 100% in 1.45s   stand transition 100% at 3.10s   (train 96% /  88%)
  train    410 episodes, mean length  6.40s
  scenarios  rise 6/6 (+0.0, +0.0, +0.0)
  recent   10.0s @ (+0.00, +0.00, +0.00)   ...
  reward/s + lin_vel_tracking +6.586  ...  stand_pose +3.120  handoff_bonus +1.000  positive_clip +0.007
           - z_vel -0.001  ...  stand_still -0.013
  critic   explained variance +0.97   policy std 0.262
  noisy    survived 10.00s (eval 10.00s)   rise 4/6
  curriculum advanced to stage hold: stage 2/2 hold
  next     cmd stage 2/2 hold   rise depth 1.0
```

(Illustrative values.)

| Line | Meaning |
|---|---|
| `=== Iter` | Iteration, wall-clock time, time since the last evaluation, SimSpeed |
| `eval` | Mean deterministic return, the best checkpoint's return, reward per step and survival, over all evaluation episodes (gating and monitored) |
| `rise` | Fold-start eval episodes: the fraction that rose and their mean rise time, and the fraction that reached the **stand transition** and when. `train` gives the same two fractions for fold and mid training episodes since the last evaluation |
| `train` | Training episodes finished since the last evaluation and their mean length |
| `scenarios` | Passed / total per scenario, with the (capped) command used |
| `recent` | The last 4 training episodes: length @ each command it was given, in order. A short episode with no commands is one that ended before it rose |
| `reward/s +` / `-` | Every active reward term over the evaluation, weighted and **per second**, so it compares with the weights. `positive_clip` is what the ≥ 0 clip added back; large values mean many steps had a negative rate sum |
| `critic` | Explained variance of the critic, and the current action std |
| `noisy` | The noisy evaluation (§11.4) |
| `curriculum` | Only when something changed: `widened`, `narrowed` or `advanced to stage …` |
| `next` | The curriculum state for the next iterations: stage (and ranges for stand-drive-turn), rise depth, and the stepping events seen in this evaluation |

### 12.3 Checkpoints, resuming and warm starts

A checkpoint holds:
- the policy, critic and both optimizers;
- the normalizer statistics;
- metadata: iteration, best return, curriculum state;
- a **fingerprint**: **the policy name**, the observation layout, the policy's action mapping (stand pose and its action scales), decimation, command encoding, hidden sizes, and a hash of `scene.xml` with line endings normalized.

Loading a checkpoint whose fingerprint differs raises `IncompatibleCheckpoint` and names what changed. Changing the network size, action scales, observation layout or the robot model therefore needs a fresh run. Checkpoints of the single-policy trainer carry no policy name and are rejected.

- **`--load CKPT` resumes** a run of the **same** policy: all of the above, the current learning rates, the curriculum where it was, the std at its floor, written to a **new** run folder.
- **`--init CKPT` warm starts** a new run from a checkpoint of **any** policy. Only the network shapes and inputs must match; the policy name and action mapping may differ. It takes the policy, critic and normalizer, rescales the policy's leg outputs if the action scales differ (`PolicyNetwork.rescale_leg_actions`: same joint targets for small actions), and starts fresh optimizers, a fresh curriculum and the std schedule from the top. The intended use is stand-drive-turn from rise-stand, which can already balance.

Checkpoints are written to a temporary file and swapped in, so `play.py` never reads a half-written file.

### 12.4 Replay, the chain check and teleoperation

- **`train.py --view_result --load CKPT`** replays one checkpoint's deterministic policy in real time. The checkpoint names its policy.
  - `--pose fold|stand|handoff` sets the start pose (default: fold for rise-stand, stand otherwise). It prints when the stand transition is reached.
  - `--cmd VX VY W` fixes the command once risen. Without it, a random command at the full ranges is drawn every 10 s.
- **`chain.py`** checks the chain headless. Each episode starts from the fold with the evaluation's randomization (seeds 1000, 1001, …), rises under rise-stand and hands over at the stand transition. Then it drives a script under stand-drive-turn: stand 2 s, forward 4 s, backward 4 s, strafe 4 s, turn 4 s, stop 3 s. Commands are `--frac` (default 0.5) of the drive checkpoint's trained ranges, and untrained axes are skipped. It prints rise and handoff times, the mean tracking error per segment, falls, and whether the robot is back in the stand transition after the stop. It exits 0 when every episode handed over and finished without falling. With `--drive none` (or no drive checkpoint yet) it only checks that the stand transition is reached.
- **`play.py`** drives the chain with the keyboard. By default it uses the newest compatible `training_current_best.pt` of each policy (under `weights/<policy>/`). Pass `--rise` / `--drive CKPT` (or `none`) to choose. It starts and resets from the fold (`--pose stand` to start standing under stand-drive-turn). The status panel shows which policy is in control and when the handoff happened.

  | Key | Effect |
  |---|---|
  | W / S (hold) | forward / backward ($v_x$) |
  | A / D (hold) | strafe left / right ($v_y$) |
  | ← / → (hold) | turn left / right ($\omega$) |
  | ↑ / ↓ | speed cap ± 10% of the trained ranges |
  | Space | stop |
  | Delete | reset |

  - Held keys ramp the command at a fixed acceleration and release back to 0. Holding needs Windows; elsewhere each tap steps the command by 10% of the range.
  - Commands are clamped to the ranges the stand-drive-turn checkpoint was trained to (from its curriculum metadata). Pass `--full_range` to go beyond them.
  - Until the handoff the command is 0.
  - `--debug_keys` prints raw key codes.
  - Ctrl + right-drag pushes the robot. After a fall it resets after 1 s.

---

## 13. Status and results

### 13.1 Multi-policy (this branch, from December 3, 2026)

| Policy | Runs | Outcome |
|---|---|---|
| rise-stand | `run_dec3_2.30pm`, `run_dec3_3.03pm`, with `stand_pose` as a penalty | Rose from the full fold in about 1.4 s by iteration 140, then drove off at 5–9 m/s; by iteration 200 it stayed folded until the rise timeout. Cause: the unbounded `stand_pose` penalty swamped the ≥ 0 clip (§7.2). Now a bounded reward; not retrained yet |
| stand-drive-turn | — | not trained yet; planned warm start from rise-stand |

**Throughput:** about 6–12× real time on the CPU with 32 environments. Rising episodes are short early in training (under 1 s while the policy still falls), which costs resets. Running two trainings at once roughly halves each one's speed.

### 13.2 History: the single-policy trainer (`one-policy` branch, runs in `archive/weights/`)

One command-conditioned policy had to rise, stand, drive, strafe, turn and recover from pushes, in a six-stage curriculum (rise, stand, drive, lateral, drive_turn, push).

| Runs | Setup | Outcome |
|---|---|---|
| `run_dec1_2.53pm` | Before rising was added: 3 stages (stand, drive, drive_turn), commands $(v, \omega)$, stand starts only | Reached the final stage: drive ±1.0 m/s and turn ±0.5 rad/s passing, in 1,000 iterations |
| Dec 2 – Dec 3 morning (about 20 runs) | Rising added; 6 stages; std decayed to a floor of 0.05–0.08 | Stalled either in the rise stage or in the drive stage at ±0.3 – ±0.8 m/s |
| `run_dec3_10.59am` | `STD_SCHEDULE` (0.3, 0.15, 300), restarted per stage | **Full-fold rise by iteration 80** (100% in about 1.42 s). Drive widened to ±1.8 m/s at std 0.25, **then collapsed as the std decayed** to 0.15; the noisy evaluation passed drive while the deterministic one failed |
| `run_dec3_1.37pm` | Resumed at drive ±1.3 m/s, std floor 0.25, linear `stand_still` | The last single-policy run: by iteration 100 drive had narrowed to ±0.8 m/s and the rise scenario failed 0/3 |

Lessons carried over: the rise rate limit and rise refund, the high std floor, the linear `stand_still` term, the drive scenario's yaw-rate check, and the observation and network design. That rising and standing trained reliably while driving didn't is part of why they are now separate policies. Lateral driving, turning and push recovery were never reached with rising in the same network.

### 13.3 Known issues and open questions

1. **The stand transition limits are a first guess.** The hold time, joint tolerances and rate limits (§3.2) aren't tuned. Too tight, and rise-stand takes long to reach it; too loose, and stand-drive-turn must cover more. `chain.py` and the `HandoffRate` / `HandoffTime` columns show how rise-stand copes.
2. **Deterministic vs. noisy gap** (from the single-policy trainer). In stalled drive stages the noisy evaluation passed while the deterministic one failed. The std floor of 0.25 is meant to keep policies out of that regime.
3. **At 1.8 m/s the single policy undershot** (mean speed 1.60–1.65 m/s against 1.8). stand-drive-turn may hit the same limit.
4. **Placeholders.** Motor torques, armature, friction and sensing latency are not yet hardware values. Base linear velocity and height are observed directly; on hardware they would need an estimator.
5. **One expected test failure.** `test_fold_pose_rests_on_body_and_wheels` is marked `xfail`: the fold now sits on the wheels, not on the body and wheels.

---

## 14. Code reference

**[classes.py](classes.py)**

| Name | Purpose |
|---|---|
| `policy_spec` | A `POLICIES` entry with every default filled in, validated |
| `convert_action` | Re-express an action for another leg action scale (same targets), for the handoff |
| `STANDING_POSES` | Start poses that begin risen: `stand`, `handoff` |
| `mirror_obs`, `mirror_action` | Left-right mirror of observations and actions, for the symmetry loss |
| `CommandSampler.sample` | Draw a command type from the stage mix, then uniform components within the current ranges |
| `PushSchedule` | The shared push strength $P_{\max}$ |
| `RobotModel.__init__`, `use_policy` | Load the scene; find bodies, geoms, joints and actuators; read joint ranges and torque limits; compute the target height and rise rate limits. `use_policy` sets the policy's reward weights, episode length and action scale |
| `RobotModel.reset` | Pick a pose (stage mix or hard starts), apply domain randomization, sample a handoff start, place on the floor, set `start_action`, and reset rise, transition, command, push and stepping state |
| `_handoff_joints`, `_handoff_velocities` | Handoff start sampling (§9.2) |
| `at_stand_transition`, `transition_ready`, `_update_transition` | The stand transition (§3.2) and its hold timer |
| `leg_targets`, `leg_action_for_pose` | Leg action → joint targets, and the inverse |
| `apply_action` | One policy step: rate limit while rising, 4 physics steps of PD control, contact scan, rise detection or stepping tracking, command start, settle and resampling, pushes, transition tracking |
| `_update_rise`, `_track_wheel_air` | Risen detection; stepping events |
| `_next_push`, `_push`, `_apply_pushes` | Random or scripted pushes, only once risen |
| `terminated`, `terminal_penalty` | The termination rules and the crash or timeout penalty |
| `_scan_contacts` | One pass over contacts: wheel forces, body and leg floor contact, self-contacts |
| `observe`, `add_observation_noise` | The 43-number observation and its training noise |
| `heading_velocity`, `tracking_errors` | Forward and lateral speed in the heading frame, yaw rate, and the command errors |
| `_new_command` | Fixed, sampled or zero command, resampled every 10 s |
| `step_reward`, `_reward_term`, `_term_active`, `_support_error` | The reward (§7) |
| `PolicyNetwork` | `act` (deterministic), `sample` (training), `evaluate` (log-probability of stored raw actions), `set_std`, `project_std`, `rescale_leg_actions` (warm start) |
| `ValueNetwork` | The critic |
| `RunningNorm` | Observation statistics with fixed-scale blocks |

**[train.py](train.py)**

| Name | Purpose |
|---|---|
| `Agent.create`, `Agent.save` | Build fresh networks for a policy, resume one (`--load`), or warm start one from any policy (`--init`); save a checkpoint |
| `VecCollector.collect` | Step all environments with a batched policy and return a time-major `RolloutBatch` |
| `make_collector` | Build the policy's training environments, sharing one command sampler and push schedule |
| `RiseCurriculum`, `PushCurriculum`, `CommandCurriculum` | The curricula (§10); `CommandCurriculum` runs the policy's stages |
| `compute_gae`, `ppo_update`, `_policy_step` | GAE and the PPO update (clipped surrogate, symmetry loss, KL early stop, critic MSE) |
| `scenario_specs`, `run_eval_batch`, `scenario_passed`, `evaluate`, `EvalResult`, `make_eval_robots` | Build the policy's capped scenario runs, run them in lockstep (deterministic or noisy), apply the pass rules, aggregate |
| `EvalTracker` | Log block, `debug.csv`, `eval_scenarios.csv`, `debug_plots.png` |
| `train`, `_train_loop` | Set up and run the training loop for one policy |
| `view_result` | Real-time replay of one checkpoint |

**[chain.py](chain.py)**

| Name | Purpose |
|---|---|
| `PolicyChain` | `reset` (from the fold under rise-stand, or standing under stand-drive-turn) and `step(cmd)`, with the handoff at the stand transition (§3.4) |
| `load_policy`, `LoadedPolicy` | A checkpoint of a given policy, ready to act |
| `find_latest_checkpoint`, `trained_ranges` | Newest compatible best checkpoint of a policy; the command ranges a checkpoint was trained to |
| `command_script`, `run_episode`, `main` | The headless end-to-end check (§12.4) |

**[functions.py](functions.py)**

| Name | Purpose |
|---|---|
| `model_fingerprint`, `action_mapping`, `checkpoint_policy` | The per-policy compatibility key stored in every checkpoint, and the policy a checkpoint names |
| `save_checkpoint`, `load_checkpoint`, `IncompatibleCheckpoint` | Atomic save; load with fingerprint and policy check (or the looser warm-start check) |
| `RunLogger` | Run folder under `weights/<policy>/`, log lines, `save_log`, `save_weights` (snapshot), `save_best` |

**[play.py](play.py):** `Teleop` (keyboard command state), `windows_key_state` (held-key polling), `play` (the chain in the viewer).

**Training loop (one policy):**

```mermaid
flowchart TD
    S([python train.py --policy P]) --> INIT["Agent.create (new, --load or --init), RunLogger.create(P),<br/>32 training robots + evaluation robots, curricula (restored on --load)"]
    INIT --> LOOP{"iteration < --iters ?"}
    LOOP -- no --> END["final snapshot, log, plots; exit 1"]
    LOOP -- yes --> STD["set the action std from the schedule"]
    STD --> COL["VecCollector.collect: 8,192 transitions"]
    COL --> UPD["ppo_update: GAE, 5 epochs (policy stops at KL 0.02)"]
    UPD --> EV{"iteration % 10 == 0 ?"}
    EV -- no --> SV
    EV -- yes --> E["evaluate (deterministic): stage's gating + monitored scenarios × the policy's seeds"]
    E --> BEST["rank → training_current_best.pt; log block; CSVs"]
    BEST --> NZ["noisy evaluation (logged only)"]
    NZ --> CUR["CommandCurriculum.update (gating pass?)<br/>RiseCurriculum.update (rise-stand: training mid-start rise rate)"]
    CUR --> OK{"final stage at limit and<br/>all gating scenarios pass 2× in a row?"}
    OK -- yes --> WIN["success checkpoint; exit 0"]
    OK -- no --> SV{"iteration % 100 == 0 ?"}
    SV -- yes --> SNAP["t&lt;N&gt;.pt + it&lt;N&gt;.txt"] --> LOOP
    SV -- no --> LOOP
```

---

## 15. Tests

`python -m pytest tests` runs 117 tests (116 pass, 1 expected failure, §13.3) in about 25 s.

| File | Tests | What it checks |
|---|---|---|
| [test_model.py](tests/test_model.py) | 32 | Joint ranges, URDF vs MJCF bodies and joints, generator output, poses resting correctly, the action residual (both policies' scales; the fold and the transition edges in reach), reset clearance and start action, holding the fold or stand, fold compactness |
| [test_physics.py](tests/test_physics.py) | 13 | Actuators and torque limits, decimation, substep contact detection, rise detection, push timing and strength, mid poses and hard-start tilt, stepping events |
| [test_policies.py](tests/test_policies.py) | 28 | Policy specs and how they split the task, switching policies, the stand transition (each condition, the hold, `stand_pose`, `handoff_bonus`), handoff starts staying inside it and reaching its edges, per-policy checkpoints and run folders, warm-start rescaling, resume checks |
| [test_training.py](tests/test_training.py) | 31 | Normalization, GAE, the collector, PPO, commands and their fixed-scale encoding, the reward, checkpoint fingerprints, both policies' curricula, evaluation scenarios and pass rules |
| [test_play.py](tests/test_play.py) | 13 | Teleop key handling and ramps, trained-range clamping, per-policy checkpoint discovery (skipping incompatible, other-policy or corrupt files), the chain's handoff, `convert_action`, the chain check's command script |

---

## References

[1] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. *Proximal Policy Optimization Algorithms.* arXiv:1707.06347, 2017.
[2] J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel. *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* ICLR, 2016.
[3] E. Todorov, T. Erez, Y. Tassa. *MuJoCo: A physics engine for model-based control.* IEEE/RSJ IROS, 2012.
[4] T. Haarnoja, A. Zhou, P. Abbeel, S. Levine. *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor.* ICML, 2018.

## License

MIT. See [LICENSE](LICENSE).
