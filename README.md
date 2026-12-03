# companion: one policy that rises, stands, drives, strafes, turns and recovers from pushes on a wheeled biped

This repository trains **one command-conditioned neural-network policy** for a 7.6 kg wheeled biped simulated in MuJoCo [3]. Each leg has four actuated joints (hip pitch, hip roll, hip yaw, knee) and ends in a driven wheel. The same network is trained to:

1. **rise** from a folded sitting pose,
2. **stand** still on a zero command,
3. **drive** forward and backward, **strafe** sideways (by steering the wheels with hip yaw) and **turn**, following a command $(v_x, v_y, \omega)$,
4. **recover from pushes**.

Training uses Proximal Policy Optimization (PPO) [1] with Generalized Advantage Estimation (GAE) [2], domain randomization, a six-stage curriculum, and fixed evaluation scenarios that gate the curriculum.

**Status (December 3, 2026).** Rising and standing are learned reliably. The best run reached forward driving at ±1.8 m/s before regressing as its exploration noise decayed. The lateral, turning and push stages have not been reached yet with rising included. See [§12](#12-status-and-results).

---

## Contents

1. [Quick start](#1-quick-start)
2. [Repository layout](#2-repository-layout)
3. [Robot](#3-robot)
4. [Observations, actions and networks](#4-observations-actions-and-networks)
5. [Episodes: resets, rising, commands, termination](#5-episodes-resets-rising-commands-termination)
6. [Reward](#6-reward)
7. [PPO](#7-ppo)
8. [Domain randomization, pushes and hard starts](#8-domain-randomization-pushes-and-hard-starts)
9. [Curriculum](#9-curriculum)
10. [Evaluation](#10-evaluation)
11. [Run outputs and how to read the log](#11-run-outputs-and-how-to-read-the-log)
12. [Status and results](#12-status-and-results)
13. [Code reference](#13-code-reference)
14. [Tests](#14-tests)

---

## 1. Quick start

Requirements are in [requirements.txt](requirements.txt) (NumPy, MuJoCo 4.0.1, PyTorch 2.15, matplotlib, pytest). Use a Python ≥ 3.10 virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

| Task | Command |
|---|---|
| Train headless | `python train.py --iters 1500` |
| Train while watching environment 0 | `python train.py --view_train --iters 1500` |
| Resume a run (policy, critic, optimizers, normalizer and curriculum) | `python train.py --iters 1500 --load weights\run_...\training_current_best.pt` |
| Replay a checkpoint | `python train.py --view_result --load CKPT --pose fold --cmd 1.0 0 0` |
| Drive a checkpoint with the keyboard | `python play.py` (newest compatible best checkpoint) or `python play.py --load CKPT` |
| Throughput benchmark | `python bench.py` |
| Unit tests | `python -m pytest tests` |
| Regenerate the robot model | `python tools/generate_model.py` |

`--iters` defaults to 200 and `--seed` to 0. Training runs on the CPU on purpose: each step is one small batch of 32 observations, so a GPU only adds copies.

---

## 2. Repository layout

| Path | Contents |
|---|---|
| [globals.py](globals.py) | **All configuration**: poses, rise settings, termination, action scales, commands, curriculum stages, observation layout and noise, network sizes, reward weights and phases, PPO hyperparameters, evaluation scenarios, domain randomization |
| [classes.py](classes.py) | `RobotModel` (MuJoCo wrapper: reset, act, observe, reward, terminate), `CommandSampler`, `PushSchedule`, `PolicyNetwork`, `ValueNetwork`, `RunningNorm`, mirror-symmetry maps |
| [train.py](train.py) | Rollout collection, PPO update, the three curricula, evaluation, logging, the training loop and the command line |
| [functions.py](functions.py) | Checkpoint save/load with a compatibility fingerprint; `RunLogger` (run folder, log, snapshots) |
| [play.py](play.py) | Keyboard teleoperation of a trained policy in the MuJoCo viewer |
| [bench.py](bench.py) | Collection and update throughput |
| [tools/generate_model.py](tools/generate_model.py) | Generates [scene.xml](scene.xml) and [robot.urdf](robot.urdf) from one `PARAMS` table |
| [tests/](tests/) | 82 unit tests (§14) |
| `weights/run_<date>_<time>/` | One folder per training run (§11) |
| [archive/](archive/) | Earlier standalone stand / drive / spin controllers and their runs. Not used by the current trainer |

---

## 3. Robot

### 3.1 Model

The robot is **generated** by [tools/generate_model.py](tools/generate_model.py), which writes both `scene.xml` (MJCF, loaded by the trainer) and `robot.urdf`. To change the robot, edit `PARAMS` and re-run the script; don't edit the two files by hand. [tests/test_model.py](tests/test_model.py) checks that both files match the generator and agree with each other.

Changing `scene.xml` changes the checkpoint fingerprint (§11.3), so policies trained on the old model can no longer be loaded.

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

### 3.2 Poses

Poses are per leg (hip pitch, hip roll, hip yaw, knee) in radians and apply to both legs.

| Pose | Joints | Description |
|---|---|---|
| `FOLD_POSE` | (−π/2, 0, 0, 2.7) | Sitting fold. The thighs point forward, the shins fold back under them, and the robot sits on its wheels, which rest against the hip roll motors. The torso bottom is about 0.17 m off the floor (base at 0.255 m). The fold can tip forward onto the knees (about 33°). |
| `STAND_POSE` | (−0.572, 0, 0, 1.0) | Nominal stance. Hip pitch is solved so the COM sits over the wheel axle with the torso upright. Base at **0.650 m, the target height**. |
| `mid` | `stand + depth × (fold − stand)` | Training starts partway down, with `depth` set by the rise curriculum (§9.2). |

At every reset the robot is placed with its lowest part 2 mm above the floor (`START_CLEARANCE`).

### 3.3 Actuation and control rate

The policy outputs $a \in [-1, 1]^{10}$ at **100 Hz**: one policy step is held for `DECIMATION` = 4 physics steps of 2.5 ms.

**Legs** (components 1–8) are joint targets, a **residual around `STAND_POSE`**:

$$q^{\text{target}} = \operatorname{clip}\big(q^{\text{stand}} + a \cdot s,\ \pm q^{\text{half}}\big), \qquad \tau = \operatorname{clip}\big(K_p (q^{\text{target}} - q) - K_d \dot q,\ \pm \tau^{\max}\big)$$

- $a = 0$ holds the stance. The PD torque is recomputed every physics step, with $K_p$ = 40 N·m/rad and $K_d$ = 2 N·m·s/rad.
- `LEG_ACTION_SCALE` $s$ = (1.1, 0.1, 1.65, 1.8) rad for (hip pitch, hip roll, hip yaw, knee).
  - Hip pitch and knee reach the fold.
  - Hip yaw reaches ±94°, so the wheels can be turned sideways for strafing.
  - Hip roll is limited to ±0.1 rad: at ±0.25 the policy rolled both hips inward while driving, hit the hip yaw motors on the torso and fell.

**Wheels** (components 9–10) are torques: $\tau = a \cdot \tau^{\max}_{\text{wheel}}$.

**While rising** the leg targets are rate-limited (§5.2).

---

## 4. Observations, actions and networks

### 4.1 Observation (43 numbers)

In the order of `OBS_LAYOUT` ([globals.py](globals.py)). In training, uniform noise $\mathcal U(-s, s)$ is added to the blocks that have a noise value. Evaluation and replay use clean observations, except the noisy evaluation (§10.4).

| Block | Dim | Noise s | Notes |
|---|---|---|---|
| Command $(v_x, v_y, \omega)$ | 3 | — | encoded as symlog: $\operatorname{sign}(c)\ln(1 + \lvert c\rvert/0.5)$ (0.3 → 0.47, 1 → 1.10, 10 → 3.04) |
| Gravity direction, body frame | 3 | 0.05 | |
| Base linear velocity, body frame | 3 | 0.1 m/s | |
| Base angular velocity, body frame | 3 | 0.2 rad/s | |
| Leg joint positions | 8 | 0.01 rad | |
| Leg joint velocities | 8 | 1.5 rad/s | |
| Wheel velocities | 2 | 0.1 rad/s | |
| Previous action | 10 | — | |
| Base height | 1 | — | |
| Wheel normal contact force ÷ half the body weight | 2 | — | |

**Normalization (`RunningNorm`):**
- Running mean and variance (Welford, batched with Chan et al.'s parallel form), updated during collection, frozen during evaluation and replay, and saved in every checkpoint.
- Normalized values are clipped to ±5 (`OBS_CLIP`).
- The **command block uses a fixed scale of 1 instead of running statistics** (`OBS_FIXED_SCALE`). In the stand stages commands are always 0, so a running std would collapse and the first non-zero command would clip to ±5.

### 4.2 Networks

```mermaid
flowchart LR
    O["observation (43)"] --> N["RunningNorm"]
    N --> P["Linear 43→256, tanh<br/>Linear 256→128, tanh<br/>Linear 128→10 = μ"]
    P --> G["Gaussian N(μ, σ²)<br/>σ from STD_SCHEDULE"]
    G --> T["tanh"] --> A["action ∈ [-1,1]^10"]
    N --> V["Linear 43→256, tanh<br/>Linear 256→128, tanh<br/>Linear 128→1"] --> VAL["value V(o)"]
```

- **Policy (`PolicyNetwork`):** tanh-squashed Gaussian [4]. A raw sample $u \sim \mathcal N(\mu, \sigma^2)$ becomes $a = \tanh u$. The log-probability includes the correction $-\sum \log(1 - \tanh^2 u)$. Evaluation, replay and `play.py` act deterministically with $a = \tanh \mu$.
- **Value (`ValueNetwork`):** a separate MLP with the same hidden sizes (`POLICY_HIDDEN` = `VALUE_HIDDEN` = (256, 128)). At 64×64 one policy couldn't hold rising, standing and driving at once.

### 4.3 Exploration noise (action std)

The std is **not learned**. It follows `STD_SCHEDULE = (0.3, 0.25, 300)`: it falls linearly from 0.3 to 0.25 over 300 iterations, then holds.
- The schedule **restarts at every curriculum stage change**, so each new skill is learned with more exploration.
- A **resumed** run (`--load` with curriculum state) starts at the floor (0.25). Restarting at the high std made trained policies drift to a cautious crouch.
- **The floor stays high on purpose.** With floors of 0.08 and then 0.15, the drive stage collapsed back to ±0.3 m/s as the std decayed (§12.1).
- `PolicyNetwork.MAX_STD` is set to the schedule's highest value. It is only a safety bound, for example on a checkpoint saved with a larger std.
- **History:** a learned std was pushed to its cap, and the policy learned to balance only with that noise. A std decayed once to 0.05–0.08 for the whole run left later stages too little exploration to learn driving (see §12).

### 4.4 Symmetry loss

The robot is left-right symmetric, so the policy should be too. The policy loss adds

$$0.5 \cdot \big\lVert \mu(\text{mirror}(o)) - \text{mirror}(\mu(o)) \big\rVert^2 \quad (\texttt{SYMMETRY\_COEF})$$

Mirroring swaps left and right legs and wheels and flips:
- hip roll and hip yaw;
- the y components of gravity and linear velocity;
- the x and z components of angular velocity;
- the $v_y$ and $\omega$ commands.

The maps are `mirror_obs` and `mirror_action` in [classes.py](classes.py). Observations are un-normalized, mirrored and re-normalized, because the normalizer's mean isn't itself symmetric.

---

## 5. Episodes: resets, rising, commands, termination

### 5.1 Episode and reset

An episode lasts at most **20 s** (2,000 policy steps). Reaching the limit is a **truncation**: GAE still bootstraps from the critic's value of the last state. 32 environments run at once and each resets independently when its episode ends.

The training start pose is sampled from the current stage's reset mix (`"poses"` in `CMD_STAGES`), or from `HARD_START_POSE_PROBS` once hard starts are on (§8). Reset noise: joint angles $\mathcal U(\pm 0.05)$ rad, all velocities $\mathcal N(0, 0.2^2)$. These are the same for training and evaluation, so the policy trains on what it is judged on.

### 5.2 Rising

A `fold` or `mid` start begins with `risen = False`; a `stand` start is risen immediately.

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

### 5.3 Commands

- **Until risen**, the command is (0, 0, 0).
- **After a rise**, once the rate limit has been released, the command stays 0 for another **1 s** (`CMD_SETTLE_S`). Sampled right at "risen", the policy learned to accelerate while still coming up, and fell.
- **From a stand start**, commands begin at t = 0.
- Then a new command is drawn every **10 s** (`CMD_RESAMPLE_SECONDS`).

`CommandSampler` first picks a command **type** from the current stage's mix, then draws each component the type uses uniformly within the current range:

| Type | Command |
|---|---|
| stand | (0, 0, 0) |
| straight | ($v_x$, 0, 0) |
| lateral | (0, $v_y$, 0) |
| turn | (0, 0, $\omega$) |
| combined | ($v_x$, $v_y$, $\omega$) |

The full mix (used from the drive_turn stage on) is stand 0.2, straight 0.2, lateral 0.15, turn 0.1, combined 0.35. The ranges are set by the curriculum (§9). Linear tracking is in the **heading frame**: the world frame rotated by the base's yaw.

### 5.4 Termination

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

## 6. Reward

### 6.1 Structure

$$r_t = \max\Big(0,\ \Delta t \sum_{i\in\text{rate}} k_i w_i \phi_i\Big) + \sum_{i\in\text{step-free}} w_i \phi_i \;-\; \text{rise refund} \;-\; \text{terminal penalty}$$

- **Rate terms** are multiplied by $\Delta t$ = 0.01 s, so their weights are **per second**. A second of perfect tracking earns about 16.5, so a perfect 20 s episode returns about 330.
- **The rate-term sum is clipped at ≥ 0** (`ONLY_POSITIVE_REWARDS`), so staying alive never costs reward. The log shows the amount added back as `positive_clip`.
- **Step-free terms** (`com_support`, `rise_progress`, `rise_bonus`) are potential differences or one-off events. They are unscaled, in return units, and added after the clip.
- **Rise refund:** if a fold or mid episode ends before rising, all `rise_progress` paid in that episode is taken back. Jumping up and tipping over at the top used to keep it.
- $k_i$ is a curriculum scale. Only `joint_acc` has one: 0.2 at the first stage rising linearly to 1.0 at the last (`REWARD_CURRICULUM`).
- A term with weight 0 isn't computed, and a term outside its phase is skipped.

### 6.2 Terms

Tracking kernel: $\exp(-e^2/\sigma^2)$ with $\sigma^2 = 1/16 + (0.05\,\lvert\text{cmd}\rvert)^2$ (`TRACKING_SCALE`, `TRACKING_REL`), so the width is 0.25 m/s at low speed and grows at high speed. The coarse kernel has $\sigma$ = 1.0 (`TRACKING_COARSE`).

| Term | $\phi$ | Phase | Weight |
|---|---|---|---|
| `lin_vel_tracking` | $\exp(-\lVert v^{\text{cmd}}_{xy} - v_{xy}\rVert^2/\sigma^2)$, heading frame | always | +7.5 |
| `ang_vel_tracking` | $\exp(-(\omega^{\text{cmd}} - \omega_z)^2/\sigma^2)$ | always | +4.0 |
| `lin_vel_coarse` | same error, wide kernel: after a range widen, the narrow kernel gave no gradient toward the new top speed | always | +2.5 |
| `ang_vel_coarse` | same error, wide kernel | always | +1.5 |
| `survival` | 1 | always | +1.0 |
| `com_support` (step-free) | $e_{t-1}^2 - e_t^2$, $e$ = horizontal COM distance from the line through the wheel centres | always | +2.0 |
| `rise_progress` (step-free) | height gained this step, counted only up to the target height and at most 0.2 m/s, ÷ target height | rising | +20.0 |
| `rise_bonus` (step-free) | 1 on the step the robot first counts as risen | always (fires once) | +10.0 |
| `z_vel` | $v_z^2$ | always | −0.5 |
| `ang_vel_xy` | $\omega_x^2 + \omega_y^2$ | always | −0.06 |
| `orientation` | $g_x^2 + g_y^2$ (projected gravity) | always | −20 |
| `stand_upright` | same as `orientation` | zero command (rising included) | −60 |
| `base_height` | $\lvert h_{\text{target}} - h\rvert$ | always | −10 |
| `joint_acc` | $\min(\sum \ddot q_{\text{leg}}^2,\ 3\times10^4)$ | risen | −5×10⁻⁵ × $k$ |
| `action_rate` | $\lVert a_t - a_{t-1}\rVert^2$ | always | −0.1 |
| `joint_torque` | $\sum \tau^2$, legs and wheels | always | −2.5×10⁻⁵ |
| `collision` | self-contacts (max over substeps) | risen | −30 |
| `torque_limit` | $\sum \max(0, \lvert\tau_{\text{PD}}\rvert - \tau^{\max})$, before clipping | always | −0.01 |
| `rise_vz` | $\max(0, \lvert v_z\rvert - 0.2)^2$ | rising | −20 |
| `stand_still` | $\lVert v_{xy}\rVert$ (linear: squared, it cost almost nothing at the 0.05 m/s pass limit) | risen, zero command | −5.0 |
| `lin_vel_smooth`, `wheel_symmetry` | — | — | 0 (off) |

Phases (`REWARD_PHASES`): **always**; **risen** (after rising); **rising** (before); **stand_cmd** (risen and command 0); **zero_cmd** (command 0, rising included).

Some design notes:
- Tracking is paid while rising too. The command is 0 then, so it rewards staying upright and still.
- `orientation` is light (−20) because driving needs some lean. The extra `stand_upright` term makes it −80 on a zero command; −20 alone let the robot stand 7–10° tilted.
- Nothing penalizes lifting a wheel, so stepping can emerge if it helps. Evaluation counts stepping events (§10).

---

## 7. PPO

| Setting | Value |
|---|---|
| Environments | 32 (`N_ENVS`), stepped together with one batched policy call per step |
| Transitions per update | 8,192 (`ROLLOUT_STEPS`) = 256 steps (2.56 s) per environment; episodes carry over between updates |
| γ / λ | 0.99 / 0.95 (discount horizon 1 s at 100 Hz) |
| Clip ε | 0.2 |
| Epochs / minibatch | 5 / 2,048 |
| Learning rate (Adam), policy / value | 2×10⁻⁴ / 1×10⁻³ (5×10⁻⁴ swung the policy between standing and falling) |
| KL early stop | the policy stops updating for this batch once the approximate KL on a minibatch exceeds 0.02 (`TARGET_KL`); the critic keeps training for all epochs |
| Entropy coefficient | 0 (the std is scheduled, §4.3) |
| Symmetry coefficient | 0.5 |
| Max gradient norm | 0.5 |

- **Advantages:** GAE along each environment's time series. The recursion stops at every episode end. The next state's value is zeroed only on termination, not on truncation. Advantages are normalized per batch.
- **Critic loss:** plain MSE to the GAE returns, without value clipping (ε = 0.2 is far too tight for unnormalized returns).
- **Diagnostics:** each update reports the critic's explained variance $1 - \operatorname{Var}(R - V)/\operatorname{Var}(R)$, measured before the update.

---

## 8. Domain randomization, pushes and hard starts

Applied at every randomized reset (training and evaluation):

| Parameter | Distribution |
|---|---|
| Floor sliding friction μ | $\mathcal U(0.5, 1.25)$; torsional 0.005 μ, rolling 0.0001 μ |
| Payload on the torso | $\mathcal U(-1, 1)$ kg |
| Start position x, y | $\mathcal U(-1, 1)$ m |
| Start joint angles | pose + $\mathcal U(\pm 0.05)$ rad |
| Start velocities | $\mathcal N(0, 0.2^2)$ on every DOF |

**Random pushes** (training, only in the push stage, only after rising): every $\mathcal U(2, 5)$ s, a sudden horizontal velocity change of $\mathcal U(0, P_{\max})$ m/s in a random direction, plus a yaw-rate kick of up to ±0.2 rad/s. $P_{\max}$ is set by the push curriculum (§9.3).

**Hard starts** (training, push stage, once $P_{\max} \ge 1.0$ m/s):
- the reset mix becomes 40% `mid`, 60% `stand`;
- mid starts are tilted up to 5° and stand starts up to 10°;
- stand starts also get a random horizontal velocity of up to 0.5 m/s.

Evaluation robots never get random pushes or hard starts. Only the push scenarios push them, at fixed times.

---

## 9. Curriculum

Three curricula run together, all updated after each evaluation (every 10 iterations):
- the **command curriculum**, which is staged and owns everything else;
- the **rise-depth curriculum**;
- the **push curriculum**.

### 9.1 Command curriculum (`CMD_STAGES`, `train.CommandCurriculum`)

Each stage sets:
- the training reset mix (`poses`);
- the command type mix (`types`);
- whether random pushes and hard starts are on;
- the evaluation scenarios that **gate** it (`scenarios`; `None` means all);
- scenarios that are only **monitored** (`monitor`: run and logged, not gating);
- what it grows (`grow`).

| # | Stage | Reset mix | Command types | Grows | Gated by | Monitored |
|---|---|---|---|---|---|---|
| 1 | rise | 60% mid, 40% stand | stand | rise depth → 1.0 (full fold) | rise, stand | — |
| 2 | stand | 50% mid, 50% stand | stand | — | rise, stand | — |
| 3 | drive | 20% mid, 80% stand | 25% stand, 75% straight | $v_x$: ±0.3 → ±3.0 m/s, steps of 0.5 | stand, drive | rise |
| 4 | lateral | 20% mid, 80% stand | 20% stand, 30% straight, 50% lateral | $v_y$: ±0.3 → ±3.0 m/s, steps of 0.25 | stand, drive, strafe | rise |
| 5 | drive_turn | 20% mid, 80% stand | full mix (§5.3) | $\omega$: ±0.3 → ±4.0 rad/s, steps of 0.25 | stand, drive, strafe, turn, drive_turn, omni | rise |
| 6 | push | 20% mid, 80% stand (hard starts later) | full mix | push strength → ≥ 1.5 m/s | **all scenarios** | — |

**Rules:**
- **Ranges.** When a stage starts, ranges grown by earlier stages are at their limits, the stage's own range is at its start (±0.3), and ranges not grown yet are 0. Stage 3 therefore drives straight only, and stage 4 adds strafing.
- **Widen.** After each evaluation in which **all of the stage's gating scenarios pass**, the stage's range widens by one step.
- **Narrow.** After **3 failing evaluations in a row** (`CMD_NARROW_AFTER`), it narrows by one step, never below its start. With 2, drive flip-flopped between ±0.3 and ±0.8 m/s. A stage is never demoted.
- **Advance.** Once the stage's quantity is at its limit, **2 passing evaluations in a row** (`CMD_STAGE_STREAK`) start the next stage. The rise and push stages wait for their own curricula to reach their limits.
- **Keep rising.** From stage 3 on, 20% of training episodes still start from `mid` (at full depth), rise, settle and then follow the sampled command, so the rise isn't forgotten. The rise is evaluated as a monitor, so a flaky rise doesn't block driving progress. The final push stage checks everything again.
- **Reward scale.** The `joint_acc` weight scale is set from the stage index: 0.2, 0.36, 0.52, 0.68, 0.84, 1.0.
- **Std.** The exploration std schedule restarts at each stage change (§4.3).
- **Saving.** The curriculum state (stage, ranges, rise depth, push strength) is saved in every checkpoint and restored by `--load`.

```mermaid
flowchart LR
    E["evaluation (every 10 iterations)"] --> P{"stage's gating<br/>scenarios all pass?"}
    P -- no --> F["fail streak +1<br/>3 in a row → narrow range"]
    P -- yes --> L{"stage at its limit?"}
    L -- no --> W["widen range<br/>(rise / push grow on their own)"]
    L -- yes --> S["pass streak +1<br/>2 in a row → next stage<br/>(std schedule restarts)"]
```

### 9.2 Rise-depth curriculum (`RiseCurriculum`)

`mid` starts go `depth` of the way from stand to fold: half the time exactly at `depth`, otherwise $\mathcal U(\text{depth}/2, \text{depth})$. After each evaluation it looks at the mid-start **training** episodes finished since the last evaluation (at least 10 are needed to decide):
- at least 80% rose: depth **+0.1**, up to 1.0 (the full fold);
- fewer than 40% rose: depth **−0.1**, down to 0.2.

It starts at 0.2. The rise *scenario* always starts from the full fold.

### 9.3 Push curriculum (`PushCurriculum`)

Active only in the push stage. $P_{\max}$ starts at 0.3 m/s. After each evaluation, survival over the `push_stand` and `push_drive` episodes sets the next step:
- survival ≥ 80%: **+0.1 m/s**, up to 2.5;
- survival < 50%: **−0.1 m/s**, down to 0.3.

Hard starts switch on at 1.0 m/s, and the stage's limit is 1.5 m/s (`SUCCESS_MIN_PUSH`).

---

## 10. Evaluation

### 10.1 When and how

Every 10 iterations, the **current stage's gating and monitored scenarios** run once per seed (42, 43, 44) on separate evaluation robots, so training episodes in progress aren't disturbed.
- All episodes step in lockstep with one batched, **deterministic** policy call per step: $a = \tanh\mu$, clean observations, frozen normalizer.
- Each episode is seeded by its seed, so its friction, payload, start offset and start noise are **the same at every evaluation**. A seed that is consistently worse has consistently harder conditions.
- Commands are fixed per scenario (no resampling).

### 10.2 Scenarios (`EVAL_SCENARIOS`)

Every episode must also **survive the full 20 s**.

| Scenario | Start | Command target $(v_x, v_y, \omega)$ | Pushes | Pass if |
|---|---|---|---|---|
| stand | stand | (0, 0, 0) | — | mean speed < 0.05 m/s; mean tilt < 5° |
| rise | **fold** | (0, 0, 0) | — | risen within 4 s; then mean speed < 0.05 m/s |
| drive | stand | (3.0, 0, 0) | — | mean speed error < 0.15 m/s; mean yaw-rate error < 0.15 rad/s |
| strafe | stand | (0, 3.0, 0) | — | mean speed error < 0.1 m/s |
| turn | stand | (0, 0, 4.0) | — | mean yaw-rate error < 0.1 rad/s |
| drive_turn | stand | (3.0, 0, 4.0) | — | speed error < 0.1 m/s and yaw-rate error < 0.1 rad/s |
| omni | stand | (3.0, 3.0, 4.0) | — | speed error < 0.15 m/s and yaw-rate error < 0.15 rad/s |
| push_stand | stand | (0, 0, 0) | 1.5 m/s at 5, 10, 15 s | speed below 0.1 m/s within 2 s of each push |
| push_drive | stand | (2.0, 0, 0) | 1.5 m/s at 5, 10, 15 s | mean speed error < 0.2 m/s |

How these are measured:
- **Capped targets.** Command and push targets are **capped at the current curriculum levels**. The targets are the range limits, so after the cap each evaluation tests the **edge of the range currently being trained**. For example, in the drive stage at ±1.8 m/s, the drive scenario commands 1.8 m/s.
- **Settled window.** Speed and tracking errors are averaged from 1 s after the command starts (`TRACK_SETTLE_S`). After a rise, the command starts only after the rate-limit release and the 1 s settle. Tilt is averaged from the moment the robot has risen.
- **Relaxed limits.** Speed-error limits are relaxed to 5% of the commanded speed when that is larger (`EVAL_V_ERR_REL`). At 3 m/s the drive limit is therefore still 0.15 m/s, while the turn limit at 4 rad/s becomes 0.2 rad/s.
- **Errors.** Speed error is $\lVert v^{\text{cmd}}_{xy} - v_{xy}\rVert$ in the heading frame. Yaw-rate error is $\lvert \omega^{\text{cmd}} - \omega_z\rvert$.
- **Stepping.** Each episode also records stepping events: a wheel off the ground for at least 0.05 s.

### 10.3 What the evaluation decides

- **Curriculum.** Only the deterministic result of the **gating** scenarios drives the command curriculum.
- **Best checkpoint.** `training_current_best.pt` is replaced when a new evaluation ranks higher by, in order:
  1. whether it passed its stage;
  2. the curriculum level it passed (stage, then the sum of ranges, rise depth and push strength);
  3. the fraction of scenarios passed;
  4. mean return.

  A failing evaluation never displaces a passing one. Returns from different stages test different scenarios, so they aren't compared directly.
- **Stopping rule.** Training stops with success when the curriculum is in its final stage at its limit (rise depth 1.0, push ≥ 1.5 m/s, all command ranges at their limits) and **every scenario passes in 2 evaluations in a row** (`SUCCESS_STREAK`). Otherwise it runs until `--iters`.

### 10.4 Noisy evaluation

Right after each evaluation, the **same scenarios** run again with the training-time policy: sampled actions at the current std, plus observation noise. It is **logged only**: it doesn't gate the curriculum, choose the best checkpoint, or go into `eval_scenarios.csv`.

What it tells you:
- **Noisy survives as long as the deterministic eval, but fails the tight speed limits.** That's expected at a std of about 0.2, because the sampled jitter makes the robot creep over 0.05 m/s.
- **Noisy passes where the deterministic eval fails.** The policy relies on the exploration noise: the mean action alone is a different, worse controller.
- **Noisy survives much less.** The policy is fragile to the noise it trains with.

---

## 11. Run outputs and how to read the log

### 11.1 Files

Each run writes to `weights/run_<mon><day>_<h>.<mm><am|pm>/` (with `_2`, `_3`, … if the name exists):

| File | Contents |
|---|---|
| `training_current_best.pt` | Best checkpoint so far (§10.3) |
| `t<N>_<time>.pt` | Snapshot every 100 iterations (`SAVE_EVERY`) and at the end |
| `it<N>_<time>.txt` | The full training log up to iteration N, written with each snapshot |
| `debug.csv` | One row per evaluation (columns below) |
| `eval_scenarios.csv` | One row per evaluation episode (columns below) |
| `debug_plots.png` | Return, reward, survival, time per evaluation and SimSpeed, written when the run ends |

**`debug.csv`:** `It`, `Eval` (mean return), `Best`, `Reward` (per step), `Survival` (s), `Elapsed`, `Delta` (s since the previous evaluation), `SimSpeed` (simulated ÷ wall-clock seconds, training plus evaluation), `TrainEpLen`, `TrainEps`, `RiseRate`, `RiseTime`, `TrainRiseRate`.

**`eval_scenarios.csv`:** `It`, `Scenario`, `Seed`, `Passed`, `Survived`, `RiseTime`, `MeanSpeed`, `MeanVErr`, `MeanWErr`, `MeanTilt`, `MaxSettle` (worst push settle time), `StepEvents`, `CmdV`, `CmdVy`, `CmdW` (after capping), `Push`.

### 11.2 Log lines

Each evaluation prints a block like this:

```
=== Iter  380  |   4507.1s elapsed (+101.1s, sim 11.7x) ====================
  eval     return   258.42 (best 258.42)   reward/step +0.1292   survived 20.00s / 20s
           rise 100% in 1.43s   (train 100%)
  train    45 episodes, mean length 18.45s
  scenarios  stand 3/3 (+0.0, +0.0, +0.0)   rise 3/3 (+0.0, +0.0, +0.0)   drive 3/3 (+1.3, +0.0, +0.0)
  recent   20.0s @ (-0.66, +0.00, +0.00)>(-0.94, +0.00, +0.00)>(-1.22, +0.00, +0.00)   ...
  reward/s + lin_vel_tracking +6.586  ang_vel_tracking +2.562  ...  positive_clip +0.007
           - z_vel -0.001  ...  stand_still -0.013
  critic   explained variance +0.97   policy std 0.231
  noisy    survived 20.00s (eval 20.00s)   stand 0/3   rise 0/3   drive 0/3
  curriculum widened: stage 3/6 drive: vx +-1.8 m/s, vy +-0.00 m/s, w +-0.00 rad/s
  next     cmd stage 3/6 drive: vx +-1.8 m/s, ...   rise depth 1.0   eval stepping events 9
```

| Line | Meaning |
|---|---|
| `=== Iter` | Iteration, wall-clock time, time since the last evaluation, SimSpeed |
| `eval` | Mean deterministic return, the best checkpoint's return, reward per step and survival, over all evaluation episodes (gating and monitored) |
| `rise` | Fraction of fold-start eval episodes that rose and their mean rise time; `train` is the same for fold and mid training episodes since the last evaluation |
| `train` | Training episodes finished since the last evaluation and their mean length |
| `scenarios` | Passed / total per scenario, with the (capped) command used |
| `recent` | The last 4 training episodes: length @ each command it was given, in order. A short episode with no commands is one that ended before it rose |
| `reward/s +` / `-` | Every active reward term over the evaluation, weighted and **per second**, so it compares with the weights. `positive_clip` is what the ≥ 0 clip added back; large values mean many steps had a negative rate sum |
| `critic` | Explained variance of the critic, and the current action std |
| `noisy` | The noisy evaluation (§10.4) |
| `curriculum` | Only when something changed: `widened`, `narrowed` or `advanced to stage …` |
| `next` | The curriculum state for the next iterations: stage and ranges, rise depth, push strength (in the push stage), and the stepping events seen in this evaluation |

### 11.3 Checkpoints and resuming

A checkpoint holds:
- the policy, critic and both optimizers;
- the normalizer statistics;
- metadata: iteration, best return, curriculum state;
- a **fingerprint**: the observation layout, the action mapping (stand pose and action scales), decimation, command encoding, hidden sizes, and a hash of `scene.xml` with line endings normalized.

Loading a checkpoint whose fingerprint differs raises `IncompatibleCheckpoint` and names what changed. Changing the network size, action scales, observation layout or the robot model therefore needs a fresh run.

`--load` restores all of the above, uses the current learning rates, continues the curriculum where it was, starts the std at its floor, and writes to a **new** run folder. Checkpoints are written to a temporary file and swapped in, so `play.py` never reads a half-written file.

### 11.4 Replay and teleoperation

- **`train.py --view_result`** replays the deterministic policy in real time.
  - `--pose fold|stand` sets the start pose.
  - `--cmd VX VY W` fixes the command once risen. Without it, a random command at the full ranges is drawn every 10 s.
- **`play.py`** drives a policy with the keyboard. By default it uses the newest run's compatible `training_current_best.pt`, skipping incompatible or unreadable ones.

  | Key | Effect |
  |---|---|
  | W / S (hold) | forward / backward ($v_x$) |
  | A / D (hold) | strafe left / right ($v_y$) |
  | ← / → (hold) | turn left / right ($\omega$) |
  | ↑ / ↓ | speed cap ± 10% of the trained ranges |
  | Space | stop |
  | Delete | reset |

  - Held keys ramp the command at a fixed acceleration and release back to 0. Holding needs Windows; elsewhere each tap steps the command by 10% of the range.
  - Commands are clamped to the ranges the checkpoint was trained to (from its curriculum metadata). Pass `--full_range` to go beyond them.
  - As in training, the command is held at 0 until the robot has risen and settled.
  - `--pose fold` starts and resets from the fold, and `--debug_keys` prints raw key codes.
  - Ctrl + right-drag pushes the robot. After a fall it resets after 1 s.

---

## 12. Status and results

### 12.1 History

| Runs | Setup | Outcome |
|---|---|---|
| `run_dec1_2.53pm` | Before rising was added: 3 stages (stand, drive, drive_turn), commands $(v, \omega)$, stand starts only | Reached the final stage: drive ±1.0 m/s and turn ±0.5 rad/s passing, in 1,000 iterations |
| Dec 2 – Dec 3 morning (about 20 runs) | Rising added; 6 stages; std decayed to a floor of 0.05–0.08 | Stalled either in the rise stage or in the drive stage at ±0.3 – ±0.8 m/s. The longest (2,000 iterations) swung between ±0.3 and ±0.8 with std pinned at 0.08 and never left the drive stage |
| `run_dec3_10.59am` | `STD_SCHEDULE` (0.3, 0.15, 300), restarted per stage, start clipped to 0.25; 32 environments | **Full-fold rise by iteration 80** (100% in about 1.42 s). Stand stage at 220, drive at 240. Drive widened to ±0.8 (270), ±1.3 (300), ±1.8 (320), passing at 1.8 m/s at 330 and 350, all at std 0.25. **Then it collapsed as the std decayed** (0.22 at 400, 0.15 from 550): narrowed back to ±0.3 by 470, rise briefly lost at 730–750, and bouncing between ±0.3 and ±0.8 at 860 when it was stopped. The noisy evaluation passed drive while the deterministic one failed. Best checkpoint: iteration 380 (drive stage, ±1.3 m/s) |
| Next (resumed from iteration 380) | Std floor raised to 0.25, linear `stand_still`, drive scenario also checks yaw rate | — |

**Throughput:** about 12× real time on the CPU with 32 environments, or roughly 10 s per iteration including evaluations. A 1,500-iteration run takes about 4 hours. Running two trainings at once roughly halves each one's speed.

### 12.2 Known issues

1. **Deterministic vs. noisy gap.** In stalled drive stages the noisy evaluation passes while the deterministic one fails: the mean action alone is a worse controller. The raised std floor is meant to keep the policy out of that regime, but it isn't verified yet.
2. **Recent changes are untested in training** (December 3, 2026):
   - `stand_still` was $-2\lVert v\rVert^2$ and is now $-5\lVert v\rVert$. Standing used to creep at 0.05–0.065 m/s against the 0.05 m/s limit, which failed the stand scenario that gates every stage.
   - The drive scenario now also requires yaw-rate error < 0.15 rad/s. Before, it passed while yawing at 0.2–0.4 rad/s, so this may make drive harder to pass at first.
   - The std floor is now 0.25.
3. **At 1.8 m/s the policy undershoots.** Drive failed mostly on tracking error (mean speed 1.60–1.65 m/s, error 0.15–0.22 m/s), not on crashes.
4. **Runs before December 3, 11:50 am had a clipped std.** `MAX_STD` was a fixed 0.25, so the schedule's 0.3 start never took effect. The cap now follows the schedule.
5. **Placeholders.** Motor torques, armature, friction and sensing latency are not yet hardware values. Base linear velocity and height are observed directly; on hardware they would need an estimator.
6. **One expected test failure.** `test_fold_pose_rests_on_body_and_wheels` is marked `xfail`: the fold now sits on the wheels, not on the body and wheels.

---

## 13. Code reference

**[classes.py](classes.py)**

| Name | Purpose |
|---|---|
| `mirror_obs`, `mirror_action` | Left-right mirror of observations and actions, for the symmetry loss |
| `CommandSampler.sample` | Draw a command type from the stage mix, then uniform components within the current ranges |
| `PushSchedule` | The shared push strength $P_{\max}$ |
| `RobotModel.__init__` | Load the scene; find bodies, geoms, joints and actuators; read joint ranges and torque limits; compute the target height and rise rate limits |
| `RobotModel.reset` | Pick a pose (stage mix or hard starts), apply domain randomization and hard-start tilt and velocity, place on the floor, and reset rise, command, push and stepping state |
| `leg_targets`, `leg_action_for_pose` | Leg action → joint targets, and the inverse |
| `apply_action` | One policy step: rate limit while rising, 4 physics steps of PD control, contact scan, rise detection or stepping tracking, command start, settle and resampling, pushes |
| `_update_rise`, `_track_wheel_air` | Risen detection; stepping events |
| `_next_push`, `_push`, `_apply_pushes` | Random or scripted pushes, only once risen |
| `terminated`, `terminal_penalty` | The termination rules and the crash or timeout penalty |
| `_scan_contacts` | One pass over contacts: wheel forces, body and leg floor contact, self-contacts |
| `observe`, `add_observation_noise` | The 43-number observation and its training noise |
| `heading_velocity`, `tracking_errors` | Forward and lateral speed in the heading frame, yaw rate, and the command errors |
| `_new_command` | Fixed, sampled or zero command, resampled every 10 s |
| `step_reward`, `_reward_term`, `_term_active`, `_support_error` | The reward (§6) |
| `PolicyNetwork` | `act` (deterministic), `sample` (training), `evaluate` (log-probability of stored raw actions), `set_std`, `project_std` |
| `ValueNetwork` | The critic |
| `RunningNorm` | Observation statistics with fixed-scale blocks |

**[train.py](train.py)**

| Name | Purpose |
|---|---|
| `Agent.create`, `Agent.save` | Build or resume networks, optimizers and normalizer; save a checkpoint |
| `VecCollector.collect` | Step all environments with a batched policy and return a time-major `RolloutBatch` |
| `make_collector` | Build the training environments, sharing one command sampler and push schedule |
| `RiseCurriculum`, `PushCurriculum`, `CommandCurriculum` | The three curricula (§9) |
| `compute_gae`, `ppo_update`, `_policy_step` | GAE and the PPO update (clipped surrogate, symmetry loss, KL early stop, critic MSE) |
| `scenario_specs`, `run_eval_batch`, `scenario_passed`, `evaluate`, `EvalResult` | Build capped scenario runs, run them in lockstep (deterministic or noisy), apply the pass rules, aggregate |
| `EvalTracker` | Log block, `debug.csv`, `eval_scenarios.csv`, `debug_plots.png` |
| `train`, `_train_loop` | Set up and run the training loop |
| `view_result` | Real-time replay |

**[functions.py](functions.py)**

| Name | Purpose |
|---|---|
| `model_fingerprint` | The compatibility key stored in every checkpoint |
| `save_checkpoint`, `load_checkpoint`, `IncompatibleCheckpoint` | Atomic save; load with fingerprint check |
| `RunLogger` | Run folder, log lines, `save_log`, `save_weights` (snapshot), `save_best` |

**[play.py](play.py):** `Teleop` (keyboard command state), `windows_key_state` (held-key polling), `find_latest_checkpoint`, `trained_ranges`, `policy_step`, `play`.

**Training loop:**

```mermaid
flowchart TD
    S([python train.py]) --> INIT["Agent.create (new or --load), RunLogger.create,<br/>32 training robots + evaluation robots, curricula (restored on --load)"]
    INIT --> LOOP{"iteration < --iters ?"}
    LOOP -- no --> END["final snapshot, log, plots; exit 1"]
    LOOP -- yes --> STD["set the action std from the schedule"]
    STD --> COL["VecCollector.collect: 8,192 transitions"]
    COL --> UPD["ppo_update: GAE, 5 epochs (policy stops at KL 0.02)"]
    UPD --> EV{"iteration % 10 == 0 ?"}
    EV -- no --> SV
    EV -- yes --> E["evaluate (deterministic): stage's gating + monitored scenarios × 3 seeds"]
    E --> BEST["rank → training_current_best.pt; log block; CSVs"]
    BEST --> NZ["noisy evaluation (logged only)"]
    NZ --> CUR["CommandCurriculum.update (gating pass?)<br/>PushCurriculum.update (push survival)<br/>RiseCurriculum.update (training mid-start rise rate)"]
    CUR --> OK{"final stage at limit and<br/>all scenarios pass 2× in a row?"}
    OK -- yes --> WIN["success checkpoint; exit 0"]
    OK -- no --> SV{"iteration % 100 == 0 ?"}
    SV -- yes --> SNAP["t&lt;N&gt;.pt + it&lt;N&gt;.txt"] --> LOOP
    SV -- no --> LOOP
```

---

## 14. Tests

`python -m pytest tests` runs 82 tests (81 pass, 1 expected failure, §12.2) in about 15 s.

| File | Tests | What it checks |
|---|---|---|
| [test_model.py](tests/test_model.py) | 12 | Joint ranges, URDF vs MJCF bodies and joints, generator output, poses resting correctly, the action residual, reset clearance, holding the fold or stand, fold compactness |
| [test_physics.py](tests/test_physics.py) | 12 | Actuators and torque limits, decimation, substep contact detection, rise detection, push timing and strength, mid poses and hard-start tilt, stepping events |
| [test_training.py](tests/test_training.py) | 29 | Normalization, GAE, the collector, PPO, commands and their fixed-scale encoding, the reward, checkpoint fingerprints, curricula, evaluation scenarios |
| [test_play.py](tests/test_play.py) | 9 | Teleop key handling and ramps, trained-range clamping, checkpoint discovery (skipping incompatible or corrupt files), the policy step |

---

## References

[1] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. *Proximal Policy Optimization Algorithms.* arXiv:1707.06347, 2017.
[2] J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel. *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* ICLR, 2016.
[3] E. Todorov, T. Erez, Y. Tassa. *MuJoCo: A physics engine for model-based control.* IEEE/RSJ IROS, 2012.
[4] T. Haarnoja, A. Zhou, P. Abbeel, S. Levine. *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor.* ICML, 2018.

## License

MIT. See [LICENSE](LICENSE).
