# companion: One Policy for Rising, Standing, Driving and Push Recovery on a Wheeled Biped

**Abstract.** This repository trains a single command-conditioned control policy for a 7.6 kg wheeled biped, simulated in MuJoCo [3]. Each of the robot's two legs has four actuated joints (hip pitch, hip roll, hip yaw and knee) and ends in a driven wheel, in a humanoid-style layout with the shin on the outside of the thigh and the wheel on the inside of the shin, so the legs fold compactly. One neural network is meant to cover four behaviours:
- rising from a folded transport pose, in which the body and both wheels rest on the floor;
- standing still when commanded $(v, \omega) = (0, 0)$;
- driving and turning to follow forward-speed and yaw-rate commands;
- recovering from pushes, stepping if needed.

The policy outputs leg joint targets, tracked by joint-level PD controllers at 400 Hz, plus wheel torques, and acts at 100 Hz. It is trained with Proximal Policy Optimization (PPO) [1] and Generalized Advantage Estimation (GAE) [2]. Training uses domain randomization, curricula on the command range and push strength, and an evaluation over eight fixed scenarios. **Status:** the full method is implemented and tested (66 unit tests), but the policy doesn't yet learn to rise or balance; see §5.

Dependencies are in [requirements.txt](requirements.txt): `pip install -r requirements.txt` in a Python ≥ 3.10 virtual environment. The step-by-step build plan is in [implementation_plan.md](implementation_plan.md).

---

## 1. Robot

### 1.1 Mechanical model

The robot is **generated** by [`tools/generate_model.py`](tools/generate_model.py) from a single `PARAMS` table. The script writes both [`scene.xml`](scene.xml) (MuJoCo MJCF, which the trainer loads) and [`robot.urdf`](robot.urdf). [`tests/test_model.py`](tests/test_model.py) checks that both files match the generator and agree with each other. To change the robot, edit `PARAMS` and re-run the script; don't edit the two files by hand.

The legs follow a humanoid lower-body layout, with the ankle and foot replaced by a wheel:

```mermaid
flowchart LR
    T["torso box<br/>+ pelvis cylinder<br/>(both hip pitch motors)"] -->|"hip pitch (y)"| R["large hip roll motor<br/>(outboard)"]
    R -->|"hip roll (x)"| Y["hip yaw motor"]
    Y -->|"hip yaw (z): spins the leg"| TH["thigh<br/>(exterior plane)<br/>+ knee motor"]
    TH -->|"knee (y)"| SH["shin<br/>(EXTERIOR of the thigh)"]
    SH -->|"wheel (y)"| W["wheel<br/>(INTERIOR of the shin)"]
```

Thigh and shin sit side by side rather than in line, so the knee can fold to 2.6 rad without the links colliding. The wheel is on the inside of the shin, so when folded it tucks in between the leg and the torso.

| Part | Geometry | Mass (kg) |
|---|---|---|
| Torso box | 0.28 × 0.36 × 0.20 m | 3.4 |
| Pelvis cylinder (both hip pitch motors) | r = 0.05 m, spans y = ±0.23 m | 0.6 |
| Hip roll motor (×2) | cylinder r = 0.05 m, axis x | 0.25 |
| Hip yaw motor (×2) | cylinder r = 0.04 m, axis z | 0.15 |
| Thigh (×2), plus knee motor | box 0.06 × 0.05 m; hip pitch axis to knee = 0.30 m | 0.45 + 0.15 |
| Shin (×2) | box 0.05 × 0.05 × 0.30 m | 0.5 |
| Wheel (×2) | cylinder r = 0.08 m, width 0.06 m | 0.3 |
| **Total** | | **7.6** |

**Lateral layout** (distance from the centreline):

| Item | y (m) |
|---|---|
| Hip pitch joint (end of the pelvis cylinder) | 0.23 |
| Thigh plane | 0.285 |
| Shin plane (exterior) | 0.34 |
| Wheel plane (interior of the shin) | 0.22 |
| Track (distance between wheel centres) | **0.44** |

| Joint (per leg, in order) | Axis | Range (rad) | Actuator limit* |
|---|---|---|---|
| Hip pitch | y | ±2.9 | ±30 N·m |
| Hip roll | x | ±0.6 | ±30 N·m |
| Hip yaw | z | ±0.8 | ±15 N·m |
| Knee | y | ±2.9 | ±30 N·m |
| Wheel | y | continuous | ±3 N·m |

\*The actuator limits are placeholders until the motors are chosen. The code reads them from `ctrlrange` in `scene.xml`.

**Joint and simulation settings:**
- Every leg joint's range is **symmetric about 0, and 0 means a straight leg**.
- Joint damping is 1 N·m·s/rad (0.02 on the wheels), with a placeholder armature of 0.005.
- The simulation uses the `implicitfast` integrator with Δt = 2.5 ms.

**Collision groups:** floor 1, torso 2, upper leg 4 (hip motors, thigh, knee motor), wheel 8, shin 16.
- All of them collide with the floor and the torso.
- Wheels and shins collide with upper-leg parts and with each other (a wheel against the other leg's shin, for example).
- Upper-leg parts don't collide with each other, and neither do two shins or two wheels.
- MuJoCo also skips every pair of directly joined bodies.

### 1.2 Poses

Poses are given per leg as (hip pitch, hip roll, hip yaw, knee) in radians, and apply to both legs.

| Pose | Joints | Contact with the floor | Size / height |
|---|---|---|---|
| `FOLD_POSE` (transport) | (−2.7459, 0, 0, 2.6) | torso bottom and both wheels | legs add 0.16 m to the torso's 0.28 m length; 0.43 m tall |
| `STAND_POSE` (nominal) | (−0.572, 0, 0, 1.0) | wheels only | base at 0.650 m (the target height); hip pitch is solved so the COM sits over the axle with the torso upright |
| straight | (0, 0, 0, 0) | wheels only | base at 0.68 m |
| `mid` (harder starts only) | random point between fold and stand | depends | — |

**In the fold**, each thigh points up beside the torso, the shin folds down along the outside of the thigh, and the wheel sits at the bottom, inside the shin and next to the torso. The hip pitch angle is solved so the torso and both wheels touch the floor at exactly the same time. A numerical search over the lateral layout and fold angles (in [`tools/generate_model.py`](tools/generate_model.py)'s parameter space) chose the narrowest track whose fold keeps every part at least 5 mm from every other; the tightest gap is 1 cm, between each wheel and the torso. Folding the knee further than 2.6 rad would bring the inner wheel into the pelvis cylinder or the hip roll motor.

At every reset, `RobotModel._place_on_floor()` positions the robot so its lowest part sits 2 mm above the floor.

### 1.3 Actuation

The policy outputs an action $a \in [-1, 1]^{10}$, and each policy step is held for 4 physics steps.

**Legs** (components 1–8) set PD joint targets, recomputed at every physics step:

$$q^{\text{target}}_j = \operatorname{clip}\big(q^{\text{stand}}_j + a_j\, s_j,\ \pm q^{\text{half}}_j\big),\qquad
\tau_j = \operatorname{clip}\big(K_p (q^{\text{target}}_j - q_j) - K_d \dot q_j,\ \pm\tau^{\max}_j\big)$$

- The action is a **residual around `STAND_POSE`**: $a = 0$ holds the nominal stance. The scale $s$ (`LEG_ACTION_SCALE`) is 0.5 rad for hip pitch and knee and 0.1 rad for hip roll and hip yaw. Turning is done with the wheels. At ±0.25 the policy rolled its hips inward while driving and hit the hip yaw motors on the torso.
- The earlier mapping $a\,q^{\text{half}}$ made $a = 0$ mean straight legs. It also turned the initial exploration noise into ~0.9 rad of random joint target every step, which saturated 36% of PD torques.
- The fold is out of reach at this scale, so the rise stage will need a wider `RobotModel.action_scale`.
- $q^{\text{half}}$ is each joint's half-range, read from `scene.xml`.
- The gains are $K_p = 40$ N·m/rad and $K_d = 2$ N·m·s/rad.

**Wheels** (components 9–10) are torque commands: $\tau = a\,\tau^{\max}$.

**Control rate:** the physics step is 2.5 ms. The policy acts every `DECIMATION` = 4 physics steps, so it runs at **100 Hz**.

---

## 2. Network architecture

Both networks are small multilayer perceptrons (MLPs) with tanh activations. They are defined in [`classes.py`](classes.py).

```mermaid
flowchart LR
    O["observation o_t (42)"] --> N["RunningNorm<br/>(o - mean) / std"]
    N --> P1["Linear 42→64 + tanh"] --> P2["Linear 64→64 + tanh"] --> MU["Linear 64→10<br/>mean μ"]
    MU --> G["Gaussian N(μ, σ²)<br/>σ = exp(log_std), learned, init −1.2"]
    G --> T["tanh squash"] --> A["action a_t ∈ [-1,1]^10"]
    N --> V1["Linear 42→64 + tanh"] --> V2["Linear 64→64 + tanh"] --> V3["Linear 64→1"] --> VAL["value V(o_t)"]
```

**Policy (`PolicyNetwork`):**
- The policy is a tanh-squashed Gaussian [4]. A raw sample $u \sim \mathcal N(\mu_\theta(o), \sigma^2)$ becomes the action $a = \tanh u$.
- Its log-probability includes the change-of-variables correction $-\sum_j \log(1 - \tanh^2 u_j)$.
- The standard deviation σ doesn't depend on the state.
- During evaluation and replay, the policy acts deterministically: $a = \tanh\mu$.

**Value function (`ValueNetwork`):** a separate MLP with the same hidden layers and one output.

**Observation normalization (`RunningNorm`):**
- It keeps a running mean and variance, updated with Welford's algorithm, or for a whole batch with the parallel form by Chan et al.
- The statistics are frozen during evaluation and saved with each checkpoint.

**Observation vector**, 42 numbers in this order (`OBS_LAYOUT` in [`globals.py`](globals.py)). During training, uniform noise $\mathcal U(-s, s)$ is added to each block:

| Block | Dim | Noise s |
|---|---|---|
| Command $(v_{\text{cmd}}, \omega_{\text{cmd}})$ | 2 | — |
| Gravity direction in the body frame | 3 | 0.05 |
| Base linear velocity (body frame) | 3 | 0.1 m/s |
| Base angular velocity (body frame) | 3 | 0.2 rad/s |
| Leg joint positions | 8 | 0.01 rad |
| Leg joint velocities | 8 | 1.5 rad/s |
| Wheel velocities | 2 | 0.1 rad/s |
| Previous action | 10 | — |
| Base height | 1 | — |
| Wheel normal contact force (÷ half the body weight) | 2 | — |

---

## 3. Reinforcement-learning method

### 3.1 Episodes, rising and termination

An episode lasts at most 20 s (2,000 policy steps). Its start pose is drawn from `RESET_POSE_PROBS`: stand only in stage 1. Fold and `mid` starts come back with the rise stage.

**Rising.** A fold start begins with `risen = False`. The robot counts as **risen** once all of the following have held together for 0.2 s:
- the body is off the floor;
- both wheels are touching the ground;
- the base height is at least 0.7 × the target height;
- tilt is below 30°.

**Termination.** The episode ends when any of these happens:
- a thigh, shin or hip yaw motor touches the floor (at any time);
- the torso or a hip roll motor touches the floor after the robot has risen;
- the robot hasn't risen within 5 s of a fold or `mid` start.

Contacts are checked on every physics substep. Termination adds a penalty (`RobotModel.terminal_penalty`): −2 for a crash (`FALL_PENALTY`), but only −0.5 for not rising in time (`RISE_TIMEOUT_PENALTY`), so crashing early is never the cheaper way out.

The penalties are in return units. The per-step reward's rate terms are clipped at ≥ 0 (`ONLY_POSITIVE_REWARDS`, §3.3), so staying alive never costs reward. Reaching the 20 s limit is a **truncation**, not a failure: the critic's estimate of the final state's value is still used to finish the return.

### 3.2 Commands

Until the robot has risen, the command is held at $(v, \omega) = (0, 0)$. After that, `CommandSampler` draws a new command every 10 s:

| Command type | Probability | Command |
|---|---|---|
| stand | 0.25 | (0, 0) |
| straight | 0.25 | (v, 0) |
| turn in place | 0.15 | (0, ω) |
| combined | 0.35 | (v, ω) |

Speeds are drawn uniformly within the current ranges, which start at ±0.3 m/s and ±0.3 rad/s and grow up to ±1.0 (see §3.6). All tracking is in the **heading frame**: the world frame rotated by the base's yaw.

### 3.3 Reward

The reward at each step is

$$r_t = \max\Big(0,\ \Delta t \sum_{i \in \text{rate}} w_i \phi_i\Big) + \sum_{i \in \text{step-free}} w_i \phi_i,$$

summed over the terms active at that point (`REWARD_WEIGHTS`, `REWARD_PHASES` and `STEP_FREE_TERMS` in [`globals.py`](globals.py)).
- **Rate terms** are scaled by $\Delta t$ = 0.01 s, so their weights are per second.
- **Step-free terms** are potential differences and one-off events (`com_support`, and later `rise_progress` and `rise_bonus`). They are added unscaled, after the clip.

The weights below are for stage 1 (standing and driving):

| Term | $\phi_i$ | Active | $w_i$ |
|---|---|---|---|
| Forward speed tracking | $\exp(-16\,((v_{\text{cmd}} - v_{\text{fwd}})^2 + v_{\text{lat}}^2))$ | risen | +7.5 |
| Yaw-rate tracking | $\exp(-16\,(\omega_{\text{cmd}} - \omega_z)^2)$ | risen | +4.0 |
| Survival | 1 | always | +1.0 |
| COM over support (step-free) | $e_{t-1}^2 - e_t^2$, $e$ = COM distance from the wheel line | always | +2.0 |
| Vertical velocity | $v_z^2$ | always | −0.5 |
| Roll/pitch rate | $\omega_x^2 + \omega_y^2$ | always | −0.06 |
| Tilt | $g_x^2 + g_y^2$ | always | −20.0 |
| Height | $\lvert h - h_{\text{target}}\rvert$ | always | −10.0 |
| Action rate | $\lVert a_t - a_{t-1}\rVert^2$ | always | −0.01 |
| Torque | $\sum \tau^2$ (N·m) | always | −2.5×10⁻⁵ |
| Self-collision | contacts between robot parts | always | −30.0 |
| Torque over limit | $\sum \max(0, \lvert\tau_{\text{PD}}\rvert - \tau_{\max})$ | always | −0.01 |

`joint_acc` and `lin_vel_smooth` are off (weight 0) for now. Under exploration noise, they and a larger `torque_limit` made every step alive cost more than falling, so the policy learned to fall. They can come back once the robot stands.

Nothing penalizes lifting a wheel, so stepping can emerge when it helps.

**Symmetry loss.** The robot is left-right symmetric, so the policy should be too. `ppo_update` adds $0.5\,\lVert \mu(\text{mirror}(o)) - \text{mirror}(\mu(o)) 
Vert^2$ (`SYMMETRY_COEF`) to the policy loss, where mirroring swaps the legs and wheels and flips hip roll, hip yaw, lateral velocity, roll and yaw rates and the yaw-rate command (`mirror_obs`, `mirror_action` in [`classes.py`](classes.py)). This stops the policy from settling on a one-sided habit, such as always dropping the same knee.

### 3.4 Domain randomization

| Parameter | Distribution |
|---|---|
| Floor friction μ | $\mathcal U(0.5, 1.25)$; torsional and rolling friction scaled by 0.005μ and 0.0001μ |
| Payload on the body | $\mathcal U(-1, 1)$ kg |
| Start position x, y | $\mathcal U(-1, 1)$ m |
| Start joint angles | pose + $\mathcal U(\pm 0.03)$ rad (training) or $\pm 0.05$ (evaluation) |
| Start velocities | $\mathcal N(0, 0.05^2)$ (training) or $0.2^2$ (evaluation) |
| Pushes (only after rising) | sudden velocity change of $\mathcal U(0, P_{\max})$ m/s in a random direction, every $\mathcal U(2, 5)$ s, plus a yaw kick of up to ±0.2 rad/s |
| Hard starts (once $P_{\max} \ge 1$ m/s) | tilted folds (≤ 5°), `mid` poses, tilted (≤ 10°) and moving (≤ 0.5 m/s) stand starts |

### 3.5 PPO

**Data collection:**
- `VecCollector` steps **16 environments at once**, with one batched policy call per step.
- Episodes in progress carry over between batches.
- Each update uses **4,096 transitions**: 256 steps from each of the 16 environments.

**Advantages and losses:**
- Advantages come from GAE along each environment's time series. The recursion stops at every episode end, and the next state's value is zeroed only on terminations.
- Advantages are normalized within each batch.
- The policy minimizes the clipped PPO loss, with an entropy bonus computed from the current policy.
- The critic minimizes the mean squared error to the GAE returns, without value clipping.

| Hyperparameter | Value |
|---|---|
| γ / λ | 0.99 / 0.95 (1 s discount horizon at 100 Hz) |
| Clip ε / entropy coefficient | 0.2 / 0.01 |
| Learning rates (Adam), policy / value | 5×10⁻⁴ / 1×10⁻³ |
| Transitions per update | 4,096 (256 steps × 16 environments) |
| Epochs / minibatch | 5 / 1,024 |
| Max gradient norm | 0.5 |
| Normalized observation clip | ±5 (`OBS_CLIP`); the normalizer is seeded from the first batch |

### 3.6 Curricula, evaluation and stopping rule

**Evaluation.** Every 10 iterations, 8 scenarios × 3 seeds are run on separate robots, all at once with one batched, deterministic policy call per step.

| Scenario | Start | Command | Pushes | Pass if (and the robot survives 20 s) |
|---|---|---|---|---|
| rise | fold | (0, 0) | — | rises within 3 s; then mean speed < 0.05 m/s |
| rise_drive | fold | (0.5, 0) | — | rises within 3 s; then mean speed error < 0.1 m/s |
| stand | stand | (0, 0) | — | mean speed < 0.05 m/s; mean tilt < 5° |
| drive | stand | (v_max, 0) | — | mean speed error < 0.1 m/s |
| turn | stand | (0, ω_max) | — | mean yaw-rate error < 0.1 rad/s |
| drive_turn | stand | (v_max, ω_max) | — | both of the above |
| push_stand | stand | (0, 0) | 1.0 m/s at 5, 10, 15 s | slows below 0.1 m/s within 2 s of each push |
| push_drive | stand | (0.5, 0) | 1.0 m/s at 5, 10, 15 s | mean speed error < 0.2 m/s |

- Speed and tracking errors are measured from 1 s after the command starts.
- Each scenario's command and push strength are **capped at the current curriculum level**, so evaluation never tests beyond what training has reached.

**Curricula:**
- **Commands** run in three stages (`CMD_STAGES`, `train.CommandCurriculum`). Each stage sets the training command mix and the scenarios it is evaluated on; only those scenarios run.

  | Stage | Training commands | Range it grows | Evaluated on |
  |---|---|---|---|
  | 1 stand | (0, 0) only | — | stand |
  | 2 drive | 25% stand, 75% straight | v: ±0.3 → ±1.0 m/s | stand, drive |
  | 3 drive_turn | 25% stand, 25% straight, 15% turn, 35% combined (v at ±1.0) | ω: ±0.3 → ±1.0 rad/s | stand, drive, turn, drive_turn |

  - The stage's range widens by 0.1 after each evaluation in which all of the stage's scenarios pass. It narrows by 0.1 after two failures in a row, but never below its start, and a stage is never demoted.
  - Once the range is at its limit (stand has none), 2 passing evaluations in a row (`CMD_STAGE_STREAK`) start the next stage.
  - The fastest possible path is 2 + 9 + 9 = 20 evaluations, about 200 iterations.
  - The curriculum state is saved in every checkpoint, and `--load` resumes it.
  - `training_current_best.pt` is ranked first by whether the evaluation passed its stage, then by the curriculum level it passed, then by the fraction of scenarios passed, then by return. A failing evaluation never replaces a passing one.
- **Pushes:** $P_{\max}$ goes up by 0.1 m/s when push-scenario survival is at least 80%, and down by 0.1 when it is below 50%.

**Stopping rule:** the command curriculum is in its last stage at ±1.0 m/s and ±1.0 rad/s, and every scenario passes in 2 evaluations in a row. When pushes are on, $P_{\max} \ge 1.0$ m/s is also required.

---

## 4. Code organization and logic

### 4.1 Training loop

```mermaid
flowchart TD
    S([python train.py]) --> INIT["train(): seed, Agent.create (new or --load),<br/>RunLogger.create, open viewer if --view_train"]
    INIT --> MC["make_collector: 16 RobotModels sharing<br/>one CommandSampler and one PushSchedule"]
    MC --> LOOP{"iteration < --iters ?"}
    LOOP -- no --> END["save weights, log and plots; return 1"]
    LOOP -- yes --> COL["VecCollector.collect()<br/>256 steps × 16 envs → RolloutBatch"]
    COL --> UPD["ppo_update(): values → compute_gae → 5 epochs × minibatches<br/>clipped surrogate + entropy; critic MSE"]
    UPD --> EV{"it % EVAL_EVERY == 0 ?"}
    EV -- no --> SV{"it % SAVE_EVERY == 0 ?"}
    EV -- yes --> E["evaluate(): scenario_specs → run_eval_batch (24 episodes)<br/>→ scenario_passed per episode"]
    E --> REC["EvalTracker.record: log line, debug.csv, eval_scenarios.csv;<br/>save training_current_best.pt if return improved"]
    REC --> CUR["CommandCurriculum.update(drive/turn pass)<br/>PushCurriculum.update(push survival) → hard starts"]
    CUR --> OK{"all scenarios pass, curricula at limits,<br/>2 evaluations in a row?"}
    OK -- yes --> WIN["save success checkpoint; return 0"]
    OK -- no --> SV
    SV -- yes --> SNAP["save t&lt;N&gt;_&lt;time&gt;.pt and the log"] --> LOOP
    SV -- no --> LOOP
```

### 4.2 One environment step (inside `VecCollector.collect`)

```mermaid
flowchart TD
    OBS["observe(prev_action) + observation noise"] --> NORM["RunningNorm: normalize, then update_batch"]
    NORM --> PI["PolicyNetwork.sample (batched, no_grad)"]
    PI --> AA["RobotModel.apply_action"]
    subgraph AA_SUB [apply_action: one policy step]
        direction TB
        SUB["× DECIMATION (4): PD torques → mj_step → _scan_contacts<br/>→ aggregate contact flags → _update_rise (folded) or _track_wheel_air (risen)"]
        SUB --> JR{"just risen?"}
        JR -- yes --> STARTC["first command and first push scheduled"]
        JR -- no --> RES{"command due?"}
        STARTC --> PUSH
        RES -- yes --> NEWC["_new_command"] --> PUSH
        RES -- no --> PUSH["_apply_pushes (only once risen)"]
    end
    AA --> RW["step_reward: active terms by REWARD_PHASES"]
    RW --> TERM{"terminated()?"}
    TERM -- yes --> PEN["reward −= terminal_penalty(); record FinishedEpisode; reset (sample a new pose)"]
    TERM -- no --> TR{"time limit reached?"}
    TR -- yes --> TRUNC["mark truncated; record FinishedEpisode; reset"]
    TR -- no --> NEXT["carry the episode on"]
```

### 4.3 Function reference

**[`globals.py`](globals.py)** holds constants only: robot, poses, rise and termination settings, observation layout and noise, reward weights and phases, commands, PPO, domain randomization, pushes, hard starts and evaluation scenarios.

**[`classes.py`](classes.py): simulation and networks**

| Name | Purpose |
|---|---|
| `joint_qpos_adr`, `joint_dof_adr` | Look up a joint's position and velocity indices in MuJoCo, by joint name |
| `CommandSampler.sample` | Draw a (v, ω) command by type, within the current ranges |
| `PushSchedule` | The current push strength $P_{\max}$, shared by all training environments |
| `RobotModel.__init__` | Load the scene; find bodies, geoms, joints and actuators; read the half-ranges and torque limits; compute the target height |
| `RobotModel.reset` | Choose a pose, apply domain randomization (and hard starts), place the robot on the floor, and reset the rise, command, push and stepping state |
| `_place_on_floor`, `_lowest_point` | Shift the base so the lowest part sits a given clearance above the floor |
| `apply_action` | One policy step: 4 physics steps of PD control, contact checks, rise detection, starting and resampling commands, pushes |
| `_update_rise` | Track how long the "risen" conditions have held; set `risen` and `rise_time` |
| `_next_push`, `_push`, `_apply_pushes` | Schedule and apply random or scripted (`fixed_pushes`) pushes |
| `_track_wheel_air` | Count stepping events (a wheel off the ground for at least 0.05 s) |
| `terminated` | Leg on the floor, body on the floor after rising, rise timeout, or the optional height, tilt and drift checks |
| `_scan_contacts` | One pass over contacts: wheel forces, body and leg floor contact, self-contacts |
| `observe`, `add_observation_noise` | Build the 42-number observation; add the per-block noise |
| `heading_velocity`, `tracking_errors` | Forward and sideways speed in the heading frame, the world-frame yaw rate, and the command errors |
| `_new_command` | Set the next command: fixed, sampled, or zero |
| `step_reward`, `_reward_term`, `_term_active` | The weighted reward, with the terms gated by phase |
| `PolicyNetwork.act / sample / evaluate` | Deterministic action / sampled action with log-probability and entropy / log-probability and entropy of stored raw actions |
| `ValueNetwork` | The critic |
| `RunningNorm.update / update_batch / normalize` | Running observation statistics |

**[`train.py`](train.py): training, evaluation and the command line**

| Name | Purpose |
|---|---|
| `Agent.create / save` | Build or resume the networks, optimizers and normalization; save a checkpoint |
| `VecCollector.collect` | Step 16 environments with a batched policy and return a time-major `RolloutBatch` |
| `make_collector` | Build the environments, sharing one command sampler and one push schedule |
| `CommandCurriculum`, `PushCurriculum` | Widen or narrow the command ranges; raise or lower the push strength and switch on hard starts |
| `compute_gae` | GAE over `[T]` or `[T, N]`, with episode boundaries |
| `ppo_update` | The PPO update on one `RolloutBatch` |
| `scenario_specs`, `run_eval_batch`, `scenario_passed`, `evaluate` | Build the evaluation runs, run them in lockstep, apply the pass rules, and aggregate the results into an `EvalResult` |
| `EvalTracker.record / save_plots` | The log lines, `debug.csv`, `eval_scenarios.csv` and `debug_plots.png` |
| `train`, `_train_loop` | Set up and run the main loop (§4.1) |
| `view_result` | Replay a checkpoint in real time (`--pose`, `--cmd`) |

**[`functions.py`](functions.py): input/output**

| Name | Purpose |
|---|---|
| `model_fingerprint` | A checkpoint's compatibility key: observation layout, action mapping, decimation, and a hash of `scene.xml` |
| `save_checkpoint`, `load_checkpoint` | Save and load the policy, normalization, critic and optimizers; loading raises `IncompatibleCheckpoint` if the fingerprint doesn't match |
| `RunLogger` | The run folder `weights/run_<date>_<time>/`: the log, snapshots and the best checkpoint |

**[`tools/generate_model.py`](tools/generate_model.py)** generates `scene.xml` and `robot.urdf` from `PARAMS` (§1.1).

**[`bench.py`](bench.py)** measures throughput: policy steps per second and SimSpeed (simulated seconds per wall-clock second).

**Tests:** run `python -m pytest tests`, 66 tests in total.

| File | What it checks |
|---|---|
| [`test_model.py`](tests/test_model.py) | The geometry, that the URDF matches the MJCF, that both files match the generator, the poses, and that the fold is compact |
| [`test_physics.py`](tests/test_physics.py) | Actuators, decimation, rise detection, pushes and stepping |
| [`test_training.py`](tests/test_training.py) | Normalization, GAE, the collector, PPO, commands, the reward, checkpoint fingerprints and the scenarios |

---

## 5. Results

> **Status:** the method is implemented, but **not yet learning the task**. The run below used the previous leg design (in-line thigh and shin, 3 joints per leg); the leg redesign in §1 came after it and hasn't been trained yet.

**Throughput** (`bench.py`, on a CPU-only Windows machine):

| Version | SimSpeed |
|---|---|
| Single environment at 500 Hz | 3.4× real time |
| With decimation (policy at 125 Hz) | 7.8× real time |
| With 16 environments at once | 20× real time (~1,900 policy steps/s including the update) |

**A 400-iteration run** (seed 0, about 820k policy steps, 10 minutes):
- Evaluation return improved from −814 to −19.
- Evaluation episodes still ended after **about 0.45 s**.
- The rise rate stayed at **0%**, and **no scenario passed**.
- The curricula stayed at their starting levels.

Replaying the best checkpoint shows why:
- **From the fold, the policy kicks a leg into the floor after 0.22 s.** That ends the episode with the same −20 penalty as timing out after 5 s, but avoids 5 s of small per-step penalties. Ending the episode early is the best option the current reward offers.
- **From standing, it earns +25 to +38 and then sags** (base at about 0.31 m, tilted about 20°) until a leg touches the floor after 0.5–0.8 s.

## 6. Limitations and next steps

1. **The reward made ending early attractive.** Since that run, a crash costs more than a rise timeout (−2 against −0.5, in the rescaled return units of §3.3), survival is paid per second alive, starts move from stand toward the fold by a curriculum, and a symmetry loss is added. These changes have not been trained yet.
2. **Training budget.** Balancing a wheeled inverted pendulum and getting up from the fold typically take tens of millions of steps. At about 1,900 steps/s, 50 million steps take roughly 7 hours.
3. **Throughput.** Python per-environment overhead dominates. Running the environments in worker processes, one per CPU core, is the next speedup; the plan lists it as an optional part of step 2.
4. **Placeholders.** Motor torques, armature, friction and latency must be replaced with real hardware values, followed by retraining. Joint stops, hip position and the fold pose still need to be confirmed against the CAD.
5. **Network size.** The 64-unit networks are smaller than the reference [512, 256, 128]. A history of past observations may be needed for push recovery.

## Appendix: usage

```powershell
python train.py --iters 2000                    # train headless
python train.py --view_train                    # train while watching environment 0
python train.py --view_result --load weights\run_...\training_current_best.pt --pose fold --cmd 0.5 0
python bench.py                                 # throughput
python -m pytest tests                          # unit tests
python play.py                                  # drive the newest compatible best checkpoint
python play.py --load weights\run_...\t1000_....pt --full_range
```

**Playing a policy** ([`play.py`](play.py)) opens the viewer with the camera following the robot:

| Key | Effect |
|---|---|
| ↑ / ↓ | forward speed command ±0.1 m/s |
| ← / → | yaw-rate command ±0.1 rad/s (← turns left) |
| Enter | stop |
| Delete | reset the robot |

- Commands are clamped to the ranges the checkpoint was trained to (its saved curriculum). A stand-stage checkpoint therefore can't be driven unless you pass `--full_range`.
- Every key press, and whether it hit the limit, is printed and shown in the on-screen overlay. `--debug_keys` prints the raw key codes.
- Ctrl + right-drag pushes the robot. After a fall it resets itself.

Each run writes to `weights/run_<date>_<time>/`:

| File | Contents |
|---|---|
| `training_current_best.pt` | The checkpoint with the best evaluation return so far |
| `t<N>_<time>.pt` | A snapshot every `SAVE_EVERY` iterations and at the end |
| `it<N>_<time>.txt` | The training log up to iteration N |
| `debug.csv` | One row per evaluation |
| `eval_scenarios.csv` | One row per evaluation episode |
| `debug_plots.png` | Plots of `debug.csv`, written at the end of the run |

Checkpoints from before the model revision, or from a different observation, action or model definition, are rejected with a clear message.

## References

[1] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. *Proximal Policy Optimization Algorithms.* arXiv:1707.06347, 2017.
[2] J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel. *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* ICLR, 2016.
[3] E. Todorov, T. Erez, Y. Tassa. *MuJoCo: A physics engine for model-based control.* IEEE/RSJ IROS, 2012.
[4] T. Haarnoja, A. Zhou, P. Abbeel, S. Levine. *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor.* ICML, 2018.

## License

MIT. See [LICENSE](LICENSE).
