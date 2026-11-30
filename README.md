# Learning Stand-Up Balance for a Wheeled Biped with Proximal Policy Optimization

**Abstract.** This repository trains a balance controller for a 7.6 kg wheeled biped in simulation. The robot has two legs with three actuated joints each (hip roll, hip pitch and knee), and each leg ends in a driven wheel. A neural-network policy outputs joint position targets, which are tracked by a joint-level PD controller, plus wheel torques. The policy is trained with Proximal Policy Optimization (PPO) [1] and Generalized Advantage Estimation (GAE) [2] in MuJoCo [3]. The task is to rise from a crouched starting pose and stay upright for a 20 s episode. Training randomizes floor friction, payload mass, start position and external pushes, and adds sensor noise to the observations, so that the policy is robust to these variations. This document describes the system model, the learning formulation and the training procedure, reports early results and lists known limitations. Setup instructions are in [setup.md](setup.md).

---

## 1. Introduction

Wheeled bipeds combine the efficiency of wheels with the ability of legs to change height and step over obstacles. The system is underactuated and unstable when it stands still. Hand-designed controllers for it usually depend on an accurate model and careful tuning. Reinforcement learning can instead learn a controller directly from interaction with a simulator, and domain randomization can then help that controller carry over to hardware.

This work studies a first step: **standing balance in place**. The policy has to bring the robot from a deep crouch to a target base height of 0.71 m and keep it there with little drift, tilt or actuator effort. Its reward also includes gait-shaping terms (a reference foot phase and swing height) that prepare for later locomotion. The hyperparameters, observation noise levels and randomization ranges follow the reference values listed in [`parameters.md`](parameters.md).

## 2. System Model

### 2.1 Mechanical description

The robot is defined in [`scene.xml`](scene.xml) (MuJoCo MJCF). A URDF version is in [`robot.urdf`](robot.urdf).

| Body | Geometry | Mass (kg) |
|---|---|---|
| Base (torso) | Box, 0.28 × 0.36 × 0.20 m | 4.0 |
| Hip housing (×2) | Cylinder, r = 0.035 m | 0.3 |
| Thigh (×2) | Box, length 0.30 m | 0.7 |
| Shin (×2) | Box, length 0.30 m | 0.5 |
| Wheel (×2) | Cylinder, r = 0.08 m, width 0.06 m | 0.3 |
| **Total** | | **7.6** |

The base is a free-floating body with 6 degrees of freedom. Each leg adds four joints:

| Joint | Axis | Range (rad) | Actuator limit |
|---|---|---|---|
| Hip roll | x | [−0.6, 0.6] | ±30 N·m |
| Hip pitch | y | [−1.2, 1.2] | ±30 N·m |
| Knee | y | [−2.0, 0.0] | ±30 N·m |
| Wheel | y | continuous | ±3 N·m |

Every joint has a damping coefficient of 1 N·m·s/rad, except the wheels, which have 0.02. Robot parts collide with the floor but not with each other. The simulation uses MuJoCo's default integrator with a time step of $\Delta t = 2$ ms.

### 2.2 Actuation

The policy outputs an action $a \in [-1, 1]^8$. Its six leg components set joint position targets around a nominal pose, and a PD law turns those targets into joint torques:

$$
q^{\text{target}} = q_c + h \odot a_{1:6}, \qquad
\tau_{\text{leg}} = \operatorname{clip}\!\left(K_p\,(q^{\text{target}} - q) - K_d\,\dot q,\; \pm\tau_{\max}\right)
$$

The constants are:
- nominal pose $q_c$ = (0, 0.70, −1.5) rad per leg (hip roll, hip pitch, knee);
- half-ranges $h$ = (0.6, 1.2, 1.0) rad;
- gains $K_p = 40$ N·m/rad and $K_d = 2$ N·m·s/rad;
- torque limit $\tau_{\max} = 30$ N·m.

The two wheel components are torque commands: $\tau_{\text{wheel}} = 30\, a_{7:8}$ N·m, which the actuator then clamps to ±3 N·m (§6). A new action is applied at every physics step, so the policy runs at 500 Hz.

## 3. Learning Formulation

The task is a partially observed Markov decision process with discount factor $\gamma = 0.995$.

### 3.1 Observation space

The observation $o_t \in \mathbb{R}^{34}$ joins nine signals, listed below in order (`OBS_LAYOUT` in [`globals.py`](globals.py)). During training, each signal gets additive uniform noise $n \sim \mathcal{U}(-s, s)$ of the scale given in the table. Evaluation episodes use clean observations.

| Signal | Dim | Noise $s$ |
|---|---|---|
| Gravity direction in the base frame | 3 | 0.05 |
| Base linear velocity (base frame) | 3 | 0.1 m/s |
| Base angular velocity | 3 | 0.2 rad/s |
| Leg joint positions | 6 | 0.01 rad |
| Leg joint velocities | 6 | 1.5 rad/s |
| Wheel velocities | 2 | 0.1 rad/s |
| Previous action | 8 | — |
| Base height | 1 | — |
| Wheel normal contact force (normalized by half the body weight) | 2 | — |

Observations are standardized using running estimates of their mean and variance (Welford's algorithm). The statistics are updated during training rollouts, frozen during evaluation, and saved with each checkpoint.

### 3.2 Reward

The reward at each step is a weighted sum of named terms, $r_t = \sum_i w_i\, \phi_i(s_t, a_t)$. Each weight is set in `REWARD_WEIGHTS` in [`globals.py`](globals.py), and a weight of zero turns its term off.

| Term $\phi_i$ | Definition | $w_i$ |
|---|---|---|
| Linear velocity tracking | $\exp(-4\,\lVert v^{\text{cmd}}_{xy} - v_{xy}\rVert^2)$ | 7.5 |
| Yaw rate tracking | $\exp(-4\,(\omega^{\text{cmd}}_z - \omega_z)^2)$ | 4.0 |
| Vertical velocity | $v_z^2$ | −0.5 |
| Roll/pitch rate | $\omega_x^2 + \omega_y^2$ | −0.06 |
| Tilt | $g_x^2 + g_y^2$ (horizontal part of the gravity direction in the base frame) | −6.0 |
| Height | $\lvert h^{\text{target}} - h\rvert$, with $h^{\text{target}}$ = 0.71 m | −10.0 |
| Joint acceleration | $\lVert \ddot q_{\text{leg}}\rVert^2$ | −2.5×10⁻⁷ |
| Action rate | $\lVert a_t - a_{t-1}\rVert^2$ | −0.01 |
| Torque | $\lVert \tau\rVert^2$ | −2.5×10⁻⁵ |
| Foot swing height | $\sum_i (z_i - z_i^{\text{ref}}(t))^2$ | −6.0 |
| Foot phase | $\sum_i (+1 \text{ if } C_i(t) = S_i \text{ else } -1)$ | 2.5 |

All commands are zero for standing, so the two tracking terms reward the robot for holding still.

The gait terms follow a reference with period $T = 0.5$ s, in which the two legs alternate (they are half a period, $\pi$, out of phase). A wheel's actual phase $S_i$ is 1 in swing (normalized contact force below 0.05) and 0 in stance. Its reference phase $C_i(t)$ is 0 when $\sin(2\pi t/T + \theta_i) \ge 0$ and 1 otherwise, with $\theta = (0, \pi)$. The reference swing height is

$$z_i^{\text{ref}}(t) = \tfrac{1}{2}\,h_{\max}\,\bigl(1 - \cos(4\pi t/T)\bigr)\,\bigl(1 - C_i(t)\bigr), \qquad h_{\max} = 0.15 \text{ m}.$$

Several further terms are implemented but currently have zero weight: stand-still position, left/right symmetry of the hips, knees and wheels, and centre of mass over the support polygon.

### 3.3 Episodes and termination

An episode lasts at most 20 s (10,000 steps). It **terminates** as soon as any part of the robot other than a wheel touches the floor; this incurs a terminal penalty of −20. Height, tilt and drift limits are also implemented but disabled by default. An episode that reaches the time limit is **truncated** instead. Truncation is treated as a time limit, not a failure: the value of the final state is still used as a bootstrap target.

### 3.4 Domain randomization

Each training and evaluation episode samples:

| Parameter | Distribution |
|---|---|
| Floor sliding friction μ | $\mathcal{U}(0.5, 1.25)$; torsional and rolling friction scaled by 0.005μ and 0.0001μ |
| Payload mass on the base | $\mathcal{U}(-1, 1)$ kg |
| Base start position, x and y | $\mathcal{U}(-1, 1)$ m each |
| Base start height | 0.65 m + $\mathcal{U}(-0.1, 0.1)$ m |
| Leg joint angles at start | $q_c + \mathcal{U}(-\epsilon, \epsilon)$, with ε = 0.03 rad (training) or 0.05 rad (evaluation) |
| Start velocities | $\mathcal{N}(0, \sigma^2)$ on every velocity, with σ = 0.05 (training) or 0.2 (evaluation) |
| External push | 0.5 m/s horizontal velocity change in a random direction, every 15 s |

## 4. Training Method

### 4.1 Policy and value networks

The **policy** is a Gaussian with a learned, state-independent standard deviation, followed by a tanh squashing function [4]:
- The mean $\mu_\theta(o)$ comes from an MLP with layers 34 → 64 → 64 → 8 and tanh activations.
- The log standard deviation starts at −1.2 (σ ≈ 0.30).
- Raw samples $u \sim \mathcal{N}(\mu_\theta, \sigma^2)$ are mapped to actions $a = \tanh(u)$. Log-probabilities include the change-of-variables correction $-\sum_j \log(1 - \tanh^2 u_j)$.

The **value function** $V_\phi(o)$ is a separate MLP with layers 34 → 64 → 64 → 1 and tanh activations. Both networks are deliberately smaller than the reference architecture of [512, 256, 128].

### 4.2 Optimization

Each iteration collects $N = 2048$ transitions from one environment. The episode in progress carries over between iterations, and the environment resets only when an episode terminates or is truncated. Advantages are computed with GAE [2], using λ = 0.95. The advantage recursion stops at every episode boundary. The bootstrap value is set to zero only at terminations; at truncations and at the end of the batch it is the critic's value of the next state. Advantages are then normalized within each batch.

The policy minimizes the clipped PPO loss [1] with an entropy bonus:

$$
L^{\pi} = -\,\mathbb{E}\Bigl[\min\bigl(\rho_t \hat A_t,\; \operatorname{clip}(\rho_t, 1 - \epsilon, 1 + \epsilon)\,\hat A_t\bigr)\Bigr] - c_H\,\mathbb{E}\bigl[\mathcal{H}[\pi_\theta(\cdot \mid o_t)]\bigr],
$$

where $\rho_t = \pi_\theta(u_t \mid o_t) / \pi_{\theta_{\text{old}}}(u_t \mid o_t)$ is the probability ratio between the new and old policy. The critic minimizes the mean squared error to the GAE returns, without value clipping.

| Hyperparameter | Value |
|---|---|
| Discount γ | 0.995 |
| GAE λ | 0.95 |
| Clip range ε | 0.2 |
| Entropy coefficient $c_H$ | 0.01 |
| Policy / value learning rate (Adam) | 5×10⁻⁴ / 1×10⁻³ |
| Epochs per batch | 5 |
| Minibatch size | 512 |
| Batch size | 2048 |
| Max gradient norm | 0.5 |

### 4.3 Evaluation and stopping criterion

Every `EVAL_EVERY` (10) iterations, the policy is evaluated on a separate copy of the environment. Evaluation uses fixed seeds, deterministic actions ($a = \tanh \mu_\theta$), clean observations and frozen normalization statistics. Training stops early when **every** evaluation episode meets all of the following:
- it reaches the 20 s time limit without terminating;
- its maximum tilt stays at or below 15°;
- its horizontal drift from the start position stays at or below 1.0 m.

## 5. Results

> **Status: preliminary.** No policy has met the stopping criterion yet.

The table below comes from one 61-iteration run with seed 0 (about 125k environment steps) on a CPU-only Windows machine.

| Iteration | Eval return | Reward / step | Eval survival (s) | Mean train episode (s) |
|---|---|---|---|---|
| 0 | −707 | −3.23 | 0.44 | 0.67 |
| 10 | −704 | −2.96 | 0.48 | 0.52 |
| 20 | −150 | −0.91 | 0.33 | 0.63 |
| 30 | −141 | −0.86 | 0.33 | 0.60 |
| 40 | −128 | −0.84 | 0.31 | 0.65 |
| 50 | 34 | 0.21 | 0.33 | 0.63 |
| 60 | 99 | 0.61 | 0.33 | 0.63 |

The return per step improves steadily, but **episodes still end by body contact after about 0.3–0.7 s**. The policy has learned to collect reward within that short window rather than to stay up longer. Training ran at about 1–2× real time.

## 6. Discussion and Limitations

1. **Some starting poses put the wheels inside the floor.** The scene geometry puts the bottom of the wheels 6.2 cm above the floor at the nominal start height of 0.65 m. At the lowest sampled start height of 0.55 m, the wheels begin **3.8 cm below the floor**. The resulting contact impulse is a likely cause of the early terminations in §5. Possible fixes are to compute the start height from the crouch geometry or to narrow the height jitter.
2. **The wheel torque saturates at the actuator.** The code scales wheel actions to ±30 N·m, but `scene.xml` limits the wheel motors to ±3 N·m. The effective gain is therefore 30 N·m per unit action, saturating at |a| ≥ 0.1, so most of the wheel action range has no effect.
3. **Some PD targets are outside the joint limits.** The nominal pose ± half-range allows knee targets from −2.5 to −0.5 rad (the limit is −2 to 0) and hip-pitch targets from −0.5 to 1.9 rad (the limit is ±1.2). Targets beyond a limit only push the joint against it.
4. **The control rate is high.** The policy acts at every 2 ms physics step. The reference setup uses a decimation of 4 (a 125 Hz policy). A lower rate would cut per-step overhead about fourfold and make each step's effect easier to credit.
5. **Gait-shaping terms in a standing task.** The foot phase and swing height terms reward alternating wheel lift-off, which works against standing still. They are kept to prepare for later locomotion, but they may slow down learning to stand.
6. **Small networks, one environment.** The 64-unit networks and the single, sequential environment limit how quickly and how widely the policy explores, compared with the reference setup.

## 7. Future Work

- Fix the start-height, wheel-torque and joint-range issues above, then measure their effect on survival time.
- Add action decimation, and run several environments in parallel or in a vectorized simulator.
- Move to the reference network sizes ([512, 256, 128]) with an adaptive learning rate driven by a target KL divergence of 0.01 (as in `parameters.md`).
- Resample nonzero velocity and yaw-rate commands, as in the reference setup, to move from standing to driving.

---

## Appendix A. Reproduction

```powershell
python train.py                                  # train headless (200 iterations)
python train.py --iters 500 --seed 1             # longer run, different seed
python train.py --load path\to\checkpoint.pt     # resume (restores critic + optimizers if saved)
python train.py --view_train                     # train with the MuJoCo viewer
python train.py --view_result --load path\to\checkpoint.pt   # replay a policy
```

Each run writes to `weights/run_<date>_<time>/`:

| File | Contents |
|---|---|
| `training_current_best.pt` | The checkpoint with the best evaluation return so far |
| `t<N>_<time>.pt` | A snapshot every `SAVE_EVERY` iterations and at the end of the run |
| `it<N>_<time>.txt` | The training log up to iteration N |
| `debug.csv`, `debug_plots.png` | Metrics from each evaluation, and plots of them |

## Appendix B. Code Organization

| File | Contents |
|---|---|
| [`globals.py`](globals.py) | All constants: task, robot, observation layout and noise, reward weights, PPO hyperparameters, domain randomization |
| [`classes.py`](classes.py) | `RobotModel` (reset, observe, actuate, reward, terminate), `PolicyNetwork`, `ValueNetwork`, `RunningNorm` |
| [`functions.py`](functions.py) | `RunLogger` (run folder and log), checkpoint save and load |
| [`train.py`](train.py) | `RolloutCollector`, GAE and the PPO update, evaluation, the command line |
| [`parameters.md`](parameters.md) | Reference hyperparameters |
| `archive/` | Earlier single-task scripts and weights (they use an older network shape and are not compatible with `train.py`) |

**Changing the reward:**
1. Add a branch for the new term in `RobotModel._reward_term`.
2. Give it a weight in `REWARD_WEIGHTS`.

Every active term is logged per step at each evaluation.

**Changing the observation:**
1. Edit `OBS_LAYOUT`.
2. Change `RobotModel.observe` to build the signals in the same order.

Changing the observation size makes existing checkpoints incompatible.

## References

[1] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. *Proximal Policy Optimization Algorithms.* arXiv:1707.06347, 2017.
[2] J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel. *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* ICLR, 2016.
[3] E. Todorov, T. Erez, Y. Tassa. *MuJoCo: A physics engine for model-based control.* IEEE/RSJ IROS, 2012.
[4] T. Haarnoja, A. Zhou, P. Abbeel, S. Levine. *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor.* ICML, 2018.

## License

MIT. See [LICENSE](LICENSE).
