# companion: command-following PPO for a wheeled biped

A 7.6 kg wheeled biped in MuJoCo learns to follow forward-speed and yaw-rate
commands $(v, \omega)$ with PPO. The control design follows
[Upkie](https://github.com/upkie/upkie)'s "gyropod" setup: a PD controller
holds the legs at a fixed stance, and the policy only commands the wheels.

**Status:** STATUS_PLACEHOLDER

```powershell
pip install -r requirements.txt            # Python >= 3.10
python train.py --iters 2000               # train headless (--view to watch env 0)
python play.py --load weights\run_...\training_current_best.pt --cmd 0.5 0
python bench.py                            # throughput
python -m pytest tests                     # unit tests
```

## Code

| File | Owns |
|---|---|
| [config.py](config.py) | Every tunable constant. Robot dimensions and limits are read from `scene.xml`, not copied here. |
| [robot.py](robot.py) | `Robot`, the MuJoCo backend: reset with domain randomization, leg PD + wheel velocity servo at every physics step, sensors. Knows nothing about rewards. |
| [env.py](env.py) | `BipedEnv`: Gym-style `reset(rng) -> obs` and `step(action) -> obs, reward, terminated, truncated, info`; commands, observation, reward, termination. |
| [symmetry.py](symmetry.py) | Left-right mirror maps for the policy's symmetry loss. |
| [ppo.py](ppo.py) | Policy and value networks, observation normalization, GAE, the PPO update, checkpoints. |
| [evaluate.py](evaluate.py) | The fixed evaluation scenarios and their pass rules. |
| [train.py](train.py) | Vectorized rollout collection, command curriculum, run logging, training loop. |
| [play.py](play.py) | Replay a checkpoint in the MuJoCo viewer. |
| [tools/generate_model.py](tools/generate_model.py) | Generates `scene.xml` and `robot.urdf` from one `PARAMS` table. Don't edit those two files by hand. |

## Robot

Each leg runs hip pitch → hip roll → hip yaw → knee → wheel, in a humanoid-style
layout with the shin outside the thigh and the wheel inside the shin.

| | |
|---|---|
| Mass | 7.6 kg |
| Wheel radius / track | 0.08 m / 0.34 m (read from the model) |
| Torque limits | hip pitch, hip roll, knee 30 N·m; hip yaw 15 N·m; wheels 3 N·m (placeholders until the motors are chosen) |
| Joint ranges | hip pitch and knee ±2.9 rad, hip roll ±0.6 rad, hip yaw continuous; 0 = straight leg |
| Physics / policy rate | 400 Hz (Δt = 2.5 ms) / 200 Hz (`DECIMATION` = 2) |

## Control, observation, reward

**Action** $a \in [-1, 1]^2$:
- Ground velocity $v = 2.0\,a_0$ m/s and yaw rate $\omega = 2.0\,a_1$ rad/s.
- These become wheel velocity targets $(v \mp \omega \cdot \text{track}/2) / r$ for (left, right).
- A wheel velocity servo tracks them: $\tau = \text{clip}(1.0\,(\dot q^* - \dot q),\ \pm\tau_{\max})$.
- The legs are not in the action. A PD loop ($K_p = 40$, $K_d = 2$) holds `STAND_POSE` = (−0.5, 0, 0, 1.0) rad per leg.

**Observation**, 15 numbers (`OBS_LAYOUT`). Uniform noise $\mathcal U(-s, s)$ is added in training only.

| Block | Dim | Noise $s$ |
|---|---|---|
| Command $(v, \omega)$ | 2 | — |
| Gravity direction, base frame | 3 | 0.05 |
| Base linear velocity, base frame | 3 | 0.1 m/s |
| Base angular velocity, base frame | 3 | 0.2 rad/s |
| Wheel velocities | 2 | 0.1 rad/s |
| Previous action | 2 | — |

**Reward** per step, $\sum_i w_i \phi_i$ (`REWARD_WEIGHTS`). Velocities are in the heading frame, which is the world frame rotated by the base yaw.

| Term | $\phi_i$ | $w_i$ |
|---|---|---|
| lin_vel_tracking | $\exp(-4((v_{\text{cmd}} - v_{\text{fwd}})^2 + v_{\text{lat}}^2))$ | +7.5 |
| ang_vel_tracking | $\exp(-4(\omega_{\text{cmd}} - \omega_z)^2)$ | +4.0 |
| orientation | $g_x^2 + g_y^2$ | −6.0 |
| ang_vel_xy | $\omega_x^2 + \omega_y^2$ | −0.06 |
| action_rate | $\lVert a_t - a_{t-1}\rVert^2$ | −0.01 |
| survival | 1 | +1.0 |

**Episodes:**
- An episode lasts at most 20 s. Hitting that limit is a truncation, not a failure.
- It ends with a −20 penalty if the base tilts more than 1 rad (`FALL_TILT`).
- Every reset starts from `STAND_POSE` resting on the floor, with domain randomization:
  - floor friction $\mathcal U(0.5, 1.25)$;
  - a payload of $\mathcal U(-1, 1)$ kg;
  - a start offset of ±1 m;
  - joint and velocity noise.
- Commands are redrawn every 10 s. Each draw is one of four types: stand (0.25), straight (0.25), turn (0.15) or combined (0.35). Speeds are uniform within ranges that a curriculum widens from ±0.3 to ±1.0.

## Training and evaluation

**PPO setup:**
- 16 environments, 2,048 transitions per update.
- γ = 0.995, λ = 0.95, clip 0.2, entropy 0.01.
- Learning rates 5×10⁻⁴ (policy) and 10⁻³ (value); 5 epochs of 512-sample minibatches.
- Tanh-squashed Gaussian policy, 64-64 MLPs.
- A left-right symmetry loss with weight 0.5.

**Normalization.** Observations are normalized with running statistics. The statistics are frozen during each rollout and updated after the PPO step.

**Evaluation.** Every 10 iterations, four scenarios (stand, drive, turn, drive_turn) run on 3 seeds each, with a deterministic policy. Each scenario's command is capped at the current curriculum range. An episode passes if it survives the full 20 s and its mean errors, measured from 1 s after the start, are within the limits in `EVAL_SCENARIOS`.

**Stopping rule:** every scenario passes in 2 evaluations in a row, with the command ranges at ±1.0.

Each run writes `weights/run_<date>_<time>/` with these files:

| File | Contents |
|---|---|
| `config.json` | Every `config` constant used for the run |
| `log.txt` | The console log |
| `debug.csv` / `eval_scenarios.csv` | One row per evaluation / per evaluation episode |
| `training_current_best.pt`, `t<N>_<time>.pt` | The best checkpoint so far, and snapshots every 100 iterations |

Checkpoints carry a fingerprint: the observation layout, the action mapping, the control rate and a hash of `scene.xml`. Loading one trained for a different definition fails with a clear message.

## License

MIT. See [LICENSE](LICENSE).
