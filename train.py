import argparse
import csv
import os
import sys
import time
import mujoco.viewer
import numpy as np
import torch
import torch.nn.functional as F

from functions import log_print, init_run_dir, save_run_log, save_run_weights, _delta_str, save_current_checkpoint
from classes import RobotModel, PolicyNetwork, ValueNetwork, RunningNorm

from globals import (
    ACTION_DIM,
    CLIP_EPS,
    EPISODE_SECONDS,
    ENTROPY_COEF,
    EPOCHS,
    EVAL_EVERY,
    EVAL_JOINT_NOISE,
    EVAL_SEEDS,
    EVAL_VEL_NOISE,
    FALL_PENALTY,
    LOG_EVERY,
    GAMMA,
    LAMBDA,
    MAX_GRAD_NORM,
    MINIBATCH,
    POLICY_LR,
    ROLLOUT_STEPS,
    RUN_DIR,
    SAVE_EVERY,
    VALUE_LR,
)


# Device Set Up (CPU, GPU, Run Directory, Checkpoint Interval)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------

def create_robot_and_networks(checkpoint_path=None):
    """Create robot, policy/value networks, optimizers, rng, and norm.

    If checkpoint_path is provided, the policy weights and observation
    normalization statistics are restored from that checkpoint so training
    resumes from an existing policy.
    """
    robot = RobotModel()
    # Initialize robot to proper starting pose (crouch) instead of zeros
    robot.reset(rng=None)
    value_net = ValueNetwork().to(device)
    rng = np.random.default_rng(0)

    if checkpoint_path is not None:
        print(f"Loading checkpoint from {checkpoint_path}...", flush=True)
        policy, norm = load_checkpoint(checkpoint_path)
        policy.train()
        print("  restored policy weights and observation normalization",
              flush=True)
    else:
        policy = PolicyNetwork().to(device)
        norm = RunningNorm()

    policy_opt = torch.optim.Adam(policy.parameters(), lr=POLICY_LR)
    value_opt = torch.optim.Adam(value_net.parameters(), lr=VALUE_LR)
    return robot, policy, value_net, policy_opt, value_opt, rng, norm


def load_checkpoint(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    policy = PolicyNetwork().to(device)
    policy.load_state_dict(data["policy"])
    policy.eval()
    norm = RunningNorm()
    norm.count = float(data.get("obs_count", 1.0))
    norm.mean = np.asarray(data["obs_mean"], dtype=np.float64)
    norm.m2 = np.asarray(data["obs_m2"], dtype=np.float64)
    return policy, norm


def rollout(robot, policy, norm, rng, joint_noise=0.0, vel_noise=0.0,
            collect=None, update_norm=True, deterministic=False):
    """Run one episode.

    Returns (episode_return, survived_seconds, final_state_dict, reward_terms).
    `reward_terms` is a dict of accumulated reward-term sums for this episode.
    If `collect` is a list, the transition tuples are appended to it.
    """
    robot.reset(rng, joint_noise=joint_noise, vel_noise=vel_noise)
    prev_action = np.zeros(ACTION_DIM)
    total = 0.0
    steps = 0
    max_z = float(robot.data.qpos[2])
    min_z = float(robot.data.qpos[2])
    max_tilt = robot.tilt_deg()
    max_x = abs(float(robot.data.qpos[0]))
    max_lin_vel = 0.0
    mean_ctrl_effort = 0.0
    ctrl_effort_count = 0

    for _ in range(robot.episode_steps):
        obs = robot.observe(prev_action)

        # Add observation noise during training (not during eval)
        if not deterministic:
            obs = robot.add_observation_noise(obs, rng)

        # Normalize first (using stats before this observation), then update
        obs_t = torch.from_numpy(norm.normalize(obs)).float().unsqueeze(0).to(device)
        if update_norm:
            norm.update(obs)
        if deterministic:
            action_t = policy.act(obs_t, deterministic=True)
            action = action_t.squeeze(0).cpu().numpy()
            raw_t = torch.zeros_like(action_t)  # placeholder for collection
            log_prob_t = torch.zeros(1, device=device)
            entropy_t = torch.zeros(1, device=device)
        else:
            action_t, raw_t, log_prob_t, entropy_t = policy.sample(obs_t)
            action = action_t.squeeze(0).cpu().numpy()

        robot.apply_action(action, rng)
        reward = robot.step_reward(action, prev_action)

        done = robot.terminated()
        truncated = (not done) and (steps + 1 >= robot.episode_steps)
        if done:
            reward -= FALL_PENALTY
        total += reward

        # Track per-episode metrics
        z = float(robot.data.qpos[2])
        max_z = max(max_z, z)
        min_z = min(min_z, z)
        max_tilt = max(max_tilt, robot.tilt_deg())
        max_x = max(max_x, abs(float(robot.data.qpos[0])))
        lin_vel = float(np.linalg.norm(robot.data.qvel[0:3]))
        max_lin_vel = max(max_lin_vel, lin_vel)
        ctrl_effort = float(np.sum(robot.data.ctrl ** 2))
        mean_ctrl_effort += ctrl_effort
        ctrl_effort_count += 1

        if collect is not None:
            next_obs = robot.observe(action)
            # Add noise to next_obs as well for consistency
            if not deterministic:
                next_obs = robot.add_observation_noise(next_obs, rng)
            next_obs_t = torch.from_numpy(norm.normalize(next_obs)).float().squeeze(0).to(device)
            collect.append((obs_t.squeeze(0), raw_t.squeeze(0),
                            log_prob_t.squeeze(0), entropy_t.squeeze(0),
                            reward, done, truncated, next_obs_t))

        prev_action = action
        steps += 1
        if done or truncated:
            break

    final = {
        "z": max_z,
        "min_z": min_z,
        "tilt": max_tilt,
        "x": max_x,
        "max_lin_vel": max_lin_vel,
        "mean_ctrl_effort": mean_ctrl_effort / max(ctrl_effort_count, 1),
        "steps": steps,
        # True if the episode ended due to a terminating physical contact /
        # failure (robot.terminated()), False if it reached the time limit
        # (truncation). Per the paper, termination = time limit reached OR
        # physical contact/failure contact occurs, so success requires the
        # episode to end by time limit, not by contact.
        "terminated": done,
    }
    return total, steps * robot.dt, final, {}


def evaluate(robot, policy, norm):
    results = []
    for seed in EVAL_SEEDS:
        rng = np.random.default_rng(seed)
        ret, survived, final, ep_terms = rollout(
            robot, policy, norm, rng,
            joint_noise=EVAL_JOINT_NOISE, vel_noise=EVAL_VEL_NOISE,
            update_norm=False, deterministic=True)
        results.append((ret, survived, final, ep_terms))
    return results


def is_success(results):
    """Success means the episode ended by the time limit (truncation), not by
    a terminating physical contact / failure contact.

    Per the paper (Section 2.2.5), the termination variable dtd_tdt is triggered
    by either time limit reached OR physical contact/failure contact occurs, so
    a successful stand must survive the full episode without contact termination.
    """
    for _, survived, final, _ in results:
        if final.get("terminated", False):
            return False
        if survived < EPISODE_SECONDS - 1e-6:
            return False
        if final["tilt"] > 15.0:
            return False
        if abs(final["x"]) > 1.0:
            return False
    return True


# ---------------------------------------------------------------------------
# Main Training Loop Code
# ---------------------------------------------------------------------------

def ppo_update(transitions, policy, value_net, policy_opt, value_opt):
    """Perform PPO update on a batch of transitions.

    Returns (policy_loss_value, value_loss_value, advantages, returns).
    """
    obs = torch.stack([t[0] for t in transitions]).to(device)
    raw_actions = torch.stack([t[1] for t in transitions]).to(device)
    log_probs_old = torch.stack([t[2] for t in transitions]).to(device)
    entropies_old = torch.stack([t[3] for t in transitions]).to(device)
    rewards = torch.tensor([t[4] for t in transitions], dtype=torch.float32, device=device)
    dones = torch.tensor([t[5] for t in transitions], dtype=torch.float32, device=device)
    truncated = torch.tensor([t[6] for t in transitions], dtype=torch.float32, device=device)
    next_obs = torch.stack([t[7] for t in transitions]).to(device)

    with torch.no_grad():
        values = value_net(obs)
        next_values = value_net(next_obs)
        # Bootstrap through truncated states, only zero out on actual termination
        next_values = torch.where(dones.bool(), torch.zeros_like(next_values),
                                  next_values)

        # GAE only stops on actual termination, not truncation
        boundaries = dones.float()  # Only actual termination stops GAE
        advantages = torch.zeros_like(rewards)
        last_adv = 0.0
        for t in reversed(range(len(rewards))):
            nonterminal = 1.0 - boundaries[t]
            delta = (rewards[t] + GAMMA * next_values[t]
                     - values[t])
            last_adv = delta + GAMMA * LAMBDA * nonterminal * last_adv
            advantages[t] = last_adv
        returns = advantages + values

    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    n = len(transitions)
    policy_loss_val = 0.0
    value_loss_val = 0.0
    for _epoch in range(EPOCHS):
        perm = torch.randperm(n, device=device)
        for start_i in range(0, n, MINIBATCH):
            idx = perm[start_i:start_i + MINIBATCH]

            # Detach and recompute to avoid graph retention across epochs
            obs_b = obs[idx].detach()
            raw_b = raw_actions[idx].detach()
            logp_old_b = log_probs_old[idx].detach()
            adv_b = advantages[idx].detach()
            ret_b = returns[idx].detach()
            values_b = values[idx].detach()  # For value clipping

            log_probs = policy.log_prob(obs_b, raw_b)
            entropy = entropies_old[idx].detach().mean()  # Use stored correct entropy

            ratio = torch.exp(log_probs - logp_old_b)
            surr1 = ratio * adv_b
            surr2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv_b
            policy_loss = -torch.min(surr1, surr2).mean() - ENTROPY_COEF * entropy

            policy_opt.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD_NORM)
            policy_opt.step()

            value_pred = value_net(obs_b)
            # PPO value clipping: clip the value prediction to avoid large updates
            # v_clipped = old_value + clamp(new_value - old_value, -CLIP_EPS, CLIP_EPS)
            # value_loss = max(MSE(v_clipped, ret), MSE(new_value, ret)).mean()
            value_pred_clipped = values_b + torch.clamp(
                value_pred - values_b, -CLIP_EPS, CLIP_EPS)
            value_loss_unclipped = F.mse_loss(value_pred, ret_b)
            value_loss_clipped = F.mse_loss(value_pred_clipped, ret_b)
            value_loss = torch.max(value_loss_unclipped, value_loss_clipped)

            value_opt.zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(value_net.parameters(), MAX_GRAD_NORM)
            value_opt.step()

            policy_loss_val = policy_loss.item()
            value_loss_val = value_loss.item()

    return policy_loss_val, value_loss_val, advantages, returns

# ---------------------------------------------------------------------------
# Eval state tracking (prev/best across eval calls)
# ---------------------------------------------------------------------------

_eval_prev = None  # will hold dict of previous eval metrics
_best_episode_return = -1e18  # best single episode return seen in eval
_debug_rows = []  # (it, mean_return, best_return, mean_survived, elapsed, delta) for debug CSV/plots
_last_elapsed = 0.0  # previous eval's elapsed time, for delta

def evaluate_and_check_success(robot, policy, norm, it, best_return, start_time):
    """Run evaluation and check if success criteria are met.

    Returns (is_success, best_return, eval_results).
    """
    global _eval_prev, _best_episode_return

    results = evaluate(robot, policy, norm)
    n_eval = len(results)

    # Aggregate across eval seeds
    returns = [r[0] for r in results]
    survived = [r[1] for r in results]
    finals = [r[2] for r in results]
    ep_terms_list = [r[3] for r in results]

    mean_return = float(np.mean(returns))
    best_episode_return = float(np.max(returns))
    if best_episode_return > _best_episode_return:
        _best_episode_return = best_episode_return
    mean_survived = float(np.mean(survived))
    mean_len = float(np.mean([f["steps"] for f in finals]))
    mean_z = float(np.mean([f["z"] for f in finals]))
    mean_min_z = float(np.mean([f["min_z"] for f in finals]))
    mean_tilt = float(np.mean([f["tilt"] for f in finals]))
    mean_x = float(np.mean([f["x"] for f in finals]))
    mean_max_vel = float(np.mean([f["max_lin_vel"] for f in finals]))
    mean_ctrl = float(np.mean([f["mean_ctrl_effort"] for f in finals]))
    per_step_reward = mean_return / mean_len if mean_len else 0.0

    # Count falls (episodes that terminated early)
    n_falls = sum(1 for s in survived if s < EPISODE_SECONDS - 1e-6)

    if mean_return > best_return:
        best_return = mean_return
        save_current_checkpoint(policy, norm, it, best_return, success=False)

    best_return_disp = best_return if best_return > -1e17 else float("nan")

    # ---- Concise debug line (every LOG_EVERY iterations) ----
    if LOG_EVERY > 0 and it % LOG_EVERY == 0:
        global _last_elapsed
        elapsed = time.time() - start_time
        delta = elapsed - _last_elapsed
        _last_elapsed = elapsed
        # Sim speed: simulated time per iteration / real time per iteration
        # Each iteration collects ROLLOUT_STEPS transitions = ROLLOUT_STEPS * dt sim seconds
        # Between evals: EVAL_EVERY iterations, so sim time = EVAL_EVERY * ROLLOUT_STEPS * dt
        sim_per_eval = EVAL_EVERY * ROLLOUT_STEPS * robot.dt
        sim_speed = sim_per_eval / delta if delta > 0 else 0.0
        log_print(
            f"Iter {it:3d} | "
            f"Eval {mean_return:9.0f} ({best_return_disp:9.0f}) | "
            f"Reward {per_step_reward:7.2f} | "
            f"Survival {mean_survived:5.2f}s | "
            f"Elapsed {elapsed:6.1f}s | "
            f"Delta {delta:5.1f}s | "
            f"SimSpeed {sim_speed:5.1f}x"
        )
        # _debug_rows.append((it, mean_return, best_return_disp, mean_survived, elapsed, delta, sim_speed))
        # _save_debug_csv()

    ctrl_cost = mean_ctrl

    # ---- Save prev state for next eval ----
    _eval_prev = {
        "mean_return": mean_return,
        "mean_survived": mean_survived,
        "mean_len": mean_len,
        "mean_x": abs(mean_x),
        "mean_max_vel": mean_max_vel,
        "mean_z": mean_z,
        "mean_tilt": mean_tilt,
        "mean_ctrl": mean_ctrl,
        "best_dist": abs(mean_x),
        "best_max_vel": mean_max_vel,
        "best_survived": mean_survived,
        "best_z": mean_z,
        "best_tilt": mean_tilt,
        "best_ctrl": ctrl_cost,
        "best_mean_len": mean_len,
    }

    # ---- Periodic save every SAVE_EVERY iterations ----
    if it > 0 and it % SAVE_EVERY == 0:
        save_run_weights(policy, norm, it, best_return)

    if is_success(results):
        log_print(f"SUCCESS at iteration {it}: the policy stands for the "
              f"full {EPISODE_SECONDS:.1f}s episode in all eval runs.")
        save_current_checkpoint(policy, norm, it, best_return, success=True)
        return True, best_return, results

    return False, best_return, results


# ---------------------------------------------------------------------------
# Debug CSV + plots
# ---------------------------------------------------------------------------

def _debug_csv_path():
    if RUN_DIR is None:
        return None
    return os.path.join(RUN_DIR, "debug.csv")


def _save_debug_csv():
    """Append/rewrite the debug CSV (It, Eval, Reward, Survival, Elapsed, Delta, SimSpeed) to RUN_DIR."""
    path = _debug_csv_path()
    if path is None:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["It", "Eval", "Reward", "Survival", "Elapsed", "Delta", "SimSpeed"])
        for row in _debug_rows:
            writer.writerow(row)


def save_debug_plots():
    """Create 3 plots: Eval vs It, Reward vs It, Survival vs It."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log_print("matplotlib not available; skipping debug plots.")
        return

    if not _debug_rows:
        return

    iters, evals, rewards, survivals, elapsed, deltas, sim_speeds = zip(*_debug_rows)

    fig, axes = plt.subplots(5, 1, figsize=(8, 14), sharex=True)

    axes[0].plot(iters, evals, marker="o")
    axes[0].set_ylabel("Eval (mean return)")
    axes[0].set_title("Eval vs Iteration")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(iters, rewards, marker="o", color="orange")
    axes[1].set_ylabel("Reward (per-step)")
    axes[1].set_title("Reward vs Iteration")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(iters, survivals, marker="o", color="green")
    axes[2].set_xlabel("Iteration")
    axes[2].set_ylabel("Survival (s)")
    axes[2].set_title("Survival vs Iteration")
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(iters, deltas, marker="o", color="red")
    axes[3].set_xlabel("Iteration")
    axes[3].set_ylabel("Delta (s)")
    axes[3].set_title("Time per Iteration (Delta)")
    axes[3].grid(True, alpha=0.3)

    axes[4].plot(iters, sim_speeds, marker="o", color="purple")
    axes[4].set_xlabel("Iteration")
    axes[4].set_ylabel("SimSpeed (sim/real)")
    axes[4].set_title("Simulation Speed (Sim/Real Time)")
    axes[4].grid(True, alpha=0.3)

    fig.tight_layout()
    path = os.path.join(RUN_DIR, "debug_plots.png") if RUN_DIR else "debug_plots.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    log_print(f"Saved debug plots to {path}")


# ---------------------------------------------------------------------------
# Main Function Options
# ---------------------------------------------------------------------------

def configure_viewer_options(viewer):
    """Turn on useful MuJoCo viewer visualization options.

    Enables contact force, center of mass, and body tree rendering so the
    viewer shows what matters for debugging the stand-up policy.
    """
    opt = viewer.opt
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
    opt.flags[mujoco.mjtVisFlag.mjVIS_COM] = True
    opt.flags[mujoco.mjtVisFlag.mjVIS_BODYBVH] = True


def view_train(max_iters, checkpoint_path=None):
    """Run training with live visualization in the viewer."""
    torch.set_num_threads(max(1, torch.get_num_threads()))
    robot, policy, value_net, policy_opt, value_opt, rng, norm = create_robot_and_networks(checkpoint_path)

    init_run_dir()
    log_print(f"training PPO with live view: rollout={ROLLOUT_STEPS} steps, episode="
          f"{EPISODE_SECONDS:.1f}s, max {max_iters} iterations")

    best_return = -1e18
    start = time.time()

    with mujoco.viewer.launch_passive(robot.model, robot.data,
                                      show_left_ui=True, show_right_ui=True) as viewer:
        configure_viewer_options(viewer)
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -15
        viewer.cam.distance = 5.0

        # For continuous visualization, run episodes and sync viewer each step
        # We'll collect transitions in batches but visualize continuously
        for it in range(max_iters):
            if not viewer.is_running():
                break

            # --- collect a rollout batch -------------------------------------
            # Fixed starting pose (deep crouch)
            transitions = []
            while len(transitions) < ROLLOUT_STEPS:
                if not viewer.is_running():
                    return 0
                rng_ep = np.random.default_rng(int(rng.integers(1 << 30)))

                # Manual rollout with viewer sync at each step
                robot.reset(rng_ep, joint_noise=0.03, vel_noise=0.05)
                prev_action = np.zeros(ACTION_DIM)

                steps_this_ep = 0
                for _ in range(robot.episode_steps):
                    if not viewer.is_running():
                        return 0
                    obs = robot.observe(prev_action)
                    # Add observation noise
                    obs = robot.add_observation_noise(obs, rng_ep)
                    obs_t = torch.from_numpy(norm.normalize(obs)).float().unsqueeze(0).to(device)
                    norm.update(obs)
                    action_t, raw_t, log_prob_t, entropy_t = policy.sample(obs_t)
                    action = action_t.squeeze(0).cpu().numpy()

                    robot.apply_action(action, rng_ep)
                    reward = robot.step_reward(action, prev_action)

                    done = robot.terminated()
                    steps_this_ep += 1
                    truncated = (not done) and (steps_this_ep >= robot.episode_steps)
                    if done:
                        reward -= FALL_PENALTY

                    next_obs = robot.observe(action)
                    next_obs = robot.add_observation_noise(next_obs, rng_ep)
                    next_obs_t = torch.from_numpy(norm.normalize(next_obs)).float().squeeze(0).to(device)
                    transitions.append((obs_t.squeeze(0), raw_t.squeeze(0),
                                        log_prob_t.squeeze(0), entropy_t.squeeze(0),
                                        reward, done, truncated, next_obs_t))

                    prev_action = action
                    viewer.sync()
                    if len(transitions) >= ROLLOUT_STEPS:
                        break
                    if done:
                        break

            transitions = transitions[:ROLLOUT_STEPS]

            # --- PPO update (shared with train()) ---
            # Keep viewer responsive during training
            for epoch in range(EPOCHS):
                if epoch % 1 == 0:
                    viewer.sync()

            # Use shared ppo_update function
            ppo_update(transitions, policy, value_net, policy_opt, value_opt)

            # --- evaluation / stopping criterion ------------------------------
            if it % EVAL_EVERY == 0:
                success, best_return, _ = evaluate_and_check_success(
                    robot, policy, norm, it, best_return, start)
                if success:
                    save_run_weights(policy, norm, it, best_return, success=True)
                    save_debug_plots()
                    # Show success in viewer for a bit
                    for _ in range(100):
                        if not viewer.is_running():
                            break
                        viewer.sync()
                        time.sleep(0.05)
                    return 0

    # Final save when the cap is reached
    save_run_weights(policy, norm, max_iters, best_return)
    save_debug_plots()
    save_run_log(max_iters)
    save_current_checkpoint(policy, norm, max_iters, best_return)
    log_print(f"stopped after {max_iters} iterations without meeting the success "
          f"criterion; weights and logs are saved in {RUN_DIR}.")
    return 1


def train(max_iters, checkpoint_path=None):
    torch.set_num_threads(max(1, torch.get_num_threads()))
    robot, policy, value_net, policy_opt, value_opt, rng, norm = create_robot_and_networks(checkpoint_path)

    init_run_dir()
    log_print(f"training PPO: rollout={ROLLOUT_STEPS} steps, episode="
          f"{EPISODE_SECONDS:.1f}s, max {max_iters} iterations")

    best_return = -1e18
    start = time.time()

    for it in range(max_iters):
        # --- collect a rollout batch -------------------------------------
        # Fixed starting pose (deep crouch)
        transitions = []
        while len(transitions) < ROLLOUT_STEPS:
            rng_ep = np.random.default_rng(int(rng.integers(1 << 30)))
            rollout(robot, policy, norm, rng_ep,
                    joint_noise=0.03, vel_noise=0.05,
                    collect=transitions)

        transitions = transitions[:ROLLOUT_STEPS]

        # --- PPO update ---------------------------------------------------
        ppo_update(transitions, policy, value_net, policy_opt, value_opt)

        # --- evaluation / stopping criterion ------------------------------
        if it % EVAL_EVERY == 0:
            success, best_return, _ = evaluate_and_check_success(
                robot, policy, norm, it, best_return, start)
            if success:
                save_run_weights(policy, norm, it, best_return, success=True)
                save_debug_plots()
                return 0

    # Final save when the cap is reached
    save_run_weights(policy, norm, max_iters, best_return)
    save_debug_plots()
    save_current_checkpoint(policy, norm, max_iters, best_return)
    log_print(f"stopped after {max_iters} iterations without meeting the success "
          f"criterion; weights and logs are saved in {RUN_DIR}.")
    return 1


def view_result(checkpoint_path):
    robot = RobotModel()
    policy, norm = load_checkpoint(checkpoint_path)

    with mujoco.viewer.launch_passive(robot.model, robot.data,
                                      show_left_ui=True, show_right_ui=True) as viewer:
        configure_viewer_options(viewer)
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -15
        viewer.cam.distance = 5.0

        episode = 0
        while viewer.is_running():
            episode += 1
            print(f"=== Episode {episode} ===", flush=True)
            robot.reset(rng=None)
            prev_action = np.zeros(ACTION_DIM)
            sim_time = 0.0

            for step in range(robot.episode_steps):
                if not viewer.is_running():
                    break
                step_start = time.perf_counter()
                obs = robot.observe(prev_action)
                obs_t = torch.from_numpy(norm.normalize(obs)).float().unsqueeze(0).to(device)
                action = policy.act(obs_t, deterministic=True).squeeze(0).cpu().numpy()
                robot.apply_action(action, rng=None)
                prev_action = action
                sim_time += robot.dt
                viewer.sync()

                if step % 250 == 0:
                    print(f"  t={sim_time:4.1f}s  z={robot.data.qpos[2]:.3f}  "
                          f"tilt={robot.tilt_deg():5.1f}  x={robot.data.qpos[0]:6.2f}",
                          flush=True)

                if robot.terminated():
                    print(f"  episode ended at t={sim_time:.2f}s "
                          f"(z={robot.data.qpos[2]:.3f})", flush=True)
                    break

                time.sleep(max(0.0, robot.dt - (time.perf_counter() - step_start)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view_result", action="store_true",
                        help="replay the trained policy in the MuJoCo viewer")
    parser.add_argument("--view_train", action="store_true",
                        help="watch training live in the MuJoCo viewer (see failures & resets)")
    parser.add_argument("--iters", type=int, default=200,
                        help="maximum PPO iterations (default 200)")
    parser.add_argument("--load", type=str, default=None,
                        help="path to an existing .pt checkpoint to resume training from")
    args = parser.parse_args()

    if args.view_result:
        if args.load is None:
            print("Error: --view_result requires --load <checkpoint_path>")
            return 1
        view_result(args.load)
        return 0
    if args.view_train:
        return view_train(args.iters, checkpoint_path=args.load)
    return train(args.iters, checkpoint_path=args.load)


if __name__ == "__main__":
    sys.exit(main())
