"""PPO training for the wheeled biped: follow (v, w) commands.

  python train.py [--iters N] [--load CKPT] [--seed S] [--view]

Each run writes to weights/run_<timestamp>/: config.json, the log, debug.csv
(one row per evaluation), eval_scenarios.csv (one row per evaluation
episode), training_current_best.pt and periodic snapshots t<N>_<time>.pt.
"""
import argparse
import contextlib
import csv
import datetime
import json
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np
import torch

import config
from env import BipedEnv, CommandSampler, add_observation_noise
from evaluate import evaluate, make_eval_envs
from ppo import Agent, RolloutBatch, device, ppo_update

BEST_CHECKPOINT = "training_current_best.pt"


# ---------------------------------------------------------------------------
# Rollouts
# ---------------------------------------------------------------------------

@dataclass
class FinishedEpisode:
    ret: float
    seconds: float
    cmds: list = field(default_factory=list)  # (time, v, w) of each command


class VecCollector:
    """Steps several persistent environments with one batched policy call per
    step. Episodes carry over between batches; an env resets only when its
    episode terminates or hits the time limit."""

    def __init__(self, envs, agent, rng, viewer=None):
        self.envs, self.agent, self.rng, self.viewer = list(envs), agent, rng, viewer
        n = len(self.envs)
        self.ep_rngs = [None] * n
        self.ep_return = np.zeros(n)
        self.obs = np.zeros((n, config.OBS_DIM))  # current noisy observations
        self.finished = []                        # FinishedEpisode since last pop
        for i in range(n):
            self._start_episode(i)

    def _start_episode(self, i):
        self.ep_rngs[i] = np.random.default_rng(int(self.rng.integers(1 << 30)))
        obs = self.envs[i].reset(self.ep_rngs[i], config.TRAIN_JOINT_NOISE, config.TRAIN_VEL_NOISE)
        self.obs[i] = add_observation_noise(obs, self.ep_rngs[i])
        self.ep_return[i] = 0.0

    def collect(self, n_steps=config.ROLLOUT_STEPS):
        """RolloutBatch of n_steps transitions ([n_steps / n_envs, n_envs]),
        or None if the viewer was closed. The policy sees observations
        normalized with the current statistics; ppo_update() updates them."""
        n = len(self.envs)
        if n_steps % n:
            raise ValueError(f"n_steps={n_steps} must be a multiple of n_envs={n}")
        T = n_steps // n
        norm = self.agent.norm
        obs_buf, next_buf = torch.empty(T, n, config.OBS_DIM), torch.empty(T, n, config.OBS_DIM)
        raw_buf, logp_buf = torch.empty(T, n, config.ACTION_DIM), torch.empty(T, n)
        rew, done, trunc = (np.zeros((T, n), dtype=np.float32) for _ in range(3))
        next_obs = np.empty_like(self.obs)

        for t in range(T):
            if self.viewer is not None and not self.viewer.is_running():
                return None
            with torch.no_grad():
                action_t, raw_t, logp_t, _ = self.agent.policy.sample(
                    torch.from_numpy(norm.normalize(self.obs)).float())
            obs_buf[t] = torch.from_numpy(self.obs).float()
            for i, (env, a) in enumerate(zip(self.envs, action_t.numpy())):
                obs, r, d, tr, _ = env.step(a)
                next_obs[i] = add_observation_noise(obs, self.ep_rngs[i])
                self.ep_return[i] += r
                rew[t, i], done[t, i], trunc[t, i] = r, d, tr
                if d or tr:
                    self.finished.append(FinishedEpisode(
                        float(self.ep_return[i]), env.robot.time, list(env.cmd_log)))
                    self._start_episode(i)
                else:
                    self.obs[i] = next_obs[i]
            raw_buf[t], logp_buf[t] = raw_t, logp_t
            next_buf[t] = torch.from_numpy(next_obs).float()
            if self.viewer is not None:
                self.viewer.sync()  # the viewer shows env 0

        return RolloutBatch(obs_buf, raw_buf, logp_buf, torch.from_numpy(rew),
                            torch.from_numpy(done), torch.from_numpy(trunc), next_buf)

    def pop_finished(self):
        finished, self.finished = self.finished, []
        return finished


def make_collector(agent, rng, n_envs=config.N_ENVS, robot=None, viewer=None):
    """n_envs environments sharing one CommandSampler, so the curriculum
    widens all of them at once. `robot`, if given, is env 0's (for a viewer)."""
    sampler = CommandSampler()
    envs = [BipedEnv(robot if i == 0 else None, sampler) for i in range(n_envs)]
    collector = VecCollector(envs, agent, rng, viewer)
    collector.command_sampler = sampler
    return collector


class CommandCurriculum:
    """Widens the command ranges by CMD_CURRICULUM_STEP after each passed
    evaluation (up to the limits), narrows them after two failures in a row."""

    def __init__(self, sampler):
        self.sampler = sampler
        self.fail_streak = 0

    def update(self, passed):
        s = self.sampler
        if passed:
            self.fail_streak = 0
            s.v_max = min(config.CMD_V_MAX_LIMIT, s.v_max + config.CMD_CURRICULUM_STEP)
            s.w_max = min(config.CMD_W_MAX_LIMIT, s.w_max + config.CMD_CURRICULUM_STEP)
        else:
            self.fail_streak += 1
            if self.fail_streak >= 2:
                self.fail_streak = 0
                s.v_max = max(config.CMD_V_MAX_START, s.v_max - config.CMD_CURRICULUM_STEP)
                s.w_max = max(config.CMD_W_MAX_START, s.w_max - config.CMD_CURRICULUM_STEP)

    def at_limits(self):
        return (self.sampler.v_max >= config.CMD_V_MAX_LIMIT - 1e-9
                and self.sampler.w_max >= config.CMD_W_MAX_LIMIT - 1e-9)


# ---------------------------------------------------------------------------
# Run directory and logging
# ---------------------------------------------------------------------------

def _timestamp():
    return datetime.datetime.now().strftime("%m-%d_%H-%M-%S")


def _append_csv(path, row):
    """Append a dict as a CSV row, writing the header on first use."""
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


class RunLogger:
    """One training run's folder: log lines, CSVs, checkpoints."""

    def __init__(self, root=config.WEIGHTS_DIR):
        base = os.path.join(root, f"run_{_timestamp()}")
        self.run_dir, n = base, 2
        while os.path.exists(self.run_dir):
            self.run_dir, n = f"{base}_{n}", n + 1
        os.makedirs(self.run_dir)
        self.log_file = open(self.path("log.txt"), "a", encoding="utf-8")
        consts = {k: v for k, v in vars(config).items() if k.isupper()}
        with open(self.path("config.json"), "w", encoding="utf-8") as f:
            json.dump(consts, f, indent=2, default=str)

    def path(self, name):
        return os.path.join(self.run_dir, name)

    def log(self, msg):
        print(msg, flush=True)
        self.log_file.write(msg + "\n")
        self.log_file.flush()

    def save(self, agent, name, it, best_return, success=False):
        path = self.path(name)
        agent.save(path, {"iteration": it, "best_return": best_return, "success": success})
        return path


def log_eval(logger, it, result, best_return, finished, sampler, elapsed, sim_speed):
    """Log one evaluation and append its rows to debug.csv / eval_scenarios.csv."""
    train_len = float(np.mean([ep.seconds for ep in finished])) if finished else float("nan")
    logger.log(f"\n=== iter {it:4d} | {elapsed:7.1f}s | sim {sim_speed:4.1f}x ===")
    logger.log(f"  eval   return {result.mean_return:8.1f} (best {best_return:.1f})   "
               f"survived {result.mean_survived:5.2f}s / {config.EPISODE_SECONDS}s")
    logger.log(f"  train  {len(finished)} episodes, mean length {train_len:5.2f}s   "
               f"cmd range +-{sampler.v_max:.1f} m/s, +-{sampler.w_max:.1f} rad/s")
    cmd_of = {ep.scenario: ep.cmd for ep in result.episodes}
    logger.log("  pass   " + "   ".join(
        f"{name} {s['passed']}/{s['total']} ({cmd_of[name][0]:+.1f}, {cmd_of[name][1]:+.1f})"
        for name, s in result.scenarios.items()))
    logger.log("  reward/step " + "  ".join(
        f"{name} {value:+.3f}" for name, value in result.per_step_terms.items()))

    _append_csv(logger.path("debug.csv"), {
        "it": it, "eval_return": round(result.mean_return, 3), "best_return": round(best_return, 3),
        "eval_survived": round(result.mean_survived, 3), "train_episodes": len(finished),
        "train_ep_len": round(train_len, 3), "cmd_v_max": sampler.v_max,
        "cmd_w_max": sampler.w_max, "elapsed": round(elapsed, 1), "sim_speed": round(sim_speed, 2),
        **{f"pass_{name}": s["passed"] for name, s in result.scenarios.items()}})
    for ep in result.episodes:
        _append_csv(logger.path("eval_scenarios.csv"), {
            "it": it, "scenario": ep.scenario, "seed": ep.seed, "passed": int(ep.passed),
            "survived": round(ep.survived, 3), "cmd_v": ep.cmd[0], "cmd_w": ep.cmd[1],
            "mean_v_err": round(ep.mean_v_err, 4), "mean_w_err": round(ep.mean_w_err, 4),
            "mean_speed": round(ep.mean_speed, 4), "mean_tilt": round(ep.mean_tilt, 2)})


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(max_iters, checkpoint_path=None, seed=0, view=False):
    """Train until the stopping rule passes (returns 0) or max_iters (returns 1)."""
    torch.manual_seed(seed)
    agent = Agent.create(checkpoint_path)
    logger = RunLogger()
    logger.log(f"PPO: {config.ROLLOUT_STEPS} steps per update over {config.N_ENVS} envs, "
               f"max {max_iters} iterations, device={device}, run dir {logger.run_dir}"
               + (f", resumed from {checkpoint_path}" if checkpoint_path else ""))

    first_env = BipedEnv()
    if view:
        from play import open_viewer
        viewer_ctx = open_viewer(first_env.robot)
    else:
        viewer_ctx = contextlib.nullcontext()
    with viewer_ctx as viewer:
        collector = make_collector(agent, np.random.default_rng(seed),
                                   robot=first_env.robot, viewer=viewer)
        return _train_loop(collector, agent, logger, max_iters)


def _train_loop(collector, agent, logger, max_iters):
    # Separate envs for evaluation, so eval resets don't clobber training episodes.
    eval_envs = make_eval_envs()
    robots = [env.robot for env in collector.envs + eval_envs]
    sampler = collector.command_sampler
    curriculum = CommandCurriculum(sampler)
    best_return, streak, it = -float("inf"), 0, -1
    start, last_elapsed, last_steps = time.time(), 0.0, 0

    for it in range(max_iters):
        batch = collector.collect()
        if batch is None:
            logger.log(f"viewer closed at iteration {it}")
            break
        ppo_update(batch, agent)

        if it % config.EVAL_EVERY == 0:
            at_limits = curriculum.at_limits()
            result = evaluate(eval_envs, agent, sampler)
            if result.mean_return > best_return:
                best_return = result.mean_return
                logger.save(agent, BEST_CHECKPOINT, it, best_return)
            elapsed = time.time() - start
            steps = sum(r.total_steps for r in robots)
            sim_speed = (steps - last_steps) * robots[0].dt / max(elapsed - last_elapsed, 1e-9)
            last_elapsed, last_steps = elapsed, steps
            log_eval(logger, it, result, best_return, collector.pop_finished(), sampler,
                     elapsed, sim_speed)
            curriculum.update(result.scenario_pass("drive", "turn", "drive_turn"))

            streak = streak + 1 if (result.success and at_limits) else 0
            if streak >= config.SUCCESS_STREAK:
                logger.log(f"SUCCESS at iteration {it}: every scenario passed "
                           f"{config.SUCCESS_STREAK} evaluations in a row at full command ranges.")
                logger.save(agent, BEST_CHECKPOINT, it, best_return, success=True)
                logger.save(agent, f"t{it}_{_timestamp()}.pt", it, best_return, success=True)
                return 0

        if it > 0 and it % config.SAVE_EVERY == 0:
            logger.save(agent, f"t{it}_{_timestamp()}.pt", it, best_return)

    logger.log(f"stopped after {it + 1} iterations without meeting the stopping rule; "
               f"weights and logs are in {logger.run_dir}")
    logger.save(agent, f"t{it + 1}_{_timestamp()}.pt", it + 1, best_return)
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--iters", type=int, default=200, help="maximum PPO iterations")
    parser.add_argument("--load", help="checkpoint (.pt) to resume from")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--view", action="store_true", help="watch env 0 in the MuJoCo viewer")
    args = parser.parse_args()
    return train(args.iters, args.load, args.seed, args.view)


if __name__ == "__main__":
    sys.exit(main())
