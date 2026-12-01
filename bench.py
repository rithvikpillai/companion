"""Throughput benchmark for rollout collection and the PPO update.

  python bench.py [--batches 3]

Reports policy steps per second, simulated seconds per wall-clock second
(SimSpeed), and the time for one PPO update. Uses an untrained policy, so
episodes are short; compare numbers across commits, not against training.
"""
import argparse
import time

import numpy as np
import torch

from config import ROLLOUT_STEPS
from ppo import Agent, ppo_update
from train import make_collector


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batches", type=int, default=3)
    args = parser.parse_args()

    torch.manual_seed(0)
    agent = Agent.create()
    collector = make_collector(agent, np.random.default_rng(0))
    collector.collect()  # warm-up

    def sim_seconds():
        return sum(env.robot.total_steps * env.robot.dt for env in collector.envs)

    collect_s, update_s, sim_s = [], [], []
    for _ in range(args.batches):
        sim0 = sim_seconds()
        t0 = time.perf_counter()
        batch = collector.collect()
        t1 = time.perf_counter()
        ppo_update(batch, agent)
        t2 = time.perf_counter()
        collect_s.append(t1 - t0)
        update_s.append(t2 - t1)
        sim_s.append(sim_seconds() - sim0)

    c, u, s = np.mean(collect_s), np.mean(update_s), np.mean(sim_s)
    print(f"collect {c:.2f}s per {ROLLOUT_STEPS}-step batch -> "
          f"{ROLLOUT_STEPS / c:,.0f} policy steps/s, SimSpeed {s / c:.1f}x")
    print(f"update  {u:.2f}s per batch")
    print(f"total   {ROLLOUT_STEPS / (c + u):,.0f} policy steps/s including the update")


if __name__ == "__main__":
    main()
