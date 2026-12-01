"""Replay a trained policy in the MuJoCo viewer, in real time.

  python play.py --load weights/run_.../training_current_best.pt [--cmd V W]

Without --cmd, a random command (full ranges) is drawn every CMD_RESAMPLE_SECONDS.
"""
import argparse
import contextlib
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch

import config
from env import BipedEnv, CommandSampler
from ppo import load_checkpoint


@contextlib.contextmanager
def open_viewer(robot):
    """Passive MuJoCo viewer on a Robot."""
    with mujoco.viewer.launch_passive(robot.model, robot.data) as viewer:
        viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 135, -15, 5.0
        yield viewer


def play(checkpoint_path, cmd=None):
    policy, norm, _ = load_checkpoint(checkpoint_path)
    policy.eval()
    env = BipedEnv(command_sampler=CommandSampler(config.CMD_V_MAX_LIMIT, config.CMD_W_MAX_LIMIT))
    env.fixed_cmd = cmd
    rng = np.random.default_rng()
    with open_viewer(env.robot) as viewer:
        while viewer.is_running():
            obs, done, n_cmds = env.reset(rng), False, 0
            while viewer.is_running() and not done:
                if len(env.cmd_log) > n_cmds:
                    n_cmds = len(env.cmd_log)
                    print(f"t={env.robot.time:4.1f}s  cmd v={env.cmd[0]:+.2f} m/s, "
                          f"w={env.cmd[1]:+.2f} rad/s", flush=True)
                start = time.perf_counter()
                action = policy.act(torch.from_numpy(norm.normalize(obs)).float()).numpy()
                obs, _r, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                if terminated:
                    print(f"fell at t={env.robot.time:.2f}s", flush=True)
                viewer.sync()
                time.sleep(max(0.0, env.robot.control_dt - (time.perf_counter() - start)))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--load", required=True, help="checkpoint (.pt) to replay")
    parser.add_argument("--cmd", type=float, nargs=2, metavar=("V", "W"),
                        help="fixed command: forward speed (m/s), yaw rate (rad/s)")
    args = parser.parse_args()
    play(args.load, tuple(args.cmd) if args.cmd else None)


if __name__ == "__main__":
    main()
