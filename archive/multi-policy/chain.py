"""Chain the trained policies at their stable transition points.

    fold --[rise-stand]--> stand transition --[stand-drive-turn]--> (vx, vy, w)

rise-stand runs until the robot has held the stand transition (globals
TRANSITION_*) for TRANSITION_HOLD_S; then stand-drive-turn takes over and
follows the command. PolicyChain does this step by step (play.py drives it
with the keyboard); run this file for a headless end-to-end check:

  python chain.py                         newest best checkpoint of each policy
  python chain.py --rise CKPT --drive CKPT
  python chain.py --seeds 20 --frac 0.5   20 randomized episodes, commands at
                                          50% of the drive policy's trained ranges

Each episode starts from the fold with the evaluation's domain randomization,
rises, hands over, then drives a scripted sequence (stand, forward, backward,
strafe, turn, stop), skipping axes the drive policy wasn't trained on. With
only a rise-stand checkpoint, it checks that the stand transition is reached.
"""
import argparse
import glob
import os
import sys
from typing import NamedTuple, Optional

import numpy as np
import torch

from classes import STANDING_POSES, RobotModel, convert_action
from functions import BEST_CHECKPOINT_NAME, IncompatibleCheckpoint, load_checkpoint
from globals import (ACTION_DIM, CMD_V_MAX_LIMIT, CMD_VY_MAX_LIMIT, CMD_W_MAX_LIMIT,
                     EVAL_JOINT_NOISE, EVAL_VEL_NOISE, RISE_TIMEOUT, TRACK_SETTLE_S,
                     WEIGHTS_DIR)

RISE, DRIVE = "rise-stand", "stand-drive-turn"


class LoadedPolicy(NamedTuple):
    name: str
    net: torch.nn.Module
    norm: object
    metadata: dict
    path: str


def load_policy(path, name):
    """A checkpoint of policy `name`, ready to act (deterministic)."""
    net, norm, extras = load_checkpoint(path, name)
    net.eval()
    return LoadedPolicy(name, net, norm, dict(extras.get("metadata", {})), path)


def find_latest_checkpoint(policy, root=WEIGHTS_DIR, compatible_only=True):
    """Newest run's best checkpoint of `policy` (root/<policy>/run_*/, by
    modification time) that the current code can load, or None."""
    def mtime(path):
        try:
            return os.path.getmtime(path)
        except OSError:          # removed since the glob
            return -1.0

    paths = sorted(glob.glob(os.path.join(root, policy, "run_*", BEST_CHECKPOINT_NAME)),
                   key=mtime, reverse=True)
    for path in paths:
        if not compatible_only:
            return path
        try:
            load_checkpoint(path, policy)
            return path
        except IncompatibleCheckpoint as err:
            why = str(err).split("definition: ", 1)[-1]
            print(f"  skipping {path}: {why}", flush=True)
        except Exception as err:  # truncated, corrupt or vanished file
            print(f"  skipping {path}: unreadable ({type(err).__name__})", flush=True)
    return None


def trained_ranges(metadata):
    """(v_max, vy_max, w_max) a stand-drive-turn checkpoint was trained on:
    its saved curriculum state, else the full ranges."""
    cur = metadata.get("curriculum")
    if not cur:
        return CMD_V_MAX_LIMIT, CMD_VY_MAX_LIMIT, CMD_W_MAX_LIMIT
    return float(cur["v_max"]), float(cur.get("vy_max", 0.0)), float(cur["w_max"])


class PolicyChain:
    """Runs rise-stand from a folded start and hands over to stand-drive-turn
    once the stand transition has held (robot.transition_ready). Either
    policy may be missing: without stand-drive-turn the robot rises and
    keeps standing; without rise-stand it must start standing.

    The handoff switches the robot's action mapping to the next policy
    (RobotModel.use_policy), re-expresses the previous action in its units,
    and starts the commands at once, as in the next policy's training."""

    def __init__(self, robot, rise=None, drive=None):
        if rise is None and drive is None:
            raise ValueError("a chain needs at least one policy")
        self.robot, self.rise, self.drive = robot, rise, drive
        self.active = None              # name of the policy in control
        self.prev = np.zeros(ACTION_DIM)
        self.handoff_time: Optional[float] = None

    @property
    def current(self):
        return self.rise if self.active == RISE else self.drive

    def reset(self, rng=None, pose=None, joint_noise=0.0, vel_noise=0.0):
        """Start an episode from `pose` (default: the fold if rise-stand is
        loaded, else the stand)."""
        if pose is None:
            pose = "fold" if self.rise is not None else "stand"
        standing = pose in STANDING_POSES
        if not standing and self.rise is None:
            raise ValueError(f"starting from {pose!r} needs the rise-stand policy")
        first = DRIVE if standing and self.drive is not None else RISE
        robot = self.robot
        robot.use_policy(first)
        robot.fixed_cmd = None
        robot.reset(rng, joint_noise=joint_noise, vel_noise=vel_noise, pose=pose)
        self.active = first
        self.prev = robot.start_action.copy()
        self.handoff_time = None

    def _hand_over(self):
        robot = self.robot
        old_scale = robot.leg_action_scale
        robot.use_policy(DRIVE)
        self.prev = convert_action(self.prev, old_scale, robot.leg_action_scale)
        robot.cmds_on, robot.cmd_start_time = True, robot.time
        self.active = DRIVE
        self.handoff_time = robot.time

    def step(self, cmd=(0.0, 0.0, 0.0), rng=None):
        """One control step. `cmd` (vx, vy, w) is followed once
        stand-drive-turn is in control; until then the command is 0.
        Returns the action taken."""
        robot = self.robot
        if self.active == RISE and self.drive is not None and robot.transition_ready:
            self._hand_over()
        cmd = tuple(float(c) for c in cmd) if self.active == DRIVE else (0.0, 0.0, 0.0)
        robot.fixed_cmd = cmd            # also used if the robot resamples its command
        robot.cmd = np.asarray(cmd, dtype=np.float64)
        policy = self.current
        obs = policy.norm.normalize(robot.observe(self.prev))
        with torch.no_grad():
            action = policy.net.act(torch.from_numpy(obs).float().unsqueeze(0)).squeeze(0).numpy()
        robot.apply_action(action, rng)
        self.prev = action
        return action


# ---------------------------------------------------------------------------
# Headless end-to-end check
# ---------------------------------------------------------------------------

def command_script(ranges, frac):
    """(name, seconds, command) segments driven after the handoff, at `frac`
    of the trained ranges; axes with a zero range are skipped."""
    v, vy, w = (frac * r for r in ranges)
    script = [("stand", 2.0, (0.0, 0.0, 0.0))]
    if v > 0:
        script += [("forward", 4.0, (v, 0.0, 0.0)), ("backward", 4.0, (-v, 0.0, 0.0))]
    if vy > 0:
        script += [("strafe", 4.0, (0.0, vy, 0.0))]
    if w > 0:
        script += [("turn", 4.0, (0.0, 0.0, w))]
    return script + [("stop", 3.0, (0.0, 0.0, 0.0))]


def run_episode(chain, seed, script, max_wait=RISE_TIMEOUT + 3.0):
    """From the fold (randomized by `seed`): rise, hand over (or, without a
    drive policy, reach the stand transition), then drive `script`. Returns
    a dict of results."""
    robot = chain.robot
    chain.reset(np.random.default_rng(seed), pose="fold",
                joint_noise=EVAL_JOINT_NOISE, vel_noise=EVAL_VEL_NOISE)
    out = {"seed": seed, "rise": None, "handoff": None, "fell": None, "segments": []}
    while robot.time < max_wait:
        chain.step()
        if robot.terminated():
            out["fell"] = robot.time
            return out
        if chain.handoff_time is not None or (chain.drive is None and robot.transition_ready):
            break
    out["rise"] = robot.rise_time
    out["handoff"] = chain.handoff_time if chain.drive is not None else robot.transition_time
    if out["handoff"] is None or chain.drive is None:
        return out
    for name, seconds, cmd in script:
        start, v_errs, w_errs = robot.time, [], []
        while robot.time < start + seconds - 1e-9:
            chain.step(cmd)
            if robot.terminated():
                out["fell"] = robot.time
                out["segments"].append((name, cmd, float("nan"), float("nan")))
                return out
            if robot.time - start >= TRACK_SETTLE_S:
                v_err, w_err = robot.tracking_errors()
                v_errs.append(v_err)
                w_errs.append(w_err)
        out["segments"].append((name, cmd, float(np.mean(v_errs)), float(np.mean(w_errs))))
    out["back_at_transition"] = robot.at_stand_transition()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rise", default=None, help="rise-stand checkpoint (default: newest)")
    parser.add_argument("--drive", default=None,
                        help="stand-drive-turn checkpoint (default: newest; 'none' to skip)")
    parser.add_argument("--seeds", type=int, default=10, help="episodes (default 10)")
    parser.add_argument("--frac", type=float, default=0.5,
                        help="command size, fraction of the trained ranges (default 0.5)")
    args = parser.parse_args()

    rise_path = args.rise or find_latest_checkpoint(RISE)
    if rise_path is None:
        parser.error(f"no rise-stand checkpoint under {WEIGHTS_DIR}/{RISE}/; pass --rise")
    drive_path = None if args.drive == "none" else (args.drive or find_latest_checkpoint(DRIVE))
    rise = load_policy(rise_path, RISE)
    drive = load_policy(drive_path, DRIVE) if drive_path else None
    print(f"rise-stand:       {rise_path}\nstand-drive-turn: {drive_path or '(none)'}")
    chain = PolicyChain(RobotModel(policy=RISE), rise, drive)
    script = command_script(trained_ranges(drive.metadata), args.frac) if drive else []
    if script:
        print("after the handoff: " + ", ".join(
            f"{n} {s:.0f}s ({', '.join(f'{c:+.2f}' for c in cmd)})" for n, s, cmd in script))

    results = [run_episode(chain, 1000 + k, script) for k in range(args.seeds)]
    ok = 0
    for res in results:
        fmt = (lambda t: "  -  " if t is None else f"{t:5.2f}")
        line = (f"seed {res['seed']}: rise {fmt(res['rise'])}s  "
                f"handoff {fmt(res['handoff'])}s")
        if res["segments"]:
            line += "  |  " + "  ".join(f"{n} v{ve:.2f}/w{we:.2f}"
                                        for n, _c, ve, we in res["segments"])
        if res["fell"] is not None:
            line += f"  FELL at {res['fell']:.2f}s"
        elif "back_at_transition" in res:
            line += f"  back at transition: {'yes' if res['back_at_transition'] else 'no'}"
        good = res["fell"] is None and res["handoff"] is not None
        ok += good
        print(line)
    print(f"{ok}/{len(results)} episodes {'handed over and drove the script' if drive else 'reached the stand transition'} without falling")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
