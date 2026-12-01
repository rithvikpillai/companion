"""Drive a trained policy around the MuJoCo viewer with the keyboard.

  python play.py                       newest weights/run_*/training_current_best.pt
  python play.py --load weights\\run_...\\t1000_....pt
  python play.py --full_range          allow commands beyond the trained ranges
  python play.py --debug_keys          print every key code the viewer passes on

Keys (in the viewer window):
  Up / Down       forward speed command +/- V_STEP m/s
  Left / Right    yaw-rate command +/- W_STEP rad/s (Left turns left)
  Enter           stop: command (0, 0)
  Delete          reset the robot to the stand pose at the origin

Commands are clamped to the ranges the checkpoint was trained on (its saved
command curriculum), or to the full ranges for checkpoints without one. The
camera follows the robot; Ctrl + right-drag on the robot pushes it. When the
robot falls, it is reset after a short pause.
"""
import argparse
import glob
import os
import sys
import threading
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch

from classes import RobotModel
from functions import BEST_CHECKPOINT_NAME, IncompatibleCheckpoint, load_checkpoint
from globals import ACTION_DIM, CMD_V_MAX_LIMIT, CMD_W_MAX_LIMIT, WEIGHTS_DIR

# GLFW key codes, as passed to the viewer's key_callback
KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP = 262, 263, 264, 265
KEY_ENTER, KEY_DELETE = 257, 261

V_STEP = 0.1                 # m/s per key press
W_STEP = 0.1                 # rad/s per key press
RESET_PAUSE_S = 1.0          # pause after a fall before resetting


class Teleop:
    """Keyboard command state, shared between the viewer thread (key presses)
    and the control loop."""

    KEY_NAMES = {KEY_UP: "Up", KEY_DOWN: "Down", KEY_LEFT: "Left", KEY_RIGHT: "Right",
                 KEY_ENTER: "Enter", KEY_DELETE: "Delete"}

    def __init__(self, v_max=CMD_V_MAX_LIMIT, w_max=CMD_W_MAX_LIMIT,
                 v_step=V_STEP, w_step=W_STEP, verbose=False, debug_keys=False):
        self.v_max, self.w_max = float(v_max), float(w_max)
        self.v_step, self.w_step = float(v_step), float(w_step)
        self.verbose, self.debug_keys = verbose, debug_keys
        self._lock = threading.Lock()
        self._v = self._w = 0.0
        self._reset_requested = False
        self.last_event = "none yet"

    def on_key(self, keycode):
        """key_callback for mujoco.viewer.launch_passive."""
        if self.debug_keys:
            print(f"  key code {keycode}", flush=True)
        with self._lock:
            before = (self._v, self._w)
            if keycode == KEY_UP:
                self._v += self.v_step
            elif keycode == KEY_DOWN:
                self._v -= self.v_step
            elif keycode == KEY_LEFT:
                self._w += self.w_step
            elif keycode == KEY_RIGHT:
                self._w -= self.w_step
            elif keycode == KEY_ENTER:
                self._v = self._w = 0.0
            elif keycode == KEY_DELETE:
                self._v = self._w = 0.0
                self._reset_requested = True
            else:
                return
            # Clamp, and round away float drift so 0 is exactly 0
            self._v = round(float(np.clip(self._v, -self.v_max, self.v_max)), 6)
            self._w = round(float(np.clip(self._w, -self.w_max, self.w_max)), 6)
            name = self.KEY_NAMES[keycode]
            stuck = (keycode in (KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT)
                     and (self._v, self._w) == before)
            if stuck:
                limit = (f"+-{self.v_max:.1f} m/s" if keycode in (KEY_UP, KEY_DOWN)
                         else f"+-{self.w_max:.1f} rad/s")
                self.last_event = f"{name}: at the trained limit {limit}"
            else:
                self.last_event = f"{name} -> ({self._v:+.2f}, {self._w:+.2f})"
            event = self.last_event
        if self.verbose:
            hint = "  (pass --full_range to go beyond it)" if stuck else ""
            print(f"  key {event}{hint}", flush=True)

    @property
    def command(self):
        with self._lock:
            return self._v, self._w

    def take_reset_request(self):
        """True once after Delete was pressed."""
        with self._lock:
            requested, self._reset_requested = self._reset_requested, False
            return requested


def find_latest_checkpoint(root=WEIGHTS_DIR, compatible_only=True):
    """Newest run's best checkpoint (by modification time) that the current
    code can load, or None."""
    def mtime(path):
        try:
            return os.path.getmtime(path)
        except OSError:          # removed since the glob
            return -1.0

    paths = sorted(glob.glob(os.path.join(root, "run_*", BEST_CHECKPOINT_NAME)),
                   key=mtime, reverse=True)
    for path in paths:
        if not compatible_only:
            return path
        try:
            load_checkpoint(path)
            return path
        except IncompatibleCheckpoint as err:
            why = str(err).split("definition: ", 1)[-1]
            print(f"  skipping {path}: {why}", flush=True)
        except Exception as err:  # truncated, corrupt or vanished file
            print(f"  skipping {path}: unreadable ({type(err).__name__})", flush=True)
    return None


def trained_ranges(metadata):
    """(v_max, w_max) the checkpoint was trained on: its saved command
    curriculum state, else the full ranges."""
    cur = metadata.get("curriculum")
    if not cur:
        return CMD_V_MAX_LIMIT, CMD_W_MAX_LIMIT
    return float(cur["v_max"]), float(cur["w_max"])


def policy_step(robot, policy, norm, prev_action, cmd):
    """One control step with command cmd = (v, w): deterministic action from
    the frozen normalizer. Returns the action taken."""
    robot.fixed_cmd = cmd            # also used if the robot resamples its command
    robot.cmd = np.asarray(cmd, dtype=np.float64)
    obs = norm.normalize(robot.observe(prev_action))
    with torch.no_grad():
        action = policy.act(torch.from_numpy(obs).float().unsqueeze(0)).squeeze(0).numpy()
    robot.apply_action(action, rng=None)
    return action


def _status(robot, cmd, ranges, checkpoint, last_key):
    v_fwd, _v_lat, wz = robot.heading_velocity()
    labels = "\n".join(["command v", "command w", "actual v", "actual w",
                        "height", "tilt", "trained to", "last key", "",
                        "Up/Down", "Left/Right", "Enter", "Delete"])
    values = "\n".join([
        f"{cmd[0]:+.2f} m/s", f"{cmd[1]:+.2f} rad/s",
        f"{v_fwd:+.2f} m/s", f"{wz:+.2f} rad/s",
        f"{robot.data.qpos[2]:.3f} m", f"{robot.tilt_deg():.1f} deg",
        f"+-{ranges[0]:.1f} m/s, +-{ranges[1]:.1f} rad/s", last_key, "",
        "speed", "turn", "stop", "reset"])
    return labels, values


def play(checkpoint, full_range=False, debug_keys=False):
    policy, norm, extras = load_checkpoint(checkpoint)
    policy.eval()
    metadata = extras.get("metadata", {})
    ranges = ((CMD_V_MAX_LIMIT, CMD_W_MAX_LIMIT) if full_range
              else trained_ranges(metadata))
    teleop = Teleop(*ranges, verbose=True, debug_keys=debug_keys)
    robot = RobotModel()
    robot.reset(rng=None, pose="stand")
    stage = (metadata.get("curriculum") or {}).get("stage")
    print(f"playing {checkpoint} (iteration {metadata.get('iteration')}, curriculum "
          f"stage {'?' if stage is None else stage + 1})\n  commands clamped to "
          f"+-{ranges[0]:.1f} m/s, +-{ranges[1]:.1f} rad/s"
          f"\n{__doc__.split('Keys', 1)[1].split('Commands are', 1)[0]}", flush=True)
    if ranges[0] == 0.0 and ranges[1] == 0.0:
        print("  NOTE: this checkpoint was only trained to stand still, so the arrow keys\n"
              "  can't change the command. Train further, or pass --full_range to try anyway.",
              flush=True)

    with mujoco.viewer.launch_passive(robot.model, robot.data,
                                      key_callback=teleop.on_key,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = robot.base_body
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.5, 135, -20
        prev = np.zeros(ACTION_DIM)
        fell_at = None
        while viewer.is_running():
            start = time.perf_counter()
            if teleop.take_reset_request():
                with viewer.lock():
                    robot.reset(rng=None, pose="stand")
                prev[:], fell_at = 0.0, None
            cmd = teleop.command
            if fell_at is None:
                with viewer.lock():
                    prev = policy_step(robot, policy, norm, prev, cmd)
                if robot.terminated():
                    fell_at = time.perf_counter()
                    print(f"  fell at t={robot.time:.1f}s (cmd {cmd[0]:+.2f}, {cmd[1]:+.2f}); "
                          f"resetting", flush=True)
            elif time.perf_counter() - fell_at >= RESET_PAUSE_S:
                with viewer.lock():
                    robot.reset(rng=None, pose="stand")
                prev[:], fell_at = 0.0, None
            labels, values = _status(robot, cmd, ranges, checkpoint, teleop.last_event)
            viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150,
                              mujoco.mjtGridPos.mjGRID_TOPLEFT, labels, values))
            viewer.sync()
            time.sleep(max(0.0, robot.control_dt - (time.perf_counter() - start)))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--load", default=None,
                        help="checkpoint to play (default: newest run's best)")
    parser.add_argument("--full_range", action="store_true",
                        help="allow commands up to the full ranges, beyond what the "
                             "checkpoint was trained on")
    parser.add_argument("--debug_keys", action="store_true",
                        help="print the code of every key the viewer passes on")
    args = parser.parse_args()
    checkpoint = args.load or find_latest_checkpoint()
    if checkpoint is None:
        parser.error(f"no checkpoint the current code can load under {WEIGHTS_DIR}/run_*/; "
                     "train one, or pass --load")
    play(checkpoint, full_range=args.full_range, debug_keys=args.debug_keys)
    return 0


if __name__ == "__main__":
    sys.exit(main())
