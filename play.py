"""Drive a trained policy around the MuJoCo viewer with the keyboard.

  python play.py                       newest weights/run_*/training_current_best.pt
  python play.py --load weights\\run_...\\t1000_....pt
  python play.py --full_range          allow commands beyond the trained ranges
  python play.py --pose fold           start (and reset) from the fold
  python play.py --debug_keys          print every key code the viewer passes on

Keys (in the viewer window):
  W / S           hold: drive forward / backward (vx)
  A / D           hold: strafe left / right (vy)
  Left / Right    hold: turn left / right (yaw rate w)
  Up / Down       speed cap +/- 10% of the trained ranges
  Space           stop: command (0, 0, 0)
  Delete          reset the robot

Held keys ramp the command toward +/- (speed cap x trained range) at a fixed
acceleration, and releasing them ramps it back to 0. Holding keys needs
Windows (keys are polled with GetAsyncKeyState while the viewer has focus);
elsewhere each tap steps the command by 10% of the range instead.
Commands are clamped to the ranges the checkpoint was trained on (its saved
curriculum), or to the full ranges for checkpoints without one. The camera
follows the robot; Ctrl + right-drag on the robot pushes it. When the robot
falls, it is reset after a short pause.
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
from globals import (ACTION_DIM, CMD_V_MAX_LIMIT, CMD_VY_MAX_LIMIT, CMD_W_MAX_LIMIT,
                     WEIGHTS_DIR)

# GLFW key codes, as passed to the viewer's key_callback
KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP = 262, 263, 264, 265
KEY_ENTER, KEY_DELETE, KEY_SPACE = 257, 261, 32
KEY_W, KEY_A, KEY_S, KEY_D = ord("W"), ord("A"), ord("S"), ord("D")

# Held keys per command axis (vx, vy, w): (positive key, negative key), as
# GLFW codes (tap fallback) and Windows virtual-key codes (polling)
AXIS_KEYS = ((KEY_W, KEY_S), (KEY_A, KEY_D), (KEY_LEFT, KEY_RIGHT))
VK_LEFT, VK_RIGHT = 0x25, 0x27
AXIS_VKEYS = ((ord("W"), ord("S")), (ord("A"), ord("D")), (VK_LEFT, VK_RIGHT))

ACCEL = (5.0, 3.0, 8.0)      # command ramp rate per axis: m/s^2, m/s^2, rad/s^2
TAP_FRACTION = 0.1           # tap fallback: step per key press, x range
CAP_STEP = 0.1               # Up / Down: speed cap step (fraction of the range)
RESET_PAUSE_S = 1.0          # pause after a fall before resetting


def windows_key_state():
    """is_down(vk) using GetAsyncKeyState, True only while a window of this
    process (the viewer) has focus; None off Windows."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    pid = os.getpid()

    def focused():
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(user32.GetForegroundWindow(), ctypes.byref(owner))
        return owner.value == pid

    def is_down(vk):
        return bool(user32.GetAsyncKeyState(vk) & 0x8000) and focused()

    return is_down


class Teleop:
    """Keyboard command state (vx, vy, w), shared between the viewer thread
    (key presses) and the control loop (update(), which polls held keys).

    key_state: is_down(vk) callable for held keys, or None for the tap
    fallback (each WASD / Left / Right press steps the command)."""

    KEY_NAMES = {KEY_UP: "Up", KEY_DOWN: "Down", KEY_LEFT: "Left", KEY_RIGHT: "Right",
                 KEY_ENTER: "Enter", KEY_DELETE: "Delete", KEY_SPACE: "Space",
                 KEY_W: "W", KEY_A: "A", KEY_S: "S", KEY_D: "D"}

    def __init__(self, v_max=CMD_V_MAX_LIMIT, vy_max=CMD_VY_MAX_LIMIT, w_max=CMD_W_MAX_LIMIT,
                 key_state=None, verbose=False, debug_keys=False):
        self.ranges = np.array([v_max, vy_max, w_max], dtype=np.float64)
        self.key_state = key_state
        self.verbose, self.debug_keys = verbose, debug_keys
        self.cap = 1.0                # speed cap, fraction of the ranges
        self._lock = threading.Lock()
        self._cmd = np.zeros(3)
        self._reset_requested = False
        self.last_event = "none yet"

    @property
    def holding(self):
        return self.key_state is not None

    def on_key(self, keycode):
        """key_callback for mujoco.viewer.launch_passive."""
        if self.debug_keys:
            print(f"  key code {keycode}", flush=True)
        with self._lock:
            if keycode in (KEY_UP, KEY_DOWN):
                step = CAP_STEP if keycode == KEY_UP else -CAP_STEP
                self.cap = round(float(np.clip(self.cap + step, CAP_STEP, 1.0)), 6)
                self._cmd = np.clip(self._cmd, -self.limits, self.limits)
                self.last_event = f"speed cap {self.cap:.0%}"
            elif keycode in (KEY_SPACE, KEY_ENTER):
                self._cmd[:] = 0.0
                self.last_event = "stop"
            elif keycode == KEY_DELETE:
                self._cmd[:] = 0.0
                self._reset_requested = True
                self.last_event = "reset"
            elif not self.holding and any(keycode in k for k in AXIS_KEYS):
                axis = next(i for i, k in enumerate(AXIS_KEYS) if keycode in k)
                sign = 1.0 if keycode == AXIS_KEYS[axis][0] else -1.0
                before = self._cmd[axis]
                value = before + sign * TAP_FRACTION * self.ranges[axis]
                # Clamp, and round away float drift so 0 is exactly 0
                self._cmd[axis] = round(float(np.clip(value, -self.limits[axis],
                                                      self.limits[axis])), 6)
                name = self.KEY_NAMES[keycode]
                if self._cmd[axis] == before:
                    self.last_event = f"{name}: at the trained limit"
                else:
                    self.last_event = f"{name} -> {self._fmt()}"
            else:
                return
            event = self.last_event
        if self.verbose:
            print(f"  key {event}", flush=True)

    @property
    def limits(self):
        return self.cap * self.ranges

    def update(self, dt):
        """Ramp each axis toward its held-key target (0 when no key or both
        keys of the axis are held). No-op in the tap fallback."""
        if not self.holding:
            return
        held = [(self.key_state(p), self.key_state(n)) for p, n in AXIS_VKEYS]
        with self._lock:
            target = np.array([(float(p) - float(n)) for p, n in held]) * self.limits
            step = np.asarray(ACCEL) * dt
            self._cmd += np.clip(target - self._cmd, -step, step)
            self._cmd[np.abs(self._cmd) < 1e-9] = 0.0

    def _fmt(self):
        return "(" + ", ".join(f"{c:+.2f}" for c in self._cmd) + ")"

    @property
    def command(self):
        with self._lock:
            return tuple(float(c) for c in self._cmd)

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
    """(v_max, vy_max, w_max) the checkpoint was trained on: its saved
    curriculum state, else the full ranges."""
    cur = metadata.get("curriculum")
    if not cur:
        return CMD_V_MAX_LIMIT, CMD_VY_MAX_LIMIT, CMD_W_MAX_LIMIT
    return float(cur["v_max"]), float(cur.get("vy_max", 0.0)), float(cur["w_max"])


def policy_step(robot, policy, norm, prev_action, cmd):
    """One control step with command cmd = (vx, vy, w): deterministic action
    from the frozen normalizer. Returns the action taken."""
    robot.fixed_cmd = cmd            # also used if the robot resamples its command
    # As in training, the command is held at 0 until the robot has risen and settled
    robot.cmd = np.asarray(cmd, dtype=np.float64) if robot.cmds_on else np.zeros(3)
    obs = norm.normalize(robot.observe(prev_action))
    with torch.no_grad():
        action = policy.act(torch.from_numpy(obs).float().unsqueeze(0)).squeeze(0).numpy()
    robot.apply_action(action, rng=None)
    return action


def _status(robot, cmd, ranges, cap, last_key):
    v_fwd, v_lat, wz = robot.heading_velocity()
    labels = "\n".join(["", "vx", "vy", "w", "height", "tilt", "speed cap",
                        "trained to", "last key", "", "W/S", "A/D", "Left/Right",
                        "Up/Down", "Space", "Delete"])
    values = "\n".join([
        "command  /  actual",
        f"{cmd[0]:+6.2f}  /  {v_fwd:+6.2f} m/s",
        f"{cmd[1]:+6.2f}  /  {v_lat:+6.2f} m/s",
        f"{cmd[2]:+6.2f}  /  {wz:+6.2f} rad/s",
        f"{robot.data.qpos[2]:.3f} m", f"{robot.tilt_deg():.1f} deg", f"{cap:.0%}",
        f"vx +-{ranges[0]:.1f}, vy +-{ranges[1]:.1f} m/s, w +-{ranges[2]:.1f} rad/s",
        last_key, "", "forward / back", "strafe left / right", "turn left / right",
        "speed cap", "stop", "reset"])
    return labels, values


def play(checkpoint, full_range=False, debug_keys=False, pose="stand"):
    policy, norm, extras = load_checkpoint(checkpoint)
    policy.eval()
    metadata = extras.get("metadata", {})
    ranges = ((CMD_V_MAX_LIMIT, CMD_VY_MAX_LIMIT, CMD_W_MAX_LIMIT) if full_range
              else trained_ranges(metadata))
    key_state = windows_key_state()
    teleop = Teleop(*ranges, key_state=key_state, verbose=True, debug_keys=debug_keys)
    robot = RobotModel()
    robot.reset(rng=None, pose=pose)
    stage = (metadata.get("curriculum") or {}).get("stage")
    print(f"playing {checkpoint} (iteration {metadata.get('iteration')}, curriculum "
          f"stage {'?' if stage is None else stage + 1})\n  commands clamped to "
          f"vx +-{ranges[0]:.1f}, vy +-{ranges[1]:.1f} m/s, w +-{ranges[2]:.1f} rad/s"
          f"{'' if key_state else '  (tap mode: hold-to-drive needs Windows)'}"
          f"\n{__doc__.split('Keys', 1)[1].split('Held keys', 1)[0]}", flush=True)
    if not any(ranges):
        print("  NOTE: this checkpoint was only trained to stand still, so the drive keys\n"
              "  can't change the command. Train further, or pass --full_range to try anyway.",
              flush=True)

    with mujoco.viewer.launch_passive(robot.model, robot.data,
                                      key_callback=teleop.on_key,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = robot.base_body
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.5, 135, -20
        # The viewer's own W/A/S/D hotkeys toggle render / visual flags:
        # restore them every frame (best effort for the render flags).
        opt_flags = viewer.opt.flags.copy()
        scn_flags = viewer.user_scn.flags.copy() if viewer.user_scn is not None else None
        prev = np.zeros(ACTION_DIM)
        fell_at = None
        while viewer.is_running():
            start = time.perf_counter()
            if teleop.take_reset_request():
                with viewer.lock():
                    robot.reset(rng=None, pose=pose)
                prev[:], fell_at = 0.0, None
            teleop.update(robot.control_dt)
            cmd = teleop.command
            if fell_at is None:
                with viewer.lock():
                    prev = policy_step(robot, policy, norm, prev, cmd)
                if robot.terminated():
                    fell_at = time.perf_counter()
                    print(f"  fell at t={robot.time:.1f}s (cmd "
                          f"{', '.join(f'{c:+.2f}' for c in cmd)}); resetting", flush=True)
            elif time.perf_counter() - fell_at >= RESET_PAUSE_S:
                with viewer.lock():
                    robot.reset(rng=None, pose=pose)
                prev[:], fell_at = 0.0, None
            labels, values = _status(robot, cmd, ranges, teleop.cap, teleop.last_event)
            viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150,
                              mujoco.mjtGridPos.mjGRID_TOPLEFT, labels, values))
            with viewer.lock():
                viewer.opt.flags[:] = opt_flags
                if scn_flags is not None:
                    viewer.user_scn.flags[:] = scn_flags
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
    parser.add_argument("--pose", choices=["stand", "fold"], default="stand",
                        help="start / reset pose (default stand)")
    parser.add_argument("--debug_keys", action="store_true",
                        help="print the code of every key the viewer passes on")
    args = parser.parse_args()
    checkpoint = args.load or find_latest_checkpoint()
    if checkpoint is None:
        parser.error(f"no checkpoint the current code can load under {WEIGHTS_DIR}/run_*/; "
                     "train one, or pass --load")
    play(checkpoint, full_range=args.full_range, debug_keys=args.debug_keys, pose=args.pose)
    return 0


if __name__ == "__main__":
    sys.exit(main())
