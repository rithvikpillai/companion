"""Run directory, logging, and checkpoint I/O."""
import datetime
import hashlib
import os
import sys
import time

import numpy as np
import torch

from classes import PolicyNetwork, RunningNorm, policy_spec
from globals import (CMD_OBS_SYMLOG, DECIMATION, OBS_FIXED_SCALE, POLICIES,
                     POLICY_HIDDEN, VALUE_HIDDEN, OBS_LAYOUT, SCENE_PATH,
                     STAND_POSE,
                     WEIGHTS_DIR)

BEST_CHECKPOINT_NAME = "training_current_best.pt"


def _timestamp(now=None):
    """Human-readable timestamp, e.g. 'nov29_6.42pm'."""
    now = now or datetime.datetime.now()
    month = now.strftime("%b").lower()
    day = now.strftime("%d").lstrip("0")
    hour = now.strftime("%I").lstrip("0")
    return f"{month}{day}_{hour}.{now.strftime('%M')}{now.strftime('%p').lower()}"


def _console_safe(text):
    """Replace characters the console encoding can't display."""
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        text.encode(enc)
        return text
    except (UnicodeEncodeError, LookupError):
        return text.encode(enc, errors="replace").decode(enc)


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def action_mapping(policy):
    """The leg / wheel action mapping of a policy, as a string."""
    scale = policy_spec(policy)["leg_action_scale"]
    return ("leg=stand" + repr(tuple(STAND_POSE)) + "+a*scale" + repr(tuple(scale))
            + ",wheel=a*tau_max")


# Fingerprint entries that may differ between the source and the target of a
# warm start (train.py --init): the network shapes and inputs still match.
WARM_START_EXEMPT = ("policy", "action_mapping")


class IncompatibleCheckpoint(ValueError):
    """The checkpoint was trained with a different model/observation/action
    definition than the current code, or for a different policy."""


def model_fingerprint(policy, scene_path=SCENE_PATH):
    """What a policy depends on: which policy it is, the observation layout,
    its action mapping and control rate, the network sizes, and the robot
    model (hash of scene.xml with line endings normalized, so a CRLF checkout
    matches an LF one)."""
    with open(scene_path, "rb") as f:
        scene = f.read().replace(b"\r\n", b"\n")
    return {
        "policy": policy,
        "obs_layout": [[name, size] for name, size, _ in OBS_LAYOUT],
        "action_mapping": action_mapping(policy),
        "decimation": DECIMATION,
        "obs_fixed_scale": {k: list(v) for k, v in OBS_FIXED_SCALE.items()},
        "cmd_obs_symlog": CMD_OBS_SYMLOG,
        "hidden": [list(POLICY_HIDDEN), list(VALUE_HIDDEN)],
        "scene_sha256": hashlib.sha256(scene).hexdigest()[:16],
    }


def checkpoint_policy(data):
    """The policy name a loaded checkpoint dict was trained as (None if it
    predates multi-policy training)."""
    return (data.get("fingerprint") or {}).get("policy")

def save_checkpoint(path, policy_name, policy, norm, metadata, value_net=None,
                    policy_opt=None, value_opt=None):
    data = {
        "policy": policy.state_dict(),
        "obs_mean": norm.mean.tolist(),
        "obs_m2": norm.m2.tolist(),
        "obs_count": float(norm.count),
        "metadata": dict(metadata),
        "fingerprint": model_fingerprint(policy_name),
    }
    if value_net is not None:
        data["value"] = value_net.state_dict()
    if policy_opt is not None:
        data["policy_opt"] = policy_opt.state_dict()
    if value_opt is not None:
        data["value_opt"] = value_opt.state_dict()
    # Write to a temporary file, then swap it in, so a reader (play.py, or a
    # killed run) never sees a half-written checkpoint.
    tmp = f"{path}.tmp"
    torch.save(data, tmp)
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: the target is open in another process
            if attempt == 4:
                raise
            time.sleep(0.1)


def load_checkpoint(path, policy=None, device="cpu", warm_start=False):
    """Load a checkpoint.

    Returns (policy, norm, extras) where extras is the raw dict, so callers can
    restore the optional "value", "policy_opt" and "value_opt" entries, and
    read the policy name (checkpoint_policy).
    Raises IncompatibleCheckpoint if it was trained for a different
    observation layout, action mapping, control rate or robot model, or as
    another policy than `policy` (None accepts any). warm_start=True accepts
    any policy and action mapping (WARM_START_EXEMPT): only the network
    shapes and inputs must match.
    """
    data = torch.load(path, map_location=device, weights_only=True)
    found = data.get("fingerprint")
    name = checkpoint_policy(data)

    def incompatible(why):
        return IncompatibleCheckpoint(
            f"{path} can't be used with the current robot/policy definition: "
            f"{why}. Train a new policy instead.")

    if found is None:
        raise incompatible("it has no model fingerprint (saved by older code)")
    if name is None:
        raise incompatible("it names no policy (saved by the single-policy trainer)")
    if name not in POLICIES:
        raise incompatible(f"it is for policy {name!r}, which no longer exists")
    if policy is not None and name != policy and not warm_start:
        raise IncompatibleCheckpoint(f"{path} is a {name!r} checkpoint, not {policy!r}")
    expected = model_fingerprint(name)
    exempt = WARM_START_EXEMPT if warm_start else ()
    diff = [k for k in expected if k not in exempt and found.get(k) != expected[k]]
    if diff:
        raise incompatible("these differ from the current code: " + ", ".join(diff))
    policy = PolicyNetwork().to(device)
    policy.load_state_dict(data["policy"])
    norm = RunningNorm()
    norm.count = float(data.get("obs_count", 1.0))
    norm.mean = np.asarray(data["obs_mean"], dtype=np.float64)
    norm.m2 = np.asarray(data["obs_m2"], dtype=np.float64)
    return policy, norm, data


# ---------------------------------------------------------------------------
# Run logger
# ---------------------------------------------------------------------------

class RunLogger:
    """Owns one training run's directory and log lines."""

    def __init__(self, run_dir):
        self.run_dir = run_dir
        self.lines = []

    @classmethod
    def create(cls, policy, root=WEIGHTS_DIR):
        """Create weights/<policy>/run_<timestamp>[_N]/ (never reuses an
        existing dir)."""
        base = os.path.join(root, policy, f"run_{_timestamp()}")
        run_dir, n = base, 2
        while os.path.exists(run_dir):
            run_dir, n = f"{base}_{n}", n + 1
        os.makedirs(run_dir)
        return cls(run_dir)

    def path(self, name):
        return os.path.join(self.run_dir, name)

    def log(self, *args):
        msg = " ".join(str(a) for a in args)
        print(_console_safe(msg), flush=True)
        self.lines.append(msg)

    def save_log(self, it):
        """Write the accumulated log to it<it>_<timestamp>.txt."""
        path = self.path(f"it{it}_{_timestamp()}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines))
        return path

    def save_weights(self, agent, it, best_return, success=False, extra=None):
        """Snapshot weights to t<it>_<timestamp>.pt, plus a log snapshot.
        `extra` (e.g. curriculum state) is merged into the metadata."""
        path = self.path(f"t{it}_{_timestamp()}.pt")
        agent.save(path, {"iteration": it, "success": success,
                          "best_return": best_return, **(extra or {})})
        self.save_log(it)
        return path

    def save_best(self, agent, it, best_return, success=False, extra=None):
        """Overwrite training_current_best.pt."""
        path = self.path(BEST_CHECKPOINT_NAME)
        agent.save(path, {"iteration": it, "success": success,
                          "best_return": best_return, **(extra or {})})
        return path
