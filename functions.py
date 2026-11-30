"""Run directory, logging, and checkpoint I/O."""
import datetime
import os
import sys

import numpy as np
import torch

from classes import PolicyNetwork, RunningNorm
from globals import WEIGHTS_DIR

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

def save_checkpoint(path, policy, norm, metadata, value_net=None,
                    policy_opt=None, value_opt=None):
    data = {
        "policy": policy.state_dict(),
        "obs_mean": norm.mean.tolist(),
        "obs_m2": norm.m2.tolist(),
        "obs_count": float(norm.count),
        "metadata": dict(metadata),
    }
    if value_net is not None:
        data["value"] = value_net.state_dict()
    if policy_opt is not None:
        data["policy_opt"] = policy_opt.state_dict()
    if value_opt is not None:
        data["value_opt"] = value_opt.state_dict()
    torch.save(data, path)


def load_checkpoint(path, device="cpu"):
    """Load a checkpoint.

    Returns (policy, norm, extras) where extras is the raw dict, so callers can
    restore the optional "value", "policy_opt" and "value_opt" entries (absent
    in checkpoints written before they were saved).
    """
    data = torch.load(path, map_location=device, weights_only=True)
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
    def create(cls, root=WEIGHTS_DIR):
        """Create weights/run_<timestamp>[_N]/ (never reuses an existing dir)."""
        base = os.path.join(root, f"run_{_timestamp()}")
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

    def save_weights(self, agent, it, best_return, success=False):
        """Snapshot weights to t<it>_<timestamp>.pt, plus a log snapshot."""
        path = self.path(f"t{it}_{_timestamp()}.pt")
        agent.save(path, {"iteration": it, "success": success,
                          "best_return": best_return})
        self.save_log(it)
        return path

    def save_best(self, agent, it, best_return, success=False):
        """Overwrite training_current_best.pt."""
        path = self.path(BEST_CHECKPOINT_NAME)
        agent.save(path, {"iteration": it, "success": success,
                          "best_return": best_return})
        return path
