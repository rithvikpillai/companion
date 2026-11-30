import datetime
import os
import sys
import mujoco as mj
import torch

from globals import LOG_BUFFER, SCENE_PATH

# ---------------------------------------------------------------------------
# Logging / run directory
# ---------------------------------------------------------------------------

def _console_safe(text):
    """Encode text for the console, replacing chars the console can't show."""
    try:
        text.encode(sys.stdout.encoding or "utf-8", errors="strict")
        return text
    except (UnicodeEncodeError, LookupError, AttributeError):
        return text.encode(sys.stdout.encoding or "utf-8",
                          errors="replace").decode(sys.stdout.encoding or "utf-8")


def log_print(*args, **kwargs):
    """Print to stdout and append to the run log buffer."""
    safe_args = [_console_safe(str(a)) for a in args]
    print(*safe_args, **kwargs)
    msg = " ".join(str(a) for a in args)
    LOG_BUFFER.append(msg)


def init_run_dir():
    """Create a timestamped run directory under weights/."""
    global RUN_DIR
    now = datetime.datetime.now()
    # Format: run_nov29_6.42pm (more human-readable)
    month = now.strftime("%b").lower()  # e.g., "nov"
    day = now.strftime("%d").lstrip("0")  # e.g., "29"
    hour_12 = now.strftime("%I").lstrip("0")  # e.g., "6"
    minute = now.strftime("%M")  # e.g., "42"
    ampm = now.strftime("%p").lower()  # e.g., "pm"
    ts = f"{month}{day}_{hour_12}.{minute}{ampm}"
    run_name = f"run_{ts}"
    run_dir = os.path.join("weights", run_name)
    os.makedirs(run_dir, exist_ok=True)
    RUN_DIR = run_dir
    return run_dir


def save_run_log(it_cap):
    """Save the accumulated log to a .txt file in RUN_DIR."""
    if RUN_DIR is None:
        return None
    now = datetime.datetime.now()
    month = now.strftime("%b").lower()
    day = now.strftime("%d").lstrip("0")
    hour_12 = now.strftime("%I").lstrip("0")
    minute = now.strftime("%M")
    ampm = now.strftime("%p").lower()
    ts = f"{month}{day}_{hour_12}.{minute}{ampm}"
    log_name = f"it{it_cap}_{ts}.txt"
    log_path = os.path.join(RUN_DIR, log_name)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_BUFFER))
    return log_path

def save_run_weights(policy, norm, it_cap, best_return, success=False):
    """Save the best weights to RUN_DIR."""
    if RUN_DIR is None:
        return None
    now = datetime.datetime.now()
    month = now.strftime("%b").lower()
    day = now.strftime("%d").lstrip("0")
    hour_12 = now.strftime("%I").lstrip("0")
    minute = now.strftime("%M")
    ampm = now.strftime("%p").lower()
    ts = f"{month}{day}_{hour_12}.{minute}{ampm}"
    wname = f"t{it_cap}_{ts}.pt"
    wpath = os.path.join(RUN_DIR, wname)
    save_checkpoint(wpath, policy, norm,
                    {"iteration": it_cap, "success": success, "best_return": best_return})
    return wpath

# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------

def joint_qpos_adr(model, name):
    jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise ValueError(f"joint {name!r} not found in {SCENE_PATH}")
    return int(model.jnt_qposadr[jid])


def joint_dof_adr(model, name):
    jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise ValueError(f"joint {name!r} not found in {SCENE_PATH}")
    return int(model.jnt_dofadr[jid])

# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def save_checkpoint(path, policy, norm, metadata):
    torch.save({
        "policy": policy.state_dict(),
        "obs_mean": norm.mean.tolist(),
        "obs_m2": norm.m2.tolist(),
        "obs_count": float(norm.count),
        "metadata": str(metadata),
    }, path)


def save_current_checkpoint(policy, norm, it, best_return, success=False):
    """Save the current best checkpoint into the run directory.

    Named: training_current.pt (always overwrites with latest best)
    """
    if RUN_DIR is None:
        return None
    wname = "training_current_best.pt"
    wpath = os.path.join(RUN_DIR, wname)
    save_checkpoint(wpath, policy, norm,
                    {"iteration": it, "success": success, "best_return": best_return})
    return wpath


def _delta_str(curr, prev):
    """Return a signed delta string with up/down arrow."""
    if prev is None:
        return "    --"
    d = curr - prev
    arrow = "▲" if d > 0 else ("▼" if d < 0 else "–")
    return f"{d:+.2f} {arrow}"
