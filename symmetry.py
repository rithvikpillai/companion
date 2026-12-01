"""Left-right mirroring of observations and actions (reflection through the
robot's x-z plane), for the policy's symmetry loss.

Mirroring swaps the left and right wheels and flips every lateral quantity:
y components of vectors (gravity, linear velocity), the x and z components
of angular velocity (a pseudovector), and yaw rates (command and action).
"""
import numpy as np
import torch

import config

# Per action / observation block: (permutation, sign) within the block.
_ACTION = ([0, 1], [1.0, -1.0])                     # (v, w)
_BLOCKS = {
    "command": ([0, 1], [1.0, -1.0]),
    "gravity": ([0, 1, 2], [1.0, -1.0, 1.0]),
    "lin_vel": ([0, 1, 2], [1.0, -1.0, 1.0]),
    "ang_vel": ([0, 1, 2], [-1.0, 1.0, -1.0]),
    "wheel_vel": ([1, 0], [1.0, 1.0]),              # swap left/right, same axis
    "prev_action": _ACTION,
}


def _obs_maps():
    perm, sign, offset = [], [], 0
    for name, size, _ in config.OBS_LAYOUT:
        p, s = _BLOCKS[name]
        assert len(p) == size, name
        perm += [offset + i for i in p]
        sign += s
        offset += size
    return np.array(perm), np.array(sign)


OBS_PERM, OBS_SIGN = _obs_maps()
ACT_PERM, ACT_SIGN = np.array(_ACTION[0]), np.array(_ACTION[1])


def _apply(x, perm, sign):
    if not isinstance(x, np.ndarray):
        sign = torch.as_tensor(sign, dtype=x.dtype, device=x.device)
    return x[..., perm] * sign


def mirror_obs(obs):
    """Mirror raw (unnormalized) observations [..., OBS_DIM]; numpy or torch."""
    return _apply(obs, OBS_PERM, OBS_SIGN)


def mirror_action(action):
    """Mirror actions [..., ACTION_DIM] (or pre-tanh means); numpy or torch."""
    return _apply(action, ACT_PERM, ACT_SIGN)
