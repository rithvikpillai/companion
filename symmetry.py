"""Left-right mirroring of observations and actions (reflection through the
robot's x-z plane), for the policy's symmetry loss.

Mirroring swaps left and right and flips every lateral quantity:
  - y components of vectors (gravity, linear velocity) flip;
  - angular velocity is a pseudovector, so its x and z components flip;
  - hip roll (axis x) and hip yaw (axis z) angles flip; hip pitch, knee and
    wheels (axis y) keep their sign;
  - the yaw-rate command w flips.
"""
import numpy as np
import torch

import config

_FLIPPED_JOINTS = ("hip_roll", "hip_yaw")


def _joint_mirror(names):
    """(perm, sign) for a list of left_/right_ joint names."""
    perm = [names.index(("right_" + n[5:]) if n.startswith("left_") else ("left_" + n[6:]))
            for n in names]
    sign = [-1.0 if n.split("_", 1)[1] in _FLIPPED_JOINTS else 1.0 for n in names]
    return perm, sign


def _mirror_maps():
    leg_p, leg_s = _joint_mirror(config.LEG_JOINTS)
    wheel_p, wheel_s = _joint_mirror(config.WHEEL_JOINTS)
    act_perm = leg_p + [len(config.LEG_JOINTS) + i for i in wheel_p]
    act_sign = leg_s + wheel_s
    blocks = {
        "command": ([0, 1], [1.0, -1.0]),
        "gravity": ([0, 1, 2], [1.0, -1.0, 1.0]),
        "lin_vel": ([0, 1, 2], [1.0, -1.0, 1.0]),
        "ang_vel": ([0, 1, 2], [-1.0, 1.0, -1.0]),
        "dof_pos": (leg_p, leg_s),
        "dof_vel": (leg_p, leg_s),
        "wheel_vel": (wheel_p, wheel_s),
        "prev_action": (act_perm, act_sign),
        "height": ([0], [1.0]),
        "contact_force": (wheel_p, [1.0] * len(wheel_p)),
    }
    obs_perm, obs_sign, offset = [], [], 0
    for name, size, _ in config.OBS_LAYOUT:
        p, s = blocks[name]
        assert len(p) == size, name
        obs_perm += [offset + i for i in p]
        obs_sign += s
        offset += size
    return (np.array(obs_perm), np.array(obs_sign),
            np.array(act_perm), np.array(act_sign))


OBS_PERM, OBS_SIGN, ACT_PERM, ACT_SIGN = _mirror_maps()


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
