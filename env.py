"""Command-following task on top of robot.Robot, with a Gym-style API.

    obs = env.reset(rng)
    obs, reward, terminated, truncated, info = env.step(action)

Observations are clean (noise-free); training adds noise with
add_observation_noise().
"""
import math

import numpy as np

import config
from robot import Robot

_N_LEG = len(config.LEG_JOINTS)


def _noise_slices():
    slices, offset = [], 0
    for _name, size, scale in config.OBS_LAYOUT:
        if scale > 0:
            slices.append((slice(offset, offset + size), scale))
        offset += size
    return slices


_NOISE_SLICES = _noise_slices()


def add_observation_noise(obs, rng):
    """Uniform noise U(-s, s) on each OBS_LAYOUT block (s = its noise half-width)."""
    noisy = obs.copy()
    for sl, scale in _NOISE_SLICES:
        noisy[sl] += rng.uniform(-scale, scale, size=sl.stop - sl.start)
    return noisy


class CommandSampler:
    """Draws (v, w): a command type by CMD_TYPE_PROBS, then uniform speeds in
    +/- v_max, +/- w_max. The curriculum widens the ranges; all training
    environments share one sampler."""

    def __init__(self, v_max=config.CMD_V_MAX_START, w_max=config.CMD_W_MAX_START):
        self.v_max = v_max
        self.w_max = w_max
        self.types = list(config.CMD_TYPE_PROBS)
        self.probs = list(config.CMD_TYPE_PROBS.values())

    def sample(self, rng):
        kind = self.types[rng.choice(len(self.types), p=self.probs)]
        v = rng.uniform(-self.v_max, self.v_max) if kind in ("straight", "combined") else 0.0
        w = rng.uniform(-self.w_max, self.w_max) if kind in ("turn", "combined") else 0.0
        return np.array([v, w])


class BipedEnv:
    """Follow (v, w) commands. Action in [-1, 1]^ACTION_DIM: leg joint targets
    a * q_half, then wheel torques a * tau_max."""

    def __init__(self, robot=None, command_sampler=None):
        self.robot = robot or Robot()
        self.command_sampler = command_sampler or CommandSampler()
        self.episode_steps = int(round(config.EPISODE_SECONDS / self.robot.control_dt))
        self.fixed_cmd = None      # if set, replaces sampling (evaluation, replay)
        self.rng = None
        self.cmd = np.zeros(2)
        self.cmd_log = []          # (time, v, w) of each command this episode
        self.next_cmd_time = 0.0
        self.step_count = 0
        self.prev_action = np.zeros(config.ACTION_DIM)
        self._acc_xy = np.zeros(2)         # base horizontal acceleration, last step
        self._acc_xy_prev = np.zeros(2)
        self._support_err_prev = 0.0       # COM-to-wheel-line distance at step start

    def reset(self, rng=None, joint_noise=0.0, vel_noise=0.0):
        """New episode. rng=None: no randomization and a (0, 0) command
        (unless fixed_cmd is set)."""
        self.rng = rng
        self.robot.reset(rng, joint_noise, vel_noise)
        self.step_count = 0
        self.prev_action = np.zeros(config.ACTION_DIM)
        self._acc_xy[:] = 0.0
        self._acc_xy_prev[:] = 0.0
        self._support_err_prev = self.robot.support_error()
        self.cmd_log = []
        self._new_command()
        return self.observe()

    def step(self, action):
        r, d = self.robot, self.robot.data
        action = np.asarray(action, dtype=np.float64)
        leg_targets = r.q_half * np.clip(action[:_N_LEG], -1.0, 1.0)
        wheel_tau = r.wheel_tau_max * np.clip(action[_N_LEG:], -1.0, 1.0)

        v_xy_prev = d.qvel[0:2].copy()
        self._acc_xy_prev = self._acc_xy.copy()
        self._support_err_prev = r.support_error()
        r.step(leg_targets, wheel_tau)
        self._acc_xy = (d.qvel[0:2] - v_xy_prev) / r.control_dt
        self.step_count += 1
        if r.time >= self.next_cmd_time:
            self._new_command()

        terms = self.reward_terms(action)
        reward = float(sum(terms.values()))
        terminated = bool(r.floor_contact)
        if terminated:
            reward -= config.FALL_PENALTY
        truncated = not terminated and self.step_count >= self.episode_steps
        self.prev_action = action
        return self.observe(), reward, terminated, truncated, {"terms": terms}

    # ---- commands ----------------------------------------------------------

    def _new_command(self):
        """Command for the next CMD_RESAMPLE_SECONDS: fixed, sampled, or (0, 0)."""
        if self.fixed_cmd is not None:
            self.cmd = np.asarray(self.fixed_cmd, dtype=np.float64).copy()
        elif self.rng is not None:
            self.cmd = self.command_sampler.sample(self.rng)
        else:
            self.cmd = np.zeros(2)
        self.next_cmd_time = self.robot.time + config.CMD_RESAMPLE_SECONDS
        self.cmd_log.append((self.robot.time, float(self.cmd[0]), float(self.cmd[1])))

    def tracking_errors(self):
        """|v_cmd - v_fwd| (m/s) and |w_cmd - w_z| (rad/s)."""
        v_fwd, _v_lat, wz = self.robot.heading_velocity()
        return abs(self.cmd[0] - v_fwd), abs(self.cmd[1] - wz)

    # ---- observation and reward --------------------------------------------

    def observe(self):
        """Observation vector, blocks in config.OBS_LAYOUT order."""
        r, d = self.robot, self.robot.data
        R = r.base_rot()
        return np.concatenate([
            self.cmd,                    # command
            r.gravity_body(),            # gravity
            R.T @ d.qvel[0:3],           # lin_vel
            d.qvel[3:6],                 # ang_vel
            d.qpos[r.leg_qpos],          # dof_pos
            d.qvel[r.leg_dof],           # dof_vel
            d.qvel[r.wheel_dof],         # wheel_vel
            self.prev_action,            # prev_action
            [d.qpos[2]],                 # height
            r.wheel_forces,              # contact_force
        ]).astype(np.float64)

    def reward_terms(self, action):
        """Weighted reward terms for the step just taken (weights in config)."""
        values = {}
        for name, weight in config.REWARD_WEIGHTS.items():
            if weight != 0.0:
                values[name] = weight * self._term(name, action)
        return values

    def _term(self, name, action):
        r, d = self.robot, self.robot.data
        if name == "lin_vel_tracking":
            v_fwd, v_lat, _ = r.heading_velocity()
            return math.exp(-config.TRACKING_SCALE * ((self.cmd[0] - v_fwd) ** 2 + v_lat ** 2))
        if name == "ang_vel_tracking":
            wz = r.heading_velocity()[2]
            return math.exp(-config.TRACKING_SCALE * (self.cmd[1] - wz) ** 2)
        if name == "survival":
            return 1.0
        if name == "z_vel":
            return d.qvel[2] ** 2
        if name == "ang_vel_xy":
            return d.qvel[3] ** 2 + d.qvel[4] ** 2
        if name == "orientation":
            g = r.gravity_body()
            return g[0] ** 2 + g[1] ** 2
        if name == "base_height":
            return abs(r.stand_height - float(d.qpos[2]))
        if name == "joint_acc":
            return np.sum(d.qacc[r.leg_dof] ** 2) + np.sum(d.qacc[r.wheel_dof] ** 2)
        if name == "action_rate":
            return np.sum((action - self.prev_action) ** 2)
        if name == "joint_torque":
            return np.sum(d.ctrl[r.leg_act] ** 2) + np.sum(d.ctrl[r.wheel_act] ** 2)
        if name == "collision":
            return float(r.self_contacts)
        if name == "torque_limit":
            return np.sum(np.maximum(r.pd_tau_max - r.leg_tau_max, 0.0))
        if name == "lin_vel_smooth":
            return float(np.linalg.norm(self._acc_xy - self._acc_xy_prev))
        if name == "com_support":
            return self._support_err_prev ** 2 - r.support_error() ** 2
        raise KeyError(f"unknown reward term {name!r}")
