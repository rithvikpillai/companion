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
    """Follow (v, w) commands. Action in [-1, 1]^2: ground velocity
    a0 * MAX_GROUND_VEL and yaw rate a1 * MAX_YAW_VEL for the wheels; the
    legs hold STAND_POSE."""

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

    def reset(self, rng=None, joint_noise=0.0, vel_noise=0.0):
        """New episode. rng=None: no randomization and a (0, 0) command
        (unless fixed_cmd is set)."""
        self.rng = rng
        self.robot.reset(rng, joint_noise, vel_noise)
        self.step_count = 0
        self.prev_action = np.zeros(config.ACTION_DIM)
        self.cmd_log = []
        self._new_command()
        return self.observe()

    def step(self, action):
        r = self.robot
        action = np.asarray(action, dtype=np.float64)
        a = np.clip(action, -1.0, 1.0)
        r.step(r.stand_q, r.wheel_targets(a[0] * config.MAX_GROUND_VEL, a[1] * config.MAX_YAW_VEL))
        self.step_count += 1
        if r.time >= self.next_cmd_time:
            self._new_command()

        terms = self.reward_terms(action)
        reward = float(sum(terms.values()))
        terminated = r.tilt() > config.FALL_TILT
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
            d.qvel[r.wheel_dof],         # wheel_vel
            self.prev_action,            # prev_action
        ]).astype(np.float64)

    def reward_terms(self, action):
        """Weighted reward terms for the step just taken (weights in config)."""
        r, d = self.robot, self.robot.data
        v_fwd, v_lat, wz = r.heading_velocity()
        g = r.gravity_body()
        k = config.TRACKING_SCALE
        raw = {
            "lin_vel_tracking": math.exp(-k * ((self.cmd[0] - v_fwd) ** 2 + v_lat ** 2)),
            "ang_vel_tracking": math.exp(-k * (self.cmd[1] - wz) ** 2),
            "orientation": g[0] ** 2 + g[1] ** 2,       # 0 when upright
            "ang_vel_xy": d.qvel[3] ** 2 + d.qvel[4] ** 2,  # roll and pitch rates
            "action_rate": float(np.sum((action - self.prev_action) ** 2)),
            "survival": 1.0,
        }
        return {name: w * raw[name] for name, w in config.REWARD_WEIGHTS.items() if w != 0.0}
