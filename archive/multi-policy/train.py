"""PPO training for one policy of the wheeled biped (globals.POLICIES).

  python train.py --policy P [--iters N] [--seed S]        train headless
  python train.py --policy P --load CKPT                   resume a run of policy P
  python train.py --policy P --init CKPT                   warm start P from another
                                                           policy's weights
  python train.py --policy P --view_train ...              train with live viewer
  python train.py --view_result --load CKPT [--pose X]     replay a checkpoint
                                                           (X = fold|stand|handoff)

Policies: rise-stand (fold -> stand transition), stand-drive-turn (stand
transition -> follow (vx, vy, w)). Runs go to weights/<policy>/run_<time>/.
"""
import argparse
import contextlib
import csv
import os
import sys
import time
from dataclasses import dataclass, field
from typing import NamedTuple, Optional

import mujoco
import mujoco.viewer
import numpy as np
import torch
import torch.nn.functional as F

from classes import (CommandSampler, PolicyNetwork, PushSchedule, RobotModel,
                     RunningNorm, ValueNetwork, mirror_action, mirror_obs, policy_spec)
from functions import RunLogger, checkpoint_policy, load_checkpoint, save_checkpoint
from globals import (
    ACTION_DIM,
    CMD_NARROW_AFTER,
    CMD_STAGE_STREAK,
    CMD_STEPS,
    CMD_V_MAX_LIMIT,
    CMD_V_MAX_START,
    CMD_VY_MAX_LIMIT,
    CMD_VY_MAX_START,
    CMD_W_MAX_LIMIT,
    CMD_W_MAX_START,
    CLIP_EPS,
    STD_SCHEDULE,
    TARGET_KL,
    ENTROPY_COEF,
    SYMMETRY_COEF,
    EPOCHS,
    EVAL_EVERY,
    EVAL_JOINT_NOISE,
    EVAL_V_ERR_REL,
    EVAL_VEL_NOISE,
    RISE_DEPTH_FAIL_RATE,
    RISE_DEPTH_FLOOR,
    RISE_DEPTH_MIN_EPISODES,
    RISE_DEPTH_PASS_RATE,
    RISE_DEPTH_STEP,
    GAMMA,
    HARD_START_PUSH,
    LAMBDA,
    MAX_GRAD_NORM,
    MINIBATCH,
    N_ENVS,
    OBS_CLIP,
    OBS_DIM,
    POLICY_LR,
    POLICY_ORDER,
    PUSH_CURRICULUM_STEP,
    PUSH_FAIL_RATE,
    PUSH_MAX_FLOOR,
    PUSH_MAX_LIMIT,
    PUSH_PASS_RATE,
    ROLLOUT_STEPS,
    SAVE_EVERY,
    SUCCESS_MIN_PUSH,
    SUCCESS_STREAK,
    TRACK_SETTLE_S,
    TRAIN_JOINT_NOISE,
    TRAIN_VEL_NOISE,
    VALUE_LR,
)

# CPU on purpose: rollouts run one small batch (N_ENVS observations) per
# step, so a GPU only adds host<->device copies, and the (256, 128) MLPs are too
# small to benefit from it in the update either.
device = torch.device("cpu")


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

class RolloutBatch(NamedTuple):
    """Time-major rollout from several environments: fields are [T, N, ...]."""
    obs: torch.Tensor         # normalized observations
    raw_action: torch.Tensor  # pre-tanh action samples
    log_prob: torch.Tensor
    reward: torch.Tensor
    done: torch.Tensor        # 1 where the episode terminated (failure)
    truncated: torch.Tensor   # 1 where the episode hit the time limit
    next_obs: torch.Tensor    # normalized observation after the step


@dataclass
class FinishedEpisode:
    """Summary of a training episode, reported by the collector."""
    pose: str
    ret: float
    seconds: float
    rise_time: Optional[float]
    cmds: list = field(default_factory=list)  # (time, vx, vy, w) of each command
    transition_time: Optional[float] = None   # s until the stand transition held


@dataclass
class EpisodeStats:
    ret: float
    steps: int
    survived: float           # seconds
    terminated: bool          # ended by failure rather than time limit
    max_tilt: float           # degrees
    max_drift: float          # m from the start position
    reward_terms: dict = field(default_factory=dict)  # summed weighted terms
    pose: str = "stand"       # reset pose
    rise_time: Optional[float] = None  # s until risen (fold resets that rose)
    transition_time: Optional[float] = None  # s until the stand transition held
    mean_v_err: float = float("nan")   # mean |v_cmd_xy - v_xy| while risen
    mean_w_err: float = float("nan")   # mean |w_cmd - w_z| while risen
    step_events: int = 0               # wheel lift-offs >= STEP_MIN_AIR_TIME
    air_time: float = 0.0              # s, summed over those lift-offs
    scenario: str = ""                 # evaluation scenario name
    seed: int = 0
    cmd: tuple = (0.0, 0.0, 0.0)       # command used (after capping)
    push: float = 0.0                  # push magnitude used (after capping)
    mean_speed: float = float("nan")   # mean horizontal speed once settled
    mean_tilt: float = float("nan")    # mean tilt once risen (deg)
    settle_times: list = field(default_factory=list)  # s per push
    passed: bool = False


@dataclass
class Agent:
    policy: PolicyNetwork
    value_net: ValueNetwork
    policy_opt: torch.optim.Optimizer
    value_opt: torch.optim.Optimizer
    norm: RunningNorm
    metadata: dict = field(default_factory=dict)  # from the loaded checkpoint, if any
    policy_name: str = POLICY_ORDER[0]            # which globals.POLICIES entry

    @classmethod
    def create(cls, policy_name=POLICY_ORDER[0], checkpoint_path=None, init_path=None):
        """Fresh networks for policy `policy_name`; or resume a run of it
        from checkpoint_path (networks, optimizers, normalizer, curriculum);
        or warm start from init_path, a checkpoint of any policy (networks
        and normalizer only: fresh optimizers and curriculum; the leg action
        head is rescaled if the action scales differ)."""
        if checkpoint_path is not None and init_path is not None:
            raise ValueError("pass a checkpoint to resume or one to warm start from, not both")
        policy_spec(policy_name)   # validates the name
        value_net = ValueNetwork().to(device)
        extras, keys = {}, ("value", "policy_opt", "value_opt")
        if checkpoint_path is not None:
            print(f"Loading checkpoint from {checkpoint_path}...", flush=True)
            policy, norm, extras = load_checkpoint(checkpoint_path, policy_name, device)
        elif init_path is not None:
            print(f"Warm start from {init_path}...", flush=True)
            policy, norm, extras = load_checkpoint(init_path, policy_name, device,
                                                   warm_start=True)
            source = checkpoint_policy(extras)
            src_scale = policy_spec(source)["leg_action_scale"]
            dst_scale = policy_spec(policy_name)["leg_action_scale"]
            if src_scale != dst_scale:
                policy.rescale_leg_actions(src_scale, dst_scale)
                print(f"  leg actions rescaled from {source} {src_scale} to {dst_scale}",
                      flush=True)
            keys = ("value",)
            extras = {k: v for k, v in extras.items() if k != "metadata"}
        else:
            policy, norm = PolicyNetwork().to(device), RunningNorm()
        policy_opt = torch.optim.Adam(policy.parameters(), lr=POLICY_LR)
        value_opt = torch.optim.Adam(value_net.parameters(), lr=VALUE_LR)

        targets = {"value": value_net, "policy_opt": policy_opt, "value_opt": value_opt}
        for key in keys:
            if key in extras:
                targets[key].load_state_dict(extras[key])
                print(f"  restored {key}", flush=True)
        # Current config wins over learning rates stored in the checkpoint
        for opt, lr in ((policy_opt, POLICY_LR), (value_opt, VALUE_LR)):
            for group in opt.param_groups:
                group["lr"] = lr
        return cls(policy, value_net, policy_opt, value_opt, norm,
                   dict(extras.get("metadata", {})), policy_name)

    def save(self, path, metadata):
        save_checkpoint(path, self.policy_name, self.policy, self.norm, metadata,
                        self.value_net, self.policy_opt, self.value_opt)


def to_tensor(norm, obs):
    """Normalize an observation and convert it to a (1, OBS_DIM) tensor."""
    return torch.from_numpy(norm.normalize(obs)).float().unsqueeze(0).to(device)


# ---------------------------------------------------------------------------
# Rollouts
# ---------------------------------------------------------------------------

class VecCollector:
    """Collects training data from several persistent environments at once.

    Each step runs the policy once on the batch of all environments'
    observations, then steps each environment. Episodes in progress carry
    over between batches; an environment resets (sampling its own start pose)
    only when its episode terminates or reaches the time limit.
    """

    def __init__(self, robots, agent, rng, viewer=None):
        self.robots, self.agent, self.rng, self.viewer = list(robots), agent, rng, viewer
        n = len(self.robots)
        self.ep_rngs = [None] * n
        self.prev_action = np.zeros((n, ACTION_DIM))
        self.ep_return = np.zeros(n)
        self.obs = np.zeros((n, OBS_DIM))  # current raw (noisy) observations
        self.finished = []                 # FinishedEpisode since last pop
        for i in range(n):
            self._start_episode(i)

    @property
    def n_envs(self):
        return len(self.robots)

    def _start_episode(self, i):
        self.ep_rngs[i] = np.random.default_rng(int(self.rng.integers(1 << 30)))
        self.robots[i].reset(self.ep_rngs[i], joint_noise=TRAIN_JOINT_NOISE,
                             vel_noise=TRAIN_VEL_NOISE)
        self.prev_action[i] = self.robots[i].start_action
        self.ep_return[i] = 0.0
        self.obs[i] = self._observe(i, self.prev_action[i])

    def _observe(self, i, prev_action):
        robot = self.robots[i]
        return robot.add_observation_noise(robot.observe(prev_action), self.ep_rngs[i])

    def collect(self, n_steps=ROLLOUT_STEPS):
        """Return a RolloutBatch of n_steps transitions in total (shape
        [n_steps / n_envs, n_envs]), or None if the viewer was closed."""
        n = self.n_envs
        if n_steps % n:
            raise ValueError(f"n_steps={n_steps} must be a multiple of n_envs={n}")
        T = n_steps // n
        policy, norm = self.agent.policy, self.agent.norm
        obs_buf = torch.empty(T, n, OBS_DIM)
        next_buf = torch.empty(T, n, OBS_DIM)
        raw_buf = torch.empty(T, n, ACTION_DIM)
        logp_buf = torch.empty(T, n)
        rew = np.zeros((T, n), dtype=np.float32)
        done = np.zeros((T, n), dtype=np.float32)
        trunc = np.zeros((T, n), dtype=np.float32)
        next_raw = np.empty_like(self.obs)

        for t in range(T):
            if self.viewer is not None and not self.viewer.is_running():
                return None
            # Normalize with stats from before these observations, then
            # update. A fresh normalizer (no data yet, std ~1e-6) is seeded
            # with this batch first, so its first output isn't ~1e6.
            fresh = norm.count < 1.0
            if fresh:
                norm.update_batch(self.obs)
            obs_t = torch.from_numpy(norm.normalize(self.obs)).float()
            if not fresh:
                norm.update_batch(self.obs)
            with torch.no_grad():  # don't build a graph during collection
                action_t, raw_t, logp_t, _ = policy.sample(obs_t)
            actions = action_t.numpy()

            for i, robot in enumerate(self.robots):
                a = actions[i]
                robot.apply_action(a, self.ep_rngs[i])
                r, _terms = robot.step_reward(a, self.prev_action[i])
                d = robot.terminated()
                tr = not d and robot.step_count >= robot.episode_steps
                if d:
                    r -= robot.terminal_penalty()
                self.ep_return[i] += r
                rew[t, i], done[t, i], trunc[t, i] = r, d, tr
                next_raw[i] = self._observe(i, a)
                if d or tr:
                    self.finished.append(FinishedEpisode(
                        robot.reset_pose, float(self.ep_return[i]), robot.time,
                        robot.rise_time, list(robot.cmd_log), robot.transition_time))
                    self._start_episode(i)
                else:
                    self.obs[i] = next_raw[i]
                    self.prev_action[i] = a

            obs_buf[t], raw_buf[t], logp_buf[t] = obs_t, raw_t, logp_t
            next_buf[t] = torch.from_numpy(norm.normalize(next_raw)).float()
            if self.viewer is not None:
                self.viewer.sync()  # the viewer shows environment 0

        return RolloutBatch(obs_buf, raw_buf, logp_buf, torch.from_numpy(rew),
                            torch.from_numpy(done), torch.from_numpy(trunc), next_buf)

    def pop_finished(self):
        finished, self.finished = self.finished, []
        return finished

    def sim_seconds(self):
        """Simulated seconds stepped so far, summed over environments."""
        return sum(r.total_steps * r.dt for r in self.robots)


def make_collector(agent, rng, robot=None, viewer=None, n_envs=N_ENVS):
    """Training collector over n_envs environments of the agent's policy,
    sharing one CommandSampler (so a curriculum widens all of them at once).
    `robot`, if given, is used as environment 0 (the one a viewer shows)."""
    name = agent.policy_name
    robots = ([robot or RobotModel(policy=name)]
              + [RobotModel(policy=name) for _ in range(n_envs - 1)])
    for r in robots:
        if r.policy_name != name:
            r.use_policy(name)
    sampler, pushes = CommandSampler(), PushSchedule()
    for r in robots:
        r.command_sampler = sampler
        r.push_schedule = pushes
    collector = VecCollector(robots, agent, rng, viewer)
    collector.command_sampler = sampler
    collector.push_schedule = pushes
    return collector


class RiseCurriculum:
    """Moves the "mid" training starts from near the stand toward the full
    fold: deepens by RISE_DEPTH_STEP when at least RISE_DEPTH_PASS_RATE of
    the mid-start training episodes since the last update rose, backs off
    below RISE_DEPTH_FAIL_RATE."""

    def __init__(self, robots):
        self.robots = robots

    @property
    def depth(self):
        return self.robots[0].rise_depth

    def update(self, episodes):
        mids = [ep for ep in episodes if ep.pose == "mid"]
        if len(mids) < RISE_DEPTH_MIN_EPISODES:
            return
        rate = sum(ep.rise_time is not None for ep in mids) / len(mids)
        depth = self.depth
        if rate >= RISE_DEPTH_PASS_RATE:
            depth = min(1.0, depth + RISE_DEPTH_STEP)
        elif rate < RISE_DEPTH_FAIL_RATE:
            depth = max(RISE_DEPTH_FLOOR, depth - RISE_DEPTH_STEP)
        for r in self.robots:
            r.rise_depth = depth

    def describe(self):
        return f"rise depth {self.depth:.1f}"


class PushCurriculum:
    """Raises the push strength by PUSH_CURRICULUM_STEP when push survival is
    at least PUSH_PASS_RATE, lowers it below PUSH_FAIL_RATE. Only runs while
    `enabled` (set by the command curriculum's stage); once it reaches
    HARD_START_PUSH, and the stage allows them, the training robots also get
    harder starting states."""

    def __init__(self, schedule, robots):
        self.schedule = schedule
        self.robots = robots
        self.enabled = False
        self.hard_allowed = False

    def update(self, survival_rate):
        if not self.enabled:
            return
        s = self.schedule
        if survival_rate >= PUSH_PASS_RATE:
            s.max_vel = min(PUSH_MAX_LIMIT, s.max_vel + PUSH_CURRICULUM_STEP)
        elif survival_rate < PUSH_FAIL_RATE:
            s.max_vel = max(PUSH_MAX_FLOOR, s.max_vel - PUSH_CURRICULUM_STEP)
        self.apply_hard_starts()

    def apply_hard_starts(self):
        hard = (self.enabled and self.hard_allowed
                and self.schedule.max_vel >= HARD_START_PUSH - 1e-9)
        for r in self.robots:
            r.hard_starts = hard

    def describe(self):
        if not self.enabled:
            return "pushes off"
        hard = " (hard starts on)" if self.robots and self.robots[0].hard_starts else ""
        return f"pushes up to {self.schedule.max_vel:.1f} m/s{hard}"


_RANGE_ATTR = {"v": ("v_max", CMD_V_MAX_START, CMD_V_MAX_LIMIT),
               "vy": ("vy_max", CMD_VY_MAX_START, CMD_VY_MAX_LIMIT),
               "w": ("w_max", CMD_W_MAX_START, CMD_W_MAX_LIMIT)}


class CommandCurriculum:
    """Staged curriculum over one policy's stages (globals.POLICIES
    "stages"; e.g. rise -> hold for rise-stand, stand -> drive -> lateral ->
    turn for stand-drive-turn). It owns the shared CommandSampler's type mix
    and ranges, and sets the training robots' reset mix and whether pushes /
    hard starts are on.

    Within a stage, a command range widens by CMD_STEPS after each evaluation
    in which all the stage's scenarios pass, and narrows after
    CMD_NARROW_AFTER failures in a row (not below its start); the rise and push stages instead wait for
    RiseCurriculum / PushCurriculum to reach their limits. Once at the limit,
    CMD_STAGE_STREAK passes in a row move on to the next stage.
    """

    def __init__(self, sampler, policy, stage=0, robots=(), rise=None, push=None,
                 eval_robots=()):
        self.sampler = sampler
        self.policy = policy_spec(policy)
        self.stages = self.policy["stages"]
        self.robots = list(robots)
        self.eval_robots = list(eval_robots)   # get the reward scales only
        self.rise = rise
        self.push = push
        self.set_stage(stage)

    # ---- state -------------------------------------------------------------

    @property
    def spec(self):
        return self.stages[self.stage]

    @property
    def name(self):
        return self.spec["name"]

    @property
    def scenarios(self):
        """Evaluation scenarios this stage is judged on (None = all of the
        policy's)."""
        names = self.spec["scenarios"]
        if names is None:
            return tuple(sc["name"] for sc in self.policy["scenarios"])
        return tuple(names)

    @property
    def eval_names(self):
        """Scenarios to run: the gating ones plus the stage's "monitor" ones
        (logged, not gating)."""
        extra = tuple(n for n in self.spec.get("monitor", ()) if n not in self.scenarios)
        return self.scenarios + extra

    @property
    def is_last(self):
        return self.stage == len(self.stages) - 1

    def at_stage_limit(self):
        grow = self.spec["grow"]
        if grow is None:
            return True
        if grow == "rise":
            return self._rise_done()
        if grow == "push":
            return self.push is None or self.push.schedule.max_vel >= SUCCESS_MIN_PUSH - 1e-9
        attr, _start, limit = _RANGE_ATTR[grow]
        return getattr(self.sampler, attr) >= limit - 1e-9

    @property
    def complete(self):
        """Final stage at its limit, with rising trained to the full fold."""
        return self.is_last and self.at_stage_limit() and self._rise_done()

    def _rise_done(self):
        return self.rise is None or self.rise.depth >= 1.0 - 1e-9

    def set_stage(self, stage):
        """Enter a stage: its type mix and reset mix, pushes / hard starts,
        earlier stages' ranges at their limits, its own range at the start,
        later ones at 0."""
        if not 0 <= stage < len(self.stages):
            raise ValueError(f"no stage {stage} in {self.policy['name']}")
        self.stage = stage
        self.fail_streak = 0
        self.pass_streak = 0
        s = self.sampler
        s.types = list(self.spec["types"])
        s.probs = [float(p) for p in self.spec["types"].values()]
        grown_before = {self.stages[j]["grow"] for j in range(stage)}
        for key, (attr, start, limit) in _RANGE_ATTR.items():
            value = limit if key in grown_before else start if key == self.spec["grow"] else 0.0
            setattr(s, attr, value)
        for r in self.robots:
            r.reset_pose_probs = dict(self.spec.get("poses", {"stand": 1.0}))
            r.pushes_enabled = bool(self.spec.get("pushes", False))
        frac = stage / max(1, len(self.stages) - 1)
        scale = {name: lo + frac * (hi - lo)
                 for name, (lo, hi) in self.policy["reward_curriculum"].items()}
        for r in self.robots + self.eval_robots:
            r.reward_scale = dict(scale)
        if self.push is not None:
            self.push.enabled = bool(self.spec.get("pushes", False))
            self.push.hard_allowed = bool(self.spec.get("hard_starts", False))
            self.push.apply_hard_starts()

    def state(self):
        """Checkpoint metadata, to resume with restore()."""
        state = {"stage": self.stage, "v_max": self.sampler.v_max,
                 "vy_max": self.sampler.vy_max, "w_max": self.sampler.w_max}
        if self.rise is not None:
            state["rise_depth"] = self.rise.depth
        if self.push is not None:
            state["push_max"] = self.push.schedule.max_vel
        return state

    def restore(self, state):
        self.set_stage(int(state["stage"]))
        self.sampler.v_max = float(state["v_max"])
        self.sampler.vy_max = float(state.get("vy_max", self.sampler.vy_max))
        self.sampler.w_max = float(state["w_max"])
        if self.rise is not None and "rise_depth" in state:
            for r in self.rise.robots:
                r.rise_depth = float(state["rise_depth"])
        if self.push is not None and "push_max" in state:
            self.push.schedule.max_vel = float(state["push_max"])
            self.push.apply_hard_starts()

    # ---- update --------------------------------------------------------------

    def _step(self, direction):
        grow = self.spec["grow"]
        attr, start, limit = _RANGE_ATTR[grow]
        value = getattr(self.sampler, attr) + direction * CMD_STEPS[grow]
        setattr(self.sampler, attr, round(min(limit, max(start, value)), 6))

    def update(self, passed):
        """Apply one evaluation's outcome (all of this stage's scenarios
        passed or not). Returns a short description of any change, or ""."""
        if not passed:
            self.pass_streak = 0
            self.fail_streak += 1
            if self.fail_streak >= CMD_NARROW_AFTER and self.spec["grow"] in _RANGE_ATTR:
                self.fail_streak = 0
                before = self.level()
                self._step(-1)
                return "narrowed" if self.level() != before else ""
            return ""
        self.fail_streak = 0
        if not self.at_stage_limit():
            self.pass_streak = 0   # the streak counts only passes at the limit
            if self.spec["grow"] not in _RANGE_ATTR:
                return ""          # rise / push grow in their own curricula
            self._step(+1)
            return "widened"
        self.pass_streak += 1
        if self.pass_streak >= CMD_STAGE_STREAK and not self.is_last:
            self.set_stage(self.stage + 1)
            return f"advanced to stage {self.name}"
        return ""

    def level(self):
        """Curriculum progress, comparable across evaluations: (stage, sum
        of ranges, rise depth and push strength)."""
        s = self.sampler
        total = s.v_max + s.vy_max + s.w_max
        if self.rise is not None:
            total += self.rise.depth
        if self.push is not None:
            total += self.push.schedule.max_vel
        return (self.stage, round(total, 6))

    def describe(self):
        s = self.sampler
        text = f"stage {self.stage + 1}/{len(self.stages)} {self.name}"
        if not any(st["grow"] in _RANGE_ATTR for st in self.stages):
            return text    # commands are always 0 (rise-stand)
        return (f"{text}: vx +-{s.v_max:.1f} m/s, vy +-{s.vy_max:.2f} m/s, "
                f"w +-{s.w_max:.2f} rad/s")


# ---------------------------------------------------------------------------
# PPO
# ---------------------------------------------------------------------------

def compute_gae(rewards, values, next_values, episode_ends):
    """Generalized advantage estimation along the time axis (dim 0).

    Inputs are [T] or [T, N] (N environments, each its own time series).
    next_values must already be zeroed where an episode terminated (but not
    where it was truncated, so truncation still bootstraps). episode_ends is
    1 where an episode ended for either reason; accumulation stops there so
    advantage never leaks from one episode into the previous one.
    Returns (advantages, returns).
    """
    advantages = torch.zeros_like(rewards)
    last_adv = torch.zeros_like(rewards[0])
    for t in reversed(range(rewards.shape[0])):
        nonterminal = 1.0 - episode_ends[t]
        delta = rewards[t] + GAMMA * next_values[t] - values[t]
        last_adv = delta + GAMMA * LAMBDA * nonterminal * last_adv
        advantages[t] = last_adv
    return advantages, advantages + values


class UpdateStats(NamedTuple):
    policy_loss: float        # last minibatch
    value_loss: float         # last minibatch
    explained_var: float      # 1 - Var(returns - V) / Var(returns), before the update


def ppo_update(batch, agent):
    """One PPO update on a RolloutBatch. Returns UpdateStats."""
    policy, value_net = agent.policy, agent.value_net
    T, N = batch.reward.shape
    obs = batch.obs.reshape(T * N, -1).to(device)
    next_obs = batch.next_obs.reshape(T * N, -1).to(device)

    with torch.no_grad():
        values = value_net(obs).reshape(T, N)
        # Bootstrap through truncation; zero the next value on termination
        next_values = value_net(next_obs).reshape(T, N) * (1.0 - batch.done)
        episode_ends = torch.clamp(batch.done + batch.truncated, max=1.0)
        advantages, returns = compute_gae(batch.reward, values, next_values,
                                          episode_ends)
        ret_var = torch.var(returns)
        explained_var = float(1.0 - torch.var(returns - values) / ret_var) \
            if ret_var > 0 else float("nan")
    advantages = advantages.reshape(-1)
    returns = returns.reshape(-1)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    raw_actions = batch.raw_action.reshape(T * N, -1).to(device)
    log_probs_old = batch.log_prob.reshape(-1).to(device)

    # Mirrored observations for the symmetry loss: un-normalize, mirror,
    # re-normalize (the normalizer's mean is not itself symmetric).
    norm = agent.norm
    mean = torch.as_tensor(norm.center, dtype=obs.dtype, device=device)
    std = torch.as_tensor(norm.std, dtype=obs.dtype, device=device)
    obs_mirror = torch.clamp((mirror_obs(obs * std + mean) - mean) / std,
                             -OBS_CLIP, OBS_CLIP)

    n = T * N
    policy_loss = value_loss = torch.tensor(0.0)
    policy.project_std()       # e.g. a checkpoint saved above the cap
    policy_done = False        # set once the policy has moved TARGET_KL
    for _epoch in range(EPOCHS):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, MINIBATCH):
            idx = perm[start:start + MINIBATCH]
            obs_b, adv_b, ret_b = obs[idx], advantages[idx], returns[idx]

            # Policy: clipped surrogate + entropy bonus
            if not policy_done:
                policy_loss = _policy_step(agent, obs_b, obs_mirror[idx], raw_actions[idx],
                                           log_probs_old[idx], adv_b)
                with torch.no_grad():   # approx KL(old || new) on this minibatch
                    log_ratio = policy.evaluate(obs_b, raw_actions[idx])[0] - log_probs_old[idx]
                    kl = float(((log_ratio.exp() - 1.0) - log_ratio).mean())
                policy_done = kl > TARGET_KL

            # Value: plain MSE to the GAE returns. (PPO-style value clipping
            # with CLIP_EPS=0.2 is far too tight for unnormalized returns.)
            value_loss = F.mse_loss(value_net(obs_b), ret_b)
            agent.value_opt.zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(value_net.parameters(), MAX_GRAD_NORM)
            agent.value_opt.step()

    return UpdateStats(policy_loss.item(), value_loss.item(), explained_var)


def _policy_step(agent, obs_b, obs_mirror_b, raw_b, log_probs_old_b, adv_b):
    """One policy minibatch step: clipped surrogate, entropy bonus and the
    mirror-symmetry loss. Returns the loss."""
    policy = agent.policy
    log_probs, entropies = policy.evaluate(obs_b, raw_b)
    entropy = entropies.mean()
    ratio = torch.exp(log_probs - log_probs_old_b)
    surr1 = ratio * adv_b
    surr2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv_b
    # Symmetry: the mean action for the mirrored state should be the
    # mirrored mean action (tanh is odd, so pre-tanh means suffice).
    sym_loss = F.mse_loss(policy(obs_mirror_b), mirror_action(policy(obs_b)))
    policy_loss = (-torch.min(surr1, surr2).mean() - ENTROPY_COEF * entropy
                   + SYMMETRY_COEF * sym_loss)
    agent.policy_opt.zero_grad()
    policy_loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD_NORM)
    agent.policy_opt.step()
    policy.project_std()
    return policy_loss


# ---------------------------------------------------------------------------
# Evaluation: fixed scenarios (globals.EVAL_SCENARIOS)
# ---------------------------------------------------------------------------

@dataclass
class EvalResult:
    episodes: list            # EpisodeStats, one per (scenario, seed)
    scenarios: dict           # name -> {"passed": n, "total": n, "all": bool}
    mean_return: float
    mean_survived: float
    per_step_reward: float
    per_step_terms: dict
    success: bool             # every scenario passed on every seed
    rise_rate: float          # fraction of fold-start episodes that rose
    mean_rise_time: float     # s, over those that rose (nan if none)
    transition_rate: float = float("nan")         # fraction of fold starts that reached
    mean_transition_time: float = float("nan")    # ... the stand transition, and when

    def scenario_pass(self, *names):
        return all(self.scenarios[n]["all"] for n in names if n in self.scenarios)

    def survival_rate(self, *names):
        eps = [ep for ep in self.episodes if ep.scenario in names]
        return float(np.mean([not ep.terminated for ep in eps])) if eps else float("nan")


def _capped(value, cap):
    """Scenario target value, capped at the current curriculum level."""
    return float(np.sign(value) * min(abs(value), cap))


def scenario_specs(policy, sampler, pushes, names=None):
    """(scenario, seed, command, push magnitude) for every evaluation run of
    a policy: its scenarios (only those in `names`, if given; e.g. the
    current curriculum stage's), once per seed. Commands and pushes are
    capped at the current curriculum levels, so a scenario never tests beyond
    what training has reached; the stopping rule additionally requires the
    curricula to be at their limits."""
    spec = policy_spec(policy)
    specs = []
    for sc in spec["scenarios"]:
        if names is not None and sc["name"] not in names:
            continue
        caps = (sampler.v_max, sampler.vy_max, sampler.w_max)
        cmd = tuple(_capped(c, cap) for c, cap in zip(sc.get("cmd", (0.0, 0.0, 0.0)), caps))
        push = _capped(sc.get("push", 0.0), pushes.max_vel)
        for seed in spec["eval_seeds"]:
            specs.append((sc, seed, cmd, push))
    return specs


def _settle_times(push_times, times, speeds, threshold):
    """For each push: seconds until horizontal speed first drops below
    `threshold` (inf if it never does)."""
    times, speeds = np.asarray(times), np.asarray(speeds)
    out = []
    for tp in push_times:
        idx = np.nonzero((times > tp) & (speeds < threshold))[0]
        out.append(float(times[idx[0]] - tp) if len(idx) else float("inf"))
    return out


def scenario_passed(sc, ep, episode_seconds):
    """Whether one episode (of episode_seconds at most) meets its scenario's
    pass conditions."""
    if ep.terminated or ep.survived < episode_seconds - 1e-6:
        return False
    for key, value in (("rise_within", ep.rise_time),
                       ("transition_within", ep.transition_time)):
        if key in sc and (value is None or value > sc[key]):
            return False
    # Tracking limits are relaxed to EVAL_V_ERR_REL x the commanded speed
    v_mag, w_mag = float(np.hypot(ep.cmd[0], ep.cmd[1])), abs(ep.cmd[2])
    checks = (("max_speed", ep.mean_speed, 0.0), ("max_mean_tilt", ep.mean_tilt, 0.0),
              ("max_v_err", ep.mean_v_err, EVAL_V_ERR_REL * v_mag),
              ("max_w_err", ep.mean_w_err, EVAL_V_ERR_REL * w_mag))
    for key, value, relaxed in checks:
        if key in sc and not value <= max(sc[key], relaxed):  # nan fails
            return False
    if "settle_within" in sc and any(t > sc["settle_within"] for t in ep.settle_times):
        return False
    return True


def run_eval_batch(robots, agent, specs, noisy=False):
    """Run every spec on its own robot, all in lockstep with one batched,
    deterministic policy call per step (mean action, no observation noise,
    frozen normalization). Returns EpisodeStats in spec order. noisy=True
    runs the policy as in training instead (sampled actions, observation
    noise), to compare."""
    policy, norm = agent.policy, agent.norm
    states = []
    for robot, (sc, seed, cmd, push) in zip(robots, specs):
        rng = np.random.default_rng(seed)
        robot.fixed_cmd = cmd
        robot.fixed_pushes = [(t, push) for t in sc.get("push_times", ())]  # [] = none
        robot.reset(rng, joint_noise=EVAL_JOINT_NOISE, vel_noise=EVAL_VEL_NOISE,
                    pose=sc["pose"])
        states.append({"rng": rng, "prev": robot.start_action.copy(), "ret": 0.0,
                       "done": False, "terms": {}, "max_tilt": robot.tilt_deg(),
                       "max_drift": 0.0, "times": [], "speeds": [], "tilts": [],
                       "v_errs": [], "w_errs": []})

    active = list(range(len(specs)))
    while active:
        obs = np.stack([robots[i].observe(states[i]["prev"]) for i in active])
        if noisy:
            obs = np.stack([robots[i].add_observation_noise(o, states[i]["rng"])
                            for i, o in zip(active, obs)])
            with torch.no_grad():
                actions = policy.sample(torch.from_numpy(norm.normalize(obs)).float())[0].numpy()
        else:
            actions = policy.act(torch.from_numpy(norm.normalize(obs)).float()).numpy()
        still = []
        for k, i in enumerate(active):
            robot, st, a = robots[i], states[i], actions[k]
            robot.apply_action(a, st["rng"])
            reward, terms = robot.step_reward(a, st["prev"])
            done = robot.terminated()
            if done:
                reward -= robot.terminal_penalty()
            st["ret"] += reward
            for name, value in terms.items():
                st["terms"][name] = st["terms"].get(name, 0.0) + value
            st["max_tilt"] = max(st["max_tilt"], robot.tilt_deg())
            st["max_drift"] = max(st["max_drift"], robot.drift())
            if robot.risen:
                st["times"].append(robot.time)
                st["speeds"].append(float(np.linalg.norm(robot.data.qvel[0:2])))
                st["tilts"].append(robot.tilt_deg())
                # Tracking is judged once the command has had time to take effect
                cmd_start = robot.cmd_start_time
                if cmd_start is not None and robot.time - cmd_start >= TRACK_SETTLE_S:
                    v_err, w_err = robot.tracking_errors()
                    st["v_errs"].append(v_err)
                    st["w_errs"].append(w_err)
            st["prev"] = a
            if done or robot.step_count >= robot.episode_steps:
                st["done"] = done
            else:
                still.append(i)
        active = still

    episodes = []
    for robot, st, (sc, seed, cmd, push) in zip(robots, states, specs):
        mean = (lambda xs: float(np.mean(xs)) if xs else float("nan"))
        late = [s for t, s in zip(st["times"], st["speeds"])
                if robot.cmd_start_time is not None
                and t - robot.cmd_start_time >= TRACK_SETTLE_S]
        ep = EpisodeStats(
            ret=st["ret"], steps=robot.step_count, survived=robot.time,
            terminated=st["done"], max_tilt=st["max_tilt"], max_drift=st["max_drift"],
            reward_terms=st["terms"], pose=sc["pose"], rise_time=robot.rise_time,
            transition_time=robot.transition_time,
            mean_v_err=mean(st["v_errs"]), mean_w_err=mean(st["w_errs"]),
            step_events=robot.step_events, air_time=robot.air_time,
            scenario=sc["name"], seed=seed, cmd=cmd, push=push,
            mean_speed=mean(late), mean_tilt=mean(st["tilts"]),
            settle_times=_settle_times(robot.push_times, st["times"], st["speeds"],
                                       sc.get("settle_speed", 0.1)))
        ep.passed = scenario_passed(sc, ep, robot.episode_steps * robot.control_dt)
        episodes.append(ep)
    return episodes


def evaluate(robots, agent, sampler, pushes, names=None, noisy=False):
    """Run the agent's policy's evaluation scenarios (all, or only those in
    `names`). `robots` must hold at least make_eval_robots(policy) of them."""
    specs = scenario_specs(agent.policy_name, sampler, pushes, names)
    if not specs:
        raise ValueError(f"no {agent.policy_name} evaluation scenarios match {names}")
    if len(robots) < len(specs):
        raise ValueError(f"{len(specs)} evaluation runs need as many robots, got {len(robots)}")
    for robot in robots[:len(specs)]:
        if robot.policy_name != agent.policy_name:
            robot.use_policy(agent.policy_name)
    episodes = run_eval_batch(robots[:len(specs)], agent, specs, noisy=noisy)

    scenarios = {}
    for ep in episodes:
        s = scenarios.setdefault(ep.scenario, {"passed": 0, "total": 0})
        s["passed"] += ep.passed
        s["total"] += 1
    for s in scenarios.values():
        s["all"] = s["passed"] == s["total"]

    folds = [ep for ep in episodes if ep.pose == "fold"]
    rise_times = [ep.rise_time for ep in folds if ep.rise_time is not None]
    handoffs = [ep.transition_time for ep in folds if ep.transition_time is not None]
    total_steps = sum(ep.steps for ep in episodes)
    mean_return = float(np.mean([ep.ret for ep in episodes]))
    mean_len = total_steps / len(episodes)
    terms = {}
    for ep in episodes:
        for name, value in ep.reward_terms.items():
            terms[name] = terms.get(name, 0.0) + value
    return EvalResult(
        episodes=episodes,
        scenarios=scenarios,
        mean_return=mean_return,
        mean_survived=float(np.mean([ep.survived for ep in episodes])),
        per_step_reward=mean_return / mean_len if mean_len else 0.0,
        per_step_terms={k: v / max(total_steps, 1) for k, v in terms.items()},
        success=all(s["all"] for s in scenarios.values()),
        rise_rate=len(rise_times) / len(folds) if folds else float("nan"),
        mean_rise_time=float(np.mean(rise_times)) if rise_times else float("nan"),
        transition_rate=len(handoffs) / len(folds) if folds else float("nan"),
        mean_transition_time=float(np.mean(handoffs)) if handoffs else float("nan"),
    )


def make_eval_robots(policy):
    """One RobotModel per evaluation run of a policy (scenarios x seeds)."""
    spec = policy_spec(policy)
    return [RobotModel(policy=policy)
            for _ in range(len(spec["scenarios"]) * len(spec["eval_seeds"]))]


class EvalTracker:
    """Formats eval log lines and records history for debug.csv / plots."""

    COLUMNS = ["It", "Eval", "Best", "Reward", "Survival", "Elapsed", "Delta",
               "SimSpeed", "TrainEpLen", "TrainEps", "RiseRate", "RiseTime",
               "TrainRiseRate", "HandoffRate", "HandoffTime", "TrainHandoffRate"]

    def __init__(self, logger, robots):
        """robots: every RobotModel that steps physics (for SimSpeed)."""
        self.logger = logger
        self.robots = robots
        self.last_sim_steps = 0
        self.start = time.time()
        self.last_elapsed = 0.0
        self.rows = []

    def record(self, it, result, best_return, train_episodes):
        """train_episodes: FinishedEpisode list of training episodes finished
        since the previous record."""
        elapsed = time.time() - self.start
        delta = elapsed - self.last_elapsed
        self.last_elapsed = elapsed
        # Simulated seconds (training + eval) per wall-clock second
        sim_steps = sum(r.total_steps for r in self.robots)
        sim_seconds = (sim_steps - self.last_sim_steps) * self.robots[0].dt
        self.last_sim_steps = sim_steps
        sim_speed = sim_seconds / delta if delta > 0 else 0.0
        n_train = len(train_episodes)
        train_len = (float(np.mean([ep.seconds for ep in train_episodes]))
                     if train_episodes else float("nan"))
        train_folds = [ep for ep in train_episodes if ep.pose in ("fold", "mid")]

        def rate(eps, attr):
            return (sum(getattr(ep, attr) is not None for ep in eps) / len(eps)
                    if eps else float("nan"))

        train_rise = rate(train_folds, "rise_time")
        train_handoff = rate(train_folds, "transition_time")

        log = self.logger.log
        robot = self.robots[0]
        episode_s = robot.episode_steps * robot.control_dt
        rising = any(ep.pose in ("fold", "mid") for ep in result.episodes) or train_folds
        log(f"\n=== Iter {it:4d}  |  {elapsed:7.1f}s elapsed (+{delta:4.1f}s, "
            f"sim {sim_speed:4.1f}x) " + "=" * 20)
        log(f"  eval     return {result.mean_return:8.2f} (best {best_return:.2f})   "
            f"reward/step {result.per_step_reward:+.4f}   "
            f"survived {result.mean_survived:5.2f}s / {episode_s:.0f}s")
        if rising:
            log(f"           rise {result.rise_rate:4.0%} in {result.mean_rise_time:4.2f}s   "
                f"stand transition {result.transition_rate:4.0%} at "
                f"{result.mean_transition_time:4.2f}s   "
                f"(train {train_rise:4.0%} / {train_handoff:4.0%})")
        log(f"  train    {n_train} episodes, mean length {train_len:5.2f}s")

        cmd_of = {ep.scenario: ep.cmd for ep in result.episodes}
        log("  scenarios  " + "   ".join(
            f"{name} {sc['passed']}/{sc['total']} "
            f"({', '.join(f'{c:+.1f}' for c in cmd_of[name])})"
            for name, sc in result.scenarios.items()))
        recent = train_episodes[-4:]
        if recent:
            log("  recent   " + "   ".join(
                f"{ep.seconds:4.1f}s @ " + ">".join(
                    f"({v:+.2f}, {vy:+.2f}, {w:+.2f})" for _t, v, vy, w in ep.cmds)
                for ep in recent) + "   (vx, vy m/s, w rad/s)")

        # Every reward term (weighted, per second of simulated time, so the
        # values compare with the weights), split by the sign of its weight,
        # in REWARD_WEIGHTS order; terms not active this eval show 0.
        # positive_clip is what the >= 0 clip added back.
        dt = robot.control_dt
        terms = {n: v / dt for n, v in result.per_step_terms.items()}
        for label, sign in (("reward/s +", 1), ("         -", -1)):
            names = [n for n, w in robot.reward_weights.items()
                     if w != 0 and (w > 0) == (sign > 0)]
            if sign > 0 and "positive_clip" in terms:
                names.append("positive_clip")
            log(f"  {label} " + "  ".join(f"{n} {terms.get(n, 0.0):+.3f}" for n in names))
        self._write_scenarios(it, result)

        self.rows.append([it, result.mean_return, best_return, result.per_step_reward,
                          result.mean_survived, elapsed, delta, sim_speed,
                          train_len, n_train, result.rise_rate, result.mean_rise_time,
                          train_rise, result.transition_rate, result.mean_transition_time,
                          train_handoff])
        with open(self.logger.path("debug.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(self.COLUMNS)
            writer.writerows(self.rows)

    SCENARIO_COLUMNS = ["It", "Scenario", "Seed", "Passed", "Survived", "RiseTime",
                        "HandoffTime", "MeanSpeed", "MeanVErr", "MeanWErr", "MeanTilt",
                        "MaxSettle", "StepEvents", "CmdV", "CmdVy", "CmdW", "Push"]

    def _write_scenarios(self, it, result):
        """Append one row per evaluation episode to eval_scenarios.csv."""
        path = self.logger.path("eval_scenarios.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(self.SCENARIO_COLUMNS)
            for ep in result.episodes:
                writer.writerow([
                    it, ep.scenario, ep.seed, int(ep.passed), round(ep.survived, 3),
                    "" if ep.rise_time is None else round(ep.rise_time, 3),
                    "" if ep.transition_time is None else round(ep.transition_time, 3),
                    round(ep.mean_speed, 4), round(ep.mean_v_err, 4),
                    round(ep.mean_w_err, 4), round(ep.mean_tilt, 2),
                    round(max(ep.settle_times), 3) if ep.settle_times else "",
                    ep.step_events, *ep.cmd, ep.push])

    def save_plots(self):
        if not self.rows:
            return
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            self.logger.log("matplotlib not available; skipping debug plots.")
            return

        cols = list(zip(*self.rows))
        iters = cols[0]
        panels = [  # (column index, y label, color)
            (1, "Eval (mean return)", "C0"),
            (3, "Reward (per step)", "orange"),
            (4, "Survival (s)", "green"),
            (6, "Delta (s)", "red"),
            (7, "SimSpeed (sim/real)", "purple"),
        ]
        fig, axes = plt.subplots(len(panels), 1, figsize=(8, 14), sharex=True)
        for ax, (col, label, color) in zip(axes, panels):
            ax.plot(iters, cols[col], marker="o", color=color)
            ax.set_ylabel(label)
            ax.grid(True, alpha=0.3)
        axes[-1].set_xlabel("Iteration")
        fig.tight_layout()
        path = self.logger.path("debug_plots.png")
        fig.savefig(path, dpi=120)
        plt.close(fig)
        self.logger.log(f"Saved debug plots to {path}")


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def open_viewer(robot):
    """Passive MuJoCo viewer with contact force / CoM / BVH overlays."""
    with mujoco.viewer.launch_passive(robot.model, robot.data,
                                      show_left_ui=True, show_right_ui=True) as viewer:
        flags = viewer.opt.flags
        flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False
        flags[mujoco.mjtVisFlag.mjVIS_COM] = False
        flags[mujoco.mjtVisFlag.mjVIS_BODYBVH] = False
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -15
        viewer.cam.distance = 5.0
        yield viewer


def train(policy, max_iters, checkpoint_path=None, init_path=None, seed=0,
          show_viewer=False):
    """Train one policy until success or max_iters: fresh, resumed from
    checkpoint_path, or warm started from init_path. Returns 0 on success,
    else 1."""
    torch.manual_seed(seed)
    agent = Agent.create(policy, checkpoint_path, init_path)
    agent.policy.train()
    robot = RobotModel(policy=policy)
    robot.reset(rng=None)
    rng = np.random.default_rng(seed)

    logger = RunLogger.create(policy)
    source = (f", resumed from {checkpoint_path}" if checkpoint_path
              else f", warm started from {init_path}" if init_path else "")
    logger.log(f"training {policy} with PPO{' with live view' if show_viewer else ''}: "
               f"rollout={ROLLOUT_STEPS} steps over {N_ENVS} envs, "
               f"episode={robot.episode_steps * robot.control_dt:.1f}s, "
               f"max {max_iters} iterations, device={device}, run dir {logger.run_dir}"
               f"{source}")

    viewer_ctx = open_viewer(robot) if show_viewer else contextlib.nullcontext()
    with viewer_ctx as viewer:
        collector = make_collector(agent, rng, robot=robot, viewer=viewer)
        return _train_loop(collector, agent, logger, max_iters)


def _train_loop(collector, agent, logger, max_iters):
    # Separate models for evaluation, so eval resets don't clobber the
    # collector's in-progress training episodes.
    policy = agent.policy_name
    eval_robots = make_eval_robots(policy)
    tracker = EvalTracker(logger, collector.robots + eval_robots)
    sampler, pushes = collector.command_sampler, collector.push_schedule
    push_curriculum = PushCurriculum(pushes, collector.robots)
    # The rise depth only matters to policies that start from mid poses
    stages = policy_spec(policy)["stages"]
    rise_curriculum = (RiseCurriculum(collector.robots)
                       if any("mid" in st.get("poses", {}) for st in stages) else None)
    curriculum = CommandCurriculum(sampler, policy, robots=collector.robots,
                                   rise=rise_curriculum, push=push_curriculum,
                                   eval_robots=eval_robots)
    saved = agent.metadata.get("curriculum")
    if saved:  # resuming: continue the curriculum where it was
        curriculum.restore(saved)
        logger.log(f"resumed curriculum: {curriculum.describe()}")
    # The collector started its first episodes before the curriculum set the
    # reset mix: restart them with it.
    for i in range(collector.n_envs):
        collector._start_episode(i)
    # The best checkpoint is ranked by whether the evaluation passed its stage,
    # then by the curriculum level it passed, then by the fraction of
    # scenarios passed, then by return (returns from different stages test
    # different scenarios and aren't comparable on their own).
    best_key = None
    best_return = -float("inf")
    iters_done = 0
    streak = 0

    def extra():
        return {"curriculum": curriculum.state()}

    std_start, std_end, std_iters = STD_SCHEDULE
    # Iteration the current stage began. A resumed run starts at the std floor:
    # restarting at the high std made trained policies drift to a cautious
    # crouch and drive slower; the high std is for learning a new stage.
    stage_start = -std_iters if saved else 0
    for it in range(max_iters):
        frac = min(1.0, (it - stage_start) / std_iters)
        agent.policy.set_std(std_start + (std_end - std_start) * frac)
        batch = collector.collect()
        if batch is None:
            logger.log(f"viewer closed at iteration {it}")
            break
        stats = ppo_update(batch, agent)
        iters_done = it + 1

        if it % EVAL_EVERY == 0:
            at_limits = curriculum.complete
            # Only the current stage's scenarios (all of them in the last stage)
            result = evaluate(eval_robots, agent, sampler, pushes,
                              names=curriculum.eval_names)
            stage_passed = result.scenario_pass(*curriculum.scenarios)
            passed_frac = (sum(s["all"] for s in result.scenarios.values())
                           / len(result.scenarios))
            # Rank by the level actually passed: a failing evaluation (even
            # one at a wider range, right after a widen or a stage change)
            # never displaces a passing one.
            key = (stage_passed, curriculum.level() if stage_passed else (-1, 0.0),
                   passed_frac, result.mean_return)
            if best_key is None or key > best_key:
                best_key, best_return = key, result.mean_return
                logger.save_best(agent, it, best_return, extra=extra())
            finished = collector.pop_finished()
            tracker.record(it, result, best_return, finished)
            logger.log(f"  critic   explained variance {stats.explained_var:+.2f}   "
                       f"policy std {agent.policy.std().mean():.3f}")
            # The same scenarios with the training-time policy (sampled actions,
            # observation noise): a gap to the eval above means the policy
            # relies on the exploration noise.
            noisy = evaluate(eval_robots, agent, sampler, pushes,
                             names=curriculum.eval_names, noisy=True)
            logger.log(f"  noisy    survived {noisy.mean_survived:5.2f}s (eval "
                       f"{result.mean_survived:5.2f}s)   " + "   ".join(
                           f"{name} {sc['passed']}/{sc['total']}"
                           for name, sc in noisy.scenarios.items()))

            # Curricula: the command stage advances or its range widens when
            # the stage's scenarios pass; pushes strengthen with push survival.
            stage_before = curriculum.stage
            change = curriculum.update(result.scenario_pass(*curriculum.scenarios))
            if curriculum.stage != stage_before:
                stage_start = it + 1   # restart the std schedule for the new stage
            if change:
                logger.log(f"  curriculum {change}: {curriculum.describe()}")
            push_curriculum.update(result.survival_rate("push_stand", "push_drive"))
            if rise_curriculum is not None:
                rise_curriculum.update(finished)
            parts = [f"cmd {curriculum.describe()}"]
            if rise_curriculum is not None and "mid" in collector.robots[0].reset_pose_probs:
                parts.append(rise_curriculum.describe())
            if push_curriculum.enabled:
                parts.append(push_curriculum.describe())
            steps = sum(ep.step_events for ep in result.episodes)
            if steps:
                parts.append(f"eval stepping events {steps}")
            logger.log("  next     " + "   ".join(parts))

            streak = streak + 1 if (result.success and at_limits) else 0
            if streak >= SUCCESS_STREAK:
                logger.log(f"SUCCESS at iteration {it}: every {policy} scenario passed "
                           f"{SUCCESS_STREAK} evaluations in a row with the curriculum "
                           f"at its limit ({curriculum.describe()}).")
                logger.save_best(agent, it, best_return, success=True, extra=extra())
                logger.save_weights(agent, it, best_return, success=True, extra=extra())
                tracker.save_plots()
                return 0

        if it > 0 and it % SAVE_EVERY == 0:
            logger.save_weights(agent, it, best_return, extra=extra())

    tracker.save_plots()
    logger.log(f"stopped after {iters_done} iterations without meeting the success "
               f"criterion; weights and logs are saved in {logger.run_dir}.")
    logger.save_weights(agent, iters_done, best_return, extra=extra())  # also writes the log
    return 1


def view_result(checkpoint_path, pose=None, cmd=None):
    """Replay a checkpoint's deterministic policy in real time from `pose`,
    following `cmd` = (vx, vy, w) once risen; cmd=None samples a random command
    (full ranges) for each episode and every CMD_RESAMPLE_SECONDS. The
    checkpoint names its policy. (play.py chains the policies.)"""
    policy, norm, extras = load_checkpoint(checkpoint_path, device=device)
    policy.eval()
    robot = RobotModel(policy=checkpoint_policy(extras))
    robot.fixed_cmd = cmd
    robot.command_sampler = CommandSampler(CMD_V_MAX_LIMIT, CMD_W_MAX_LIMIT, CMD_VY_MAX_LIMIT)
    rng = np.random.default_rng()
    if pose is None:
        pose = "fold" if robot.policy_name == "rise-stand" else "stand"
    print(f"replaying {robot.policy_name} from {checkpoint_path}", flush=True)

    with open_viewer(robot) as viewer:
        episode = 0
        while viewer.is_running():
            episode += 1
            robot.reset(rng=None, pose=pose)
            if cmd is None:
                robot._new_command(rng)
                robot.cmd_log = robot.cmd_log[-1:]
            print(f"=== Episode {episode}: cmd vx={robot.cmd[0]:+.2f}, "
                  f"vy={robot.cmd[1]:+.2f} m/s, w={robot.cmd[2]:+.2f} rad/s ===", flush=True)
            prev_action = robot.start_action.copy()
            reported = False

            for step in range(robot.episode_steps):
                if not viewer.is_running():
                    break
                step_start = time.perf_counter()
                obs_t = to_tensor(norm, robot.observe(prev_action))
                action = policy.act(obs_t).squeeze(0).cpu().numpy()
                n_cmds = len(robot.cmd_log)
                robot.apply_action(action, rng=None)
                # Without an rng, apply_action sets 0 on rising and at
                # each resample; replace that with a random command.
                if cmd is None and len(robot.cmd_log) > n_cmds:
                    robot.cmd_log.pop()
                    robot._new_command(rng)
                    print(f"  t={robot.time:4.1f}s  new cmd vx={robot.cmd[0]:+.2f}, "
                          f"vy={robot.cmd[1]:+.2f}, w={robot.cmd[2]:+.2f}", flush=True)
                prev_action = action
                viewer.sync()
                if robot.transition_time is not None and not reported:
                    reported = True
                    print(f"  t={robot.time:4.1f}s  stand transition reached "
                          f"(handoff point)", flush=True)

                sim_time = robot.time
                if step % int(round(0.5 / robot.control_dt)) == 0:
                    print(f"  t={sim_time:4.1f}s  z={robot.data.qpos[2]:.3f}  "
                          f"tilt={robot.tilt_deg():5.1f}  x={robot.data.qpos[0]:6.2f}",
                          flush=True)
                if robot.terminated():
                    print(f"  episode ended at t={sim_time:.2f}s "
                          f"(z={robot.data.qpos[2]:.3f})", flush=True)
                    break
                time.sleep(max(0.0, robot.control_dt - (time.perf_counter() - step_start)))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--view_result", action="store_true",
                        help="replay the trained policy in the MuJoCo viewer")
    parser.add_argument("--view_train", action="store_true",
                        help="watch training live in the MuJoCo viewer")
    parser.add_argument("--policy", choices=POLICY_ORDER, default=None,
                        help="the policy to train (required for training)")
    parser.add_argument("--iters", type=int, default=200,
                        help="maximum PPO iterations (default 200)")
    parser.add_argument("--load", type=str, default=None,
                        help="a checkpoint of the same policy to resume (or to replay "
                             "with --view_result)")
    parser.add_argument("--init", type=str, default=None,
                        help="warm start: a checkpoint of any policy whose networks and "
                             "normalizer start this run (fresh optimizers and curriculum)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--pose", choices=["fold", "stand", "handoff"], default=None,
                        help="start pose for --view_result (default: fold for rise-stand, "
                             "stand otherwise)")
    parser.add_argument("--cmd", type=float, nargs=3, default=None,
                        metavar=("VX", "VY", "W"),
                        help="command for --view_result once risen: forward and "
                             "lateral speed m/s, yaw rate rad/s (default: random each episode)")
    args = parser.parse_args()

    if args.view_result:
        if args.load is None:
            parser.error("--view_result requires --load <checkpoint_path>")
        view_result(args.load, args.pose, tuple(args.cmd) if args.cmd else None)
        return 0
    if args.policy is None:
        parser.error(f"--policy is required for training: one of {', '.join(POLICY_ORDER)}")
    if args.load and args.init:
        parser.error("--load resumes a run, --init warm starts a new one: pass one of them")
    return train(args.policy, args.iters, args.load, args.init, args.seed,
                 show_viewer=args.view_train)


if __name__ == "__main__":
    sys.exit(main())
