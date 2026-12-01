"""PPO agent: networks, observation normalization, GAE, update, checkpoints."""
import hashlib
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from symmetry import mirror_action, mirror_obs

# CPU on purpose: rollouts run one small batch (N_ENVS observations) per
# step, and the 64-unit MLPs are too small to gain from a GPU.
device = torch.device("cpu")


# ---------------------------------------------------------------------------
# Networks and normalization
# ---------------------------------------------------------------------------

def _tanh_squash(raw):
    """tanh(raw) and the log-det-Jacobian correction sum(log(1 - tanh^2))."""
    action = torch.tanh(raw)
    return action, torch.log(1.0 - action.pow(2) + 1e-6).sum(-1)


class PolicyNetwork(nn.Module):
    """Tanh-squashed Gaussian policy over [-1, 1]^ACTION_DIM, state-independent std."""

    INIT_LOG_STD = -1.2  # std ~= 0.30

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(config.OBS_DIM, 64)
        self.fc2 = nn.Linear(64, 64)
        self.mu = nn.Linear(64, config.ACTION_DIM)
        self.log_std = nn.Parameter(torch.full((config.ACTION_DIM,), self.INIT_LOG_STD))

    def forward(self, obs):
        """Pre-tanh action mean."""
        x = torch.tanh(self.fc1(obs))
        return self.mu(torch.tanh(self.fc2(x)))

    def _dist(self, obs):
        return torch.distributions.Normal(self.forward(obs), torch.exp(self.log_std))

    @torch.no_grad()
    def act(self, obs):
        """Deterministic action tanh(mean)."""
        return torch.tanh(self.forward(obs))

    def sample(self, obs):
        """(action, raw pre-tanh sample, log_prob, entropy of the unsquashed Gaussian)."""
        dist = self._dist(obs)
        raw = dist.sample()
        action, correction = _tanh_squash(raw)
        return action, raw, dist.log_prob(raw).sum(-1) - correction, dist.entropy().sum(-1)

    def evaluate(self, obs, raw_actions):
        """(log_prob, entropy) of stored raw actions under the current parameters."""
        dist = self._dist(obs)
        _, correction = _tanh_squash(raw_actions)
        return dist.log_prob(raw_actions).sum(-1) - correction, dist.entropy().sum(-1)


class ValueNetwork(nn.Module):
    """Critic V(obs)."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(config.OBS_DIM, 64)
        self.fc2 = nn.Linear(64, 64)
        self.out = nn.Linear(64, 1)

    def forward(self, obs):
        x = torch.tanh(self.fc1(obs))
        return self.out(torch.tanh(self.fc2(x))).squeeze(-1)


class RunningNorm:
    """Running mean/std of observations (Welford; Chan et al. for batches).
    Starts at mean 0, variance 1, so the first rollout is not rescaled."""

    def __init__(self, dim=config.OBS_DIM):
        self.count = 1e-4
        self.mean = np.zeros(dim)
        self.m2 = np.full(dim, self.count)   # variance = m2 / count = 1

    def update(self, x):
        self.count += 1.0
        delta = x - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (x - self.mean)

    def update_batch(self, x):
        """Merge a batch x[N, dim]; equivalent to N calls to update()."""
        x = np.asarray(x, dtype=np.float64)
        n_b = x.shape[0]
        mean_b = x.mean(axis=0)
        m2_b = ((x - mean_b) ** 2).sum(axis=0)
        total = self.count + n_b
        delta = mean_b - self.mean
        self.mean = self.mean + delta * (n_b / total)
        self.m2 = self.m2 + m2_b + delta ** 2 * (self.count * n_b / total)
        self.count = total

    @property
    def std(self):
        return np.sqrt(self.m2 / self.count) + 1e-6

    def normalize(self, x):
        return (x - self.mean) / self.std


# ---------------------------------------------------------------------------
# Agent and checkpoints
# ---------------------------------------------------------------------------

ACTION_MAPPING = (f"legs=STAND_POSE,v=a0*{config.MAX_GROUND_VEL},w=a1*{config.MAX_YAW_VEL},"
                  f"wheel_vel_servo_kd={config.WHEEL_KD}")


class IncompatibleCheckpoint(ValueError):
    """The checkpoint was trained for a different model, observation or action definition."""


def model_fingerprint(scene_path=config.SCENE_PATH):
    """What a policy depends on: observation layout, action mapping, control
    rate, and the robot model (scene.xml hash, line endings normalized)."""
    with open(scene_path, "rb") as f:
        scene = f.read().replace(b"\r\n", b"\n")
    return {
        "obs_layout": [[name, size] for name, size, _ in config.OBS_LAYOUT],
        "action_mapping": ACTION_MAPPING,
        "decimation": config.DECIMATION,
        "scene_sha256": hashlib.sha256(scene).hexdigest()[:16],
    }


def load_checkpoint(path):
    """(policy, norm, raw dict). Raises IncompatibleCheckpoint on a fingerprint mismatch."""
    data = torch.load(path, map_location=device, weights_only=True)
    expected, found = model_fingerprint(), data.get("fingerprint")
    if found != expected:
        if found is None:
            why = "it has no model fingerprint (saved by older code)"
        else:
            why = "these differ from the current code: " + ", ".join(
                k for k in expected if found.get(k) != expected[k])
        raise IncompatibleCheckpoint(f"{path} can't be used with the current robot/policy "
                                     f"definition: {why}. Train a new policy instead.")
    policy = PolicyNetwork().to(device)
    policy.load_state_dict(data["policy"])
    norm = RunningNorm()
    norm.count = float(data["obs_count"])
    norm.mean = np.asarray(data["obs_mean"], dtype=np.float64)
    norm.m2 = np.asarray(data["obs_m2"], dtype=np.float64)
    return policy, norm, data


@dataclass
class Agent:
    policy: PolicyNetwork
    value_net: ValueNetwork
    policy_opt: torch.optim.Optimizer
    value_opt: torch.optim.Optimizer
    norm: RunningNorm

    @classmethod
    def create(cls, checkpoint_path=None):
        """Fresh networks, or resume everything a checkpoint holds. Learning
        rates always come from config."""
        value_net = ValueNetwork().to(device)
        data = {}
        if checkpoint_path is None:
            policy, norm = PolicyNetwork().to(device), RunningNorm()
        else:
            policy, norm, data = load_checkpoint(checkpoint_path)
        policy_opt = torch.optim.Adam(policy.parameters(), lr=config.POLICY_LR)
        value_opt = torch.optim.Adam(value_net.parameters(), lr=config.VALUE_LR)
        for key, target in (("value", value_net), ("policy_opt", policy_opt),
                            ("value_opt", value_opt)):
            if key in data:
                target.load_state_dict(data[key])
        for opt, lr in ((policy_opt, config.POLICY_LR), (value_opt, config.VALUE_LR)):
            for group in opt.param_groups:
                group["lr"] = lr
        return cls(policy, value_net, policy_opt, value_opt, norm)

    def save(self, path, metadata):
        torch.save({
            "policy": self.policy.state_dict(),
            "value": self.value_net.state_dict(),
            "policy_opt": self.policy_opt.state_dict(),
            "value_opt": self.value_opt.state_dict(),
            "obs_mean": self.norm.mean.tolist(),
            "obs_m2": self.norm.m2.tolist(),
            "obs_count": float(self.norm.count),
            "metadata": dict(metadata),
            "fingerprint": model_fingerprint(),
        }, path)


# ---------------------------------------------------------------------------
# PPO update
# ---------------------------------------------------------------------------

class RolloutBatch(NamedTuple):
    """Time-major rollout from several environments: fields are [T, N, ...]."""
    obs: torch.Tensor         # raw (noisy, unnormalized) observations
    raw_action: torch.Tensor  # pre-tanh action samples
    log_prob: torch.Tensor
    reward: torch.Tensor
    done: torch.Tensor        # 1 where the episode terminated (failure)
    truncated: torch.Tensor   # 1 where the episode hit the time limit
    next_obs: torch.Tensor    # raw observation after the step


def compute_gae(rewards, values, next_values, episode_ends):
    """GAE along dim 0 of [T] or [T, N] inputs. next_values must be zeroed on
    termination (not truncation); accumulation stops at every episode end.
    Returns (advantages, returns)."""
    advantages = torch.zeros_like(rewards)
    last_adv = torch.zeros_like(rewards[0])
    for t in reversed(range(rewards.shape[0])):
        delta = rewards[t] + config.GAMMA * next_values[t] - values[t]
        last_adv = delta + config.GAMMA * config.LAMBDA * (1.0 - episode_ends[t]) * last_adv
        advantages[t] = last_adv
    return advantages, advantages + values


def ppo_update(batch, agent):
    """One PPO update (clipped surrogate + entropy + symmetry loss; critic
    MSE), then fold the batch into the observation statistics.

    Observations are normalized with the statistics the policy acted on
    during collection, so the PPO ratio starts at exactly 1.
    Returns (policy_loss, value_loss) of the last minibatch."""
    policy, value_net, norm = agent.policy, agent.value_net, agent.norm
    T, N = batch.reward.shape
    obs_raw = batch.obs.reshape(T * N, -1).to(device)
    mean = torch.as_tensor(norm.mean, dtype=obs_raw.dtype, device=device)
    std = torch.as_tensor(norm.std, dtype=obs_raw.dtype, device=device)
    obs = (obs_raw - mean) / std
    obs_mirror = (mirror_obs(obs_raw) - mean) / std
    next_obs = (batch.next_obs.reshape(T * N, -1).to(device) - mean) / std

    with torch.no_grad():
        values = value_net(obs).reshape(T, N)
        next_values = value_net(next_obs).reshape(T, N) * (1.0 - batch.done)
        episode_ends = torch.clamp(batch.done + batch.truncated, max=1.0)
        advantages, returns = compute_gae(batch.reward, values, next_values, episode_ends)
    advantages = advantages.reshape(-1)
    returns = returns.reshape(-1)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    raw_actions = batch.raw_action.reshape(T * N, -1).to(device)
    log_probs_old = batch.log_prob.reshape(-1).to(device)

    n = T * N
    policy_loss = value_loss = torch.tensor(0.0)
    for _epoch in range(config.EPOCHS):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, config.MINIBATCH):
            idx = perm[start:start + config.MINIBATCH]
            obs_b, adv_b, ret_b = obs[idx], advantages[idx], returns[idx]

            log_probs, entropies = policy.evaluate(obs_b, raw_actions[idx])
            ratio = torch.exp(log_probs - log_probs_old[idx])
            surrogate = torch.min(ratio * adv_b,
                                  torch.clamp(ratio, 1 - config.CLIP_EPS, 1 + config.CLIP_EPS) * adv_b)
            # The mean action for the mirrored state should be the mirrored
            # mean action (tanh is odd, so pre-tanh means suffice).
            sym_loss = F.mse_loss(policy(obs_mirror[idx]), mirror_action(policy(obs_b)))
            policy_loss = (-surrogate.mean() - config.ENTROPY_COEF * entropies.mean()
                           + config.SYMMETRY_COEF * sym_loss)
            agent.policy_opt.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), config.MAX_GRAD_NORM)
            agent.policy_opt.step()

            # Plain MSE: PPO-style value clipping at CLIP_EPS is far too
            # tight for unnormalized returns.
            value_loss = F.mse_loss(value_net(obs_b), ret_b)
            agent.value_opt.zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(value_net.parameters(), config.MAX_GRAD_NORM)
            agent.value_opt.step()

    norm.update_batch(obs_raw.double().cpu().numpy())
    return policy_loss.item(), value_loss.item()
