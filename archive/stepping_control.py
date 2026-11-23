"""Stepping control policy (PyTorch implementation).

This module computes joint angles using a small neural network policy (see
`PolicyNetwork`), trained online via PPO. The network *is* the planner --
there is no separate sinusoidal/hand-tuned trajectory generator.

True closed-loop feedback: when run as the `__main__` entry point, this
process reads one real observation line from stdin per control step (IMU
angular velocity, gravity vector, joint positions, joint velocities,
velocity command, foot phase reference, and the reward from the previous
action -- all measured from the live MuJoCo simulation by the driving
script, e.g. web_server.py), evaluates the policy, and writes the
resulting joint-angle action to stdout. "Previous action" is tracked
internally (not sent over the wire) and starts at zero.

At episode end (a "DONE <reward>" line), this process runs a full PPO
update (advantage -> clipped objective -> gradient descent -> weight
update) over the episode's collected transitions, saves the updated
weights to a checkpoint file, and prints a confirmation before exiting --
so each new episode's subprocess picks up the previous episode's updated
weights, giving "each episode updated weights" as requested.

Uses PyTorch (autograd + batched tensor ops) rather than hand-written
NumPy backprop, for both correctness (no manual gradient derivation) and
speed (the PPO update batches the whole episode into a handful of
vectorized matrix operations instead of a Python loop per transition).
"""

import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


# ---------------------------------------------------------------------------
# Neural network policy (PyTorch) -- this IS the planner.
# ---------------------------------------------------------------------------
#
#   290-d observation history
#     -> Linear(290, 512) -> ELU
#     -> Linear(512, 256) -> ELU
#     -> GRU(256, 128)
#     -> Linear(128, 128) -> ELU
#     -> Linear(128, 6)
#     -> action (joint angles)
#
# Current observation (29-d, one timestep):
#   IMU angular velocity   (3)
#   Gravity vector         (3)
#   Joint positions        (6)
#   Joint velocities       (6)
#   Previous action        (6)
#   Velocity command       (3)   -- vx_cmd, vy_cmd, yaw_rate_cmd
#   Foot phase reference   (2)   -- left, right
#   -----------------------------
#   total                  29
#
# History length = 10  ->  total input = 290
#
# This robot is a simple point-foot biped (rubber-nub feet, no ankle
# actuator) with two hip DOFs (roll + pitch) per leg instead of one, so the
# 6 action outputs map onto this project's actual joints as follows:
#   left_hip  -> left_hip_roll, left_hip_pitch
#   left_knee -> left_knee
#   right_hip -> right_hip_roll, right_hip_pitch
#   right_knee-> right_knee
# (there is no ankle joint in this design).

OBS_DIM = 29
HISTORY_LEN = 10
ACTION_DIM = 6

HIDDEN1 = 512
HIDDEN2 = 256
GRU_HIDDEN = 128
HIDDEN3 = 128
VALUE_HIDDEN1 = 256
VALUE_HIDDEN2 = 128

ACTION_JOINTS = [
    'left_hip_roll', 'left_hip_pitch', 'left_knee_pitch',
    'right_hip_roll', 'right_hip_pitch', 'right_knee_pitch',
]

JOINT_LIMITS = {
    'left_hip_roll': (-0.6, 0.6),
    'left_hip_pitch': (-1.2, 1.2),
    'left_knee_pitch': (-2.0, 0.0),
    'right_hip_roll': (-0.6, 0.6),
    'right_hip_pitch': (-1.2, 1.2),
    'right_knee_pitch': (-2.0, 0.0),
}


def build_observation(imu_gyro, gravity_vector, joint_pos, joint_vel,
                       prev_action, velocity_command, foot_phase):
    """Concatenate named inputs into the fixed 29-d observation vector."""
    return np.concatenate([
        np.asarray(imu_gyro, dtype=np.float32),         # 3
        np.asarray(gravity_vector, dtype=np.float32),   # 3
        np.asarray(joint_pos, dtype=np.float32),        # 6
        np.asarray(joint_vel, dtype=np.float32),        # 6
        np.asarray(prev_action, dtype=np.float32),      # 6
        np.asarray(velocity_command, dtype=np.float32), # 3
        np.asarray(foot_phase, dtype=np.float32),       # 2
    ])


class ObservationHistory:
    """Fixed-length FIFO buffer of the last `HISTORY_LEN` observations."""

    def __init__(self, length=HISTORY_LEN, obs_dim=OBS_DIM):
        self.length = length
        self.obs_dim = obs_dim
        self.buffer = np.zeros((length, obs_dim), dtype=np.float32)

    def reset(self):
        self.buffer[:] = 0.0

    def push(self, obs):
        self.buffer = np.roll(self.buffer, -1, axis=0)
        self.buffer[-1] = obs

    def flatten(self):
        """Oldest-to-newest flattened history, shape (HISTORY_LEN * OBS_DIM,)."""
        return self.buffer.reshape(-1)


class PolicyNetwork(nn.Module):
    """Gaussian policy for PPO -- this is the planner.

    290-d observation history -> Linear+ELU -> Linear+ELU -> GRUCell
        -> Linear+ELU -> Linear -> mean (6,); combined with a learned
        per-dimension log_std to form a diagonal Gaussian action
        distribution N(mean, exp(log_std)^2), as PPO requires a stochastic
        policy to sample actions and compute log-probabilities for the
        clipped surrogate objective.

    Weights are randomly initialized (PyTorch defaults) unless loaded from
    a checkpoint, and are updated via `ppo_update` once per completed
    episode.
    """

    INIT_LOG_STD = -1.2  # std ~= 0.30 rad initial exploration noise

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(HISTORY_LEN * OBS_DIM, HIDDEN1)
        self.fc2 = nn.Linear(HIDDEN1, HIDDEN2)
        self.gru = nn.GRUCell(HIDDEN2, GRU_HIDDEN)
        self.fc3 = nn.Linear(GRU_HIDDEN, HIDDEN3)
        self.fc4 = nn.Linear(HIDDEN3, ACTION_DIM)
        self.log_std = nn.Parameter(torch.full((ACTION_DIM,), self.INIT_LOG_STD))

        self.hidden = torch.zeros(1, GRU_HIDDEN)

    def reset(self):
        """Reset the GRU's recurrent hidden state (call at episode start)."""
        self.hidden = torch.zeros(1, GRU_HIDDEN)

    def forward(self, obs, hidden_in):
        """obs: (B, 290), hidden_in: (B, 128) -> mean (B, 6), hidden_out (B, 128)."""
        x = F.elu(self.fc1(obs))
        x = F.elu(self.fc2(x))
        hidden_out = self.gru(x, hidden_in)
        x = F.elu(self.fc3(hidden_out))
        mean = self.fc4(x)
        return mean, hidden_out

    @torch.no_grad()
    def act(self, obs_np):
        """Rollout-time step: advances self.hidden, samples a stochastic
        action. Returns (raw_action np(6,), log_prob float, hidden_in np(128,))."""
        obs_t = torch.from_numpy(obs_np).unsqueeze(0)
        hidden_in_snapshot = self.hidden.clone()
        mean, hidden_out = self.forward(obs_t, self.hidden)
        self.hidden = hidden_out

        std = torch.exp(self.log_std)
        dist = torch.distributions.Normal(mean.squeeze(0), std)
        raw_action = dist.sample()
        log_prob = dist.log_prob(raw_action).sum()
        return raw_action.numpy(), float(log_prob.item()), hidden_in_snapshot.squeeze(0).numpy()


class ValueNetwork(nn.Module):
    """Feedforward critic (baseline for the advantage estimate).

    Deliberately simpler than the (recurrent) policy network -- a plain
    feedforward MLP over the same 290-d observation history:
    Linear(290,256)->ELU->Linear(256,128)->ELU->Linear(128,1). PPO's
    architecture diagram only specifies the actor; this critic is an
    additional, clearly-separated component required to compute the
    advantage estimate PPO's objective depends on.
    """

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(HISTORY_LEN * OBS_DIM, VALUE_HIDDEN1)
        self.fc2 = nn.Linear(VALUE_HIDDEN1, VALUE_HIDDEN2)
        self.fc3 = nn.Linear(VALUE_HIDDEN2, 1)

    def forward(self, obs):
        x = F.elu(self.fc1(obs))
        x = F.elu(self.fc2(x))
        return self.fc3(x).squeeze(-1)

    @torch.no_grad()
    def value(self, obs_np):
        obs_t = torch.from_numpy(obs_np).unsqueeze(0)
        return float(self.forward(obs_t).item())


# ---------------------------------------------------------------------------
# PPO training (runs once per completed episode)
# ---------------------------------------------------------------------------
GAMMA = 0.99          # discount factor for returns-to-go
CLIP_EPS = 0.2        # PPO clipped-objective epsilon
ENTROPY_COEF = 0.001  # entropy bonus weight (encourages exploration)
POLICY_LR = 3e-4
VALUE_LR = 1e-3
N_EPOCHS = 4          # passes over the episode's data per PPO update
MAX_GRAD_NORM = 1.0   # gradient-norm clipping, for numerical stability
REWARD_CLIP = 50.0    # clip raw per-step reward before using in returns
CHECKPOINT_PATH = "policy_checkpoint.pt"


def compute_returns(rewards, gamma=GAMMA):
    """Discounted return-to-go G_t = r_t + gamma*G_{t+1}, computed backward."""
    returns = torch.zeros_like(rewards)
    running = 0.0
    for i in reversed(range(len(rewards))):
        running = float(rewards[i]) + gamma * running
        returns[i] = running
    return returns


def ppo_update(policy, value_net, policy_opt, value_opt, transitions):
    """Run PPO's full update (advantage -> clipped objective -> gradient
    descent -> weight update) over one completed episode's transitions.

    `transitions` is a list of dicts, one per environment step, each with:
      obs (290,), hidden_in (128,) [policy GRU state entering that step],
      action (6,) [raw sampled, pre-joint-limit-clamp], log_prob_old (float),
      value_old (float), reward (float).

    The whole episode is processed as a single batch per epoch (vectorized
    tensor ops via autograd) rather than looping per-transition in Python,
    which is what makes this fast enough to run once per episode in
    real time.
    """
    n = len(transitions)
    if n == 0:
        return {'episode_return': 0.0, 'policy_loss': 0.0, 'value_loss': 0.0}

    obs = torch.from_numpy(np.stack([t['obs'] for t in transitions]))
    hidden_in = torch.from_numpy(np.stack([t['hidden_in'] for t in transitions]))
    actions = torch.from_numpy(np.stack([t['action'] for t in transitions]))
    old_log_probs = torch.tensor([t['log_prob_old'] for t in transitions], dtype=torch.float32)
    old_values = torch.tensor([t['value_old'] for t in transitions], dtype=torch.float32)
    rewards = torch.clamp(
        torch.tensor([t['reward'] for t in transitions], dtype=torch.float32),
        -REWARD_CLIP, REWARD_CLIP,
    )

    returns = compute_returns(rewards)
    advantages = returns - old_values
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    last_policy_loss = 0.0
    last_value_loss = 0.0

    for _epoch in range(N_EPOCHS):
        # hidden_in is fixed/stored data from rollout (not recomputed through
        # time), so this is a "stored-state" truncated-BPTT update: each
        # transition's GRU step is treated independently given its own
        # stored hidden_in, which is exactly what lets the whole episode be
        # processed as one batched (not sequential) forward/backward pass.
        mean, _ = policy(obs, hidden_in)
        std = torch.exp(policy.log_std)
        dist = torch.distributions.Normal(mean, std)
        new_log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1).mean()

        ratio = torch.exp(new_log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * advantages
        policy_loss = -torch.min(surr1, surr2).mean() - ENTROPY_COEF * entropy

        policy_opt.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD_NORM)
        policy_opt.step()

        values = value_net(obs)
        value_loss = F.mse_loss(values, returns)

        value_opt.zero_grad()
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(value_net.parameters(), MAX_GRAD_NORM)
        value_opt.step()

        last_policy_loss = float(policy_loss.item())
        last_value_loss = float(value_loss.item())

    return {
        'episode_return': float(rewards.sum().item()),
        'policy_loss': last_policy_loss,
        'value_loss': last_value_loss,
    }


def save_checkpoint(path, policy, value_net):
    torch.save({'policy': policy.state_dict(), 'value': value_net.state_dict()}, path)


def load_checkpoint(path, policy, value_net):
    data = torch.load(path, map_location='cpu')
    policy.load_state_dict(data['policy'])
    value_net.load_state_dict(data['value'])


if __name__ == "__main__":
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    policy = PolicyNetwork()
    value_net = ValueNetwork()
    policy_opt = torch.optim.Adam(policy.parameters(), lr=POLICY_LR)
    value_opt = torch.optim.Adam(value_net.parameters(), lr=VALUE_LR)

    if os.path.exists(CHECKPOINT_PATH):
        try:
            load_checkpoint(CHECKPOINT_PATH, policy, value_net)
            print(f"INFO loaded checkpoint from {CHECKPOINT_PATH}", file=sys.stderr, flush=True)
        except Exception as e:
            print(f"WARNING failed to load checkpoint ({e}); using fresh weights", file=sys.stderr, flush=True)

    history = ObservationHistory()

    # "Previous action" starts at zero; it is purely internal feedback (the
    # policy's own last output) and is never read from stdin.
    prev_action = np.zeros(ACTION_DIM, dtype=np.float32)

    episode_buffer = []
    pending = None  # transition awaiting its reward (filled in on the next line)

    # Each line of stdin is one real observation from the live simulation:
    #   t  gyro_x gyro_y gyro_z  grav_x grav_y grav_z
    #   jp0 jp1 jp2 jp3 jp4 jp5  jv0 jv1 jv2 jv3 jv4 jv5
    #   vx vy yaw  foot_left foot_right  reward_prev
    # (1 + 3 + 3 + 6 + 6 + 3 + 2 + 1 = 25 fields). reward_prev is the reward
    # resulting from the PREVIOUS action (0.0 on an episode's first line,
    # since there is no prior action yet).
    #
    # A line "DONE <final_reward>" signals episode end: the reward for the
    # last action just taken, after which this process runs the PPO update,
    # saves the updated weights to CHECKPOINT_PATH, and prints a one-line
    # "TRAINED ..." confirmation before exiting.
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        if line.startswith("DONE"):
            parts = line.split()
            try:
                final_reward = float(parts[1]) if len(parts) > 1 else 0.0
            except ValueError:
                final_reward = 0.0

            if pending is not None:
                pending['reward'] = final_reward
                episode_buffer.append(pending)
                pending = None

            try:
                summary = ppo_update(policy, value_net, policy_opt, value_opt, episode_buffer)
                save_checkpoint(CHECKPOINT_PATH, policy, value_net)
                print(f"TRAINED episode_return={summary['episode_return']:.4f} "
                      f"policy_loss={summary['policy_loss']:.6f} "
                      f"value_loss={summary['value_loss']:.6f} "
                      f"steps={len(episode_buffer)}", flush=True)
            except Exception as e:
                print(f"TRAINED error={e}", flush=True)
                print(f"ERROR PPO update failed: {e}", file=sys.stderr, flush=True)
            break

        parts = line.split()
        if len(parts) < 25:
            print(f"ERROR malformed observation ({len(parts)} fields)", file=sys.stderr, flush=True)
            continue

        try:
            vals = [float(p) for p in parts[:25]]
        except ValueError:
            print("ERROR could not parse observation line", file=sys.stderr, flush=True)
            continue

        t = vals[0]
        imu_gyro = vals[1:4]
        gravity_vector = vals[4:7]
        joint_pos = vals[7:13]
        joint_vel = vals[13:19]
        velocity_command = vals[19:22]
        foot_phase = vals[22:24]
        reward_prev = vals[24]

        if pending is not None:
            pending['reward'] = reward_prev
            episode_buffer.append(pending)
            pending = None

        obs = build_observation(
            imu_gyro, gravity_vector, joint_pos, joint_vel,
            prev_action, velocity_command, foot_phase,
        )
        history.push(obs)
        obs_flat = history.flatten()

        raw_action, log_prob, hidden_in_snapshot = policy.act(obs_flat)
        value_old = value_net.value(obs_flat)

        action = np.array([
            clamp(raw_action[i], *JOINT_LIMITS[name]) for i, name in enumerate(ACTION_JOINTS)
        ], dtype=np.float32)

        pending = {
            'obs': obs_flat,
            'hidden_in': hidden_in_snapshot,
            'action': raw_action,
            'log_prob_old': log_prob,
            'value_old': value_old,
            'reward': None,
        }

        print(f"{t:.4f} {action[0]:.6f} {action[1]:.6f} {action[2]:.6f} "
              f"{action[3]:.6f} {action[4]:.6f} {action[5]:.6f}")
        sys.stdout.flush()

        prev_action = action
