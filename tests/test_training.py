"""Training machinery: normalization, GAE, vectorized collection, PPO update.

Run from the repo root:  python -m pytest tests
"""
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # RobotModel loads scene.xml relative to the repo

import train  # noqa: E402
from classes import RunningNorm  # noqa: E402
from globals import ACTION_DIM, GAMMA, LAMBDA, OBS_DIM  # noqa: E402


def test_running_norm_batch_matches_sequential():
    rng = np.random.default_rng(0)
    seq, bat = RunningNorm(dim=5), RunningNorm(dim=5)
    for _ in range(4):
        x = rng.normal(size=(16, 5)) * 3 + 1
        for row in x:
            seq.update(row)
        bat.update_batch(x)
    assert bat.count == pytest.approx(seq.count)
    np.testing.assert_allclose(bat.mean, seq.mean, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(bat.m2, seq.m2, rtol=1e-9)


def test_gae_episode_boundaries_1d():
    r = torch.tensor([1., 1., 1., 1.])
    v = torch.zeros(4)
    nv = torch.tensor([0., 5., 0., 0.])    # step 1 truncated (V=5), step 3 terminated
    ends = torch.tensor([0., 1., 0., 1.])
    adv, _ = train.compute_gae(r, v, nv, ends)
    exp1 = 1 + GAMMA * 5
    exp3 = 1.0
    expected = [1 + GAMMA * LAMBDA * exp1, exp1, 1 + GAMMA * LAMBDA * exp3, exp3]
    np.testing.assert_allclose(adv.numpy(), expected, rtol=1e-6)


def test_gae_2d_matches_per_env_1d():
    g = torch.Generator().manual_seed(0)
    T, N = 12, 3
    r, v, nv = (torch.randn(T, N, generator=g) for _ in range(3))
    ends = (torch.rand(T, N, generator=g) < 0.2).float()
    adv, ret = train.compute_gae(r, v, nv, ends)
    for i in range(N):
        a1, r1 = train.compute_gae(r[:, i], v[:, i], nv[:, i], ends[:, i])
        torch.testing.assert_close(adv[:, i], a1)
        torch.testing.assert_close(ret[:, i], r1)


@pytest.fixture(scope="module")
def agent():
    torch.manual_seed(0)
    return train.Agent.create()


def test_collector_batch_shapes(agent):
    col = train.make_collector(agent, np.random.default_rng(0), n_envs=4)
    batch = col.collect(n_steps=32)
    T, N = 8, 4
    assert batch.obs.shape == (T, N, OBS_DIM) == batch.next_obs.shape
    assert batch.raw_action.shape == (T, N, ACTION_DIM)
    for name in ("log_prob", "reward", "done", "truncated"):
        assert getattr(batch, name).shape == (T, N)
    assert torch.isfinite(batch.reward).all()


def test_collector_rejects_uneven_batch(agent):
    col = train.make_collector(agent, np.random.default_rng(0), n_envs=3)
    with pytest.raises(ValueError):
        col.collect(n_steps=32)


def test_each_env_resets_independently(agent):
    """Short episodes: every env reports finished episodes with its own pose,
    and the time limit shows up as truncation, not termination."""
    col = train.make_collector(agent, np.random.default_rng(1), n_envs=4)
    for robot in col.robots:
        robot.episode_steps = 5
    batch = col.collect(n_steps=4 * 20)
    finished = col.pop_finished()
    assert len(finished) >= 4 * 3
    assert {ep.pose for ep in finished} <= {"fold", "stand"}
    assert batch.truncated.sum() > 0
    assert not torch.any((batch.truncated > 0) & (batch.done > 0))


def test_ppo_update_runs_and_changes_policy(agent):
    col = train.make_collector(agent, np.random.default_rng(2), n_envs=4)
    batch = col.collect(n_steps=64)
    before = [p.detach().clone() for p in agent.policy.parameters()]
    pl, vl = train.ppo_update(batch, agent)
    assert np.isfinite(pl) and np.isfinite(vl)
    assert any(not torch.equal(b, p) for b, p in zip(before, agent.policy.parameters()))
