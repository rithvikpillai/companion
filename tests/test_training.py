"""Commands, normalization, GAE, collection, PPO, checkpoints, evaluation."""
import numpy as np
import pytest
import torch

import config
import evaluate
import train
from env import CommandSampler
from ppo import Agent, IncompatibleCheckpoint, RunningNorm, compute_gae, load_checkpoint, ppo_update


# ---- commands and heading frame -------------------------------------------

def test_command_sampler_types_and_ranges():
    s = CommandSampler(v_max=0.5, w_max=0.4)
    rng = np.random.default_rng(0)
    cmds = np.array([s.sample(rng) for _ in range(20000)])
    assert np.all(np.abs(cmds[:, 0]) <= 0.5) and np.all(np.abs(cmds[:, 1]) <= 0.4)
    zero = np.mean(np.all(cmds == 0, axis=1))
    v_only = np.mean((cmds[:, 0] != 0) & (cmds[:, 1] == 0))
    w_only = np.mean((cmds[:, 0] == 0) & (cmds[:, 1] != 0))
    assert zero == pytest.approx(config.CMD_TYPE_PROBS["stand"], abs=0.02)
    assert v_only == pytest.approx(config.CMD_TYPE_PROBS["straight"], abs=0.02)
    assert w_only == pytest.approx(config.CMD_TYPE_PROBS["turn"], abs=0.02)


def test_command_sampled_with_rng_zero_without(env):
    env.command_sampler.probs = [0.0, 1.0, 0.0, 0.0]  # always "straight"
    obs = env.reset(np.random.default_rng(3))
    assert env.cmd[0] != 0.0 and env.cmd[1] == 0.0
    np.testing.assert_allclose(obs[:2], env.cmd)       # command block comes first
    env.reset(None)
    assert not np.any(env.cmd)


def test_command_resamples_after_interval(env):
    env.reset(np.random.default_rng(4))
    t_next = env.next_cmd_time
    assert t_next == pytest.approx(config.CMD_RESAMPLE_SECONDS)
    env.robot.time = t_next      # jump the clock to the resample time
    env.step(np.zeros(config.ACTION_DIM))
    assert env.next_cmd_time > t_next and len(env.cmd_log) == 2


def test_fixed_command_overrides_sampling(env):
    env.fixed_cmd = (0.5, -0.2)
    env.reset(np.random.default_rng(0))
    np.testing.assert_allclose(env.cmd, [0.5, -0.2])


def test_heading_frame_velocity(robot):
    import mujoco as mj
    robot.reset(rng=None)
    d = robot.data
    yaw = np.pi / 2  # facing +y
    d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    d.qvel[:] = 0
    d.qvel[0:2] = [0.3, 1.0]   # world frame: mostly along +y = forward
    d.qvel[5] = 0.7            # body-frame yaw rate (upright: = world)
    mj.mj_forward(robot.model, d)
    v_fwd, v_lat, wz = robot.heading_velocity()
    assert v_fwd == pytest.approx(1.0, abs=1e-6)
    assert v_lat == pytest.approx(-0.3, abs=1e-6)  # +x is to the robot's right
    assert wz == pytest.approx(0.7, abs=1e-6)


# ---- symmetry ---------------------------------------------------------------

def _set_state(env, roll, qvel6, wheel_vel, cmd, prev_action):
    import mujoco as mj
    d = env.robot.data
    d.qpos[3:7] = [np.cos(roll / 2), np.sin(roll / 2), 0, 0]
    d.qvel[0:6] = qvel6
    d.qvel[env.robot.wheel_dof] = wheel_vel
    env.cmd, env.prev_action = np.array(cmd), np.array(prev_action)
    mj.mj_forward(env.robot.model, d)
    return env.observe()


def test_mirror_obs_matches_mirrored_physical_state(env):
    from symmetry import mirror_action, mirror_obs
    env.reset()
    obs = _set_state(env, 0.1, [0.3, 0.2, 0.05, 0.4, -0.6, 0.7], [3.0, 5.0], [0.5, 0.3], [0.2, -0.4])
    mirrored = _set_state(env, -0.1, [0.3, -0.2, 0.05, -0.4, -0.6, -0.7], [5.0, 3.0],
                          [0.5, -0.3], [0.2, 0.4])
    np.testing.assert_allclose(mirror_obs(obs), mirrored, atol=1e-12)
    np.testing.assert_allclose(mirror_obs(mirror_obs(obs)), obs)
    np.testing.assert_allclose(mirror_action(np.array([0.2, -0.4])), [0.2, 0.4])


# ---- normalization and GAE ------------------------------------------------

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
    adv, _ = compute_gae(r, v, nv, ends)
    g, lam = config.GAMMA, config.LAMBDA
    exp1, exp3 = 1 + g * 5, 1.0
    np.testing.assert_allclose(adv.numpy(), [1 + g * lam * exp1, exp1, 1 + g * lam * exp3, exp3],
                               rtol=1e-6)


def test_gae_2d_matches_per_env_1d():
    g = torch.Generator().manual_seed(0)
    T, N = 12, 3
    r, v, nv = (torch.randn(T, N, generator=g) for _ in range(3))
    ends = (torch.rand(T, N, generator=g) < 0.2).float()
    adv, ret = compute_gae(r, v, nv, ends)
    for i in range(N):
        a1, r1 = compute_gae(r[:, i], v[:, i], nv[:, i], ends[:, i])
        torch.testing.assert_close(adv[:, i], a1)
        torch.testing.assert_close(ret[:, i], r1)


# ---- collection and PPO ---------------------------------------------------

@pytest.fixture(scope="module")
def agent():
    torch.manual_seed(0)
    return Agent.create()


def test_collector_batch_shapes(agent):
    col = train.make_collector(agent, np.random.default_rng(0), n_envs=4)
    batch = col.collect(n_steps=32)
    T, N = 8, 4
    assert batch.obs.shape == (T, N, config.OBS_DIM) == batch.next_obs.shape
    assert batch.raw_action.shape == (T, N, config.ACTION_DIM)
    for name in ("log_prob", "reward", "done", "truncated"):
        assert getattr(batch, name).shape == (T, N)
    assert torch.isfinite(batch.reward).all()


def test_collector_rejects_uneven_batch(agent):
    col = train.make_collector(agent, np.random.default_rng(0), n_envs=3)
    with pytest.raises(ValueError):
        col.collect(n_steps=32)


def test_time_limit_is_truncation_not_termination(agent):
    col = train.make_collector(agent, np.random.default_rng(1), n_envs=4)
    for env in col.envs:
        env.episode_steps = 5
    batch = col.collect(n_steps=4 * 20)
    assert len(col.pop_finished()) >= 4 * 3
    assert batch.truncated.sum() > 0
    assert not torch.any((batch.truncated > 0) & (batch.done > 0))


def test_normalization_frozen_during_collection(agent):
    """Re-evaluating the stored actions right after collection gives the
    stored log-probs (PPO ratio 1); the stats change only in ppo_update."""
    col = train.make_collector(agent, np.random.default_rng(5), n_envs=4)
    count = agent.norm.count
    batch = col.collect(n_steps=32)
    assert agent.norm.count == count
    obs = torch.from_numpy(agent.norm.normalize(batch.obs.double().numpy())).float()
    with torch.no_grad():
        log_prob, _ = agent.policy.evaluate(obs, batch.raw_action)
    torch.testing.assert_close(log_prob, batch.log_prob, rtol=1e-4, atol=1e-4)
    ppo_update(batch, agent)
    assert agent.norm.count == pytest.approx(count + 32)


def test_ppo_update_runs_and_changes_policy(agent):
    col = train.make_collector(agent, np.random.default_rng(2), n_envs=4)
    batch = col.collect(n_steps=64)
    before = [p.detach().clone() for p in agent.policy.parameters()]
    pl, vl = ppo_update(batch, agent)
    assert np.isfinite(pl) and np.isfinite(vl)
    assert any(not torch.equal(b, p) for b, p in zip(before, agent.policy.parameters()))


def test_checkpoint_fingerprint_roundtrip_and_rejection(tmp_path, agent):
    path = str(tmp_path / "ok.pt")
    agent.save(path, {"iteration": 0})
    _policy, _norm, data = load_checkpoint(path)
    assert "fingerprint" in data
    data["fingerprint"]["scene_sha256"] = "0" * 16
    bad = str(tmp_path / "bad.pt")
    torch.save(data, bad)
    with pytest.raises(IncompatibleCheckpoint, match="scene_sha256"):
        load_checkpoint(bad)
    del data["fingerprint"]
    torch.save(data, bad)
    with pytest.raises(IncompatibleCheckpoint, match="no model fingerprint"):
        load_checkpoint(bad)


# ---- evaluation -------------------------------------------------------------

def _ep(**kw):
    base = dict(scenario="drive", seed=0, cmd=(0.5, 0.0), survived=config.EPISODE_SECONDS)
    base.update(kw)
    return evaluate.EpisodeStats(**base)


def test_scenario_pass_rules():
    sc = {"max_v_err": 0.1, "max_mean_tilt": 5.0}
    assert evaluate.scenario_passed(sc, _ep(mean_v_err=0.05, mean_tilt=1.0))
    assert not evaluate.scenario_passed(sc, _ep(mean_v_err=0.2, mean_tilt=1.0))
    assert not evaluate.scenario_passed(sc, _ep(mean_v_err=float("nan"), mean_tilt=1.0))
    assert not evaluate.scenario_passed({}, _ep(terminated=True))
    assert not evaluate.scenario_passed({}, _ep(survived=1.0))


def test_scenario_commands_capped_at_curriculum():
    specs = evaluate.scenario_specs(CommandSampler(0.3, 0.2))
    assert len(specs) == len(config.EVAL_SCENARIOS) * len(config.EVAL_SEEDS)
    assert all(abs(cmd[0]) <= 0.3 and abs(cmd[1]) <= 0.2 for _sc, _s, cmd in specs)
    assert {sc["name"]: cmd for sc, _s, cmd in specs}["drive"] == (0.3, 0.0)
    full = evaluate.scenario_specs(CommandSampler(1.0, 1.0))
    assert {sc["name"]: cmd for sc, _s, cmd in full}["drive"] == (0.5, 0.0)


def test_evaluate_runs_every_scenario(agent):
    result = evaluate.evaluate(evaluate.make_eval_envs(), agent, CommandSampler())
    assert set(result.scenarios) == {sc["name"] for sc in config.EVAL_SCENARIOS}
    assert all(s["total"] == len(config.EVAL_SEEDS) for s in result.scenarios.values())
    assert len(result.episodes) == len(config.EVAL_SCENARIOS) * len(config.EVAL_SEEDS)
