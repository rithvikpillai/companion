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
    stats = train.ppo_update(batch, agent)
    assert np.isfinite(stats.policy_loss) and np.isfinite(stats.value_loss)
    assert any(not torch.equal(b, p) for b, p in zip(before, agent.policy.parameters()))


def test_fresh_normalizer_is_seeded_and_clipped():
    """The very first batch must not be divided by the initial std (~1e-6)."""
    from globals import OBS_CLIP
    torch.manual_seed(0)
    fresh = train.Agent.create()
    col = train.make_collector(fresh, np.random.default_rng(5), n_envs=4)
    batch = col.collect(n_steps=16)
    assert float(batch.obs.abs().max()) <= OBS_CLIP
    assert float(batch.next_obs.abs().max()) <= OBS_CLIP


def test_rate_reward_is_never_negative(robot):
    """ONLY_POSITIVE_REWARDS: the rate terms never make being alive cost
    reward, even when flailing. Step-free terms (potential differences) are
    added after the clip, and the logged terms always add up to the total."""
    from globals import STEP_FREE_TERMS
    rng = np.random.default_rng(6)
    robot.reset(rng, pose="stand")
    prev = np.zeros(ACTION_DIM)
    for _ in range(50):
        a = rng.uniform(-1, 1, ACTION_DIM)
        robot.apply_action(a, rng)
        total, terms = robot.step_reward(a, prev)
        step_free = sum(v for n, v in terms.items() if n in STEP_FREE_TERMS)
        assert total - step_free >= -1e-12
        assert total == pytest.approx(sum(terms.values()))
        prev = a
        if robot.terminated():
            break


def test_step_free_terms_ignore_control_rate(robot):
    """A potential-difference term is not scaled by control_dt."""
    robot.reset(rng=None, pose="stand")
    robot.apply_action(np.zeros(ACTION_DIM))
    _, terms = robot.step_reward(np.zeros(ACTION_DIM), np.zeros(ACTION_DIM))
    from globals import REWARD_WEIGHTS
    expected = REWARD_WEIGHTS["com_support"] * robot._reward_term(
        "com_support", np.zeros(ACTION_DIM), np.zeros(ACTION_DIM))
    assert terms["com_support"] == pytest.approx(expected)


def test_fingerprint_tracks_stand_pose(monkeypatch):
    """The residual action is relative to STAND_POSE, so changing it must
    invalidate old checkpoints."""
    import importlib
    import functions
    import globals as g
    before = functions.model_fingerprint("rise-stand")["action_mapping"]
    monkeypatch.setattr(g, "STAND_POSE", (-0.4, 0.0, 0.0, 1.0))
    try:
        importlib.reload(functions)
        assert functions.model_fingerprint("rise-stand")["action_mapping"] != before
    finally:
        monkeypatch.undo()
        importlib.reload(functions)


# ---------------------------------------------------------------------------
# Commands, heading frame, rise reward terms, checkpoint fingerprint
# ---------------------------------------------------------------------------

def test_command_sampler_types_and_ranges():
    from classes import CommandSampler
    from globals import CMD_TYPE_PROBS
    s = CommandSampler(v_max=0.5, w_max=0.4, vy_max=0.3)
    rng = np.random.default_rng(0)
    cmds = np.array([s.sample(rng) for _ in range(20000)])
    assert np.all(np.abs(cmds) <= [0.5, 0.3, 0.4])
    nz = cmds != 0
    assert np.mean(~nz.any(axis=1)) == pytest.approx(CMD_TYPE_PROBS["stand"], abs=0.02)
    for kind, axis in (("straight", 0), ("lateral", 1), ("turn", 2)):
        only = nz[:, axis] & (nz.sum(axis=1) == 1)
        assert np.mean(only) == pytest.approx(CMD_TYPE_PROBS[kind], abs=0.02)
    assert np.mean(nz.all(axis=1)) == pytest.approx(CMD_TYPE_PROBS["combined"], abs=0.02)


@pytest.fixture()
def robot():
    from classes import RobotModel
    return RobotModel()


def test_command_zero_until_risen_then_sampled(robot):
    rng = np.random.default_rng(3)
    robot.command_sampler.types = ["straight"]
    robot.command_sampler.probs = [1.0]
    robot.reset(rng, pose="stand")
    robot.risen = False          # pretend it started folded
    robot.cmd[:] = 0.0
    hold = np.r_[robot.leg_action_for_pose(robot.poses["stand"]), 0.0, 0.0]
    robot.cmds_on, robot.cmd_start_time = False, None
    while not robot.cmds_on:
        assert not np.any(robot.cmd)
        assert not np.any(robot.observe(np.zeros(ACTION_DIM))[:3])  # command block
        robot.apply_action(hold, rng)
    from globals import CMD_SETTLE_S
    assert robot.cmd_start_time >= robot.rise_time + CMD_SETTLE_S - 1e-6  # settled first
    assert robot.cmd[0] != 0.0 and robot.cmd[1] == 0.0 and robot.cmd[2] == 0.0


def test_command_resamples_after_interval(robot):
    from globals import CMD_RESAMPLE_SECONDS
    rng = np.random.default_rng(4)
    robot.reset(rng, pose="stand")
    first, t_next = robot.cmd.copy(), robot.next_cmd_time
    assert t_next == pytest.approx(CMD_RESAMPLE_SECONDS)
    robot.time = t_next          # jump the clock to the resample time
    robot.apply_action(np.r_[robot.leg_action_for_pose(robot.poses["stand"]), 0, 0], rng)
    assert robot.next_cmd_time > t_next


def test_fixed_command_overrides_sampling(robot):
    robot.fixed_cmd = (0.5, -0.2)
    robot.reset(np.random.default_rng(0), pose="stand")
    np.testing.assert_allclose(robot.cmd, [0.5, -0.2])


def test_heading_frame_velocity(robot):
    import mujoco as mj
    robot.reset(rng=None, pose="stand")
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


def test_rise_terms(robot, monkeypatch):
    import classes
    assert classes.REWARD_WEIGHTS["rise_progress"] > 0 and classes.REWARD_WEIGHTS["rise_bonus"] > 0
    assert classes.REWARD_PHASES["rise_progress"] == "rising"
    robot.reset(rng=None, pose="stand")
    robot.risen = False
    hold = np.r_[robot.leg_action_for_pose(robot.poses["stand"]), 0.0, 0.0]
    bonuses, progress, h0 = 0, 0.0, float(robot.data.qpos[2])
    w = classes.REWARD_WEIGHTS["rise_progress"]
    while robot.time < 1.0:
        robot.apply_action(hold)
        _, terms = robot.step_reward(hold, hold)
        if not robot.risen:        # the step it rises on isn't "rising" any more
            h_last = float(robot.data.qpos[2])
        progress += terms.get("rise_progress", 0.0)
        bonuses += terms.get("rise_bonus", 0.0) > 0
        if robot.risen:
            assert "rise_progress" not in terms  # only before rising
    assert robot.risen and bonuses == 1
    # Without fast moves, the steps sum to the net height gained while rising,
    # counting height only up to the target
    ht = robot.target_height
    assert progress == pytest.approx(w * (min(h_last, ht) - min(h0, ht)) / ht, abs=1e-6)


def test_failed_rise_refunds_the_rise_progress(robot):
    """Gaining height and then tipping over before rising keeps nothing."""
    robot.reset(rng=None, pose="fold")
    robot._h_prev = float(robot.data.qpos[2]) - 0.003   # pretend it just rose 3 mm
    _, terms = robot.step_reward(np.zeros(ACTION_DIM), np.zeros(ACTION_DIM))
    gained = terms["rise_progress"]
    assert gained > 0 and "rise_refund" not in terms
    robot.data.qpos[3:7] = [np.cos(0.7), np.sin(0.7), 0.0, 0.0]   # ~80 deg roll
    import mujoco
    mujoco.mj_forward(robot.model, robot.data)
    robot._h_prev = float(robot.data.qpos[2])
    total, terms = robot.step_reward(np.zeros(ACTION_DIM), np.zeros(ACTION_DIM))
    assert robot.terminated()
    assert terms["rise_refund"] == pytest.approx(-(gained + terms.get("rise_progress", 0.0)))
    assert robot._rise_gain == 0.0


def test_checkpoint_fingerprint_roundtrip_and_rejection(tmp_path, agent):
    import torch as _torch
    from functions import IncompatibleCheckpoint, load_checkpoint
    path = str(tmp_path / "ok.pt")
    agent.save(path, {"iteration": 0})
    policy, norm, extras = load_checkpoint(path)
    assert "fingerprint" in extras
    data = _torch.load(path, weights_only=True)
    data["fingerprint"]["scene_sha256"] = "0" * 16
    bad = str(tmp_path / "bad.pt")
    _torch.save(data, bad)
    with pytest.raises(IncompatibleCheckpoint, match="scene_sha256"):
        load_checkpoint(bad)
    del data["fingerprint"]
    _torch.save(data, bad)
    with pytest.raises(IncompatibleCheckpoint, match="no model fingerprint"):
        load_checkpoint(bad)


# ---------------------------------------------------------------------------
# Evaluation scenarios (step 5)
# ---------------------------------------------------------------------------

def test_settle_times():
    times = [0.1 * i for i in range(1, 31)]
    speeds = [1.0 if 1.0 < t < 1.75 else 0.05 for t in times]
    out = train._settle_times([1.0, 2.5], times, speeds, threshold=0.1)
    assert out[0] == pytest.approx(0.8, abs=1e-9)   # first t > 1.0 with speed < 0.1
    assert out[1] == pytest.approx(0.1, abs=1e-9)
    assert train._settle_times([5.0], times, speeds, 0.1) == [float("inf")]


def _ep(**kw):
    base = dict(ret=0.0, steps=1, survived=10.0, terminated=False,
                max_tilt=1.0, max_drift=0.0)
    base.update(kw)
    return train.EpisodeStats(**base)


def test_scenario_pass_rules():
    sc = {"rise_within": 3.0, "max_v_err": 0.1, "settle_within": 2.0}

    def ok(ep):
        return train.scenario_passed(sc, ep, 10.0)

    assert ok(_ep(rise_time=2.0, mean_v_err=0.05, settle_times=[1.0]))
    assert not ok(_ep(rise_time=None, mean_v_err=0.05))
    assert not ok(_ep(rise_time=4.0, mean_v_err=0.05))
    assert not ok(_ep(rise_time=2.0, mean_v_err=float("nan")))
    assert not ok(_ep(rise_time=2.0, mean_v_err=0.05, settle_times=[float("inf")]))
    assert not train.scenario_passed({}, _ep(terminated=True), 10.0)
    assert not train.scenario_passed({}, _ep(survived=9.0), 10.0)     # must last the episode
    handoff = {"transition_within": 5.0}
    assert train.scenario_passed(handoff, _ep(transition_time=4.0), 10.0)
    assert not train.scenario_passed(handoff, _ep(transition_time=None), 10.0)
    assert not train.scenario_passed(handoff, _ep(transition_time=6.0), 10.0)


def test_scenario_targets_capped_at_curriculum():
    from classes import CommandSampler, PushSchedule, policy_spec
    from globals import CMD_V_MAX_LIMIT, CMD_VY_MAX_LIMIT, CMD_W_MAX_LIMIT
    spec = policy_spec("stand-drive-turn")
    specs = train.scenario_specs("stand-drive-turn", CommandSampler(0.3, 0.2, 0.1),
                                 PushSchedule(0.4))
    assert len(specs) == len(spec["scenarios"]) * len(spec["eval_seeds"])
    for sc, _seed, cmd, push in specs:
        assert np.all(np.abs(cmd) <= [0.3, 0.1, 0.2]) and push <= 0.4
        assert sc["pose"] == "handoff"     # from anywhere in the stand transition
    by_name = {sc["name"]: (cmd, push) for sc, _s, cmd, push in specs}
    assert by_name["drive"][0] == (0.3, 0.0, 0.0)
    assert by_name["strafe"][0] == (0.0, 0.1, 0.0)
    assert by_name["omni"][0] == (0.3, 0.1, 0.2)
    full = train.scenario_specs(
        "stand-drive-turn",
        CommandSampler(CMD_V_MAX_LIMIT, CMD_W_MAX_LIMIT, CMD_VY_MAX_LIMIT), PushSchedule(2.5))
    full = {sc["name"]: cmd for sc, _s, cmd, _p in full}
    assert full["drive"] == (CMD_V_MAX_LIMIT, 0.0, 0.0)
    assert full["omni"] == (CMD_V_MAX_LIMIT, CMD_VY_MAX_LIMIT, CMD_W_MAX_LIMIT)
    rise = train.scenario_specs("rise-stand", CommandSampler(), PushSchedule())
    assert {sc["name"] for sc, *_ in rise} == {"rise"}
    assert len(rise) == len(policy_spec("rise-stand")["eval_seeds"])
    assert all(cmd == (0.0, 0.0, 0.0) and sc["pose"] == "fold" for sc, _s, cmd, _p in rise)


@pytest.mark.parametrize("policy", ["rise-stand", "stand-drive-turn"])
def test_evaluate_runs_every_scenario(policy):
    from classes import CommandSampler, PushSchedule, policy_spec
    spec = policy_spec(policy)
    torch.manual_seed(0)
    agent = train.Agent.create(policy)
    result = train.evaluate(train.make_eval_robots(policy), agent,
                            CommandSampler(), PushSchedule())
    assert set(result.scenarios) == {sc["name"] for sc in spec["scenarios"]}
    assert all(s["total"] == len(spec["eval_seeds"]) for s in result.scenarios.values())
    assert len(result.episodes) == len(spec["scenarios"]) * len(spec["eval_seeds"])
    folds = [ep for ep in result.episodes if ep.pose == "fold"]
    assert {ep.scenario for ep in folds} == ({"rise"} if policy == "rise-stand" else set())


# ---------------------------------------------------------------------------
# Staged curricula, one per policy
# ---------------------------------------------------------------------------

def _stage_names(policy):
    from classes import policy_spec
    return [s["name"] for s in policy_spec(policy)["stages"]]


def _advance(cur, name):
    from globals import CMD_STAGE_STREAK
    for _ in range(CMD_STAGE_STREAK - 1):
        cur.update(True)
    assert cur.update(True).startswith("advanced") and cur.name == name


def test_rise_stand_curriculum_walks_its_stages():
    from classes import CommandSampler, PushSchedule, RobotModel
    robots = [RobotModel(policy="rise-stand")]
    s, pushes = CommandSampler(), PushSchedule()
    rise = train.RiseCurriculum(robots)
    cur = train.CommandCurriculum(s, "rise-stand", robots=robots, rise=rise,
                                  push=train.PushCurriculum(pushes, robots))
    assert _stage_names("rise-stand") == ["rise", "hold"]
    rng = np.random.default_rng(0)
    # Rise: zero commands, mostly mid starts; waits for the rise depth
    assert cur.name == "rise" and not np.any([s.sample(rng) for _ in range(50)])
    assert "mid" in robots[0].reset_pose_probs and not robots[0].pushes_enabled
    assert cur.scenarios == ("rise",)
    for _ in range(5):
        assert cur.update(True) == "" and cur.name == "rise"
    assert not cur.complete
    robots[0].rise_depth = 1.0
    _advance(cur, "hold")
    assert cur.is_last and cur.complete
    assert not np.any([s.sample(rng) for _ in range(50)])   # never a command
    assert cur.update(True) == "" and cur.name == "hold"     # nowhere further
    assert cur.state()["rise_depth"] == 1.0
    assert robots[0].reward_scale["joint_acc"] == pytest.approx(0.36)


def test_stand_drive_turn_curriculum_walks_its_stages():
    from classes import CommandSampler, PushSchedule, RobotModel
    from globals import (CMD_STEPS, CMD_V_MAX_LIMIT, CMD_V_MAX_START, CMD_VY_MAX_LIMIT,
                         CMD_VY_MAX_START, CMD_W_MAX_LIMIT, CMD_W_MAX_START)
    robots = [RobotModel(policy="stand-drive-turn")]
    s, pushes = CommandSampler(), PushSchedule()
    push = train.PushCurriculum(pushes, robots)
    cur = train.CommandCurriculum(s, "stand-drive-turn", robots=robots, push=push)
    assert _stage_names("stand-drive-turn") == ["stand", "drive", "lateral", "turn"]
    rng = np.random.default_rng(0)
    # Stand: zero commands, handoff starts only (no rising at all)
    assert cur.name == "stand" and not np.any([s.sample(rng) for _ in range(50)])
    assert robots[0].reset_pose_probs == {"handoff": 1.0}
    _advance(cur, "drive")
    # Drive: v starts at its start range, vy and w stay 0
    assert s.v_max == pytest.approx(CMD_V_MAX_START) and s.vy_max == 0.0 and s.w_max == 0.0
    cmds = np.array([s.sample(rng) for _ in range(200)])
    assert np.all(cmds[:, 1:] == 0.0) and np.any(cmds[:, 0] != 0.0)
    widened = 0
    while not cur.at_stage_limit():
        assert cur.update(True) == "widened"
        widened += 1
    assert s.v_max == pytest.approx(CMD_V_MAX_LIMIT)
    assert widened == int(np.ceil((CMD_V_MAX_LIMIT - CMD_V_MAX_START) / CMD_STEPS["v"]))
    _advance(cur, "lateral")
    # Lateral: v stays at its limit, vy starts
    assert s.v_max == pytest.approx(CMD_V_MAX_LIMIT) and s.vy_max == pytest.approx(CMD_VY_MAX_START)
    cmds = np.array([s.sample(rng) for _ in range(200)])
    assert np.any(cmds[:, 1] != 0.0) and np.all(cmds[:, 2] == 0.0)
    while not cur.at_stage_limit():
        cur.update(True)
    _advance(cur, "turn")
    assert s.vy_max == pytest.approx(CMD_VY_MAX_LIMIT) and s.w_max == pytest.approx(CMD_W_MAX_START)
    assert set(cur.scenarios) == {"stand", "drive", "strafe", "turn", "drive_turn", "omni"}
    assert not cur.complete
    while not cur.at_stage_limit():
        cur.update(True)
    assert cur.complete and cur.is_last and not push.enabled
    assert s.w_max == pytest.approx(CMD_W_MAX_LIMIT)
    assert cur.update(True) == "" and cur.name == "turn"     # nowhere further
    assert robots[0].reward_scale["joint_acc"] == pytest.approx(1.0)


def test_command_curriculum_needs_consecutive_passes_at_the_limit():
    from classes import CommandSampler
    cur = train.CommandCurriculum(CommandSampler(), "stand-drive-turn", stage=0)   # stand
    cur.update(True)
    cur.update(False)            # breaks the streak
    cur.update(True)
    assert cur.name == "stand"
    cur.update(True)
    assert cur.name == "drive"


def test_command_curriculum_narrows_after_failures_not_below_start():
    from classes import CommandSampler
    from globals import CMD_NARROW_AFTER, CMD_STEPS, CMD_V_MAX_START
    s = CommandSampler()
    cur = train.CommandCurriculum(s, "stand-drive-turn", stage=1)   # drive
    step = CMD_STEPS["v"]
    cur.update(True)
    cur.update(True)
    assert s.v_max == pytest.approx(CMD_V_MAX_START + 2 * step)
    for _ in range(CMD_NARROW_AFTER - 1):
        assert cur.update(False) == ""
    assert cur.update(False) == "narrowed"
    assert s.v_max == pytest.approx(CMD_V_MAX_START + step)
    for _ in range(6):
        cur.update(False)
    assert s.v_max == pytest.approx(CMD_V_MAX_START)
    assert cur.name == "drive"   # never demoted to an earlier stage
    stand = train.CommandCurriculum(CommandSampler(), "stand-drive-turn", stage=0)
    assert stand.update(False) == "" and stand.update(False) == ""


def test_command_curriculum_state_roundtrip():
    from classes import CommandSampler
    a = train.CommandCurriculum(CommandSampler(), "stand-drive-turn", stage=1)
    a.update(True)
    b = train.CommandCurriculum(CommandSampler(), "stand-drive-turn")
    b.restore(a.state())
    assert b.state() == a.state() and b.name == "drive"
    assert b.sampler.types == a.sampler.types and b.sampler.probs == a.sampler.probs


def test_evaluation_runs_only_the_stage_scenarios():
    from classes import CommandSampler, PushSchedule, policy_spec
    torch.manual_seed(0)
    agent = train.Agent.create("stand-drive-turn")
    seeds = policy_spec("stand-drive-turn")["eval_seeds"]
    specs = train.scenario_specs("stand-drive-turn", CommandSampler(), PushSchedule(),
                                 names=("stand",))
    assert {sc["name"] for sc, *_ in specs} == {"stand"} and len(specs) == len(seeds)
    cur = train.CommandCurriculum(CommandSampler(), "stand-drive-turn", stage=1)
    robots = train.make_eval_robots("stand-drive-turn")
    result = train.evaluate(robots, agent, cur.sampler, PushSchedule(), names=cur.eval_names)
    assert set(result.scenarios) == {"stand", "drive"} == set(cur.scenarios)
    with pytest.raises(ValueError):
        train.evaluate(robots, agent, cur.sampler, PushSchedule(), names=("nope",))
    with pytest.raises(ValueError):      # a scenario of another policy
        train.evaluate(robots, agent, cur.sampler, PushSchedule(), names=("rise",))


def test_commands_use_a_fixed_scale_not_running_stats():
    """In the stand stage commands are always 0; a running std would collapse
    and clip the first drive commands to +/-5. They use a fixed scale of 1,
    because observe() already encodes them with symlog."""
    from classes import RobotModel, RunningNorm
    from globals import CMD_OBS_SYMLOG, CMD_V_MAX_LIMIT, OBS_CLIP
    norm = RunningNorm()
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, OBS_DIM))
    x[:, 0:3] = 0.0                       # stand stage: zero commands only
    norm.update_batch(x)
    probe = x[0].copy()
    probe[0:3] = [0.3, 0.2, -0.5]
    out = norm.normalize(probe)
    np.testing.assert_allclose(out[0:3], [0.3, 0.2, -0.5])
    robot = RobotModel()
    robot.cmd = np.array([0.3, 0.0, -CMD_V_MAX_LIMIT])
    np.testing.assert_allclose(robot.observe(np.zeros(ACTION_DIM))[0:3],
                               [np.log1p(0.3 / CMD_OBS_SYMLOG), 0.0,
                                -np.log1p(CMD_V_MAX_LIMIT / CMD_OBS_SYMLOG)])
    assert np.all(np.abs(out) <= OBS_CLIP)
    np.testing.assert_allclose(norm.center[0:2], 0.0)
    # Other blocks still use the running statistics
    np.testing.assert_allclose(norm.center[2:], norm.mean[2:])
