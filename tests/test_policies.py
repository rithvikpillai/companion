"""Multi-policy machinery: policy specs, the stand transition (the handoff
point between rise-stand and stand-drive-turn), handoff starts, per-policy
checkpoints and warm starts.

Run from the repo root:  python -m pytest tests
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # RobotModel loads scene.xml relative to the repo

import train  # noqa: E402
from classes import RobotModel, policy_spec  # noqa: E402
from globals import (ACTION_DIM, POLICIES, POLICY_ORDER, REWARD_WEIGHTS,  # noqa: E402
                     TRANSITION_HOLD_S, TRANSITION_JOINT_TOL, TRANSITION_MAX_JOINT_VEL,
                     TRANSITION_MAX_SPEED, TRANSITION_MAX_TILT_DEG,
                     TRANSITION_MAX_TILT_RATE, TRANSITION_MAX_YAW_RATE)

TOL = np.tile(TRANSITION_JOINT_TOL, 2)


# ---------------------------------------------------------------------------
# Policy specs
# ---------------------------------------------------------------------------

def test_policies_are_chained_in_order():
    assert POLICY_ORDER == ("rise-stand", "stand-drive-turn")


@pytest.mark.parametrize("name", list(POLICIES))
def test_policy_spec_fills_defaults(name):
    spec = policy_spec(name)
    assert spec["name"] == name and spec["stages"] and spec["scenarios"]
    assert set(spec["reward_weights"]) == set(REWARD_WEIGHTS)
    for term, weight in POLICIES[name].get("reward_weights", {}).items():
        assert spec["reward_weights"][term] == weight
    # Every stage gates on scenarios the policy has
    names = {sc["name"] for sc in spec["scenarios"]}
    for stage in spec["stages"]:
        assert stage["scenarios"] is None or set(stage["scenarios"]) <= names
    robot = RobotModel(policy=name)
    assert robot.episode_steps * robot.control_dt == pytest.approx(spec["episode_seconds"])
    assert robot.reward_weights == spec["reward_weights"]


def test_unknown_policy_is_rejected():
    with pytest.raises(KeyError, match="unknown policy"):
        policy_spec("walk")
    with pytest.raises(KeyError):
        RobotModel(policy="walk")


def test_policies_split_the_task():
    rise, drive = policy_spec("rise-stand"), policy_spec("stand-drive-turn")
    # rise-stand never drives; stand-drive-turn never rises
    assert all(st["types"] == {"stand": 1.0} for st in rise["stages"])
    assert all(set(st["poses"]) == {"handoff"} for st in drive["stages"])
    assert [sc["pose"] for sc in rise["scenarios"]] == ["fold"]
    assert {sc["pose"] for sc in drive["scenarios"]} == {"handoff"}
    # rise-stand is rewarded for reaching the transition
    assert rise["reward_weights"]["handoff_bonus"] > 0
    assert drive["reward_weights"]["handoff_bonus"] == 0
    assert any("transition_within" in sc for sc in rise["scenarios"])


def test_use_policy_switches_the_action_mapping():
    robot = RobotModel(policy="rise-stand")
    a = np.zeros(8)
    a[2] = 1.0                                      # left hip yaw, full action
    yaw_rise = robot.leg_targets(a)[2]
    robot.use_policy("stand-drive-turn")
    assert robot.leg_targets(a)[2] > yaw_rise       # hip yaw reaches further
    assert robot.policy_name == "stand-drive-turn"


# ---------------------------------------------------------------------------
# The stand transition
# ---------------------------------------------------------------------------

@pytest.fixture()
def standing():
    robot = RobotModel(policy="rise-stand")
    robot.reset(rng=None, pose="stand")
    return robot


def _hold(robot, seconds):
    """Advance the transition hold timer with the state frozen."""
    for _ in range(int(round(seconds / robot.control_dt))):
        robot._update_transition()


def test_stand_pose_at_rest_is_in_the_transition(standing):
    assert standing.at_stand_transition()


def test_transition_needs_to_hold(standing):
    _hold(standing, TRANSITION_HOLD_S - 2 * standing.control_dt)
    assert not standing.transition_ready and standing.transition_time is None
    _hold(standing, 2 * standing.control_dt)
    assert standing.transition_ready and standing.transition_time is not None
    first = standing.transition_time
    _hold(standing, 1.0)
    assert standing.transition_time == first          # the first time only


@pytest.mark.parametrize("perturb", [
    "speed", "yaw_rate", "tilt_rate", "joint", "joint_vel", "tilt", "not_risen",
    "slewing", "wheel_up", "body_floor"])
def test_transition_conditions(standing, perturb):
    import mujoco as mj
    d = standing.data
    if perturb == "speed":
        d.qvel[0] = 1.5 * TRANSITION_MAX_SPEED
    elif perturb == "yaw_rate":
        d.qvel[5] = 1.5 * TRANSITION_MAX_YAW_RATE
    elif perturb == "tilt_rate":
        d.qvel[4] = 1.5 * TRANSITION_MAX_TILT_RATE
    elif perturb == "joint":
        d.qpos[standing.leg_qpos[3]] += 1.5 * TRANSITION_JOINT_TOL[3]
    elif perturb == "joint_vel":
        d.qvel[standing.leg_dof[2]] = 1.5 * TRANSITION_MAX_JOINT_VEL
    elif perturb == "tilt":
        a = math.radians(1.5 * TRANSITION_MAX_TILT_DEG)
        d.qpos[3:7] = [math.cos(a / 2), 0.0, math.sin(a / 2), 0.0]
    elif perturb == "not_risen":
        standing.risen = False
    elif perturb == "slewing":
        standing._slewing = True
    elif perturb == "wheel_up":
        standing._wheel_air[0] = 1.0
    elif perturb == "body_floor":
        standing._body_floor = True
    mj.mj_forward(standing.model, d)
    assert not standing.at_stand_transition()
    # ... and leaving it resets the hold timer
    standing._transition_held = TRANSITION_HOLD_S / 2
    standing._update_transition()
    assert standing._transition_held == 0.0


def test_handoff_bonus_fires_once_and_only_after_a_rise(standing):
    zero = np.zeros(ACTION_DIM)
    _hold(standing, TRANSITION_HOLD_S)               # a stand start reaching it
    assert standing._just_transitioned
    _, terms = standing.step_reward(zero, zero)
    assert terms.get("handoff_bonus", 0.0) == 0.0    # not earned without rising
    standing.reset(rng=None, pose="stand")
    standing.rise_time = 1.2                         # pretend it rose from the fold
    _hold(standing, TRANSITION_HOLD_S)
    _, terms = standing.step_reward(zero, zero)
    assert terms["handoff_bonus"] == pytest.approx(standing.reward_weights["handoff_bonus"])
    _hold(standing, standing.control_dt)
    _, terms = standing.step_reward(zero, zero)
    assert terms.get("handoff_bonus", 0.0) == 0.0    # once


def test_stand_pose_term_is_a_bounded_reward(standing):
    import mujoco as mj
    from globals import STAND_POSE_KERNEL
    zero = np.zeros(ACTION_DIM)
    assert standing._reward_term("stand_pose", zero, zero) == pytest.approx(1.0)
    values = []
    for k in (1.0, 2.0, 3.0, 10.0):      # k x the transition's joint tolerances
        standing.data.qpos[standing.leg_qpos] = standing.poses["stand"] + k * TOL
        mj.mj_forward(standing.model, standing.data)
        values.append(standing._reward_term("stand_pose", zero, zero))
    assert values[0] == pytest.approx(math.exp(-1.0 / STAND_POSE_KERNEL))
    assert values == sorted(values, reverse=True) and 0.0 <= values[-1] < 1e-6
    # Positive in every policy, so it can never swamp the >= 0 clip of the rate terms
    for name in POLICIES:
        assert policy_spec(name)["reward_weights"]["stand_pose"] > 0


def test_apply_action_tracks_the_transition(standing):
    standing.apply_action(standing.start_action)
    assert standing._transition_held == pytest.approx(standing.control_dt)


# ---------------------------------------------------------------------------
# Handoff starts: anywhere in the stand transition
# ---------------------------------------------------------------------------

def test_handoff_starts_sample_the_whole_transition():
    from globals import EVAL_JOINT_NOISE, EVAL_VEL_NOISE
    robot = RobotModel(policy="stand-drive-turn")
    rng = np.random.default_rng(0)
    offsets, speeds, tilts = [], [], []
    for _ in range(100):
        robot.reset(rng, joint_noise=EVAL_JOINT_NOISE, vel_noise=EVAL_VEL_NOISE,
                    pose="handoff")
        d = robot.data
        assert robot.risen and robot.reset_pose == "handoff"
        assert robot.cmds_on and robot.rise_time is None
        assert robot.at_stand_transition(), "a handoff start must be in the transition"
        off = d.qpos[robot.leg_qpos] - robot.poses["stand"]
        assert np.all(np.abs(off) <= TOL + 1e-12)
        offsets.append(off)
        speeds.append(np.linalg.norm(d.qvel[0:2]))
        tilts.append(robot.tilt_deg())
        np.testing.assert_allclose(robot.leg_targets(robot.start_action[:8]),
                                   d.qpos[robot.leg_qpos], atol=1e-9)
    offsets = np.abs(np.array(offsets))
    # The samples reach out toward the edges, not just the middle
    assert np.all(offsets.max(axis=0) > 0.8 * TOL)
    assert max(speeds) > 0.8 * TRANSITION_MAX_SPEED
    assert max(tilts) > 0.8 * TRANSITION_MAX_TILT_DEG


def test_handoff_without_rng_is_the_stand():
    robot = RobotModel(policy="stand-drive-turn")
    robot.reset(rng=None, pose="handoff")
    np.testing.assert_allclose(robot.data.qpos[robot.leg_qpos], robot.poses["stand"])
    assert robot.risen


# ---------------------------------------------------------------------------
# Per-policy checkpoints and warm starts
# ---------------------------------------------------------------------------

def test_checkpoints_name_their_policy(tmp_path):
    from functions import IncompatibleCheckpoint, checkpoint_policy, load_checkpoint
    torch.manual_seed(0)
    path = str(tmp_path / "rs.pt")
    train.Agent.create("rise-stand").save(path, {"iteration": 0})
    _, _, extras = load_checkpoint(path)
    assert checkpoint_policy(extras) == "rise-stand"
    load_checkpoint(path, "rise-stand")
    with pytest.raises(IncompatibleCheckpoint, match="'rise-stand' checkpoint"):
        load_checkpoint(path, "stand-drive-turn")
    # ... but it can warm start the other policy
    load_checkpoint(path, "stand-drive-turn", warm_start=True)
    data = torch.load(path, weights_only=True)
    del data["fingerprint"]["policy"]
    torch.save(data, path)
    with pytest.raises(IncompatibleCheckpoint, match="single-policy"):
        load_checkpoint(path)


def test_warm_start_rescales_the_leg_actions(tmp_path):
    torch.manual_seed(0)
    path = str(tmp_path / "rs.pt")
    src = train.Agent.create("rise-stand")
    src.save(path, {"iteration": 5, "curriculum": {"stage": 1, "v_max": 0.0,
                                                   "vy_max": 0.0, "w_max": 0.0}})
    dst = train.Agent.create("stand-drive-turn", init_path=path)
    assert dst.policy_name == "stand-drive-turn"
    assert dst.metadata == {}             # fresh curriculum, not the source's
    rise, drive = RobotModel(policy="rise-stand"), RobotModel(policy="stand-drive-turn")
    x = torch.randn(32, 43) * 0.05
    with torch.no_grad():
        mu_src, mu_dst = src.policy(x), dst.policy(x)
    # Same leg targets for small actions (tanh ~ linear); wheels unchanged
    t_src = rise.action_scale * mu_src[:, :8].numpy()
    t_dst = drive.action_scale * mu_dst[:, :8].numpy()
    np.testing.assert_allclose(t_dst, t_src, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(mu_dst[:, 8:], mu_src[:, 8:])
    # The critic and normalizer come along; optimizers start fresh
    for p, q in zip(src.value_net.parameters(), dst.value_net.parameters()):
        torch.testing.assert_close(p, q)
    np.testing.assert_allclose(dst.norm.mean, src.norm.mean)
    assert not dst.policy_opt.state


def test_resume_needs_the_same_policy(tmp_path):
    from functions import IncompatibleCheckpoint
    path = str(tmp_path / "rs.pt")
    train.Agent.create("rise-stand").save(path, {"iteration": 0})
    with pytest.raises(IncompatibleCheckpoint):
        train.Agent.create("stand-drive-turn", checkpoint_path=path)
    with pytest.raises(ValueError):
        train.Agent.create("rise-stand", checkpoint_path=path, init_path=path)


def test_run_folders_are_per_policy(tmp_path):
    from functions import RunLogger
    a = RunLogger.create("rise-stand", root=str(tmp_path))
    b = RunLogger.create("stand-drive-turn", root=str(tmp_path))
    assert os.path.dirname(a.run_dir) == str(tmp_path / "rise-stand")
    assert os.path.dirname(b.run_dir) == str(tmp_path / "stand-drive-turn")


def test_collector_starts_from_the_start_action():
    torch.manual_seed(0)
    agent = train.Agent.create("rise-stand")
    col = train.make_collector(agent, np.random.default_rng(0), n_envs=2)
    for robot in col.robots:
        assert robot.policy_name == "rise-stand"
        robot.reset_pose_probs = {"fold": 1.0}
    for i in range(col.n_envs):
        col._start_episode(i)
        np.testing.assert_allclose(col.prev_action[i], col.robots[i].start_action)
        assert np.any(col.prev_action[i] != 0)   # the fold is not the stand
