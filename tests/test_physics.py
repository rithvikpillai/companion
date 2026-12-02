"""Actuation, decimation and rise detection (RobotModel in classes.py).

Run from the repo root:  python -m pytest tests
"""
import os
import sys

import mujoco as mj
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from classes import RobotModel  # noqa: E402
from globals import (  # noqa: E402
    ACTION_DIM, DECIMATION, LEG_JOINTS, RISE_LIFTOFF_HOLD, RISE_TIMEOUT, WHEEL_JOINTS)

N_LEG = len(LEG_JOINTS)


@pytest.fixture()
def robot():
    return RobotModel(os.path.join(ROOT, "scene.xml"))


def test_each_joint_has_its_own_actuator(robot):
    m = robot.model
    acts = list(robot.leg_act) + list(robot.wheel_act)
    assert len(set(acts)) == len(LEG_JOINTS) + len(WHEEL_JOINTS) == m.nu
    for act, name in zip(acts, LEG_JOINTS + WHEEL_JOINTS):
        jid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, name)
        assert m.actuator_trnid[act, 0] == jid


@pytest.mark.parametrize("a", [-1.0, 1.0])
def test_full_wheel_action_gives_actuator_limit(robot, a):
    robot.reset(rng=None, pose="stand")
    action = np.zeros(ACTION_DIM)
    action[N_LEG:] = a
    robot.apply_action(action)
    lo, hi = robot.model.actuator_ctrlrange[robot.wheel_act].T
    np.testing.assert_allclose(robot.data.ctrl[robot.wheel_act], hi if a > 0 else lo)


def test_leg_torque_respects_actuator_limit(robot):
    robot.reset(rng=None, pose="stand")
    action = np.zeros(ACTION_DIM)
    action[:N_LEG] = 1.0  # far from the current pose -> PD saturates
    robot.apply_action(action)
    assert np.all(np.abs(robot.data.ctrl[robot.leg_act]) <= robot.leg_tau_max + 1e-12)


def test_policy_step_is_decimation_physics_steps(robot):
    robot.reset(rng=None, pose="stand")
    before = robot.total_steps
    robot.apply_action(np.zeros(ACTION_DIM))
    assert robot.total_steps - before == DECIMATION
    assert robot.time == pytest.approx(DECIMATION * robot.dt)
    assert robot.control_dt == pytest.approx(DECIMATION * robot.dt)


def test_contact_on_any_substep_counts(robot, monkeypatch):
    """A leg/floor contact seen on one substep only must still terminate."""
    robot.reset(rng=None, pose="stand")
    calls = {"n": 0}
    original = robot._scan_contacts

    def scan_with_blip():
        original()
        calls["n"] += 1
        if calls["n"] == 2:  # second of the DECIMATION substeps
            robot._leg_floor = True

    monkeypatch.setattr(robot, "_scan_contacts", scan_with_blip)
    robot.apply_action(np.r_[robot.leg_action_for_pose(robot.poses["stand"]), 0.0, 0.0])
    assert robot._leg_floor_any and robot.terminated()


def _reach(robot, q):
    """Widen the robot's action scale so joint angles q are reachable."""
    robot.action_scale = np.maximum(robot.action_scale, np.abs(q - robot.poses["stand"]))


def test_straight_legs_from_fold_never_count_as_risen(robot):
    """Straightening the legs flings the body up; that must not count."""
    robot.reset(rng=None, pose="fold")
    straight = np.zeros(N_LEG)
    _reach(robot, straight)
    action = np.r_[robot.leg_action_for_pose(straight), 0.0, 0.0]
    while not robot.terminated():
        robot.apply_action(action)
        assert not robot.risen
    # Ends unrisen: tipped over (a crash) or at the rise timeout
    assert robot.time <= RISE_TIMEOUT + robot.control_dt


def test_standing_upright_counts_as_risen_after_hold(robot):
    """Upright on both wheels at stand height: risen after RISE_LIFTOFF_HOLD."""
    robot.reset(rng=None, pose="stand")
    robot.risen = False  # pretend this episode started folded
    action = np.r_[robot.leg_action_for_pose(robot.poses["stand"]), 0.0, 0.0]
    while not robot.risen and robot.time < 1.0:
        robot.apply_action(action)
    assert robot.risen
    # ~0.02 s to settle the 2 mm start clearance onto the wheels, then the hold
    assert RISE_LIFTOFF_HOLD <= robot.rise_time <= RISE_LIFTOFF_HOLD + 0.05


# ---------------------------------------------------------------------------
# Pushes, harder starts, stepping metric (step 4)
# ---------------------------------------------------------------------------

def _hold(robot, pose="stand"):
    _reach(robot, robot.poses[pose])
    return np.r_[robot.leg_action_for_pose(robot.poses[pose]), 0.0, 0.0]


def test_no_pushes_before_rising(robot):
    rng = np.random.default_rng(0)
    robot.reset(rng, pose="fold")
    while not robot.terminated():
        robot.apply_action(_hold(robot, "fold"), rng)
    assert not robot.risen and robot.push_times == []


def test_random_push_intervals_and_strength(robot, monkeypatch):
    from globals import PUSH_INTERVAL_RANGE
    robot.pushes_enabled = True
    rng = np.random.default_rng(1)
    robot.push_schedule.max_vel = 0.4
    robot.reset(rng, pose="stand")
    robot.data.qvel[:] = 0.0
    lo, hi = PUSH_INTERVAL_RANGE
    while len(robot.push_times) < 4:
        v_before = robot.data.qvel[0:2].copy()
        n = len(robot.push_times)
        robot.time += robot.control_dt  # advance the clock only (no physics)
        robot._apply_pushes(rng)
        if len(robot.push_times) > n:
            assert np.linalg.norm(robot.data.qvel[0:2] - v_before) <= 0.4 + 1e-9
    gaps = np.diff(robot.push_times)
    assert np.all(gaps >= lo - robot.control_dt) and np.all(gaps <= hi + robot.control_dt)


def test_fixed_pushes_fire_on_schedule(robot):
    robot.fixed_pushes = [(0.1, 1.0), (0.3, 1.0)]
    robot.reset(rng=None, pose="stand")
    while robot.time < 0.5:
        robot.apply_action(_hold(robot))
    assert len(robot.push_times) == 2
    assert robot.push_times[0] == pytest.approx(0.1, abs=robot.control_dt)
    assert robot.push_times[1] == pytest.approx(0.3, abs=robot.control_dt)


def test_mid_pose_and_hard_start_tilt(robot):
    rng = np.random.default_rng(2)
    robot.hard_starts = True
    tilts = []
    for _ in range(30):
        robot.reset(rng, pose="mid")
        assert not robot.risen
        assert robot._lowest_point() == pytest.approx(0.002, abs=1e-6)
        tilts.append(robot.tilt_deg())
    assert max(tilts) > 0.5 and max(tilts) <= 5.0 + 1e-6


def test_stepping_metric_counts_a_lift(robot):
    from globals import STEP_MIN_AIR_TIME
    robot.reset(rng=None, pose="stand")
    seq = [1.0] * 5 + [0.0] * int(round(STEP_MIN_AIR_TIME / robot.dt) + 2) + [1.0] * 5
    seq_short = [0.0] * 3 + [1.0] * 3            # too short to count
    for f in seq + seq_short:
        robot._wheel_forces = np.array([f, 1.0])
        robot._track_wheel_air()
    assert robot.step_events == 1
    assert robot.air_time >= STEP_MIN_AIR_TIME
