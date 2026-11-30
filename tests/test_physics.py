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
    DECIMATION, LEG_JOINTS, RISE_LIFTOFF_HOLD, RISE_TIMEOUT, WHEEL_JOINTS)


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
    action = np.zeros(8)
    action[6:] = a
    robot.apply_action(action)
    lo, hi = robot.model.actuator_ctrlrange[robot.wheel_act].T
    np.testing.assert_allclose(robot.data.ctrl[robot.wheel_act], hi if a > 0 else lo)


def test_leg_torque_respects_actuator_limit(robot):
    robot.reset(rng=None, pose="stand")
    action = np.zeros(8)
    action[:6] = 1.0  # far from the current pose -> PD saturates
    robot.apply_action(action)
    assert np.all(np.abs(robot.data.ctrl[robot.leg_act]) <= robot.leg_tau_max + 1e-12)


def test_policy_step_is_decimation_physics_steps(robot):
    robot.reset(rng=None, pose="stand")
    before = robot.total_steps
    robot.apply_action(np.zeros(8))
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
    robot.apply_action(np.r_[robot.poses["stand"] / robot.q_half, 0.0, 0.0])
    assert robot._leg_floor_any and robot.terminated()


def test_zero_action_from_fold_never_counts_as_risen(robot):
    """Straightening the legs flings the body up; that must not count."""
    robot.reset(rng=None, pose="fold")
    while not robot.terminated():
        robot.apply_action(np.zeros(8))
        assert not robot.risen
    assert robot.time == pytest.approx(RISE_TIMEOUT, abs=robot.control_dt)


def test_standing_upright_counts_as_risen_after_hold(robot):
    """Upright on both wheels at stand height: risen after RISE_LIFTOFF_HOLD."""
    robot.reset(rng=None, pose="stand")
    robot.risen = False  # pretend this episode started folded
    action = np.r_[robot.poses["stand"] / robot.q_half, 0.0, 0.0]
    while not robot.risen and robot.time < 1.0:
        robot.apply_action(action)
    assert robot.risen
    # ~0.02 s to settle the 2 mm start clearance onto the wheels, then the hold
    assert RISE_LIFTOFF_HOLD <= robot.rise_time <= RISE_LIFTOFF_HOLD + 0.05
