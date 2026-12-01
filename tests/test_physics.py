"""Actuation, decimation and termination (robot.Robot, env.BipedEnv)."""
import mujoco as mj
import numpy as np
import pytest

import config

N_LEG = len(config.LEG_JOINTS)


def _hold(env, wheel=0.0):
    """Action that holds STAND_POSE with the given wheel action."""
    return np.r_[env.robot.stand_q / env.robot.q_half, wheel, wheel]


def test_each_joint_has_its_own_actuator(robot):
    m = robot.model
    acts = list(robot.leg_act) + list(robot.wheel_act)
    names = config.LEG_JOINTS + config.WHEEL_JOINTS
    assert len(set(acts)) == len(names) == m.nu
    for act, name in zip(acts, names):
        assert m.actuator_trnid[act, 0] == mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, name)


@pytest.mark.parametrize("a", [-1.0, 1.0])
def test_full_wheel_action_gives_actuator_limit(env, a):
    env.reset()
    env.step(_hold(env, a))
    r = env.robot
    lo, hi = r.model.actuator_ctrlrange[r.wheel_act].T
    np.testing.assert_allclose(r.data.ctrl[r.wheel_act], hi if a > 0 else lo)


def test_leg_torque_respects_actuator_limit(env):
    env.reset()
    env.step(np.r_[np.ones(N_LEG), 0.0, 0.0])  # far from the current pose -> PD saturates
    r = env.robot
    assert np.all(np.abs(r.data.ctrl[r.leg_act]) <= r.leg_tau_max + 1e-12)


def test_policy_step_is_decimation_physics_steps(env):
    env.reset()
    before = env.robot.total_steps
    env.step(np.zeros(config.ACTION_DIM))
    assert env.robot.total_steps - before == config.DECIMATION
    assert env.robot.time == pytest.approx(config.DECIMATION * env.robot.dt)


def test_holding_the_stand_has_no_floor_contact(env):
    env.reset()
    for _ in range(int(0.5 / env.robot.control_dt)):
        _, _, terminated, _, _ = env.step(_hold(env))
        assert not terminated


def test_contact_on_any_substep_terminates(env, monkeypatch):
    """A floor contact seen on one substep only must still end the episode."""
    env.reset()
    original, calls = env.robot._scan_contacts, {"n": 0}

    def scan_with_blip():
        floor, n_self = original()
        calls["n"] += 1
        return (floor or calls["n"] == 1), n_self  # first of the DECIMATION substeps

    monkeypatch.setattr(env.robot, "_scan_contacts", scan_with_blip)
    _, reward, terminated, truncated, info = env.step(_hold(env))
    assert terminated and not truncated
    assert reward == pytest.approx(sum(info["terms"].values()) - config.FALL_PENALTY)
