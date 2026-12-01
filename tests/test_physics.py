"""Actuation, decimation and termination (robot.Robot, env.BipedEnv)."""
import mujoco as mj
import numpy as np
import pytest

import config


def _yaw(robot):
    w, x, y, z = robot.data.qpos[3:7]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def test_each_joint_has_its_own_actuator(robot):
    m = robot.model
    acts = list(robot.leg_act) + list(robot.wheel_act)
    names = config.LEG_JOINTS + config.WHEEL_JOINTS
    assert len(set(acts)) == len(names) == m.nu
    for act, name in zip(acts, names):
        assert m.actuator_trnid[act, 0] == mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, name)


def test_wheel_targets_geometry(robot):
    r = robot.wheel_radius
    np.testing.assert_allclose(robot.wheel_targets(1.0, 0.0), [1 / r, 1 / r])
    left, right = robot.wheel_targets(0.0, 1.0)  # counter-clockwise: right wheel faster
    assert right == pytest.approx(-left) and right - left == pytest.approx(robot.track / r)


@pytest.mark.parametrize("a", [-1.0, 1.0])
def test_full_speed_action_saturates_the_wheel_servo(env, a):
    env.reset()
    env.step([a, 0.0])  # target 25 rad/s from rest: the servo hits the torque limit
    r = env.robot
    lo, hi = r.model.actuator_ctrlrange[r.wheel_act].T
    np.testing.assert_allclose(r.data.ctrl[r.wheel_act], hi if a > 0 else lo)


def test_forward_action_rolls_forward_and_yaw_action_turns_ccw(env):
    # Wheels, not the base: from rest, the body first tips back as the
    # wheels drive out from under it (inverted pendulum).
    def wheels_x():
        return np.mean([env.robot.data.xpos[b][0] for b in env.robot.wheel_bodies])
    env.reset()
    x0 = wheels_x()
    for _ in range(int(0.2 / env.robot.control_dt)):
        env.step([0.2, 0.0])
    assert wheels_x() - x0 > 0.03
    env.reset()
    for _ in range(int(0.3 / env.robot.control_dt)):
        env.step([0.0, 0.5])
    assert _yaw(env.robot) > 0.02


def test_legs_hold_stand_within_torque_limits(env):
    env.reset()
    r = env.robot
    r.data.qpos[r.leg_qpos] = 0.0          # straight legs: far from STAND_POSE
    env.step([0.0, 0.0])
    assert np.all(np.abs(r.data.ctrl[r.leg_act]) <= r.leg_tau_max + 1e-12)
    assert np.any(np.isclose(np.abs(r.data.ctrl[r.leg_act]), r.leg_tau_max))


def test_policy_step_is_decimation_physics_steps(env):
    env.reset()
    before = env.robot.total_steps
    env.step(np.zeros(config.ACTION_DIM))
    assert env.robot.total_steps - before == config.DECIMATION
    assert env.robot.time == pytest.approx(config.DECIMATION * env.robot.dt)


def test_standing_still_does_not_terminate(env):
    env.reset()
    for _ in range(int(0.5 / env.robot.control_dt)):
        _, _, terminated, _, _ = env.step(np.zeros(config.ACTION_DIM))
        assert not terminated


@pytest.mark.parametrize("tilt, ends", [(0.9, False), (1.1, True)])
def test_tilt_beyond_fall_tilt_terminates(env, tilt, ends):
    env.reset()
    d = env.robot.data
    d.qpos[3:7] = [np.cos(tilt / 2), 0, np.sin(tilt / 2), 0]  # pitch about y
    d.qvel[:] = 0.0
    mj.mj_forward(env.robot.model, d)
    _, reward, terminated, truncated, info = env.step(np.zeros(config.ACTION_DIM))
    assert terminated == ends and not truncated
    expected = sum(info["terms"].values()) - (config.FALL_PENALTY if ends else 0.0)
    assert reward == pytest.approx(expected)


def test_non_finite_target_raises_and_names_the_joint(robot):
    robot.reset()
    targets = robot.stand_q.copy()
    targets[2] = np.nan
    with pytest.raises(ValueError, match="left_hip_yaw"):
        robot.step(targets, np.zeros(2))


def test_unstable_simulation_raises(robot):
    robot.reset()
    robot.data.qvel[0] = 1e12  # MuJoCo flags this and would silently reset the state
    with pytest.raises(FloatingPointError, match="BADQVEL"):
        robot.step(robot.stand_q, np.zeros(2))
