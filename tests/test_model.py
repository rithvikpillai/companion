"""Static checks on the robot model (scene.xml) and its URDF twin.

Run from the repo root:  python -m pytest tests
"""
import os
import sys

import mujoco as mj
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SCENE = os.path.join(ROOT, "scene.xml")
URDF = os.path.join(ROOT, "robot.urdf")
ROBOT_BODIES = ["base",
                "left_hip", "left_thigh", "left_shin", "left_wheel",
                "right_hip", "right_thigh", "right_shin", "right_wheel"]
HINGES = ["left_hip_roll", "left_hip_pitch", "left_knee",
          "right_hip_roll", "right_hip_pitch", "right_knee"]


@pytest.fixture(scope="module")
def mjcf():
    return mj.MjModel.from_xml_path(SCENE)


@pytest.fixture(scope="module")
def urdf():
    return mj.MjModel.from_xml_path(URDF)


def _body(m, name):
    return mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, name)


def _joint(m, name):
    return mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, name)


def _inertia_tensor(m, b):
    """Body inertia about its CoM, expressed in the body frame."""
    R = np.zeros(9)
    mj.mju_quat2Mat(R, m.body_iquat[b])
    R = R.reshape(3, 3)
    return R @ np.diag(m.body_inertia[b]) @ R.T


def test_leg_joint_ranges_symmetric_about_straight(mjcf):
    for name in HINGES:
        lo, hi = mjcf.jnt_range[_joint(mjcf, name)]
        assert lo == pytest.approx(-hi), f"{name} range {lo, hi} not symmetric"
        assert lo < 0 < hi, f"{name}: 0 (straight) must be inside the range"


def test_default_pose_is_above_floor(mjcf):
    d = mj.MjData(mjcf)
    mj.mj_forward(mjcf, d)
    assert d.ncon == 0, "default (straight-leg) pose should not touch the floor"


@pytest.mark.parametrize("name", ROBOT_BODIES)
def test_urdf_matches_mjcf_bodies(mjcf, urdf, name):
    bm, bu = _body(mjcf, name), _body(urdf, name)
    assert urdf.body_mass[bu] == pytest.approx(mjcf.body_mass[bm], rel=1e-6)
    if name != "base":  # base pose comes from the freejoint / world placement
        np.testing.assert_allclose(urdf.body_pos[bu], mjcf.body_pos[bm], atol=1e-9)
    np.testing.assert_allclose(urdf.body_ipos[bu], mjcf.body_ipos[bm], atol=1e-6)
    np.testing.assert_allclose(_inertia_tensor(urdf, bu), _inertia_tensor(mjcf, bm),
                               rtol=0.02, atol=2e-6)


@pytest.mark.parametrize("name", HINGES + ["left_wheel", "right_wheel"])
def test_urdf_matches_mjcf_joints(mjcf, urdf, name):
    jm, ju = _joint(mjcf, name), _joint(urdf, name)
    np.testing.assert_allclose(urdf.jnt_axis[ju], mjcf.jnt_axis[jm], atol=1e-9)
    assert bool(urdf.jnt_limited[ju]) == bool(mjcf.jnt_limited[jm])
    if mjcf.jnt_limited[jm]:
        np.testing.assert_allclose(urdf.jnt_range[ju], mjcf.jnt_range[jm], atol=1e-9)
    assert urdf.dof_damping[urdf.jnt_dofadr[ju]] == pytest.approx(
        mjcf.dof_damping[mjcf.jnt_dofadr[jm]])
