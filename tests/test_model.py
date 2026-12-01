"""Static checks on the robot model (scene.xml) and its URDF twin."""
import os
import sys

import mujoco as mj
import numpy as np
import pytest

from conftest import ROOT
import config

SCENE = os.path.join(ROOT, "scene.xml")
URDF = os.path.join(ROOT, "robot.urdf")
ROBOT_BODIES = ["base"] + [f"{side}_{part}" for side in ("left", "right") for part in
                           ("hip_pitch_link", "hip_roll_link", "thigh", "shin", "wheel")]
sys.path.insert(0, os.path.join(ROOT, "tools"))
import generate_model as gen  # noqa: E402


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


def test_model_files_match_generator():
    """scene.xml and robot.urdf are generated; edit tools/generate_model.py."""
    mjcf = gen.build_mjcf(gen.PARAMS)
    urdf = gen.build_urdf(gen.PARAMS, mj.MjModel.from_xml_string(mjcf))
    for path, text in ((SCENE, mjcf), (URDF, urdf)):
        with open(path, encoding="utf-8") as f:
            on_disk = f.read().replace("\r\n", "\n")
        assert on_disk == text, (f"{os.path.basename(path)} differs from the generator; "
                                 "run python tools/generate_model.py")


def test_leg_joint_ranges_symmetric_about_straight(mjcf):
    for name in config.LEG_JOINTS:
        j = _joint(mjcf, name)
        if name.endswith("hip_yaw"):
            assert not mjcf.jnt_limited[j], f"{name} should be continuous"
            continue
        lo, hi = mjcf.jnt_range[j]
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


@pytest.mark.parametrize("name", config.LEG_JOINTS + config.WHEEL_JOINTS)
def test_urdf_matches_mjcf_joints(mjcf, urdf, name):
    jm, ju = _joint(mjcf, name), _joint(urdf, name)
    np.testing.assert_allclose(urdf.jnt_axis[ju], mjcf.jnt_axis[jm], atol=1e-9)
    assert bool(urdf.jnt_limited[ju]) == bool(mjcf.jnt_limited[jm])
    if mjcf.jnt_limited[jm]:
        np.testing.assert_allclose(urdf.jnt_range[ju], mjcf.jnt_range[jm], atol=1e-9)
    assert urdf.dof_damping[urdf.jnt_dofadr[ju]] == pytest.approx(
        mjcf.dof_damping[mjcf.jnt_dofadr[jm]])


def test_stand_pose_rests_on_wheels_only(robot):
    robot.reset(rng=None)
    robot.place_on_floor(0.0)
    mj.mj_forward(robot.model, robot.data)
    m, d = robot.model, robot.data
    for g in robot.robot_geoms:
        name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g)
        gap = mj.mj_geomDistance(m, d, g, robot.floor_geom, 2.0, None)
        if "wheel" in name:
            assert abs(gap) < 1e-3
        else:
            assert gap > 0.05, f"{name} is too close to the floor when standing"


def test_randomized_resets_start_just_above_floor(robot):
    rng = np.random.default_rng(0)
    for _ in range(50):
        robot.reset(rng, config.TRAIN_JOINT_NOISE, config.TRAIN_VEL_NOISE)
        assert robot.lowest_point() == pytest.approx(config.START_CLEARANCE, abs=1e-6)


def test_fold_is_compact(robot):
    """Folded legs stay within a short margin of the torso's footprint."""
    robot.reset(rng=None, q=np.tile(gen.FOLD_POSE, 2))
    m, d = robot.model, robot.data
    xs = [d.geom_xpos[g][0] for g in robot.robot_geoms]
    assert max(xs) - min(xs) < 0.30          # torso is 0.28 m long
    top = max(d.geom_xpos[g][2] + m.geom_rbound[g] for g in robot.robot_geoms)
    assert top < 0.5                         # vs ~0.75 m standing with straight legs
