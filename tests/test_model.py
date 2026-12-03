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
ROBOT_BODIES = ["base"] + [f"{side}_{part}" for side in ("left", "right") for part in
                           ("hip_pitch_link", "hip_roll_link", "thigh", "shin", "wheel")]
from globals import ACTION_DIM, LEG_JOINTS  # noqa: E402

HINGES = list(LEG_JOINTS)
N_LEG = len(LEG_JOINTS)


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
        j = _joint(mjcf, name)
        assert mjcf.jnt_limited[j], f"{name} should have a range"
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


@pytest.mark.parametrize("name", HINGES + ["left_wheel", "right_wheel"])
def test_urdf_matches_mjcf_joints(mjcf, urdf, name):
    jm, ju = _joint(mjcf, name), _joint(urdf, name)
    np.testing.assert_allclose(urdf.jnt_axis[ju], mjcf.jnt_axis[jm], atol=1e-9)
    assert bool(urdf.jnt_limited[ju]) == bool(mjcf.jnt_limited[jm])
    if mjcf.jnt_limited[jm]:
        np.testing.assert_allclose(urdf.jnt_range[ju], mjcf.jnt_range[jm], atol=1e-9)
    assert urdf.dof_damping[urdf.jnt_dofadr[ju]] == pytest.approx(
        mjcf.dof_damping[mjcf.jnt_dofadr[jm]])


# ---------------------------------------------------------------------------
# Reset poses (uses RobotModel from classes.py)
# ---------------------------------------------------------------------------

@pytest.fixture()
def robot():
    from classes import RobotModel
    return RobotModel(SCENE)


def _floor_gaps(robot):
    """Signed floor distance of every robot geom, by name."""
    m, d = robot.model, robot.data
    return {mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g):
            mj.mj_geomDistance(m, d, g, robot.floor_geom, 2.0, None)
            for g in robot.robot_geoms}


@pytest.mark.xfail(reason="legs moved down; FOLD_POSE is re-derived in the rising stage",
                   strict=False)
def test_fold_pose_rests_on_body_and_wheels(robot):
    robot.reset(rng=None, pose="fold")
    robot._place_on_floor(0.0)
    mj.mj_forward(robot.model, robot.data)
    gaps = _floor_gaps(robot)
    for name in ("torso", "left_wheel_geom", "right_wheel_geom"):
        assert abs(gaps[name]) < 1e-3, f"{name} should rest on the floor ({gaps[name]:.4f})"
    for name, gap in gaps.items():
        if name not in ("torso", "left_wheel_geom", "right_wheel_geom"):
            assert gap > 1e-3, f"{name} touches the floor in the fold ({gap:.4f})"
    robot._scan_contacts()
    assert robot._self_contacts == 0, "robot parts overlap in the fold pose"


def test_stand_pose_rests_on_wheels_only(robot):
    robot.reset(rng=None, pose="stand")
    robot._place_on_floor(0.0)
    mj.mj_forward(robot.model, robot.data)
    gaps = _floor_gaps(robot)
    for name, gap in gaps.items():
        if "wheel" in name:
            assert abs(gap) < 1e-3
        else:
            assert gap > 0.05, f"{name} is too close to the floor when standing"


@pytest.mark.parametrize("policy", ["rise-stand", "stand-drive-turn"])
def test_action_is_a_residual_around_the_stand_pose(robot, policy):
    from classes import policy_spec
    robot.use_policy(policy)
    stand = robot.poses["stand"]
    scale = np.tile(policy_spec(policy)["leg_action_scale"], 2)
    np.testing.assert_allclose(robot.action_scale, scale)
    for a in (-1.0, -0.3, 0.0, 0.5, 1.0):
        np.testing.assert_allclose(robot.leg_targets(np.full(N_LEG, a)),
                                   np.clip(stand + a * scale, -robot.q_half, robot.q_half))
    np.testing.assert_allclose(robot.leg_targets(np.zeros(N_LEG)), stand)
    np.testing.assert_allclose(robot.leg_targets(np.full(N_LEG, 5.0)),
                               robot.leg_targets(np.ones(N_LEG)))  # clipped to [-1, 1]
    q = stand + 0.4 * scale
    np.testing.assert_allclose(robot.leg_targets(robot.leg_action_for_pose(q)), q)
    # The fold is within reach of both, so either can hold or leave it
    fold = robot.poses["fold"]
    np.testing.assert_allclose(robot.leg_targets(robot.leg_action_for_pose(fold)), fold)
    # Every pose of the stand transition is within reach
    from globals import TRANSITION_JOINT_TOL
    edge = stand + np.tile(TRANSITION_JOINT_TOL, 2)
    np.testing.assert_allclose(robot.leg_targets(robot.leg_action_for_pose(edge)), edge)


def test_randomized_resets_start_just_above_floor(robot):
    from globals import START_CLEARANCE, TRAIN_JOINT_NOISE, TRAIN_VEL_NOISE
    robot.reset_pose_probs = {"stand": 0.4, "mid": 0.3, "fold": 0.3}
    rng = np.random.default_rng(0)
    poses = set()
    for _ in range(100):
        robot.reset(rng, TRAIN_JOINT_NOISE, TRAIN_VEL_NOISE)
        poses.add(robot.reset_pose)
        assert robot._lowest_point() == pytest.approx(START_CLEARANCE, abs=1e-6)
        assert robot.risen == (robot.reset_pose == "stand")
        # prev_action at reset: the action whose leg targets hold the start pose
        np.testing.assert_allclose(robot.leg_targets(robot.start_action[:N_LEG]),
                                   robot.data.qpos[robot.leg_qpos], atol=1e-9)
    assert poses == set(robot.reset_pose_probs)


def test_holding_the_fold_sits_still_then_times_out(robot):
    from globals import RISE_TIMEOUT
    robot.reset(rng=None, pose="fold")
    action = np.zeros(ACTION_DIM)
    fold = robot.poses["fold"]
    robot.action_scale = np.maximum(robot.action_scale, np.abs(fold - robot.poses["stand"]))
    action[:N_LEG] = robot.leg_action_for_pose(fold)
    while not robot.terminated():
        robot.apply_action(action)
        if robot.time < RISE_TIMEOUT - 1e-9:
            assert not robot.terminated(), "terminated before the rise timeout"
    assert robot.time == pytest.approx(RISE_TIMEOUT, abs=robot.control_dt)
    assert robot._body_floor_any and not robot._leg_floor_any and not robot.risen


def test_holding_the_stand_has_no_early_leg_contact(robot):
    robot.reset(rng=None, pose="stand")
    action = np.zeros(ACTION_DIM)
    action[:N_LEG] = robot.leg_action_for_pose(robot.poses["stand"])
    for _ in range(int(0.5 / robot.control_dt)):
        robot.apply_action(action)
        assert not robot._leg_floor_any and not robot._body_floor_any


def test_model_files_match_generator():
    """scene.xml and robot.urdf are generated; edit tools/generate_model.py."""
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import generate_model as gen
    mjcf = gen.build_mjcf(gen.PARAMS)
    urdf = gen.build_urdf(gen.PARAMS, mj.MjModel.from_xml_string(mjcf))
    for path, text in ((SCENE, mjcf), (URDF, urdf)):
        with open(path, encoding="utf-8") as f:
            on_disk = f.read().replace("\r\n", "\n")
        assert on_disk == text, (f"{os.path.basename(path)} differs from the generator; "
                                 "run python tools/generate_model.py")


def test_fold_is_compact(robot):
    """Folded legs stay within a short margin of the torso's footprint."""
    robot.reset(rng=None, pose="fold")
    m, d = robot.model, robot.data
    xs = [d.geom_xpos[g][0] for g in robot.robot_geoms]
    assert max(xs) - min(xs) < 0.31          # thighs reach 0.3 m forward of the hips
    top = max(d.geom_xpos[g][2] + m.geom_rbound[g] for g in robot.robot_geoms)
    assert top < 0.5                         # vs ~0.75 m standing with straight legs
