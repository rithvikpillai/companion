"""Keyboard teleop for play.py (no viewer window is opened).

Run from the repo root:  python -m pytest tests
"""
import os
import sys
import time

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # RobotModel loads scene.xml relative to the repo

import play  # noqa: E402
from globals import (ACTION_DIM, CMD_V_MAX_LIMIT, CMD_VY_MAX_LIMIT,  # noqa: E402
                     CMD_W_MAX_LIMIT)


def test_tap_fallback_steps_and_clamps_the_command():
    t = play.Teleop(v_max=1.0, vy_max=0.5, w_max=0.2)       # no key_state: tap mode
    t.on_key(play.KEY_W)
    t.on_key(play.KEY_W)
    assert t.command == (pytest.approx(0.2), 0.0, 0.0)
    for _ in range(20):
        t.on_key(play.KEY_W)
    assert t.command[0] == pytest.approx(1.0)           # clamped to v_max
    t.on_key(play.KEY_A)                                 # A = strafe left = +vy
    assert t.command[1] == pytest.approx(0.05)
    t.on_key(play.KEY_LEFT)                              # left = turn left = +w
    assert t.command[2] == pytest.approx(0.02)
    for _ in range(20):
        t.on_key(play.KEY_RIGHT)
    assert t.command[2] == pytest.approx(-0.2)          # clamped to -w_max
    for _ in range(10):
        t.on_key(play.KEY_S)
    assert t.command[0] == 0.0                           # exactly 0, no float drift
    t.on_key(ord("Q"))                                   # other keys are ignored
    assert t.command == (0.0, pytest.approx(0.05), pytest.approx(-0.2))


def test_held_keys_ramp_toward_the_capped_range_and_back():
    held = set()
    t = play.Teleop(v_max=10.0, vy_max=3.0, w_max=4.0, key_state=held.__contains__)
    held |= {ord("W"), ord("D"), play.VK_LEFT}
    t.update(0.1)
    vx, vy, w = t.command
    assert vx == pytest.approx(0.1 * play.ACCEL[0]) and vy == pytest.approx(-0.1 * play.ACCEL[1])
    assert w == pytest.approx(0.1 * play.ACCEL[2])
    for _ in range(100):
        t.update(0.1)
    assert t.command == (pytest.approx(10.0), pytest.approx(-3.0), pytest.approx(4.0))
    t.on_key(play.KEY_DOWN)                              # speed cap 90%
    assert t.command[0] == pytest.approx(9.0)
    t.on_key(play.KEY_W)                                 # taps do nothing while polling
    held.clear()
    for _ in range(100):
        t.update(0.1)
    assert t.command == (0.0, 0.0, 0.0)


def test_space_stops_and_delete_requests_one_reset():
    t = play.Teleop()
    t.on_key(play.KEY_W)
    t.on_key(play.KEY_LEFT)
    t.on_key(play.KEY_SPACE)
    assert t.command == (0.0, 0.0, 0.0) and not t.take_reset_request()
    t.on_key(play.KEY_W)
    t.on_key(play.KEY_DELETE)
    assert t.command == (0.0, 0.0, 0.0)
    assert t.take_reset_request() and not t.take_reset_request()


def test_trained_ranges_from_checkpoint_metadata():
    assert play.trained_ranges({}) == (CMD_V_MAX_LIMIT, CMD_VY_MAX_LIMIT, CMD_W_MAX_LIMIT)
    meta = {"curriculum": {"stage": 1, "v_max": 0.6, "vy_max": 0.3, "w_max": 0.0}}
    assert play.trained_ranges(meta) == (0.6, 0.3, 0.0)


def test_find_latest_checkpoint(tmp_path):
    assert play.find_latest_checkpoint(str(tmp_path)) is None
    paths = []
    for i, name in enumerate(("run_a", "run_b")):
        d = tmp_path / name
        d.mkdir()
        p = d / play.BEST_CHECKPOINT_NAME
        p.write_bytes(b"x")
        os.utime(p, (time.time() + i, time.time() + i))
        paths.append(str(p))
    assert play.find_latest_checkpoint(str(tmp_path), compatible_only=False) == paths[1]


def test_policy_step_follows_the_keyboard_command():
    from classes import PolicyNetwork, RobotModel, RunningNorm
    torch.manual_seed(0)
    policy, norm, robot = PolicyNetwork(), RunningNorm(), RobotModel()
    norm.update_batch(np.zeros((2, norm.mean.size)))
    robot.reset(rng=None, pose="stand")
    prev = np.zeros(ACTION_DIM)
    for _ in range(int(1.0 / robot.control_dt)):   # past no resample, but 1 s of steps
        prev = play.policy_step(robot, policy, norm, prev, (0.4, 0.1, -0.2))
        assert prev.shape == (ACTION_DIM,) and np.all(np.abs(prev) <= 1.0)
    np.testing.assert_allclose(robot.cmd, [0.4, 0.1, -0.2])
    # A resample (every CMD_RESAMPLE_SECONDS) keeps the keyboard command
    robot.time = robot.next_cmd_time
    play.policy_step(robot, policy, norm, prev, (0.4, 0.1, -0.2))
    np.testing.assert_allclose(robot.cmd, [0.4, 0.1, -0.2])


def test_find_latest_checkpoint_skips_incompatible_ones(tmp_path):
    import train

    torch.manual_seed(0)
    agent = train.Agent.create()
    good, bad = tmp_path / "run_old", tmp_path / "run_new"
    good.mkdir()
    bad.mkdir()
    good_path = good / play.BEST_CHECKPOINT_NAME
    agent.save(str(good_path), {"iteration": 1})
    data = torch.load(str(good_path), weights_only=True)
    data["fingerprint"]["action_mapping"] = "something older"
    bad_path = bad / play.BEST_CHECKPOINT_NAME
    torch.save(data, str(bad_path))
    os.utime(bad_path, (time.time() + 10, time.time() + 10))   # newest, but incompatible
    assert play.find_latest_checkpoint(str(tmp_path)) == str(good_path)


def test_key_at_the_trained_limit_is_reported():
    t = play.Teleop(v_max=0.0, vy_max=0.0, w_max=0.0)
    t.on_key(play.KEY_W)
    assert t.command == (0.0, 0.0, 0.0) and "trained limit" in t.last_event
    t = play.Teleop(v_max=1.0, vy_max=0.5, w_max=0.5)
    t.on_key(play.KEY_W)
    assert t.last_event == "W -> (+0.10, +0.00, +0.00)"


def test_find_latest_checkpoint_skips_corrupt_files(tmp_path):
    import train
    torch.manual_seed(0)
    good = tmp_path / "run_old"
    good.mkdir()
    good_path = good / play.BEST_CHECKPOINT_NAME
    train.Agent.create().save(str(good_path), {"iteration": 1})
    bad = tmp_path / "run_new"
    bad.mkdir()
    bad_path = bad / play.BEST_CHECKPOINT_NAME
    bad_path.write_bytes(good_path.read_bytes()[:100])          # truncated write
    os.utime(bad_path, (time.time() + 10, time.time() + 10))
    assert play.find_latest_checkpoint(str(tmp_path)) == str(good_path)
    assert not os.path.exists(str(good_path) + ".tmp")        # save is atomic
