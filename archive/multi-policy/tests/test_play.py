"""Keyboard teleop for play.py and the policy chain (no viewer window is opened).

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

import chain  # noqa: E402
import play  # noqa: E402
from functions import BEST_CHECKPOINT_NAME  # noqa: E402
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


def test_key_at_the_trained_limit_is_reported():
    t = play.Teleop(v_max=0.0, vy_max=0.0, w_max=0.0)
    t.on_key(play.KEY_W)
    assert t.command == (0.0, 0.0, 0.0) and "trained limit" in t.last_event
    t = play.Teleop(v_max=1.0, vy_max=0.5, w_max=0.5)
    t.on_key(play.KEY_W)
    assert t.last_event == "W -> (+0.10, +0.00, +0.00)"


# ---------------------------------------------------------------------------
# Checkpoint discovery, per policy
# ---------------------------------------------------------------------------

def _run_dir(root, policy, name):
    d = root / policy / name
    d.mkdir(parents=True)
    return d


def test_find_latest_checkpoint(tmp_path):
    assert chain.find_latest_checkpoint("rise-stand", str(tmp_path)) is None
    paths = []
    for i, name in enumerate(("run_a", "run_b")):
        p = _run_dir(tmp_path, "rise-stand", name) / BEST_CHECKPOINT_NAME
        p.write_bytes(b"x")
        os.utime(p, (time.time() + i, time.time() + i))
        paths.append(str(p))
    assert chain.find_latest_checkpoint("rise-stand", str(tmp_path),
                                        compatible_only=False) == paths[1]
    # Each policy has its own folder
    assert chain.find_latest_checkpoint("stand-drive-turn", str(tmp_path),
                                        compatible_only=False) is None


def test_find_latest_checkpoint_skips_incompatible_ones(tmp_path):
    import train
    torch.manual_seed(0)
    agent = train.Agent.create("rise-stand")
    good_path = _run_dir(tmp_path, "rise-stand", "run_old") / BEST_CHECKPOINT_NAME
    agent.save(str(good_path), {"iteration": 1})
    data = torch.load(str(good_path), weights_only=True)
    data["fingerprint"]["action_mapping"] = "something older"
    bad_path = _run_dir(tmp_path, "rise-stand", "run_new") / BEST_CHECKPOINT_NAME
    torch.save(data, str(bad_path))
    os.utime(bad_path, (time.time() + 10, time.time() + 10))   # newest, but incompatible
    # A checkpoint of the other policy in this policy's folder is skipped too
    other = _run_dir(tmp_path, "rise-stand", "run_newer") / BEST_CHECKPOINT_NAME
    train.Agent.create("stand-drive-turn").save(str(other), {"iteration": 1})
    os.utime(other, (time.time() + 20, time.time() + 20))
    assert chain.find_latest_checkpoint("rise-stand", str(tmp_path)) == str(good_path)


def test_find_latest_checkpoint_skips_corrupt_files(tmp_path):
    import train
    torch.manual_seed(0)
    good_path = _run_dir(tmp_path, "rise-stand", "run_old") / BEST_CHECKPOINT_NAME
    train.Agent.create("rise-stand").save(str(good_path), {"iteration": 1})
    bad_path = _run_dir(tmp_path, "rise-stand", "run_new") / BEST_CHECKPOINT_NAME
    bad_path.write_bytes(good_path.read_bytes()[:100])          # truncated write
    os.utime(bad_path, (time.time() + 10, time.time() + 10))
    assert chain.find_latest_checkpoint("rise-stand", str(tmp_path)) == str(good_path)
    assert not os.path.exists(str(good_path) + ".tmp")        # save is atomic


# ---------------------------------------------------------------------------
# The policy chain
# ---------------------------------------------------------------------------

def _loaded(name):
    from classes import PolicyNetwork, RunningNorm
    torch.manual_seed(0)
    norm = RunningNorm()
    norm.update_batch(np.zeros((2, norm.mean.size)))
    return chain.LoadedPolicy(name, PolicyNetwork().eval(), norm, {}, "<memory>")


def test_chain_follows_the_command_only_after_the_handoff():
    from classes import RobotModel
    c = chain.PolicyChain(RobotModel(), _loaded("rise-stand"), _loaded("stand-drive-turn"))
    c.reset(pose="fold")
    robot = c.robot
    assert c.active == "rise-stand" and robot.policy_name == "rise-stand"
    for _ in range(20):
        c.step((0.4, 0.1, -0.2))
        assert not np.any(robot.cmd)                    # rising: the command is 0
    # Pretend rise-stand reached and held the stand transition
    robot._transition_held = 10.0
    a = c.step((0.4, 0.1, -0.2))
    assert c.active == "stand-drive-turn" and robot.policy_name == "stand-drive-turn"
    assert c.handoff_time is not None and robot.cmds_on
    np.testing.assert_allclose(robot.cmd, [0.4, 0.1, -0.2])
    assert a.shape == (ACTION_DIM,) and np.all(np.abs(a) <= 1.0)
    # A resample (every CMD_RESAMPLE_SECONDS) keeps the keyboard command
    robot.time = robot.next_cmd_time
    c.step((0.4, 0.1, -0.2))
    np.testing.assert_allclose(robot.cmd, [0.4, 0.1, -0.2])


def test_chain_without_a_drive_policy_keeps_rise_stand():
    from classes import RobotModel
    c = chain.PolicyChain(RobotModel(), _loaded("rise-stand"), None)
    c.reset()
    c.robot._transition_held = 10.0
    c.step((1.0, 0.0, 0.0))
    assert c.active == "rise-stand" and not np.any(c.robot.cmd)


def test_chain_starting_standing_uses_the_drive_policy():
    from classes import RobotModel
    c = chain.PolicyChain(RobotModel(), _loaded("rise-stand"), _loaded("stand-drive-turn"))
    c.reset(pose="stand")
    assert c.active == "stand-drive-turn" and c.robot.policy_name == "stand-drive-turn"
    c.step((0.3, 0.0, 0.0))
    np.testing.assert_allclose(c.robot.cmd, [0.3, 0.0, 0.0])
    drive_only = chain.PolicyChain(RobotModel(), None, _loaded("stand-drive-turn"))
    with pytest.raises(ValueError):
        drive_only.reset(pose="fold")                  # can't rise without rise-stand


def test_convert_action_keeps_the_leg_targets():
    from classes import RobotModel, convert_action, policy_spec
    rise, drive = RobotModel(policy="rise-stand"), RobotModel(policy="stand-drive-turn")
    rng = np.random.default_rng(0)
    for _ in range(20):
        a = rng.uniform(-1, 1, ACTION_DIM)
        b = convert_action(a, policy_spec("rise-stand")["leg_action_scale"],
                           policy_spec("stand-drive-turn")["leg_action_scale"])
        np.testing.assert_allclose(drive.leg_targets(b[:8]), rise.leg_targets(a[:8]))
        np.testing.assert_allclose(b[8:], a[8:])           # wheel torques unchanged


def test_command_script_skips_untrained_axes():
    script = chain.command_script((1.0, 0.0, 2.0), frac=0.5)
    names = [name for name, _s, _c in script]
    assert names == ["stand", "forward", "backward", "turn", "stop"]
    assert dict((n, c) for n, _s, c in script)["turn"] == (0.0, 0.0, 1.0)
    assert [n for n, _s, _c in chain.command_script((0.0, 0.0, 0.0), 1.0)] == ["stand", "stop"]
