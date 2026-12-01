"""Shared test setup: import from the repo root and load scene.xml relative to it."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)


@pytest.fixture()
def robot():
    from robot import Robot
    return Robot()


@pytest.fixture()
def env():
    from env import BipedEnv
    return BipedEnv()
