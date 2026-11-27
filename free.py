"""Free-fall / passive-dynamics test for the companion biped.

This is `walk.py` with the controller removed. There is no policy network,
no observation history, no reward function and no PPO training loop: the
robot is placed in a standing pose with its knees very slightly bent and
then simply left alone, so the only forces acting on it are gravity, joint
damping and contact with the floor. The six actuators are never driven
(their control signal stays at zero for the whole run), which means the
robot falls over passively.

Run it with:

    python free.py

which opens MuJoCo's standard interactive viewer window
(`mujoco.viewer.launch_passive`) on `scene.xml`, exactly like `walk.py`,
and steps the physics in real time until the window is closed.

The console prints the base height and the robot's state every
`PRINT_INTERVAL` seconds of simulated time so the fall can be followed
without watching the viewer.
"""

import math
import sys
import time

import mujoco as mj
import mujoco.viewer
import numpy as np

SCENE_PATH = "scene.xml"

# Same starting pose as `reset_episode` in walk.py: feet just touching the
# floor, legs extended.
START_HEIGHT = 0.71

# Initial knee flexion, in radians. The knee range is [-2.0, 0.0], so a
# negative value bends the knee; about 3 degrees is barely visible, just
# enough that the legs are not perfectly straight.
KNEE_BEND = math.radians(-3.0)

# Base height below which the robot is considered to have fallen.
FALLEN_HEIGHT = 0.30

# How often (in simulated seconds) to print a status line.
PRINT_INTERVAL = 0.25

# Number of joints/actuators defined by scene.xml (3 per leg).
NUM_ACTUATORS = 6


def set_joint_angle(model, data, joint_name, angle):
    """Set the angle of a named hinge joint in the initial pose."""
    joint_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id < 0:
        raise ValueError(f"joint {joint_name!r} not found in {SCENE_PATH}")
    data.qpos[model.jnt_qposadr[joint_id]] = angle


def reset_robot(model, data):
    """Place the robot in its standing pose and settle the derived state."""
    mj.mj_resetData(model, data)
    data.qpos[0] = 0.0
    data.qpos[1] = 0.0
    data.qpos[2] = START_HEIGHT
    # Knees very slightly bent rather than locked straight.
    set_joint_angle(model, data, 'left_knee', KNEE_BEND)
    set_joint_angle(model, data, 'right_knee', KNEE_BEND)
    mj.mj_forward(model, data)


def base_orientation(data):
    """Return (roll, pitch) of the base in degrees, from its free joint."""
    w, x, y, z = data.qpos[3:7]
    # Roll and pitch of the body frame relative to the world.
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)

    return math.degrees(roll), math.degrees(pitch)


def main():
    model = mj.MjModel.from_xml_path(SCENE_PATH)
    data = mj.MjData(model)

    if model.nu < NUM_ACTUATORS:
        print(f"Error: {SCENE_PATH} must define {NUM_ACTUATORS} actuators",
              file=sys.stderr)
        sys.exit(1)

    reset_robot(model, data)

    dt = model.opt.timestep
    sim_time = 0.0
    next_print = 0.0
    reported_fallen = False

    print(f"Robot released at z={data.qpos[2]:.3f} with no actuation; "
          f"letting gravity do the work.", flush=True)

    with mujoco.viewer.launch_passive(
        model,
        data,
        show_left_ui=True,
        show_right_ui=True,
    ) as viewer:
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -20
        viewer.cam.distance = 4.0

        while viewer.is_running():
            # No joints actuated: the motors receive zero control (i.e. zero
            # torque) for the entire run. We never write to data.ctrl, and
            # we zero it explicitly so the intent is unambiguous.
            data.ctrl[:] = 0.0

            step_start = time.perf_counter()
            mj.mj_step(model, data)
            sim_time += dt
            viewer.sync()

            if sim_time >= next_print:
                next_print += PRINT_INTERVAL
                roll, pitch = base_orientation(data)
                z = float(data.qpos[2])
                print(f"t={sim_time:6.2f}s  z={z:6.3f}  "
                      f"roll={roll:7.2f}deg  pitch={pitch:7.2f}deg",
                      flush=True)

                if not reported_fallen and z < FALLEN_HEIGHT:
                    reported_fallen = True
                    print(f"Robot has fallen (z < {FALLEN_HEIGHT:.2f}); "
                          f"it will keep settling until the viewer closes.",
                          flush=True)

            # Pace playback to real time.
            time.sleep(max(0.0, dt - (time.perf_counter() - step_start)))

    print("Viewer closed.", flush=True)


if __name__ == "__main__":
    main()
