#!/usr/bin/env python3
"""Run stepping control with customized MuJoCo viewer featuring sidebars."""

import subprocess
import sys
import time
import math
import mujoco as mj
import mujoco.viewer
import numpy as np

Z_FALL_THRESHOLD = 0.4
TORQUE_SCALE = 20.0

# Hardcoded velocity command (stand still). Mirrors web_server.py.
VELOCITY_COMMAND = (0.0, 0.0, 0.0)  # vx_cmd, vy_cmd, yaw_rate_cmd

# Foot phase reference period (50% duty-cycle square wave). Mirrors web_server.py.
FOOT_PHASE_PERIOD = 1.0

# Reward-function design constants and weights -- mirrors web_server.py
# exactly, so training is equivalent whether run through the web viewer or
# this native-viewer script.
BASE_HEIGHT_TARGET = 0.71
TARGET_FOOT_HEIGHT = 0.0
TORQUE_LIMIT = 30.0
HIP_DEFAULT = 0.0

REWARD_WEIGHTS = {
    'lin_velocity_tracking': 7.5, 'ang_velocity_tracking': 4.0,
    'lin_velocity_z': -0.5, 'ang_velocity_xy': -0.06,
    'orientation': -6.0, 'base_height': -10.0,
    'joint_acceleration': -2.5e-7, 'action_rate': -0.01,
    'feet_air_time': 60.0, 'joint_torque': -2.5e-5,
    'feet_contact_force': -0.01, 'feet_distance': -100.0,
    'unbalance_feet_height': -60.0, 'unbalance_feet_air_time': -300.0,
    'collision': -30.0, 'joint_torque_limitation': -0.1,
    'target_feet_height': -6.0, 'feet_position_x': -3.0,
    'hip_position': -1.5, 'feet_contact_number': 2.5,
    'lin_velocity_smooth': -0.05, 'survival': -0.05, 'feet_velocity': -0.5,
}


def launch_stepping_control():
    """Launch stepping_control.py as a subprocess with a bidirectional pipe.

    Each control step, the real observation (IMU, gravity, joint state,
    velocity command, foot phase, and the previous step's reward) is written
    to stdin and the resulting action is read back from stdout -- true
    closed-loop feedback with PPO weight updates at episode end.
    """
    cmd = [sys.executable, "stepping_control.py"]
    return subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, bufsize=1,
    )


def compute_imu_and_gravity(model, data, imu_site_id, imu_gyro_adr):
    """Return (imu_gyro, gravity_vector) from the live simulation state."""
    if imu_site_id is None or imu_site_id < 0:
        return [0.0, 0.0, 0.0], [0.0, 0.0, -1.0]
    imu_gyro = data.sensordata[imu_gyro_adr:imu_gyro_adr + 3].tolist()
    R = data.site_xmat[imu_site_id].reshape(3, 3)
    gravity_vector = (R.T @ np.array([0.0, 0.0, -1.0])).tolist()
    return imu_gyro, gravity_vector


def compute_foot_phase(t):
    """50% duty-cycle square wave per foot: (left, right) in {0, 1}."""
    phase = (t % FOOT_PHASE_PERIOD) / FOOT_PHASE_PERIOD
    left = 1 if phase < 0.5 else 0
    right = 1 - left
    return left, right


def compute_foot_contacts(model, data, left_id, right_id, floor_id):
    """Return (left_force, right_force, collision_count) from live contacts."""
    left_force = 0.0
    right_force = 0.0
    collisions = 0
    force_vec = np.zeros(6)
    for i in range(data.ncon):
        con = data.contact[i]
        pair = {con.geom1, con.geom2}
        mj.mj_contactForce(model, data, i, force_vec)
        normal_force = abs(force_vec[0])
        if pair == {left_id, floor_id}:
            left_force += normal_force
        elif pair == {right_id, floor_id}:
            right_force += normal_force
        elif floor_id not in pair:
            collisions += 1
    return left_force, right_force, collisions


class RewardTracker:
    """Per-episode running state needed by the reward terms (air time, max
    foot heights, velocity/acceleration history). Mirrors web_server.py's
    sim_state reward-tracking fields."""

    def __init__(self, model):
        self.left_foot_geom_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, 'left_foot_nub')
        self.right_foot_geom_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, 'right_foot_nub')
        self.floor_geom_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, 'floor')
        self.total_mass = float(np.sum(model.body_mass))
        self.reset(model, None)

    def reset(self, model, data):
        self.left_air_time = 0.0
        self.right_air_time = 0.0
        self.left_air_time_max = 0.0
        self.right_air_time_max = 0.0
        self.left_foot_height_max = 0.0
        self.right_foot_height_max = 0.0
        self.last_left_force = 0.0
        self.last_right_force = 0.0
        self.last_collision_count = 0
        self.prev_vxy = np.zeros(2)
        self.prev_accel_xy = np.zeros(2)
        self.last_accel_jerk = np.zeros(2)
        self.left_foot_z = 0.0
        self.right_foot_z = 0.0
        self.left_foot_x = 0.0
        self.right_foot_x = 0.0
        if data is not None:
            self.prev_left_foot_pos = data.geom_xpos[self.left_foot_geom_id].copy()
            self.prev_right_foot_pos = data.geom_xpos[self.right_foot_geom_id].copy()
        else:
            self.prev_left_foot_pos = np.zeros(3)
            self.prev_right_foot_pos = np.zeros(3)
        self.last_foot_vel = (np.zeros(3), np.zeros(3))

    def update(self, model, data):
        dt = model.opt.timestep
        left_force, right_force, collisions = compute_foot_contacts(
            model, data, self.left_foot_geom_id, self.right_foot_geom_id, self.floor_geom_id)
        self.last_left_force = left_force
        self.last_right_force = right_force
        self.last_collision_count = collisions

        left_pos = data.geom_xpos[self.left_foot_geom_id].copy()
        right_pos = data.geom_xpos[self.right_foot_geom_id].copy()
        self.left_foot_z, self.right_foot_z = left_pos[2], right_pos[2]
        self.left_foot_x, self.right_foot_x = left_pos[0], right_pos[0]

        self.left_air_time = 0.0 if left_force > 1e-6 else self.left_air_time + dt
        self.right_air_time = 0.0 if right_force > 1e-6 else self.right_air_time + dt
        self.left_air_time_max = max(self.left_air_time_max, self.left_air_time)
        self.right_air_time_max = max(self.right_air_time_max, self.right_air_time)
        self.left_foot_height_max = max(self.left_foot_height_max, left_pos[2])
        self.right_foot_height_max = max(self.right_foot_height_max, right_pos[2])

        vxy = np.array([data.qvel[0], data.qvel[1]])
        accel_xy = (vxy - self.prev_vxy) / dt
        self.last_accel_jerk = accel_xy - self.prev_accel_xy
        self.prev_accel_xy = accel_xy
        self.prev_vxy = vxy

        left_vel = (left_pos - self.prev_left_foot_pos) / dt
        right_vel = (right_pos - self.prev_right_foot_pos) / dt
        self.last_foot_vel = (left_vel, right_vel)
        self.prev_left_foot_pos = left_pos
        self.prev_right_foot_pos = right_pos

    def compute_reward_terms(self, model, data, sim_time, imu_gyro, gravity_vector,
                              prev_action_display, controller_output_display):
        vx, vy, vz = data.qvel[0], data.qvel[1], data.qvel[2]
        wx, wy, wz = data.qvel[3], data.qvel[4], data.qvel[5]
        vx_cmd, vy_cmd, yaw_cmd = VELOCITY_COMMAND

        lin_vel_err = (vx_cmd - vx) ** 2 + (vy_cmd - vy) ** 2
        ang_vel_err = (yaw_cmd - wz) ** 2

        joint_acc = data.qacc[6:12]
        torque = np.asarray(data.ctrl[:6]) if model.nu > 0 else np.zeros(6)
        action_rate = np.array(controller_output_display) - np.array(prev_action_display)

        f_max = self.total_mass * 9.81 / 2.0
        left_pos = data.geom_xpos[self.left_foot_geom_id]
        right_pos = data.geom_xpos[self.right_foot_geom_id]
        feet_dist_sq = float(np.sum((left_pos - right_pos) ** 2))
        hip_angles = np.array([data.qpos[7], data.qpos[8], data.qpos[10], data.qpos[11]])
        contact_count = int(self.last_left_force > 1e-6) + int(self.last_right_force > 1e-6)

        return {
            'lin_velocity_tracking': math.exp(-4.0 * lin_vel_err),
            'ang_velocity_tracking': math.exp(-4.0 * ang_vel_err),
            'lin_velocity_z': vz ** 2,
            'ang_velocity_xy': wx ** 2 + wy ** 2,
            'orientation': gravity_vector[0] ** 2 + gravity_vector[1] ** 2,
            'base_height': abs(BASE_HEIGHT_TARGET - data.qpos[2]),
            'joint_acceleration': float(np.sum(joint_acc ** 2)),
            'action_rate': float(np.sum(action_rate ** 2)),
            'feet_air_time': self.left_air_time + self.right_air_time,
            'joint_torque': float(np.sum(torque ** 2)),
            'feet_contact_force': (self.last_left_force - f_max) ** 2 + (self.last_right_force - f_max) ** 2,
            'feet_distance': feet_dist_sq,
            'unbalance_feet_height': abs(self.left_foot_height_max - self.right_foot_height_max),
            'unbalance_feet_air_time': abs(self.left_air_time_max - self.right_air_time_max),
            'collision': float(self.last_collision_count),
            'joint_torque_limitation': float(np.sum(np.maximum(np.abs(torque) - TORQUE_LIMIT, 0.0))),
            'target_feet_height': abs(TARGET_FOOT_HEIGHT - self.left_foot_z) + abs(TARGET_FOOT_HEIGHT - self.right_foot_z),
            'feet_position_x': abs(self.left_foot_x - self.right_foot_x),
            'hip_position': float(np.sum((hip_angles - HIP_DEFAULT) ** 2)),
            'feet_contact_number': float(contact_count),
            'lin_velocity_smooth': float(np.sum(self.last_accel_jerk ** 2)),
            'survival': sim_time,
            'feet_velocity': float(np.linalg.norm(self.last_foot_vel[0]) + np.linalg.norm(self.last_foot_vel[1])),
        }


def compute_total_reward(reward_terms):
    return float(sum(REWARD_WEIGHTS[k] * v for k, v in reward_terms.items()))


def reset_episode(model, data):
    mj.mj_resetData(model, data)
    data.qpos[0] = 0
    data.qpos[1] = 0
    data.qpos[2] = 0.71
    mj.mj_forward(model, data)


def main():
    model = mj.MjModel.from_xml_path("scene.xml")
    data = mj.MjData(model)

    if model.nu < 6:
        print("Error: scene.xml must define 6 actuators", file=sys.stderr)
        sys.exit(1)

    imu_site_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, 'imu')
    imu_site_id = imu_site_id if imu_site_id >= 0 else None
    gyro_sensor_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SENSOR, 'imu_gyro')
    imu_gyro_adr = int(model.sensor_adr[gyro_sensor_id]) if gyro_sensor_id >= 0 else 0

    tracker = RewardTracker(model)

    episode = 0
    sim_time = 0.0

    # Launch viewer with sidebars enabled
    with mujoco.viewer.launch_passive(
        model, 
        data,
        show_left_ui=True,      # Enable left sidebar with model tree/controls
        show_right_ui=True,     # Enable right sidebar with settings/info
    ) as viewer:
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -20
        viewer.cam.distance = 4.0

        while viewer.is_running():
            episode += 1
            print(f"=== Episode {episode} ===", flush=True)
            reset_episode(model, data)
            sim_time = 0.0
            tracker.reset(model, data)
            prev_action_display = [0.0] * 6
            controller_output_display = [0.0] * 6
            reward_prev = 0.0

            proc = launch_stepping_control()
            try:
                while viewer.is_running() and proc.poll() is None:
                    # Build a real observation from the current (pre-step)
                    # simulation state -- true closed-loop feedback.
                    imu_gyro, gravity_vector = compute_imu_and_gravity(
                        model, data, imu_site_id, imu_gyro_adr)
                    joint_pos = data.qpos[7:13]
                    joint_vel = data.qvel[6:12]
                    foot_left, foot_right = compute_foot_phase(sim_time)

                    obs_fields = (
                        [sim_time] + list(imu_gyro) + list(gravity_vector)
                        + list(joint_pos) + list(joint_vel) + list(VELOCITY_COMMAND)
                        + [foot_left, foot_right, reward_prev]
                    )
                    obs_line = ' '.join(f'{v:.6f}' for v in obs_fields) + '\n'

                    try:
                        proc.stdin.write(obs_line)
                        proc.stdin.flush()
                        line = proc.stdout.readline()
                    except (BrokenPipeError, OSError):
                        break

                    if not line:
                        break

                    parts = line.split()
                    if len(parts) < 7:
                        continue
                    angles = [float(p) for p in parts[1:7]]

                    prev_action_display = controller_output_display
                    controller_output_display = angles

                    step_start = time.perf_counter()
                    data.ctrl[:6] = [a * TORQUE_SCALE for a in angles]
                    mj.mj_step(model, data)
                    sim_time += model.opt.timestep
                    tracker.update(model, data)
                    reward_terms = tracker.compute_reward_terms(
                        model, data, sim_time, imu_gyro, gravity_vector,
                        prev_action_display, controller_output_display)
                    reward_prev = compute_total_reward(reward_terms)
                    viewer.sync()

                    # Pace playback to real time.
                    time.sleep(max(0, model.opt.timestep - (time.perf_counter() - step_start)))

                    if data.qpos[2] < Z_FALL_THRESHOLD:
                        print(f"Base fell below z={Z_FALL_THRESHOLD}, restarting.", flush=True)
                        try:
                            proc.stdin.write(f"DONE {reward_prev:.6f}\n")
                            proc.stdin.flush()
                            done_line = proc.stdout.readline()
                            if done_line:
                                print(f"[PPO] {done_line.strip()}", flush=True)
                        except (BrokenPipeError, OSError):
                            pass
                        break
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=1.0)


if __name__ == "__main__":
    main()
