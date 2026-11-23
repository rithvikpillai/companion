#!/usr/bin/env python3
"""Flask server that runs the stepping simulation and streams to the web viewer."""

import subprocess
import sys
import time
import json
import math
import threading
import signal
import atexit
import os
import numpy as np
import base64
import io
from flask import Flask, render_template, jsonify
from flask_sock import Sock
import mujoco as mj
from PIL import Image

app = Flask(__name__, static_folder='.', template_folder='.')
sock = Sock(app)

Z_FALL_THRESHOLD = 0.4
TORQUE_SCALE = 20.0

MAX_RENDER_WIDTH = 1920
MAX_RENDER_HEIGHT = 1080
MIN_RENDER_SIZE = 160

# Hardcoded velocity command (not consumed by the simple stepping policy yet;
# exposed to the UI as the reference input a future controller would track).
VELOCITY_COMMAND = {
    'vx_cmd': 0.0,        # desired forward speed (m/s)
    'vy_cmd': 0.0,        # desired sideways speed (m/s)
    'yaw_rate_cmd': 0.0,  # desired turning rate (rad/s)
}

# Foot phase reference: a 50% duty-cycle square wave (period 1.0s) indicating
# which foot is nominally in its "stance" half of the gait cycle.
FOOT_PHASE_PERIOD = 1.0

# --- Reward-function design constants (not derived from the simulator) -----
# These are fixed hyperparameters/assumptions a reward function needs that
# the simulator itself doesn't define. Documented here so the computed
# reward-term values below are reproducible and their assumptions explicit.
BASE_HEIGHT_TARGET = 0.71   # nominal standing base height (model spawn height, m)
TARGET_FOOT_HEIGHT = 0.0    # feet assumed to target ground level (flat terrain, m)
TORQUE_LIMIT = 30.0         # matches each actuator's ctrlrange in scene.xml (N*m)
HIP_DEFAULT = 0.0           # assumed neutral/default hip joint angle (rad)

# Reward weights from the Reward Function sidebar table. The scalar total
# reward fed to PPO each step is the weighted sum of compute_reward_terms().
REWARD_WEIGHTS = {
    'lin_velocity_tracking': 7.5,
    'ang_velocity_tracking': 4.0,
    'lin_velocity_z': -0.5,
    'ang_velocity_xy': -0.06,
    'orientation': -6.0,
    'base_height': -10.0,
    'joint_acceleration': -2.5e-7,
    'action_rate': -0.01,
    'feet_air_time': 60.0,
    'joint_torque': -2.5e-5,
    'feet_contact_force': -0.01,
    'feet_distance': -100.0,
    'unbalance_feet_height': -60.0,
    'unbalance_feet_air_time': -300.0,
    'collision': -30.0,
    'joint_torque_limitation': -0.1,
    'target_feet_height': -6.0,
    'feet_position_x': -3.0,
    'hip_position': -1.5,
    'feet_contact_number': 2.5,
    'lin_velocity_smooth': -0.05,
    'survival': -0.05,
    'feet_velocity': -0.5,
}


def compute_total_reward(reward_terms):
    """Scalar reward = sum of each term's (raw value * its fixed weight)."""
    return float(sum(REWARD_WEIGHTS[k] * v for k, v in reward_terms.items()))


# Shared state
sim_state = {
    'model': None,
    'data': None,
    'running': False,
    'paused': False,
    'episode': 0,
    'time': 0.0,
    'total_time': 0.0,
    'proc': None,
    'lock': threading.Lock(),
    'renderer': None,
    'camera': None,
    'render_width': 800,
    'render_height': 600,
    'imu_site_id': None,
    'imu_gyro_adr': 0,
    'prev_action_display': [0.0] * 6,
    'controller_output_display': [0.0] * 6,
    'last_reward_terms': {},
    'last_total_reward': 0.0,
    # Reward-function tracking state (reset each episode in reset_episode()).
    'left_foot_geom_id': None,
    'right_foot_geom_id': None,
    'floor_geom_id': None,
    'total_mass': 0.0,
    'left_air_time': 0.0,
    'right_air_time': 0.0,
    'left_air_time_max': 0.0,
    'right_air_time_max': 0.0,
    'left_foot_height_max': 0.0,
    'right_foot_height_max': 0.0,
    'left_foot_z': 0.0,
    'right_foot_z': 0.0,
    'left_foot_x': 0.0,
    'right_foot_x': 0.0,
    'last_left_force': 0.0,
    'last_right_force': 0.0,
    'last_collision_count': 0,
    'prev_vxy': np.zeros(2),
    'prev_accel_xy': np.zeros(2),
    'last_accel_jerk': np.zeros(2),
    'prev_left_foot_pos': np.zeros(3),
    'prev_right_foot_pos': np.zeros(3),
    'last_foot_vel': (np.zeros(3), np.zeros(3)),
}

camera_config = {
    'distance': 4.0,
    'azimuth': 135,
    'elevation': -20,
}

render_options = {
    'grid': True,
    'inertia': False,
    'contact': False,
}

# Connected WebSocket clients
state_clients = set()
frame_clients = set()


def launch_stepping_control():
    """Launch stepping_control.py as a subprocess with a bidirectional pipe.

    Each control step, the server writes one real observation line to the
    subprocess's stdin (true closed-loop feedback) and reads back one action
    line from stdout -- see `build_observation_line` / the main sim loop.
    """
    cmd = [sys.executable, "stepping_control.py"]
    # On Windows, use CREATE_NEW_PROCESS_GROUP to allow killing child process
    kwargs = {
        'stdin': subprocess.PIPE,
        'stdout': subprocess.PIPE,
        'stderr': subprocess.PIPE,
        'text': True,
        'bufsize': 1,
    }
    if sys.platform == 'win32':
        kwargs['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP
    return subprocess.Popen(cmd, **kwargs)


def reset_episode():
    """Reset simulation to initial state."""
    model = sim_state['model']
    data = sim_state['data']
    mj.mj_resetData(model, data)
    # Base position: X, Y, Z (Z is the height/vertical axis: gravity acts
    # along -Z, and the model spawns the base at pos="0 0 0.71" in scene.xml)
    data.qpos[0] = 0.0   # X
    data.qpos[1] = 0.0   # Y
    data.qpos[2] = 0.71  # Z (height above floor)
    # Base orientation: quaternion (w, x, y, z) - identity = [1, 0, 0, 0]
    data.qpos[3] = 1.0  # w
    data.qpos[4] = 0.0  # x
    data.qpos[5] = 0.0  # y
    data.qpos[6] = 0.0  # z
    # Joint angles: 6 joints, all to 0
    for i in range(7, 13):
        data.qpos[i] = 0.0
    # Velocities are already zero after mj_resetData(); recompute derived
    # quantities (e.g. site/geom positions) for the new qpos.
    mj.mj_forward(model, data)
    sim_state['time'] = 0.0

    # Reset reward-function tracking state for the new episode.
    sim_state['left_air_time'] = 0.0
    sim_state['right_air_time'] = 0.0
    sim_state['left_air_time_max'] = 0.0
    sim_state['right_air_time_max'] = 0.0
    sim_state['left_foot_height_max'] = 0.0
    sim_state['right_foot_height_max'] = 0.0
    sim_state['last_left_force'] = 0.0
    sim_state['last_right_force'] = 0.0
    sim_state['last_collision_count'] = 0
    sim_state['prev_vxy'] = np.zeros(2)
    sim_state['prev_accel_xy'] = np.zeros(2)
    sim_state['last_accel_jerk'] = np.zeros(2)
    left_id = sim_state['left_foot_geom_id']
    right_id = sim_state['right_foot_geom_id']
    if left_id is not None and right_id is not None:
        sim_state['prev_left_foot_pos'] = data.geom_xpos[left_id].copy()
        sim_state['prev_right_foot_pos'] = data.geom_xpos[right_id].copy()
        sim_state['left_foot_z'] = data.geom_xpos[left_id][2]
        sim_state['right_foot_z'] = data.geom_xpos[right_id][2]
        sim_state['left_foot_x'] = data.geom_xpos[left_id][0]
        sim_state['right_foot_x'] = data.geom_xpos[right_id][0]
    sim_state['last_foot_vel'] = (np.zeros(3), np.zeros(3))


def compute_imu_and_gravity(model, data):
    """Return (imu_gyro, gravity_vector): real IMU angular velocity (from the
    gyro sensor) and the world gravity direction projected into the IMU frame.
    """
    imu_gyro = [0.0, 0.0, 0.0]
    gravity_vector = [0.0, 0.0, -1.0]
    imu_site_id = sim_state.get('imu_site_id')
    if imu_site_id is not None and imu_site_id >= 0:
        gyro_adr = sim_state['imu_gyro_adr']
        imu_gyro = data.sensordata[gyro_adr:gyro_adr + 3].tolist()
        R = data.site_xmat[imu_site_id].reshape(3, 3)
        gravity_vector = (R.T @ np.array([0.0, 0.0, -1.0])).tolist()
    return imu_gyro, gravity_vector


def compute_foot_phase(t):
    """50% duty-cycle square wave per foot: (left, right) in {0, 1}."""
    phase = (t % FOOT_PHASE_PERIOD) / FOOT_PHASE_PERIOD
    left = 1 if phase < 0.5 else 0
    right = 1 - left
    return left, right


def compute_foot_contacts(model, data):
    """Return (left_force, right_force, collision_count) from live contacts.

    left_force/right_force: summed normal contact force (N) between each
    foot geom and the floor geom. collision_count: number of other active
    contacts not involving the floor (treated as unwanted self-collisions).
    """
    left_force = 0.0
    right_force = 0.0
    collisions = 0
    left_id = sim_state['left_foot_geom_id']
    right_id = sim_state['right_foot_geom_id']
    floor_id = sim_state['floor_geom_id']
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


def update_reward_tracking(model, data):
    """Update running trackers (contacts, air time, max heights, velocity
    history) used by the reward terms. Must be called once per physics step
    (not just once per broadcast) so time-integrated quantities stay accurate.
    """
    dt = model.opt.timestep

    left_force, right_force, collisions = compute_foot_contacts(model, data)
    sim_state['last_left_force'] = left_force
    sim_state['last_right_force'] = right_force
    sim_state['last_collision_count'] = collisions

    left_id = sim_state['left_foot_geom_id']
    right_id = sim_state['right_foot_geom_id']
    left_pos = data.geom_xpos[left_id].copy()
    right_pos = data.geom_xpos[right_id].copy()
    sim_state['left_foot_z'] = left_pos[2]
    sim_state['right_foot_z'] = right_pos[2]
    sim_state['left_foot_x'] = left_pos[0]
    sim_state['right_foot_x'] = right_pos[0]

    # Air time: time since last ground contact, per foot.
    sim_state['left_air_time'] = 0.0 if left_force > 1e-6 else sim_state['left_air_time'] + dt
    sim_state['right_air_time'] = 0.0 if right_force > 1e-6 else sim_state['right_air_time'] + dt
    sim_state['left_air_time_max'] = max(sim_state['left_air_time_max'], sim_state['left_air_time'])
    sim_state['right_air_time_max'] = max(sim_state['right_air_time_max'], sim_state['right_air_time'])

    # Max foot height reached this episode.
    sim_state['left_foot_height_max'] = max(sim_state['left_foot_height_max'], left_pos[2])
    sim_state['right_foot_height_max'] = max(sim_state['right_foot_height_max'], right_pos[2])

    # Base xy velocity -> acceleration estimate -> jerk ("smoothness").
    vxy = np.array([data.qvel[0], data.qvel[1]])
    accel_xy = (vxy - sim_state['prev_vxy']) / dt
    sim_state['last_accel_jerk'] = accel_xy - sim_state['prev_accel_xy']
    sim_state['prev_accel_xy'] = accel_xy
    sim_state['prev_vxy'] = vxy

    # Foot velocity via finite difference of geom position.
    left_vel = (left_pos - sim_state['prev_left_foot_pos']) / dt
    right_vel = (right_pos - sim_state['prev_right_foot_pos']) / dt
    sim_state['last_foot_vel'] = (left_vel, right_vel)
    sim_state['prev_left_foot_pos'] = left_pos
    sim_state['prev_right_foot_pos'] = right_pos


def compute_reward_terms(model, data):
    """Compute all Reward Function sidebar elements from the live simulator
    state (raw, unweighted term values -- the sidebar's fixed weight column
    stays a static design constant).

    Several terms require design choices the simulator itself doesn't
    define (documented via the BASE_HEIGHT_TARGET / TARGET_FOOT_HEIGHT /
    TORQUE_LIMIT / HIP_DEFAULT constants, and the per-foot nominal support
    force f_max = total_mass * g / 2, assuming even double-stance loading).
    """
    imu_gyro, gravity_vector = compute_imu_and_gravity(model, data)

    vx, vy, vz = data.qvel[0], data.qvel[1], data.qvel[2]
    wx, wy, wz = data.qvel[3], data.qvel[4], data.qvel[5]
    vx_cmd = VELOCITY_COMMAND['vx_cmd']
    vy_cmd = VELOCITY_COMMAND['vy_cmd']
    yaw_cmd = VELOCITY_COMMAND['yaw_rate_cmd']

    lin_vel_err = (vx_cmd - vx) ** 2 + (vy_cmd - vy) ** 2
    ang_vel_err = (yaw_cmd - wz) ** 2

    joint_acc = data.qacc[6:12]
    torque = np.asarray(data.ctrl[:6]) if model.nu > 0 else np.zeros(6)
    action_rate = np.array(sim_state['controller_output_display']) - np.array(sim_state['prev_action_display'])

    left_force = sim_state['last_left_force']
    right_force = sim_state['last_right_force']
    f_max = sim_state['total_mass'] * 9.81 / 2.0  # nominal per-foot support load

    left_pos = data.geom_xpos[sim_state['left_foot_geom_id']]
    right_pos = data.geom_xpos[sim_state['right_foot_geom_id']]
    feet_dist_sq = float(np.sum((left_pos - right_pos) ** 2))

    # left_hip_roll, left_hip_pitch, right_hip_roll, right_hip_pitch
    hip_angles = np.array([data.qpos[7], data.qpos[8], data.qpos[10], data.qpos[11]])

    contact_count = int(left_force > 1e-6) + int(right_force > 1e-6)
    jerk = sim_state['last_accel_jerk']
    left_vel, right_vel = sim_state['last_foot_vel']

    return {
        'lin_velocity_tracking': math.exp(-4.0 * lin_vel_err),
        'ang_velocity_tracking': math.exp(-4.0 * ang_vel_err),
        'lin_velocity_z': vz ** 2,
        'ang_velocity_xy': wx ** 2 + wy ** 2,
        'orientation': gravity_vector[0] ** 2 + gravity_vector[1] ** 2,
        'base_height': abs(BASE_HEIGHT_TARGET - data.qpos[2]),
        'joint_acceleration': float(np.sum(joint_acc ** 2)),
        'action_rate': float(np.sum(action_rate ** 2)),
        'feet_air_time': sim_state['left_air_time'] + sim_state['right_air_time'],
        'joint_torque': float(np.sum(torque ** 2)),
        'feet_contact_force': (left_force - f_max) ** 2 + (right_force - f_max) ** 2,
        'feet_distance': feet_dist_sq,
        'unbalance_feet_height': abs(sim_state['left_foot_height_max'] - sim_state['right_foot_height_max']),
        'unbalance_feet_air_time': abs(sim_state['left_air_time_max'] - sim_state['right_air_time_max']),
        'collision': float(sim_state['last_collision_count']),
        'joint_torque_limitation': float(np.sum(np.maximum(np.abs(torque) - TORQUE_LIMIT, 0.0))),
        'target_feet_height': abs(TARGET_FOOT_HEIGHT - sim_state['left_foot_z'])
                               + abs(TARGET_FOOT_HEIGHT - sim_state['right_foot_z']),
        'feet_position_x': abs(sim_state['left_foot_x'] - sim_state['right_foot_x']),
        'hip_position': float(np.sum((hip_angles - HIP_DEFAULT) ** 2)),
        'feet_contact_number': float(contact_count),
        'lin_velocity_smooth': float(np.sum(jerk ** 2)),
        'survival': sim_state['time'],
        'feet_velocity': float(np.linalg.norm(left_vel) + np.linalg.norm(right_vel)),
    }


def broadcast_state():
    """Send current simulation state to all connected clients."""
    model = sim_state['model']
    data = sim_state['data']
    if model is None or data is None:
        return

    # IMU readings: angular velocity (gyro, in IMU/body frame) and the
    # gravity direction projected into the IMU frame (unit vector).
    imu_gyro, gravity_vector = compute_imu_and_gravity(model, data)

    # Foot phase reference: alternating 50% duty-cycle square wave per foot.
    foot_phase_left, foot_phase_right = compute_foot_phase(sim_state['time'])

    state_msg = {
        'episode': sim_state['episode'],
        'time': sim_state['time'],
        'total_time': sim_state['total_time'],
        'qpos': data.qpos.tolist()[:13],  # 7 base + 6 joints
        'qvel': data.qvel.tolist()[:12],
        'ctrl': data.ctrl.tolist()[:6] if model.nu > 0 else [],
        'imu_gyro': imu_gyro,
        'gravity_vector': gravity_vector,
        'velocity_command': VELOCITY_COMMAND,
        'foot_phase': {'left': foot_phase_left, 'right': foot_phase_right},
        'prev_action': sim_state['prev_action_display'],
        'controller_output': sim_state['controller_output_display'],
        'reward_terms': sim_state['last_reward_terms'],
        'total_reward': sim_state['last_total_reward'],
    }

    msg = json.dumps(state_msg)
    for client in list(state_clients):
        try:
            client.send(msg)
        except Exception:
            state_clients.discard(client)


def render_frame():
    """Render current simulation state using MuJoCo native renderer."""
    try:
        model = sim_state['model']
        data = sim_state['data']
        
        if model is None or data is None:
            return None
        
        width = sim_state['render_width']
        height = sim_state['render_height']

        # (Re)create renderer if missing or if the requested size changed
        renderer = sim_state['renderer']
        if renderer is None or renderer.width != width or renderer.height != height:
            if renderer is not None:
                renderer.close()
            sim_state['renderer'] = mj.Renderer(model, height=height, width=width)
            sim_state['camera'] = mj.MjvCamera()
            # Initialize camera
            sim_state['camera'].azimuth = camera_config['azimuth']
            sim_state['camera'].elevation = camera_config['elevation']
            sim_state['camera'].distance = camera_config['distance']
        
        renderer = sim_state['renderer']
        camera = sim_state['camera']
        
        # Update camera from config
        camera.azimuth = camera_config['azimuth']
        camera.elevation = camera_config['elevation']
        camera.distance = camera_config['distance']
        
        # Update scene with current camera
        renderer.update_scene(data, camera=camera)
        
        # Render
        pixels = renderer.render()
        
        # Convert to PNG and encode as base64
        img = Image.fromarray(pixels)
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        buf.seek(0)
        b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
        return f"data:image/png;base64,{b64}"
    except Exception as e:
        print(f"Render error: {e}", file=sys.stderr)
        return None


def broadcast_frame():
    """Render and send frame to all connected frame clients."""
    frame = render_frame()
    if frame:
        frame_msg = json.dumps({'frame': frame})
        for client in list(frame_clients):
            try:
                client.send(frame_msg)
            except Exception:
                frame_clients.discard(client)


def run_simulation():
    """Main simulation loop running in background thread."""
    model = mj.MjModel.from_xml_path("scene.xml")
    sim_state['model'] = model
    sim_state['data'] = mj.MjData(model)
    sim_state['running'] = True
    sim_state['episode'] = 0  # Reset episode counter when server starts
    sim_state['total_time'] = 0.0  # Reset cumulative time when server starts

    # Resolve the IMU site and its gyro sensor's address in sensordata once.
    imu_site_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, 'imu')
    sim_state['imu_site_id'] = imu_site_id if imu_site_id >= 0 else None
    gyro_sensor_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SENSOR, 'imu_gyro')
    sim_state['imu_gyro_adr'] = int(model.sensor_adr[gyro_sensor_id]) if gyro_sensor_id >= 0 else 0

    # Resolve foot/floor geom ids and total mass, used by the reward terms.
    sim_state['left_foot_geom_id'] = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, 'left_foot_nub')
    sim_state['right_foot_geom_id'] = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, 'right_foot_nub')
    sim_state['floor_geom_id'] = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, 'floor')
    sim_state['total_mass'] = float(np.sum(model.body_mass))

    print(f"[SIM] Server started. Episode counter reset to 0", flush=True)

    frame_counter = 0
    
    while sim_state['running']:
        sim_state['episode'] += 1
        print(f"[SIM] Starting episode {sim_state['episode']}", flush=True)
        reset_episode()

        proc = launch_stepping_control()
        sim_state['proc'] = proc

        try:
            # Reset the displayed previous-action / controller-output fields
            # at the start of each fresh episode (new subprocess == new policy
            # state, so its internal "previous action" also starts at zero).
            sim_state['prev_action_display'] = [0.0] * 6
            sim_state['controller_output_display'] = [0.0] * 6
            sim_state['last_reward_terms'] = {}
            sim_state['last_total_reward'] = 0.0

            # Reward for the action taken on the PREVIOUS step, sent as the
            # 25th field of the next observation line (true PPO feedback).
            # 0.0 on the episode's first line since there is no prior action.
            reward_prev = 0.0

            while sim_state['running'] and proc.poll() is None:
                if sim_state['paused']:
                    time.sleep(0.016)
                    continue

                with sim_state['lock']:
                    model = sim_state['model']
                    data = sim_state['data']

                    # Build a real observation from the CURRENT (pre-step)
                    # simulation state -- true closed-loop feedback.
                    imu_gyro, gravity_vector = compute_imu_and_gravity(model, data)
                    joint_pos = data.qpos[7:13]
                    joint_vel = data.qvel[6:12]
                    foot_left, foot_right = compute_foot_phase(sim_state['time'])
                    vel_cmd = (
                        VELOCITY_COMMAND['vx_cmd'],
                        VELOCITY_COMMAND['vy_cmd'],
                        VELOCITY_COMMAND['yaw_rate_cmd'],
                    )

                    obs_fields = (
                        [sim_state['time']] + list(imu_gyro) + list(gravity_vector)
                        + list(joint_pos) + list(joint_vel) + list(vel_cmd)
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

                    try:
                        angles = [float(p) for p in parts[1:7]]
                    except ValueError:
                        continue

                    # The action just received was computed using the
                    # subprocess's *previous* internal action as feedback;
                    # shift the display fields accordingly.
                    sim_state['prev_action_display'] = sim_state['controller_output_display']
                    sim_state['controller_output_display'] = angles

                    step_start = time.perf_counter()
                    data.ctrl[:6] = [a * TORQUE_SCALE for a in angles]
                    mj.mj_step(model, data)
                    sim_state['time'] += model.opt.timestep
                    sim_state['total_time'] += model.opt.timestep
                    update_reward_tracking(model, data)

                    # Compute this step's reward once; cache it for the state
                    # broadcast display and use it as `reward_prev` feedback
                    # to the policy on the NEXT observation line.
                    reward_terms = compute_reward_terms(model, data)
                    reward_prev = compute_total_reward(reward_terms)
                    sim_state['last_reward_terms'] = reward_terms
                    sim_state['last_total_reward'] = reward_prev

                    frame_counter += 1
                    
                    # Render frame every 4 steps (~125 Hz at 500 Hz sim)
                    if frame_counter % 4 == 0:
                        broadcast_frame()
                    
                    # Broadcast state (incl. IMU) every 5 steps -> 100 Hz at 500 Hz sim
                    if frame_counter % 5 == 0:
                        broadcast_state()

                    # Pace playback
                    elapsed = time.perf_counter() - step_start
                    time.sleep(max(0, model.opt.timestep - elapsed))

                    if data.qpos[2] < Z_FALL_THRESHOLD:
                        # Episode ended: send the final reward so the policy
                        # subprocess can finish its PPO update (advantage ->
                        # clipped objective -> gradient descent -> weight
                        # update) before this process is terminated below.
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
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()


@app.route('/')
def index():
    return render_template('viewer.html')


@app.route('/api/reset', methods=['POST'])
def api_reset():
    with sim_state['lock']:
        reset_episode()
    return jsonify({'status': 'ok'})


@app.route('/api/camera', methods=['POST'])
def api_camera():
    global camera_config
    from flask import request
    data = request.get_json()
    # Map camelCase from frontend to snake_case backend keys
    if 'cameraDistance' in data:
        camera_config['distance'] = data['cameraDistance']
    if 'cameraAzimuth' in data:
        camera_config['azimuth'] = data['cameraAzimuth']
    if 'cameraElevation' in data:
        camera_config['elevation'] = data['cameraElevation']
    return jsonify({'status': 'ok'})


@app.route('/api/render', methods=['POST'])
def api_render():
    global render_options
    from flask import request
    render_options.update(request.get_json())
    return jsonify({'status': 'ok'})


@app.route('/api/viewport', methods=['POST'])
def api_viewport():
    """Update the offscreen render resolution to match the browser viewport."""
    from flask import request
    data = request.get_json() or {}
    width = int(data.get('width', sim_state['render_width']))
    height = int(data.get('height', sim_state['render_height']))

    # Clamp to sane bounds (and the model's offwidth/offheight limits)
    width = max(MIN_RENDER_SIZE, min(MAX_RENDER_WIDTH, width))
    height = max(MIN_RENDER_SIZE, min(MAX_RENDER_HEIGHT, height))

    with sim_state['lock']:
        sim_state['render_width'] = width
        sim_state['render_height'] = height

    return jsonify({'status': 'ok', 'width': width, 'height': height})



@app.route('/api/pause', methods=['POST'])
def api_pause():
    from flask import request
    sim_state['paused'] = request.get_json().get('paused', False)
    return jsonify({'status': 'ok'})


@sock.route('/ws')
def websocket_state(ws):
    """WebSocket endpoint for state data streaming."""
    state_clients.add(ws)
    try:
        while True:
            data = ws.receive(timeout=None)
            if data is None:
                break
    except Exception:
        pass
    finally:
        state_clients.discard(ws)


@sock.route('/ws-frame')
def websocket_frame(ws):
    """WebSocket endpoint for frame streaming."""
    frame_clients.add(ws)
    try:
        while True:
            data = ws.receive(timeout=None)
            if data is None:
                break
    except Exception:
        pass
    finally:
        frame_clients.discard(ws)


if __name__ == '__main__':
    def cleanup():
        """Cleanup on exit."""
        print("\n[SHUTDOWN] Cleaning up...", flush=True)
        sim_state['running'] = False
        
        # Terminate child process if running
        if sim_state['proc'] is not None and sim_state['proc'].poll() is None:
            print("[SHUTDOWN] Terminating stepping_control subprocess...", flush=True)
            try:
                if sys.platform == 'win32':
                    # On Windows, kill the process group
                    os.killpg(os.getpgid(sim_state['proc'].pid), 9)
                else:
                    # On Unix, terminate and then kill
                    sim_state['proc'].terminate()
                    sim_state['proc'].wait(timeout=1.0)
            except (subprocess.TimeoutExpired, Exception) as e:
                print(f"[SHUTDOWN] Error terminating subprocess: {e}", flush=True)
                try:
                    if sys.platform == 'win32':
                        import signal as sig
                        os.kill(sim_state['proc'].pid, 9)
                    else:
                        sim_state['proc'].kill()
                except:
                    pass
        
        # Close WebSocket connections
        for ws in list(state_clients):
            try:
                ws.close()
            except:
                pass
        
        for ws in list(frame_clients):
            try:
                ws.close()
            except:
                pass
        
        print("[SHUTDOWN] Cleanup complete. Exiting.", flush=True)
        sys.exit(0)
    
    def signal_handler(signum, frame):
        """Handle Ctrl+C."""
        cleanup()
    
    signal.signal(signal.SIGINT, signal_handler)
    atexit.register(cleanup)
    
    # When Flask's reloader (use_reloader=True) is active, this script is executed
    # twice: once as the watcher/parent process and once as the actual server
    # child process (with WERKZEUG_RUN_MAIN set). Only start the simulation loop
    # in the real server process to avoid running two independent simulations.
    is_reloader_child = os.environ.get('WERKZEUG_RUN_MAIN') == 'true'
    if not is_reloader_child:
        print("Starting web viewer at http://localhost:5000")
        print("Open your browser and navigate to http://localhost:5000")
        print("Press Ctrl+C to stop", flush=True)
    else:
        # Start simulation in background thread (only in the active server process)
        sim_thread = threading.Thread(target=run_simulation, daemon=True)
        sim_thread.start()

    try:
        app.run(debug=True, host='127.0.0.1', port=5000, threaded=True, use_reloader=True)
    except KeyboardInterrupt:
        cleanup()


