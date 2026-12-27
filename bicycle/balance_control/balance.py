"""Plain PPO: gyro bicycle balances and follows random (speed, yaw rate) commands, standstill included.
Classical cascade balances, policy adds residuals on top.

    python balance.py --iters 1500                 # train, saves drive.pt
    python balance.py --play                       # drive, classical only: hold W throttle (release: slows to 0), S brake, A/D turn, Space push, H plots
    python balance.py --play --rl                  # same, plus drive.pt policy residuals
    python balance.py --play --nyc                 # drive in New York traffic
    python balance.py --play --nyc --mppi          # rides itself through New York traffic
    python balance.py --planner                    # window first: control (keys, MPPI, race), test type (track, fake nyc, navigation), options
"""
import argparse
import copy
import ctypes
import ctypes.wintypes
import os
import shutil
import sys
import time

import mujoco as mj
import mujoco.viewer
import numpy as np
import torch
import torch.nn as nn
from mujoco import rollout
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
SCENE = os.path.join(HERE, "..", "hardware", "scene.xml")
R_WHEEL = 0.311                            # m, tire radius
GYRO_TAU = 8.0                             # Nm, hoverboard hub (6.5", 36 V) direct drive, continuous
SCOPE_Y = {                                # fixed plot y ranges
    "tilt (deg)": (-5, 5),
    "steer_pos (deg)": (-10, 10), "wheel_spd (rpm)": (-400, 400), "gyro_trq (N-m)": (-10, 10),
    "gyro_spd (rpm)": (-700, 700), "vx (mph)": (-30, 30), "yaw rate (deg/s)": (-10, 10),
}
MAP_R = 60.0                               # m, minimap: bike to top edge
CAM_DIST, CAM_AZ, CAM_EL = 8.2, 4, -14    # start view: m, deg from bike heading, deg (behind bike)
CAM_RIGHT, CAM_UP = 1.3, 0.4               # start view: look this far right of / above bike, m (bike sits left of plots)
CAM_FOLLOW = 0.1                           # camera turns with bike: fraction of heading change per frame (~0.3 s, hides wobble)
SCOPE_LEN = 100                            # viewer plot history, viewer frames (3 s)
RPM = 60 / (2 * np.pi)                     # rad/s -> rpm, display only
MPH = 2.23694                              # m/s -> mph, display only
GYRO_MAX = 60.0                            # rad/s, ~70% of 36 V no-load (~85): torque fades to 0 here (DC motor curve)
DECIMATION = 10                            # 1 kHz physics, 100 Hz policy
SERVO_LAG = 0.8                            # motors reach this fraction of the target each policy step
GRAV_NOISE, GYRO_NOISE = 0.02, 0.02        # IMU noise on gravity (unit vec, ~1 deg incl. vibration) and gyro (rad/s, MEMS ~0.003, x6 margin)
ENC_NOISE = 0.01                           # rad, steer encoder noise
EP_STEPS = 2000                            # 20 s
PLAY_STEPS = 6000                          # 60 s, --play only
FALL_ROLL = 0.5                            # rad, |roll| past this = fell

INIT_ROLL, INIT_STEER, INIT_GYRO = 0.02, 0.2, 5.0    # reset noise: rad, rad, rad/s (gyro ~0 +- 48 rpm)
KEY_V = {0x57: 1.0, 0x53: -1.0}            # W / S (--play, Windows keys): forward, brake then reverse
A_THROTTLE, A_COAST, A_BRAKE = 3.0, 1.5, 5.0      # m/s^2: speed cmd toward held key, back to 0 on release, faster when key opposes motion
KEY_W = {0x41: 0.35, 0x44: -0.35}          # hold A / D: turn left / right, rad/s yaw cmd (env limiter caps it); release: straight
V_THROTTLE, V_REVERSE = 25 / 2.23694, 15 / 2.23694   # m/s, full-throttle speed cmd: forward 25 mph, reverse 15 mph
VIEW_RANGE = 100.0                         # m ahead of camera: farther shapes are not drawn (physics still sees them)
V_LEAD = 15 / 2.23694                      # m/s, speed cmd at most this far above real speed: 0 -> 25 mph jump makes bike fall

TRAIL_EVERY, TRAIL_LEN = 30, 200           # policy steps per trail point, points kept (60 s); drawing is slow: keep few

# Training commands: random (v, w) held a while, like a driver on WASD. Env limiter caps w to what bike can do.
CMD_HOLD = (100, 400)                      # policy steps a command is held (1-4 s)
CURRICULUM = [                             # (until iter, speed lo, hi (m/s), max yaw rate (rad/s), chance a command is stop)
    (250, 1.5, 1.5, 0.0, 0.0),             # straight, slow
    (500, 0.5, 11.2, 0.0, 0.0),            # straight, vary speed (up to 25 mph)
    (750, 0.5, 11.2, 0.3, 0.0),            # gentle turns
]
FINAL = (0.5, 11.2, 1.0, 0.2)              # after curriculum: hard turns, 20% of commands stop

# Classical cascade (baseline), policy adds residuals on top. Signs: roll + = lean right (top to -y),
# steer + = turn left, gyro torque + spins wheel +x and pushes frame -x.
L_WB = 0.996                               # m, wheelbase
MGH = 98.0                                 # Nm/rad, gravity roll stiffness (nominal m g h: 22.7 kg, h 0.44 m)
KP_ROLL, KD_ROLL = 250.0, 38.0             # gyro inner loop: Kp > MGH; wn ~5.6 rad/s, zeta ~0.7 (I_roll ~4.85)
K_MOM = 3.1e-4                             # rad per rad/s: lean that drains gyro speed, ~1 s outer loop (x1.64 roll-loop gain)
K_STEER = 1.8                              # steering roll stiffness / gravity stiffness
K_STEER_MAX = 4.0                          # rad/rad, steer gain cap: 1/v^2 blows up at low speed + steer lag = ringing
KD_STEER = 0.2                             # s, steer rate gain / stiffness
V_STEER = (1.0, 1.5)                       # m/s, steering takes over roll between (gyro owns low speed)
STEER_MAX = 0.5                            # rad, steer command clip
DELTA_FF_MAX = 0.28                        # rad, max feedforward steer for turns: rest of STEER_MAX left for balance
LEAN_MAX = np.radians(20)                  # rad, max turn lean (fall at FALL_ROLL ~29 deg): caps turn rate at high speed
LEAN_MAX_REV = np.radians(8)               # rad, same in reverse: gyro balances alone there, so gentle turns
KP_V, KI_V = 0.5, 0.3                      # rear speed PI: m/s per m/s, m/s per m
RES_REAR, RES_GYRO, RES_STEER = 1.0, 1.6, 0.1   # policy residual scales (~20% of range): rad/s, Nm, rad
# Split by frequency: steering owns steady roll + yaw when moving, gyro damps fast roll and drains itself
GYRO_FADE = 0.8                            # fraction of gyro roll stiffness removed when moving (steering holds lean)
K_DUMP = 0.017                             # Nm per rad/s: gyro drains its speed when moving (I_w / K ~3 s), steering absorbs reaction
TAU_WASH = 1.0                             # s, washout: moving gyro sees only roll changes, steady error is steering's job
KI_STEER = 0.5                             # 1/s, steering roll integral: no steady lean error
TAU_LEAN = 0.7                             # s, normal lean-in lag: roll integral ignores it (no wind-up in turns)
WC_YAW = 0.5                               # rad/s, yaw-rate loop bandwidth: yaw error -> lean (>=6x below steering roll loop)
TAU_CF = 2.0                               # s, complementary filter: gyro short term, accel long term (accel noise ~1 deg)
STEER_GAIN = (4, 8), (1, 8)                # steer servo stiffness multiplier at (4, 8) m/s: fast = tiny angles, tire forces push steer off
TAU_RATE, TAU_STEER_CMD = 0.03, 0.05       # s, low-pass on roll rate and on steer command

# Reference model: commands -> smooth references -> target closed-loop behavior
G = 9.81
TAU_V, TAU_W = 0.5, 0.15                   # s, first-order command filters (v_ref, w_ref); TAU_V 0.25: falls when braking
LAMBDA = 5.0                               # 1/s, roll sliding surface s = e_roll_rate + LAMBDA e_roll: e decays as exp(-LAMBDA t)
I_V_MAX, I_ROLL_MAX = 0.5, 0.2             # integrator clips (m, rad s): PI anti-windup
# LQR-style cost J = sum (err / max acceptable)^2 (Bryson), reward = exp(-J): always > 0, alive pays
SIG_S, SIG_V, SIG_W, SIG_GYRO = 0.2, 0.3, 0.2, 36.0   # rad/s, m/s, rad/s, rad/s
Q_GYRO = 0.1                               # slow loop: gyro wheel momentum drifts back to 0
R_EFFORT, R_RATE = 0.02, 0.05              # actuator effort, actuator bandwidth

PUSH_ITER = 750                          # start pushing at this iter
PUSH_F = (5.0, 15.0)                       # N, sideways on base_link (0.1 s: ~0.2-0.6 N m s roll impulse)
PUSH_LEN = 10                              # policy steps (0.1 s)
PUSH_GAP = (200, 500)                      # policy steps between pushes

RAND_MASS, RAND_FRIC, RAND_TAU, RAND_GYRO = 0.15, (0.6, 1.2), 0.1, 0.1   # domain randomization

OBS_DIM, ACT_DIM = 16, 3                   # errors, integrators, speed, steer, gyro speed, prev action, refs
HIDDEN = 64
N_ENVS, T = 256, 64                        # 16384 steps per update (physics-bound: more envs ~ same speed per sample)
GAMMA, LAM, CLIP, EPOCHS, MB, LR = 0.99, 0.95, 0.2, 5, 2048, 2e-4
BAND_T = 1.2                               # s, dark blue band (command): how far ahead it shows
BAND_START, BAND_W = 1.0, 0.2              # m, band start ahead of bike center (front wheel), width
BAND_MPPI, BAND_CMD = (0.05, 0.35, 1, 0.5), (0.02, 0.2, 0.65, 0.6)   # band colors: MPPI plan, command (darker)
BASE_H = 0.243                             # m, bike base above tire bottom
FRAME = 0.07                               # s real time between frames in max mode
BUTTON = 10, 220, 70, 36                    # px, max / 1x button: from left, from top, width, height
GPS_EVERY = 0.2                            # s real time between GPS map refreshes
VIEW_EVERY = 3                             # viewer refresh, in policy steps (33 fps)
UPDATE_THREADS = 4                         # torch threads in ppo_update (collect uses 1)
SAVE_EVERY = 10                            # checkpoint every N iters, plus at exit
STATE = mj.mjtState.mjSTATE_FULLPHYSICS    # [time, qpos, qvel] for this model
CONTROL = mj.mjtState.mjSTATE_CTRL | mj.mjtState.mjSTATE_XFRC_APPLIED   # [ctrl, xfrc] per env


def f4(x):
    """Number with 4 digits total, sign kept: +1.234, -12.34, +4775."""
    d = 4 - len(str(int(abs(x)))) if abs(x) >= 1 else 3
    return f"{x:+.{max(d, 0)}f}"


def quat_to_mat(q):
    """(N, 4) wxyz quaternions -> (N, 3, 3) rotation matrices."""
    w, x, y, z = q.T
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], axis=1).reshape(-1, 3, 3)


class VecEnv:
    """N bikes, stepped together in C threads by mujoco.rollout."""

    def __init__(self, n, rng, scene=SCENE):
        self.n, self.rng = n, rng
        self.pool = rollout.Rollout(nthread=os.cpu_count())
        self.load(scene)
        m = self.view_m = self.m                   # what the viewer shows (env 0)
        self.view_d = mj.MjData(m)
        self.S = np.zeros((n, mj.mj_stateSize(m, STATE)))
        self.t = np.zeros(n, dtype=int)
        self.prev = np.zeros((n, ACT_DIM))
        self.applied = np.zeros((n, ACT_DIM))      # lagged action actually sent to the motors
        self.cmd = np.zeros((n, 2))                # vx, w
        self.ref = np.zeros((n, 2))                # filtered command: v_ref, w_ref
        self.roll_ref = np.zeros(n)                # coordinated-turn lean + gyro-draining lean
        self.lean_exp = np.zeros(n)                # roll_ref with normal lean-in lag
        self.integ = np.zeros((n, 2))              # PI integrators: speed error, roll error
        self.roll_est = np.zeros(n)                # complementary-filter roll (controller's estimate)
        self.rate_f = np.zeros(n)                  # low-passed roll rate
        self.eroll_lp = np.zeros(n)                # slow roll error (washout: gyro ignores it when moving)
        self.steer_f = np.zeros(n)                 # low-passed steer command
        self.cmd_cfg = FINAL                       # (speed lo, hi, max yaw rate, chance of stop): curriculum sets
        self.cmd_t = np.zeros(n, dtype=int)        # next new command, policy step
        self.auto_cmd = True                       # False: someone else sets cmd (--play keys)
        self.trail = []                            # env 0 past positions (viewer)
        self.fast = None                           # play: True = max speed, False = real time. None: no button
        self.gps_t = 0.0                           # real time of last GPS map
        self.gps = None                            # gps(w, h) -> (h, w, 3) street map, set by world: always on, top right
        self.gps_click = None                      # gps_click(x, y, w, h): click on that map, px from its top left
        self.gps_at = 0, 0, 0, 0                   # where it is: px from left, from top, width, height
        self.route = self.stops = np.zeros((0, 2))   # planned route, stops: set by pilot (minimap)
        self.pushes = False                        # push on / off
        self.push_t = np.zeros(n, dtype=int)       # next push start, policy step
        self.push_f = np.zeros((n, 3))             # current push force (world)
        self.last_ctrl = np.zeros((n, m.nu))       # motor commands sent last step (viewer)
        self.cache = {}                            # per-state results (rotation): cleared when S changes

    def load(self, scene):
        """Physics runs in this scene. Viewer keeps the first one: later scene may leave out what is only looks. Same bike in both."""
        m = self.m = mj.MjModel.from_xml_path(scene)
        self.rear, self.gyro, self.steer = (m.actuator(a).id for a in
                                            ("rear_wheel_motor", "gyro_wheel_motor", "steering_motor"))
        jq = lambda j: m.joint(j).qposadr[0]
        jv = lambda j: m.joint(j).dofadr[0]
        self.q_steer = jq("steering_joint")
        self.v_rear, self.v_gyro, self.v_steer, self.v_front = (
            jv(j) for j in ("rear_wheel_joint", "gyro_wheel_joint", "steering_joint", "front_wheel_joint"))
        self.base = m.body("base_link").id
        self.tires = [m.geom("rear_tire").id, m.geom("front_tire").id]
        self.floor = m.geom("floor").id
        self.d = mj.MjData(m)            # scratch for resets
        self.datas = [mj.MjData(m) for _ in range(os.cpu_count())]
        # One model per env: masses, friction, motors differ. models[0] is self.m.
        self.models = [m] + [copy.deepcopy(m) for _ in range(self.n - 1)]
        self.nom = (m.body_mass.copy(), m.body_inertia.copy(), m.geom_friction.copy(),
                    m.actuator_gear.copy(), m.actuator_forcerange.copy())
        self.nctrl = mj.mj_stateSize(m, CONTROL)

    def place(self, roll, steer):
        """State with base rolled and steer turned, tires just above the floor."""
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        q0 = d.qpos[3:7].copy()                    # start pose from the scene (position, heading)
        mj.mju_mulQuat(d.qpos[3:7], q0, np.array([np.cos(roll / 2), np.sin(roll / 2), 0, 0]))
        d.qpos[self.q_steer] = steer
        mj.mj_kinematics(m, d)
        low = min(mj.mj_geomDistance(m, d, g, self.floor, 2.0, None) for g in self.tires)
        d.qpos[2] += 0.002 - low
        s = np.zeros(self.S.shape[1])
        mj.mj_getState(m, d, s, STATE)
        return s

    def randomize(self, i):
        """New masses, friction, motor strength for env i."""
        m, r = self.models[i], self.rng
        mass, inertia, fric, gear, frange = self.nom
        k = r.uniform(1 - RAND_MASS, 1 + RAND_MASS, m.nbody)
        m.body_mass[:] = mass * k
        m.body_inertia[:] = inertia * k[:, None]
        g = m.body("gyro_wheel").id
        m.body_inertia[g] *= r.uniform(1 - RAND_GYRO, 1 + RAND_GYRO)
        m.geom_friction[:] = fric
        m.geom_friction[self.tires, 0] = r.uniform(*RAND_FRIC, 2)
        m.actuator_gear[:], m.actuator_forcerange[:] = gear, frange
        m.actuator_gear[self.gyro, 0] *= r.uniform(1 - RAND_TAU, 1 + RAND_TAU)          # gyro torque
        m.actuator_forcerange[self.rear] *= r.uniform(1 - RAND_TAU, 1 + RAND_TAU)      # hub torque (gear would change speed)
        mj.mj_setConst(m, self.d)                  # refresh mass-derived constants

    def reset(self, i, t0=0):
        """New episode for env i. t0: start partway into the time limit (spreads resets out)."""
        r = self.rng
        self.randomize(i)
        self.t[i] = t0
        if self.auto_cmd:
            self.new_cmd(i)
        else:
            self.cmd[i] = 0.0
        roll0, steer0 = r.uniform(-INIT_ROLL, INIT_ROLL), r.uniform(-INIT_STEER, INIT_STEER)
        self.S[i] = self.place(roll0, steer0)
        self.roll_est[i], self.rate_f[i], self.steer_f[i], self.eroll_lp[i] = roll0, 0.0, steer0, 0.0
        v = r.uniform(0.0, 1.0) * self.cmd[i, 0]   # start moving, up to commanded speed
        nq = self.m.nq
        self.S[i, 1 + nq + 0] = v                  # base vx (world)
        self.S[i, 1 + nq + self.v_rear] = v / R_WHEEL
        self.S[i, 1 + nq + self.v_front] = v / R_WHEEL
        self.S[i, 1 + nq + self.v_gyro] = r.uniform(-INIT_GYRO, INIT_GYRO)
        self.prev[i], self.applied[i] = 0.0, 0.0
        if i == 0:
            self.trail = []
        self.ref[i], self.roll_ref[i], self.lean_exp[i], self.integ[i] = [v, 0.0], 0.0, 0.0, 0.0
        self.push_t[i], self.push_f[i] = t0 + r.integers(*PUSH_GAP), 0.0
        self.cache = {}

    def new_cmd(self, i):
        """Random (v, w) command for env i, held CMD_HOLD steps; sometimes stop."""
        v_lo, v_hi, w_max, p_stop = self.cmd_cfg
        r = self.rng
        self.cmd[i] = 0.0 if r.random() < p_stop else [r.uniform(v_lo, v_hi), r.uniform(-w_max, w_max)]
        self.cmd_t[i] = self.t[i] + r.integers(*CMD_HOLD)

    def rot(self, qpos):
        """Base rotation matrices of the current state (cached until S changes)."""
        if "R" not in self.cache:
            self.cache["R"] = quat_to_mat(qpos[:, 3:7])
        return self.cache["R"]

    def marks(self, scn):
        """Viewer overlay for env 0: blue trail."""
        if not self.trail or self.t[0] - self.trail_t >= TRAIL_EVERY:
            self.trail_t = self.t[0]
            self.trail = (self.trail + [np.r_[self.S[0, 1:3], 0.01]])[-TRAIL_LEN:]
        scn.ngeom = 0
        draw_trail(scn, self.trail)

    def qpos_qvel(self):
        nq = self.m.nq
        return self.S[:, 1:1 + nq], self.S[:, 1 + nq:]

    def errors(self, qpos, qvel, noise=False):
        """Controller errors from state (noisy = what sensors give): roll, roll rate, speed, yaw rate."""
        R = self.rot(qpos)
        up = R[:, 2]                                              # world up in base frame (IMU)
        w = qvel[:, 3:6].copy()                                   # base angular velocity (gyro)
        if noise:
            up = up + self.rng.normal(0, GRAV_NOISE, up.shape)
            w = w + self.rng.normal(0, GYRO_NOISE, w.shape)
        roll = np.arcsin(np.clip(up[:, 1], -1, 1))                # + = rotated about +x
        yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
        v = np.cos(yaw) * qvel[:, 0] + np.sin(yaw) * qvel[:, 1]   # forward speed
        yaw_rate = np.einsum("nj,nj->n", up, w)                   # world z spin
        return roll - self.roll_ref, w[:, 0], v - self.ref[:, 0], yaw_rate - self.ref[:, 1], v

    def obs(self):
        """What the controller sees: errors to the reference, PI integrators, speed, steer, gyro speed, refs."""
        qpos, qvel = self.qpos_qvel()
        e_roll, e_rate, e_v, e_w, v = self.errors(qpos, qvel, noise=True)
        steer = qpos[:, self.q_steer] + self.rng.normal(0, ENC_NOISE, self.n)
        return np.concatenate([
            np.stack([e_roll, e_rate, e_v, e_w], axis=1),
            self.integ,
            v[:, None],                                           # gain scheduling: speed
            np.sin(steer)[:, None], np.cos(steer)[:, None],       # steer angle, continuous
            qvel[:, [self.v_steer]],
            qvel[:, [self.v_gyro]] / GYRO_MAX,                    # gyro momentum, ~[-1, 1]
            self.prev,
            self.ref,                                             # feedforward
        ], axis=1)

    def classical(self, qpos, qvel):
        """Baseline cascade from sensor readings -> (rear wheel speed, gyro torque, steer angle)."""
        e_roll, rate, e_v, _, v = self.errors(qpos, qvel, noise=True)
        dt = DECIMATION * self.m.opt.timestep
        # Sensor filtering: complementary filter on roll, low-pass on rate
        a_cf = TAU_CF / (TAU_CF + dt)
        self.roll_est = a_cf * (self.roll_est + rate * dt) + (1 - a_cf) * (e_roll + self.roll_ref)
        self.rate_f += dt / (TAU_RATE + dt) * (rate - self.rate_f)
        e_roll, e_rate = self.roll_est - self.roll_ref, self.rate_f
        w_g = qvel[:, self.v_gyro]
        move = np.clip((np.abs(v) - V_STEER[0]) / (V_STEER[1] - V_STEER[0]), 0, 1)   # 0 standstill, 1 moving
        fade = move * (v > 0)                      # steering balances forward only: in reverse it first pushes wrong way
        # Rear: speed PI around reference feedforward
        rear = (self.ref[:, 0] - KP_V * e_v - KI_V * self.integ[:, 0]) / R_WHEEL
        # Gyro: roll PD + drain own speed. Moving: stiffness handed to steering, and steady roll error
        # washed out (high-pass), so no constant torque that would park the gyro at a high speed.
        self.eroll_lp += dt / (TAU_WASH + dt) * (e_roll - self.eroll_lp)
        e_gyro = e_roll - fade * self.eroll_lp
        tau = (1 - GYRO_FADE * fade) * KP_ROLL * e_gyro + KD_ROLL * e_rate - fade * K_DUMP * w_g
        # Steer: into the fall (PID on roll), gain ~ 1/v^2 (centrifugal ~ v^2), plus coordinated-turn feedforward
        vs = np.maximum(np.abs(v), V_STEER[0])
        k = np.minimum(K_STEER * G * L_WB / vs ** 2, K_STEER_MAX)
        steer = (-fade * k * (e_roll + KD_STEER * e_rate + KI_STEER * self.integ[:, 1])
                 + move * L_WB * self.ref[:, 1] / np.where(v < 0, -vs, vs))   # reverse: same yaw needs opposite steer
        return rear, tau, np.clip(steer, -STEER_MAX, STEER_MAX)

    def step(self, a):
        a = np.clip(a, -1.0, 1.0)
        self.applied += SERVO_LAG * (a - self.applied)
        qpos, qvel = self.qpos_qvel()
        rear, tau, steer = self.classical(qpos, qvel)
        ctrl = np.zeros((self.n, 1, self.nctrl))
        ctrl[:, 0, self.rear] = rear + RES_REAR * self.applied[:, 0]
        # Gyro: torque-speed curve, tau_max = GYRO_TAU (1 - |w| / GYRO_MAX) when speeding up, full when braking
        tau = np.clip(tau + RES_GYRO * self.applied[:, 1], -GYRO_TAU, GYRO_TAU)
        w_g = qvel[:, self.v_gyro]
        speeding = np.sign(tau) == np.sign(w_g)
        ctrl[:, 0, self.gyro] = np.where(speeding, tau * np.clip(1 - np.abs(w_g) / GYRO_MAX, 0, 1), tau)
        # Steer: continuous joint, target = nearest equivalent of the commanded angle
        q = qpos[:, self.q_steer]
        dt = DECIMATION * self.m.opt.timestep
        self.steer_f += dt / (TAU_STEER_CMD + dt) * (steer + RES_STEER * self.applied[:, 2] - self.steer_f)
        target = self.steer_f
        e_s = np.angle(np.exp(1j * (target - q)))
        ctrl[:, 0, self.steer] = q + np.interp(self.errors(qpos, qvel)[4], *STEER_GAIN) * e_s
        self.last_ctrl = ctrl[:, 0, :self.m.nu].copy()
        if self.pushes:
            for i in np.flatnonzero(self.t == self.push_t):     # new push: sideways in base frame
                R = quat_to_mat(qpos[i:i + 1, 3:7])[0]
                self.push_f[i] = R[:, 1] * self.rng.uniform(*PUSH_F) * self.rng.choice([-1, 1])
            for i in np.flatnonzero(self.t == self.push_t + PUSH_LEN):
                self.push_f[i] = 0.0
                self.push_t[i] = self.t[i] + self.rng.integers(*PUSH_GAP)
            xf = self.m.nu + 6 * self.base
            ctrl[:, 0, xf:xf + 3] = self.push_f
        states, _ = self.pool.rollout(self.models, self.datas, self.S, ctrl,
                                      control_spec=CONTROL, nstep=DECIMATION)
        self.S = states[:, -1].copy()
        self.cache = {}
        qpos, qvel = self.qpos_qvel()
        self.t += 1

        # Reference model: filtered commands, coordinated-turn lean (left turn = lean left = -roll),
        # plus slow outer loop: lean so gravity drains gyro speed (momentum management)
        # plus yaw-rate loop (yaw error -> lean, g/v plant gain) when moving
        # Command limiter: turn only as hard as steering can at this speed (feedforward steer <= DELTA_FF_MAX)
        dt = DECIMATION * self.m.opt.timestep
        if self.auto_cmd:
            for i in np.flatnonzero(self.t >= self.cmd_t):
                self.new_cmd(i)
        v = self.errors(qpos, qvel)[4]
        move = np.clip((np.abs(v) - V_STEER[0]) / (V_STEER[1] - V_STEER[0]), 0, 1)
        fade = move * (v > 0)
        vp = np.maximum(np.abs(v), 0.1)
        lean_max = np.where(v > 0, LEAN_MAX, LEAN_MAX_REV)
        w_max = move * np.minimum(vp * DELTA_FF_MAX / L_WB, G * np.tan(lean_max) / vp)   # steer limit, lean limit
        target = np.stack([self.cmd[:, 0], np.clip(self.cmd[:, 1], -w_max, w_max)], axis=1)
        self.ref += dt / np.array([TAU_V, TAU_W]) * (target - self.ref)
        e_w = self.errors(qpos, qvel)[3]
        roll_ref = (-move * np.arctan(self.ref[:, 0] * self.ref[:, 1] / G)          # turn lean only if steering can turn
                    + fade * WC_YAW * np.maximum(v, V_STEER[1]) / G * e_w       # too much left yaw -> lean right
                    - (1 - fade) * K_MOM * qvel[:, self.v_gyro])               # standstill, reverse: lean drains gyro
        roll_ref = np.clip(roll_ref, -0.35, 0.35)
        roll_ref_rate = (roll_ref - self.roll_ref) / dt
        self.roll_ref = roll_ref

        e_roll, e_rate, e_v, e_w, _ = self.errors(qpos, qvel)
        e_rate = e_rate - roll_ref_rate
        self.lean_exp += dt / TAU_LEAN * (roll_ref - self.lean_exp)
        self.integ += dt * np.stack([e_v, e_roll + roll_ref - self.lean_exp], axis=1)
        self.integ = np.clip(self.integ, -np.array([I_V_MAX, I_ROLL_MAX]), [I_V_MAX, I_ROLL_MAX])

        s = e_rate + LAMBDA * e_roll                          # roll sliding surface: damped decay
        cost = (
            (s / SIG_S) ** 2 +
            (e_v / SIG_V) ** 2 +
            (e_w / SIG_W) ** 2 +
            Q_GYRO * (qvel[:, self.v_gyro] / SIG_GYRO) ** 2 +   # momentum management
            R_EFFORT * np.sum(a ** 2, axis=1) +
            R_RATE * np.sum((a - self.prev) ** 2, axis=1)
        )
        reward = np.exp(-cost)
        self.err = np.abs(np.stack([e_v, e_w, e_roll + self.roll_ref], axis=1))   # stats: m/s, rad/s, rad
        self.prev = a
        fell = np.abs(e_roll + self.roll_ref) > FALL_ROLL
        return reward, fell, self.t >= EP_STEPS

    def minimap(self, w, h):
        """(h, w, 3) map image: bike in center, heading up. Streets gray, route red (dots: stops), ridden blue."""
        if getattr(self, "roads", None) is None:       # (end points, width) from scene boxes named road_*
            m, d = self.view_m, self.view_d
            self.roads = [(d.geom_xpos[g, :2] + np.array([[-1], [1]]) * m.geom_size[g, 0] * d.geom_xmat[g, [0, 3]], 2 * m.geom_size[g, 1])
                          for g in range(m.ngeom) if m.geom(g).name.startswith("road_")]
        px = h / MAP_R                                 # pixels per m at 2x size (shrunk at end: smooth lines)
        s, c = np.sin(self.cam_yaw), np.cos(self.cam_yaw)
        rot = np.array([[s, -c], [-c, -s]])            # world -> right, down on image
        to_px = lambda p: [tuple(q) for q in (p - self.S[0, 1:3]) @ rot * px + [w, h]]
        img = Image.new("RGB", (2 * w, 2 * h), (25, 30, 25))
        draw = ImageDraw.Draw(img)
        for ends, width in self.roads:
            draw.line(to_px(ends), (95, 95, 100), int(width * px))
        if len(self.route) > 4:
            draw.line(to_px(self.route[:1200:4]), (255, 60, 60), 5)
        for x, y in to_px(self.stops):
            draw.ellipse((x - 9, y - 9, x + 9, y + 9), (255, 60, 60))
        if len(self.trail) > 1:
            draw.line(to_px(np.array(self.trail)[:, :2]), (80, 180, 255), 5)
        draw.polygon([(w, h - 16), (w - 10, h + 12), (w + 10, h + 12)], (255, 255, 255))   # bike
        return np.asarray(img.resize((w, h), Image.BILINEAR))

    def button(self, vp):
        """[(place, image)] of max / 1x button: says what a click switches to, green in max mode. Empty if not in play."""
        if self.fast is None:
            return []
        x, y, w, h = BUTTON
        img = Image.new("RGB", (w, h), (30, 150, 70) if self.fast else (70, 70, 75))
        draw = ImageDraw.Draw(img)
        draw.rectangle((0, 0, w - 1, h - 1), outline=(230, 230, 230), width=2)
        draw.text((w / 2, h / 2), "1x" if self.fast else "max", (255, 255, 255), anchor="mm", font_size=20)
        return [(mj.MjrRect(vp.left + x, vp.bottom + vp.height - y - h, w, h), np.asarray(img))]

    def cull(self, cam):
        """Draw only shapes in front of camera, up to VIEW_RANGE. Others go to group 5, which viewer hides."""
        m = self.view_m
        if getattr(self, "groups", None) is None:
            self.groups = m.geom_group.copy()
        az, el = np.radians([cam.azimuth, cam.elevation])
        ahead = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        depth = (self.view_d.geom_xpos - cam.lookat) @ ahead + cam.distance
        seen = (depth > -m.geom_rbound) & (depth < VIEW_RANGE + m.geom_rbound) | (m.geom_rbound == 0)   # 0: floor plane
        m.geom_group[:] = np.where(seen, self.groups, 5)

    def show(self, viewer):
        qpos = self.S[0, 1:1 + self.m.nq]
        tilt = np.degrees(np.arcsin(np.clip(quat_to_mat(qpos[None, 3:7])[0, 2, 1], -1, 1)))
        with viewer.lock():
            mj.mj_setState(self.view_m, self.view_d, self.S[0], STATE)
            self.view_d.ctrl[:] = self.last_ctrl[0]
            mj.mj_forward(self.view_m, self.view_d)
            gyro_tau = self.view_d.actuator_force[self.gyro]      # torque on gyro wheel
            # Free cam follows bike position and heading: mouse spin, zoom, pan stay as offsets
            pos, R = qpos[:3].copy(), quat_to_mat(qpos[None, 3:7])[0]
            yaw = np.arctan2(R[1, 0], R[0, 0])
            if getattr(self, "cam_pos", None) is None:
                self.cam_yaw, az = yaw, yaw + np.radians(CAM_AZ)
                viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = CAM_DIST, np.degrees(az), CAM_EL
                viewer.cam.lookat[:] = pos + [CAM_RIGHT * np.sin(az), -CAM_RIGHT * np.cos(az), CAM_UP]
            else:
                turn = CAM_FOLLOW * np.angle(np.exp(1j * (yaw - self.cam_yaw)))
                self.cam_yaw += turn
                viewer.cam.azimuth += np.degrees(turn)
                az = np.radians(viewer.cam.azimuth)
                off = viewer.cam.lookat - self.cam_pos
                da = az - self.cam_az
                off[:2] = [np.cos(da) * off[0] - np.sin(da) * off[1], np.sin(da) * off[0] + np.cos(da) * off[1]]
                viewer.cam.lookat[:] = pos + off
            self.cam_pos, self.cam_az = pos, az
            self.cull(viewer.cam)
            viewer.opt.flags[mj.mjtVisFlag.mjVIS_CONVEXHULL] = 0   # H is also a viewer toggle
        qvel, c = self.S[0, 1 + self.m.nq:], self.last_ctrl[0]
        wrap = lambda a: np.degrees(np.angle(np.exp(1j * a)))   # rad -> deg, +-180
        vx = np.cos(yaw) * qvel[0] + np.sin(yaw) * qvel[1]
        yaw_rate = np.degrees(R[2] @ qvel[3:6])
        plots = [   # (title, [(line, value)]): measured vs commanded, like a scope
            ("tilt (deg)", [("tilt", tilt)]),
            ("steer_pos (deg)", [("pos", wrap(qpos[self.q_steer])), ("ctrl", wrap(c[self.steer]))]),
            ("wheel_spd (rpm)", [("spd", qvel[self.v_rear] * RPM), ("ctrl", c[self.rear] * RPM)]),
            ("gyro_trq (N-m)", [("trq", gyro_tau), ("ctrl", c[self.gyro])]),
            ("gyro_spd (rpm)", [("spd", qvel[self.v_gyro] * RPM)]),
            ("vx (mph)", [("vx", vx * MPH), ("cmd", self.cmd[0, 0] * MPH)]),
            ("yaw rate (deg/s)", [("rate", yaw_rate), ("cmd", np.degrees(self.cmd[0, 1]))]),
        ]
        if getattr(self, "figs", None) is None:
            self.hist = np.zeros((len(plots), 2, SCOPE_LEN))
            self.figs = []
            for title, lines in plots:
                f = mj.MjvFigure()
                mj.mjv_defaultFigure(f)
                f.title, f.flg_extend = title, 0          # 0: y range stays fixed
                f.range[0] = [-SCOPE_LEN * VIEW_EVERY * DECIMATION * self.m.opt.timestep, 0]   # x: last seconds
                f.range[1] = SCOPE_Y[title]                                       # y: fixed
                f.figurergba[:] = [0, 0, 0, 0.5]
                f.linergb[0], f.linergb[1] = [0.3, 0.7, 1.0], [1.0, 0.6, 0.2]     # measured blue, ctrl orange
                f.linergb[2] = [0.5, 0.5, 0.5]                                    # 0 reference, gray
                for i, (name, _) in enumerate(lines):
                    f.linename[i] = name
                f.linename[2] = "0"
                f.linedata[2, :4] = [f.range[0][0], 0, 0, 0]
                f.linepnt[2] = 2
                self.figs.append(f)
        self.hist = np.roll(self.hist, -1, axis=2)
        for k, (_, lines) in enumerate(plots):
            self.hist[k, :len(lines), -1] = [v for _, v in lines]
        dt = VIEW_EVERY * DECIMATION * self.m.opt.timestep
        t = np.linspace(-SCOPE_LEN, 0, SCOPE_LEN) * dt
        vp = viewer.viewport
        if not getattr(self, "plots_on", False):             # H: show / hide minimap and plots
            if getattr(self, "plots_drawn", False):          # clear once: each call waits for window to draw
                viewer.clear_figures()
                viewer.clear_images()
                self.plots_drawn, self.shown = False, None
            look = vp and (self.fast, vp.width, vp.height)
            gps_due = self.gps and time.perf_counter() - self.gps_t > GPS_EVERY
            if vp and (gps_due or look != getattr(self, "shown", None)):   # only when changed
                images, self.shown, self.gps_t = self.button(vp), look, time.perf_counter()
                if self.gps:
                    w, h = vp.width // 5, vp.height // 3
                    self.gps_at = vp.width - w, 0, w, h
                    images.append((mj.MjrRect(vp.left + vp.width - w, vp.bottom + vp.height - h, w, h), self.gps(w, h)))
                if images:
                    viewer.set_images(images)
        elif vp is not None:
            w, h = vp.width // 6, vp.height // 4             # 4 rows x 2 columns, right third (bike stays visible left)
            panes, self.gps_at = [], (vp.width - 2 * w, 0, w, h)
            viewer.set_images(self.button(vp) + [(mj.MjrRect(vp.left + vp.width - 2 * w, vp.bottom + vp.height - h, w, h), (self.gps or self.minimap)(w, h))])
            for k, (f, (_, lines)) in enumerate(zip(self.figs, plots)):
                for i, (name, v) in enumerate(lines):
                    f.linename[i] = f"{name} {f4(v)}"                # live value in legend, under title
                    f.linedata[i, 0:2 * SCOPE_LEN:2] = t
                    f.linedata[i, 1:2 * SCOPE_LEN:2] = self.hist[k, i]
                    f.linepnt[i] = SCOPE_LEN
                col, row = (k + 1) % 2, (k + 1) // 2         # top left slot: minimap
                rect = mj.MjrRect(vp.left + vp.width - (2 - col) * w, vp.bottom + vp.height - (row + 1) * h, w, h)
                panes.append((rect, f))
            viewer.set_figures(panes)
            self.plots_drawn = True
        sim, now = self.S[0, 0], time.perf_counter()
        if not getattr(self, "clock", None) or sim < self.clock[-1][0]:   # first frame or new ride: clocks restart
            self.real0, self.clock = now - sim, []
        self.clock = (self.clock + [(sim, now)])[-34:]   # last ~1 s of frames: live speed
        (s0, r0), real = self.clock[0], now - self.real0
        text = f"sim  {sim:.1f} s\nreal {real:.1f} s\nspeed x{(sim - s0) / max(now - r0, 1e-6):.2f}"
        viewer.set_texts((mj.mjtFontScale.mjFONTSCALE_150, mj.mjtGridPos.mjGRID_TOPLEFT, text, ""))
        viewer.sync()


class Norm:
    """Running mean / variance of observations."""

    def __init__(self):
        self.n, self.mean, self.var = 1e-4, np.zeros(OBS_DIM), np.ones(OBS_DIM)

    def __call__(self, x, update=True):
        if update:
            n = len(x)
            total = self.n + n
            delta = x.mean(0) - self.mean
            self.mean = self.mean + delta * n / total
            self.var = (self.var * self.n + x.var(0) * n + delta ** 2 * self.n * n / total) / total
            self.n = total
        x = np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -5.0, 5.0)
        return torch.as_tensor(x, dtype=torch.float32)


def mlp(n_out):
    return nn.Sequential(nn.Linear(OBS_DIM, HIDDEN), nn.ReLU(),
                         nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, n_out))


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.pi, self.v = mlp(ACT_DIM), mlp(1)
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), -1.2))   # std 0.3
        with torch.no_grad():
            self.pi[-1].weight *= 0.01   # start near action 0 = cruise, no torque, hold steer

    def dist(self, o):
        return torch.distributions.Normal(self.pi(o), self.log_std.exp())

    def value(self, o):
        return self.v(o).squeeze(-1)


def collect(env, obs, agent, norm, viewer):
    """T steps in every env. Returns (batch, next obs), or None if the viewer closed."""
    o_buf = torch.zeros(T, N_ENVS, OBS_DIM)
    a_buf = torch.zeros(T, N_ENVS, ACT_DIM)
    lp_buf, v_buf, r_buf, d_buf = (torch.zeros(T, N_ENVS) for _ in range(4))
    stats = {"falls": 0, "timeouts": 0, "ep_steps": [], "err": np.zeros(3)}
    start, dt = time.perf_counter(), DECIMATION * env.m.opt.timestep
    for t in range(T):
        o = norm(obs)
        with torch.no_grad():
            dist = agent.dist(o)
            a = dist.sample()
            o_buf[t], a_buf[t] = o, a
            lp_buf[t], v_buf[t] = dist.log_prob(a).sum(-1), agent.value(o)

        r, fell, timeout = env.step(a.numpy())
        obs = env.obs()
        boot = timeout & ~fell   # time limit, not failure: bootstrap
        if boot.any():
            with torch.no_grad():
                r[boot] += GAMMA * agent.value(norm(obs[boot], update=False)).numpy()
        done = fell | timeout
        stats["err"] += env.err.mean(0) / T
        stats["falls"] += int(fell.sum())
        stats["timeouts"] += int(timeout.sum())
        stats["ep_steps"] += list(env.t[done])
        for i in np.flatnonzero(done):
            env.reset(i)
        if done.any():
            obs = env.obs()
        r_buf[t], d_buf[t] = torch.as_tensor(r), torch.as_tensor(done, dtype=torch.float32)

        if viewer is not None and t % VIEW_EVERY == 0:
            if not viewer.is_running():
                return None
            with viewer.lock():
                env.marks(viewer.user_scn)
            env.show(viewer)
            wait = start + (t + 1) * dt - time.perf_counter()   # real-time pace
            if wait > 0:
                time.sleep(wait)
    with torch.no_grad():
        v_last = agent.value(norm(obs, update=False))

    adv, last = torch.zeros(T, N_ENVS), 0.0
    for t in reversed(range(T)):
        alive = 1.0 - d_buf[t]
        v_next = v_last if t == T - 1 else v_buf[t + 1]
        last = r_buf[t] + GAMMA * alive * v_next - v_buf[t] + GAMMA * LAM * alive * last
        adv[t] = last
    ret = adv + v_buf
    batch = (o_buf.reshape(-1, OBS_DIM), a_buf.reshape(-1, ACT_DIM),
             lp_buf.flatten(), adv.flatten(), ret.flatten())
    stats["reward"] = r_buf.mean().item()
    return batch, obs, stats


def ppo_update(agent, opt, batch):
    o, a, lp_old, adv, ret = batch
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(o)).split(MB):
            ratio = (agent.dist(o[idx]).log_prob(a[idx]).sum(-1) - lp_old[idx]).exp()
            pi_loss = -torch.min(ratio * adv[idx],
                                 ratio.clamp(1 - CLIP, 1 + CLIP) * adv[idx]).mean()
            v_loss = (agent.value(o[idx]) - ret[idx]).pow(2).mean()
            opt.zero_grad()
            (pi_loss + v_loss).backward()
            nn.utils.clip_grad_norm_(list(agent.pi.parameters()) + [agent.log_std], 0.5)
            nn.utils.clip_grad_norm_(agent.v.parameters(), 0.5)
            opt.step()
    return v_loss.item()


def load(path, agent, norm):
    ck = torch.load(path, weights_only=False)
    agent.load_state_dict(ck["agent"])
    norm.mean, norm.var, norm.n = ck["mean"], ck["var"], ck["n"]


def open_viewer(env, key_callback=None):
    """Passive viewer: side menus closed. H: show / hide minimap and plots."""
    def on_key(k):
        if k == ord("H"):
            env.plots_on = not getattr(env, "plots_on", False)
        elif key_callback:
            key_callback(k)

    return mujoco.viewer.launch_passive(env.view_m, env.view_d, show_left_ui=False, show_right_ui=False, key_callback=on_key)


def mouse_click(env, viewer):
    """(x, y) viewer px from top left where mouse was just clicked, else None. Viewer has no buttons of its own: ask Windows."""
    user, p = ctypes.windll.user32, ctypes.wintypes.POINT()
    down, start = bool(user.GetAsyncKeyState(1) & 0x8000), getattr(env, "mouse", None)   # start: where button went down
    if down == (start is not None):
        return None                                            # nothing changed
    user.GetCursorPos(ctypes.byref(p))
    env.mouse = (p.x, p.y) if down else None
    vp = viewer.viewport
    if down or vp is None or abs(p.x - start[0]) + abs(p.y - start[1]) > 8:   # moved: camera drag, no click
        return None
    win, title, size = user.GetForegroundWindow(), ctypes.create_unicode_buffer(64), ctypes.wintypes.RECT()
    user.GetWindowTextW(win, title, 64)
    if not title.value.startswith("MuJoCo"):
        return None
    user.ScreenToClient(win, ctypes.byref(p))
    user.GetClientRect(win, ctypes.byref(size))
    scale = vp.height / max(size.bottom, 1)                    # window px -> viewer px
    return p.x * scale, p.y * scale


def click(env, viewer):
    """Buttons drawn on viewer: max / 1x, GPS map."""
    q = mouse_click(env, viewer)
    if q is None:
        return
    inside = lambda r: 0 <= q[0] - r[0] <= r[2] and 0 <= q[1] - r[1] <= r[3]
    if inside(BUTTON):
        env.fast = not env.fast
    elif env.gps and inside(env.gps_at):
        x, y, w, h = env.gps_at
        env.gps_click(q[0] - x, q[1] - y, w, h)
        env.gps_t = 0.0                                        # redraw now


def draw_trail(scn, trail, rgba=(0.1, 0.5, 1, 1)):
    """Viewer overlay: line through points."""
    for a, b in zip(trail, trail[1:]):
        g = scn.geoms[scn.ngeom]
        mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.zeros(9), np.array(rgba, np.float32))
        mj.mjv_connector(g, mj.mjtGeom.mjGEOM_LINE, 3, a, b)
        scn.ngeom += 1


def draw_band(scn, env, p, dir=1, rgba=BAND_MPPI, lift=0.03):
    """Viewer overlay: blue band at tire bottom from front wheel through points p (n, 2). dir -1: reversing, band behind bike."""
    axes = env.rot(env.qpos_qvel()[0])[0]
    ahead = dir * axes[:2, 0] / np.linalg.norm(axes[:2, 0])
    front = env.S[0, 1:3] + BAND_START * ahead
    p = p[(p - front) @ ahead > 0.5]
    if len(p) == 0:
        return
    p = np.r_[[front], p]
    t = np.gradient(p, axis=0)
    side = BAND_W / 2 * np.c_[-t[:, 1], t[:, 0]] / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
    left, right = p + side, p - side
    up = axes[2]                                               # world z of bike axes
    z = env.S[0, 3] + dir * BAND_START * up[0] - BASE_H * up[2] + lift   # tire bottom, pitch + lean included
    for i in range(len(p) - 1):                                # flat strip: triangles share edges, so no seams
        for o, a, b in ((right[i], right[i + 1], left[i]), (left[i + 1], left[i], right[i + 1])):
            x, y = a - o, b - o                                # triangle o, o + x, o + y
            g = scn.geoms[scn.ngeom]
            mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_TRIANGLE, np.ones(3), np.array([*o, z]),
                            np.array([x[0], y[0], 0, x[1], y[1], 0, 0, 0, 1.0]), np.array(rgba, np.float32))
            g.emission, g.specular = 0.6, 0                    # flat color, no shine
            scn.ngeom += 1


def draw_cmd(scn, env):
    """Dark band, keys and MPPI: where commanded speed and yaw rate (filtered, limited) take the bike. Longer = faster, bends with yaw."""
    (v, w), axes, dt = env.ref[0], env.rot(env.qpos_qvel()[0])[0], 0.1
    yaw, dir = np.arctan2(axes[1, 0], axes[0, 0]), 1 if v >= 0 else -1
    a = yaw + w * dt * np.arange(round(BAND_T / dt))
    front = env.S[0, 1:3] + dir * BAND_START * np.array([np.cos(yaw), np.sin(yaw)])
    draw_band(scn, env, front + np.cumsum(v * dt * np.c_[np.cos(a), np.sin(a)], axis=0), dir, BAND_CMD, 0.04)   # just above MPPI band


def play(ckpt, rl=False, scene=SCENE, pilot=None, world=None):
    """Drive one bike, real time: classical only, or + policy residuals (mean action). W forward, S brake/reverse, A/D turn, Space push.
    pilot(env) -> (v, yaw rate) at 10 Hz replaces keys (pilot.manual True: keys, W up to pilot.v_max). world.step(env): moves traffic."""
    agent, norm = Agent(), Norm()
    if rl:
        load(ckpt, agent, norm)
    env = VecEnv(1, np.random.default_rng(), scene)
    env.pushes = True
    env.auto_cmd = False                   # keys set cmd
    env.fast = False
    env.reset(0)
    push, vx = [False], 0.0

    def on_key(k):
        if k == 32:                        # space: push
            push[0] = True

    viewer = open_viewer(env, key_callback=on_key)
    dt = DECIMATION * env.m.opt.timestep
    t_next, frame_t, view_t = time.perf_counter(), 0.0, 0.0    # real time of next step, of last frame; sim time in window
    try:
        while viewer.is_running():
            click(env, viewer)
            if env.view_d.time < view_t:          # viewer Reset button zeroed its time
                env.reset(0)
                view_t = 0.0
            keys = not pilot or getattr(pilot, "manual", False)
            if not keys:
                if env.t[0] % 10 == 0:
                    env.cmd[0] = pilot(env)
            else:
                down = lambda group: sum(r for k, r in group.items() if ctypes.windll.user32.GetAsyncKeyState(k) & 0x8000)
                v, v_key = env.cmd[0, 0], down(KEY_V)
                dv = (A_COAST if not v_key else A_BRAKE if v * v_key < 0 else A_THROTTLE) * dt
                v += np.clip(v_key * (getattr(pilot, "v_max", V_THROTTLE) if v_key > 0 else V_REVERSE) - v, -dv, dv)
                env.cmd[0] = [min(v, max(vx, 0) + V_LEAD), down(KEY_W)]
            if push[0]:
                env.push_t[0] = env.t[0]
            elif not env.push_f[0].any():
                env.push_t[0] = 1 << 30           # push only on space
            push[0] = False
            with torch.no_grad():
                a = agent.pi(norm(env.obs(), update=False)).numpy() if rl else np.zeros((1, ACT_DIM))
            if world:
                world.step(env)
            _, fell, _ = env.step(a)
            qpos, qvel = env.qpos_qvel()
            R = quat_to_mat(qpos[:, 3:7])[0]
            yaw = np.arctan2(R[1, 0], R[0, 0])
            vx = np.cos(yaw) * qvel[0, 0] + np.sin(yaw) * qvel[0, 1]
            if env.t[0] % 10 == 0:   # 10 Hz
                roll = np.degrees(np.arcsin(np.clip(R[2, 1], -1, 1)))
                line = (f"cmd vx{env.cmd[0, 0] * MPH:+.1f}mph w{env.cmd[0, 1]:+.2f}"
                        f" | vx{vx * MPH:+.2f}mph w{R[2] @ qvel[0, 3:6]:+.2f}"
                        f" roll{roll:+5.1f} steer{np.degrees(qpos[0, env.q_steer]):+5.0f}"
                        f" gyro{qvel[0, env.v_gyro]:+6.0f} t{env.t[0]}")
                print("\r" + line[:shutil.get_terminal_size().columns - 1], end="", flush=True)
            if fell[0] or (env.t[0] >= PLAY_STEPS and not pilot and not world):
                env.reset(0)
            now = time.perf_counter()
            if now - frame_t > FRAME if env.fast else env.t[0] % VIEW_EVERY == 0:
                frame_t = now
                with viewer.lock():   # W/S/A/D are also viewer toggles: hold them at default
                    viewer.opt.flags[mj.mjtVisFlag.mjVIS_STATIC] = 1          # D: world
                    viewer.opt.flags[mj.mjtVisFlag.mjVIS_AUTOCONNECT] = 0     # A
                    viewer.user_scn.flags[mj.mjtRndFlag.mjRND_WIREFRAME] = 0  # W
                    viewer.user_scn.flags[mj.mjtRndFlag.mjRND_SHADOW] = 1     # S
                    env.marks(viewer.user_scn)
                    if pilot:
                        pilot.draw(viewer.user_scn)
                    if keys:
                        draw_cmd(viewer.user_scn, env)
                env.show(viewer)
                view_t = env.view_d.time
            if env.fast:                          # max: no waiting
                t_next = time.perf_counter()
                continue
            t_next = max(t_next + dt, time.perf_counter() - 0.1)   # real time: slow step -> next ones catch up (max 0.1 s)
            time.sleep(max(0.0, t_next - time.perf_counter()))
    except KeyboardInterrupt:
        pass
    finally:
        viewer.close()
        env.pool.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=1500)
    p.add_argument("--view_train", action="store_true")
    p.add_argument("--play", action="store_true")
    p.add_argument("--rl", action="store_true", help="--play with policy residuals on top of classical")
    p.add_argument("--nyc", action="store_true", help="--play in New York traffic")
    p.add_argument("--mppi", action="store_true", help="--nyc: MPPI rides instead of keys")
    p.add_argument("--planner", action="store_true", help="pick test type and options in a window, then ride")
    p.add_argument("--load", help="checkpoint to resume / play (default drive.pt)")
    args = p.parse_args()

    path = os.path.join(HERE, "drive.pt")
    torch.set_num_threads(1)   # tiny batches: extra torch threads only cost time
    if args.nyc or args.planner:
        sys.path.insert(0, os.path.join(HERE, "..", "path_planning"))
        import nyc
        world, pilot = nyc.World(), None
        if args.planner:
            import trip
            pilot = world = trip.Trip()
        elif args.mppi:
            import nyc_pilot
            pilot = nyc_pilot.Pilot(world)
        return play(args.load or path, args.rl, nyc.build(track=args.planner), pilot, world)
    if args.play:
        return play(args.load or path, args.rl)
    torch.manual_seed(0)
    env = VecEnv(N_ENVS, np.random.default_rng(0))
    agent, norm = Agent(), Norm()
    if args.load:
        load(args.load, agent, norm)
    opt = torch.optim.Adam(agent.parameters(), lr=LR)

    viewer = None
    if args.view_train:   # shows env 0
        viewer = open_viewer(env)

    def save():   # write then swap: Ctrl+C mid-save can't corrupt drive.pt
        torch.save({"agent": agent.state_dict(), "mean": norm.mean, "var": norm.var,
                    "n": norm.n}, path + ".tmp")
        os.replace(path + ".tmp", path)

    stage = -1
    try:
        for it in range(args.iters):
            t0 = time.time()
            env.pushes = it >= PUSH_ITER
            k = next((k for k, c in enumerate(CURRICULUM) if it < c[0]), len(CURRICULUM))
            if k != stage:   # new stage: reset every env now
                stage = k
                env.cmd_cfg = CURRICULUM[k][1:] if k < len(CURRICULUM) else FINAL
                for i in range(N_ENVS):                    # staggered: episodes don't all end together
                    env.reset(i, t0=int(env.rng.integers(EP_STEPS)))
                obs = env.obs()
            out = collect(env, obs, agent, norm, viewer)
            if out is None:
                break
            batch, obs, s = out
            t1 = time.time()
            torch.set_num_threads(UPDATE_THREADS)   # big minibatches: threads help here
            v_loss = ppo_update(agent, opt, batch)
            torch.set_num_threads(1)
            if it % SAVE_EVERY == 0:
                save()
            t2 = time.time()
            ep = np.mean(s["ep_steps"]) * DECIMATION * env.m.opt.timestep if s["ep_steps"] else 0.0
            ends = s["falls"] + s["timeouts"]
            success = 100.0 * s["timeouts"] / ends if ends else 0.0   # episodes ended this iter that lasted full 20 s
            e_v, e_w, roll = s["err"]
            print(f"it {it:4d} st{stage} {t2 - t0:3.1f}s | rew {s['reward']:5.3f}"
                  f" | spd {e_v * MPH:4.2f}mph yaw {np.degrees(e_w):4.1f}d/s lean {np.degrees(roll):4.1f}d"
                  f" | fell {s['falls']:3d} done {s['timeouts']:3d} ok {success:3.0f}% ep {ep:4.1f}s"
                  f" | std {agent.log_std.exp().mean().item():.3f} vloss {v_loss:6.2f}",
                  flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        save()   # keep last iters too
        if viewer is not None:
            viewer.close()
        env.pool.close()


if __name__ == "__main__":
    main()
