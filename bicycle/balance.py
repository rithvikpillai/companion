"""Plain PPO: gyro bicycle balances and follows random city-like paths (straights, turns, speed changes), standstill included.
Classical path layer turns the path into (v, w) commands, classical cascade balances, policy adds residuals and sees the path ahead.

    python balance.py --iters 1500                 # train, saves city.pt
    python balance.py --play                       # watch city.pt on random paths, hold W/S speed cap (stays on release), Space push
    python balance.py --play --track               # same on oval race track
    python balance.py --play --squiggle            # crazy squiggle over the 50 x 50 m floor
    python balance.py --play --classical           # classical only (no policy)
"""
import argparse
import copy
import ctypes
import math
import os
import shutil
import time

import mujoco as mj
import mujoco.viewer
import numpy as np
import torch
import torch.nn as nn
from mujoco import rollout

HERE = os.path.dirname(os.path.abspath(__file__))
R_WHEEL = 0.311                            # m, tire radius
GYRO_TAU = 8.0                             # Nm, hoverboard hub (6.5", 36 V) direct drive, continuous
SCOPE_Y = {                                # fixed plot y ranges
    "x (m)": (-1, 1), "y (m)": (-1, 1), "tilt (deg)": (-5, 5),
    "steer_pos (deg)": (-10, 10), "wheel_spd (rpm)": (-400, 400), "gyro_trq (N-m)": (-10, 10),
    "gyro_spd (rpm)": (-700, 700), "vx (mph)": (-30, 30), "yaw rate (deg/s)": (-10, 10),
    "survival time (s)": (0, 20), "reward": (0, 1), "vloss": (0, 100),
}
CAM_SHIFT = 0.35                           # start view: look this x cam distance right of bike
SCOPE_LEN = 300                            # viewer plot history, policy steps (3 s)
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
KEY_RATE = {0x57: 5 / 2.23694, 0x53: -5 / 2.23694}   # hold W / S: speed cap +- 5 mph per s (--play, Windows keys); release: stays
V_CAP_MAX = 25 / 2.23694                   # m/s, --play speed cap range top (25 mph)
V_TRACK = 8 / 2.23694                      # m/s, --play --track start speed cap

# Path layer: path -> (v, w) commands. PID on cross-track error + curvature feedforward, speed from path profile
PATH_DS, PATH_LEN = 0.2, 4000              # m between path points, points (800 m: 60 s at 25 mph)
SEG_LEN = (5.0, 40.0)                      # m, straight length between turns
SEG_ANG = (np.radians(20), np.pi)          # rad, turn angle
R_TURN_MAX = 40.0                          # m, widest turn radius (tightest: curriculum r_min, steer limit ~3.6 m)
# --play paths: strong turns, fast (straight m, turn rad, widest radius m, lean rad, brake m/s^2, speed lo/hi m/s, tightest radius m)
PLAY_PATH = dict(seg_len=(3.0, 15.0), seg_ang=(np.radians(60), np.pi), r_max=12.0, lean=np.radians(18), brake=3.0)
PLAY_CFG = (4.0, 11.2, 4.0, 0.0)
SQUIG_HALF = 24.0                          # m, --squiggle: box half size (50 x 50 floor, 1 m margin)
SQUIG_STRAIGHT, SQUIG_R_MAX = (5.0, 30.0), 15.0   # m, road straights; widest turn radius (tightest: SQUIG_R)
SQUIG_90, SQUIG_S = 0.6, 0.25              # chance a turn is ~90 deg (80-100), chance it's an S-bend (two opposite turns)
SQUIG_FRAC, SQUIG_R = 0.3, 4.0             # training: share of path episodes that are squiggles (from iter 0), their tightest radius (m)
SQUIG_PLAY_V = (15 / 2.23694, 20 / 2.23694)   # m/s, --play --squiggle cruise speed (slows itself for tight turns)
LEAN_TURN = np.radians(15)                 # rad, speed cap in turns: v <= sqrt(g tan(LEAN_TURN) / |kappa|) (env limit LEAN_MAX)
A_BRAKE = 2.0                              # m/s^2, speed profile slows this hard before turns
WN_TRACK = 0.25                            # rad/s, path error loop (triple pole, PID): 2x below yaw loop (WC_YAW)
L_TRACK = 14.0                             # m, below WN_TRACK * L_TRACK speed: wn = v / L_TRACK (slow bike turns slowly)
IE_MAX = 20.0                              # m s, cross-track integral clip (anti-windup)
PREVIEW_T = 0.6                            # s, curvature feedforward read this far ahead: covers lean lag
W_TRACK = 1.0                              # rad/s, path turn cap (env limiter still applies)
PREVIEW = np.array([1, 2, 3, 5, 7, 10, 14, 20.0])   # m ahead: path points the policy sees, bike frame
E_LOST = 2.0                               # m off path = episode over (like a fall)
REF_T = 3.0                                # s, --play: reference line drawn this far ahead of bike
TRAIL_LEN = 1200                           # trail points (20 Hz -> 60 s)


def build_path(kap, spd, lean=LEAN_TURN, brake=A_BRAKE):
    """Curvature + target speed per point -> (points, heading, curvature, speed), from origin heading +x.
    Speed capped in turns (lean limit), then slowed ahead of them (A_BRAKE)."""
    kap, spd = np.asarray(kap[:PATH_LEN], float), np.asarray(spd[:PATH_LEN], float)
    head = np.r_[0.0, np.cumsum(kap[:-1]) * PATH_DS]
    pts = np.r_[np.zeros((1, 2)), np.cumsum(np.c_[np.cos(head), np.sin(head)][:-1] * PATH_DS, 0)]
    v = np.minimum(spd, np.sqrt(G * np.tan(lean) / np.maximum(np.abs(kap), 1e-6)))
    c, i = 2 * brake * PATH_DS, np.arange(PATH_LEN)                # brake: v^2 grows c per point going back
    v = np.sqrt(np.minimum.accumulate((v ** 2 + c * i)[::-1])[::-1] - c * i)
    return pts, head, kap, v


def random_path(rng, v_lo, v_hi, r_min, seg_len=SEG_LEN, seg_ang=SEG_ANG, r_max=R_TURN_MAX, **kw):
    """City-like: straight, then turn (radius r_min..R_TURN_MAX, either way), new target speed each pair. r_min inf = straight."""
    kap, spd = [], []
    while len(kap) < PATH_LEN:
        n0 = len(kap)
        kap += [0.0] * int(rng.uniform(*seg_len) / PATH_DS)
        if np.isfinite(r_min):
            rad = rng.uniform(r_min, max(r_min, r_max))
            kap += [rng.choice([-1.0, 1.0]) / rad] * int(rng.uniform(*seg_ang) * rad / PATH_DS)
        spd += [rng.uniform(v_lo, v_hi)] * (len(kap) - n0)
    return build_path(kap, spd, **kw)


def squiggle_path(rng, v_lo, v_hi, r_min):
    """Road-like run inside the SQUIG_HALF box: straights, then curved turns (often ~90 deg, sometimes S-bends);
    near the box edge, straight ends and the turn goes toward the center.
    Cruise speed v_lo..v_hi per path; speed plan slows for turns (lean limit) and brakes ahead of them."""
    x, y, h, kap, look = 0.0, 0.0, 0.0, [], 2 * r_min + 2           # look: room for a tight turn
    edge = lambda: max(abs(x + look * math.cos(h)), abs(y + look * math.sin(h))) > SQUIG_HALF
    center = lambda: math.copysign(1.0, -math.cos(h) * y + math.sin(h) * x + 1e-9)   # + = center on the left

    def go(k, n):                                                  # n points at curvature k
        nonlocal x, y, h
        for _ in range(n):
            kap.append(k)
            h += k * PATH_DS
            x, y = x + PATH_DS * math.cos(h), y + PATH_DS * math.sin(h)

    def turn(sgn, rad, n):                                         # arc; edge ahead -> tightest turn toward center
        while n > 0 or edge():
            go(center() / r_min if edge() else sgn / rad, 1)
            n -= 1

    while len(kap) < PATH_LEN:
        n = int(rng.uniform(*SQUIG_STRAIGHT) / PATH_DS)
        while n > 0 and not edge():                                # straight until length or edge ahead
            go(0.0, 1)
            n -= 1
        side = center() if edge() else rng.choice([-1.0, 1.0])
        bends = [side, -side] if rng.random() < SQUIG_S and not edge() else [side]
        for sgn in bends:
            rad = rng.uniform(r_min, SQUIG_R_MAX)
            ang = np.radians(rng.uniform(80, 100) if rng.random() < SQUIG_90 else rng.uniform(30, 150))
            turn(sgn, rad, int(ang * rad / PATH_DS))
    return build_path(kap, np.full(PATH_LEN, rng.uniform(v_lo, v_hi)), PLAY_PATH["lean"], PLAY_PATH["brake"])


def oval_path(rng, v_lo, v_hi, r_min):
    """Race track laps, CCW from origin heading +x: straights 20 m, half turns r ~8 m."""
    n = int(np.pi * 8 / PATH_DS)
    turn = [np.pi / (n * PATH_DS)] * n                             # exact half turn: laps close
    lap = [0.0] * 50 + turn + [0.0] * 100 + turn + [0.0] * 50
    kap = lap * (PATH_LEN // len(lap) + 1)
    return build_path(kap, [v_hi] * len(kap))


CURRICULUM = [                             # (until iter, speed lo, hi (m/s), min turn radius (m), chance of standstill), after: CITY
    (250, 1.5, 1.5, np.inf, 0.0),          # straight, slow
    (500, 0.5, 11.2, np.inf, 0.0),        # straight, vary speed (up to 25 mph)
    (750, 0.5, 11.2, 15.0, 0.0),          # gentle turns
]
CITY = (0.5, 11.2, 4.0, 0.2)               # final: tight turns (speed capped in them), 20% standstill episodes

# Classical cascade (baseline), policy adds residuals on top. Signs: roll + = lean right (top to -y),
# steer + = turn left, gyro torque + spins wheel +x and pushes frame -x.
L_WB = 0.996                               # m, wheelbase
MGH = 98.0                                 # Nm/rad, gravity roll stiffness (nominal m g h: 22.7 kg, h 0.44 m)
KP_ROLL, KD_ROLL = 250.0, 38.0             # gyro inner loop: Kp > MGH; wn ~5.6 rad/s, zeta ~0.7 (I_roll ~4.85)
K_MOM = 3.1e-4                             # rad per rad/s: lean that drains gyro speed, ~1 s outer loop (x1.64 roll-loop gain)
K_STEER = 1.5                              # steering roll stiffness / gravity stiffness
K_STEER_MAX = 4.0                          # rad/rad, steer gain cap: 1/v^2 blows up at low speed + steer lag = ringing
KD_STEER = 0.3                             # s, steer rate gain / stiffness
V_STEER = (1.0, 1.5)                       # m/s, steering takes over roll between (gyro owns low speed)
STEER_MAX = 0.5                            # rad, steer command clip
DELTA_FF_MAX = 0.28                        # rad, max feedforward steer for turns: rest of STEER_MAX left for balance
LEAN_MAX = np.radians(20)                  # rad, max turn lean (fall at FALL_ROLL ~29 deg): caps turn rate at high speed
KP_V, KI_V = 0.5, 0.3                      # rear speed PI: m/s per m/s, m/s per m
RES_REAR, RES_GYRO, RES_STEER = 1.0, 1.6, 0.1   # policy residual scales (~20% of range): rad/s, Nm, rad
# Split by frequency: steering owns steady roll + yaw when moving, gyro damps fast roll and drains itself
GYRO_FADE = 0.8                            # fraction of gyro roll stiffness removed when moving (steering holds lean)
K_DUMP = 0.017                             # Nm per rad/s: gyro drains its speed when moving (I_w / K ~3 s), steering absorbs reaction
TAU_WASH = 1.0                             # s, washout: moving gyro sees only roll changes, steady error is steering's job
KI_STEER = 0.5                             # 1/s, steering roll integral: no steady lean error
WC_YAW = 0.5                               # rad/s, yaw-rate loop bandwidth: yaw error -> lean (>=6x below steering roll loop)
TAU_CF = 2.0                               # s, complementary filter: gyro short term, accel long term (accel noise ~1 deg)
TAU_RATE, TAU_STEER_CMD = 0.03, 0.05       # s, low-pass on roll rate and on steer command

# Reference model: commands -> smooth references -> target closed-loop behavior
G = 9.81
TAU_V, TAU_W = 0.5, 0.3                    # s, first-order command filters (v_ref, w_ref)
LAMBDA = 5.0                               # 1/s, roll sliding surface s = e_roll_rate + LAMBDA e_roll: e decays as exp(-LAMBDA t)
I_V_MAX, I_ROLL_MAX = 0.5, 0.2             # integrator clips (m, rad s): PI anti-windup
# LQR-style cost J = sum (err / max acceptable)^2 (Bryson), reward = exp(-J): always > 0, alive pays
SIG_S, SIG_V, SIG_W, SIG_GYRO = 0.2, 0.3, 0.2, 36.0   # rad/s, m/s, rad/s, rad/s
SIG_E = 0.3                                # m, cross-track error
Q_GYRO = 0.1                               # slow loop: gyro wheel momentum drifts back to 0
R_EFFORT, R_RATE = 0.02, 0.05              # actuator effort, actuator bandwidth

PUSH_ITER = 750                          # start pushing at this iter
PUSH_F = (5.0, 15.0)                       # N, sideways on base_link (0.1 s: ~0.2-0.6 N m s roll impulse)
PUSH_LEN = 10                              # policy steps (0.1 s)
PUSH_GAP = (200, 500)                      # policy steps between pushes

RAND_MASS, RAND_FRIC, RAND_TAU, RAND_GYRO = 0.15, (0.6, 1.2), 0.1, 0.1   # domain randomization

OBS_DIM, ACT_DIM = 18 + 2 * len(PREVIEW), 3   # errors, integrators, speed, steer, gyro speed, prev action, refs, path
HIDDEN = 64
N_ENVS, T = 256, 64                        # 16384 steps per update (physics-bound: more envs ~ same speed per sample)
GAMMA, LAM, CLIP, EPOCHS, MB, LR = 0.99, 0.95, 0.2, 5, 2048, 2e-4
VIEW_EVERY = 1                             # viewer refresh, in policy steps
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

    def __init__(self, n, rng):
        m = self.m = mj.MjModel.from_xml_path(os.path.join(HERE, "scene.xml"))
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
        self.view_d = mj.MjData(m)       # what the viewer shows (env 0)
        nthread = os.cpu_count()
        self.datas = [mj.MjData(m) for _ in range(nthread)]
        self.pool = rollout.Rollout(nthread=nthread)
        # One model per env: masses, friction, motors differ. models[0] is self.m (viewer shows it).
        self.models = [m] + [copy.deepcopy(m) for _ in range(n - 1)]
        self.nom = (m.body_mass.copy(), m.body_inertia.copy(), m.geom_friction.copy(),
                    m.actuator_gear.copy(), m.actuator_forcerange.copy())
        self.nctrl = mj.mj_stateSize(m, CONTROL)
        self.rng = rng

        self.n = n
        self.S = np.zeros((n, mj.mj_stateSize(m, STATE)))
        self.t = np.zeros(n, dtype=int)
        self.prev = np.zeros((n, ACT_DIM))
        self.applied = np.zeros((n, ACT_DIM))      # lagged action actually sent to the motors
        self.cmd = np.zeros((n, 2))                # vx, w
        self.ref = np.zeros((n, 2))                # filtered command: v_ref, w_ref
        self.roll_ref = np.zeros(n)                # coordinated-turn lean + gyro-draining lean
        self.integ = np.zeros((n, 2))              # PI integrators: speed error, roll error
        self.roll_est = np.zeros(n)                # complementary-filter roll (controller's estimate)
        self.rate_f = np.zeros(n)                  # low-passed roll rate
        self.eroll_lp = np.zeros(n)                # slow roll error (washout: gyro ignores it when moving)
        self.steer_f = np.zeros(n)                 # low-passed steer command
        self.path_cfg = CITY                       # (speed lo, hi, min turn radius, chance of standstill): curriculum sets
        self.path_fn = random_path                 # (rng, v_lo, v_hi, r_min) -> path
        self.squig_frac = SQUIG_FRAC               # chance a path episode is a squiggle (stage speed, tight turns); --play: 0
        self.on_path = np.zeros(n, bool)           # False = standstill episode
        self.path_p = np.zeros((n, PATH_LEN, 2))   # points, heading, curvature, target speed
        self.path_h, self.path_k, self.path_v = (np.zeros((n, PATH_LEN)) for _ in range(3))
        self.pidx = np.zeros(n, int)               # nearest path point
        self.ie = np.zeros(n)                      # cross-track integral (m s)
        self.v_cap = np.full(n, np.inf)            # speed cap (--play W/S)
        self.trail = []                            # env 0 past positions (viewer, 20 Hz)
        self.pushes = False                        # push on / off
        self.push_t = np.zeros(n, dtype=int)       # next push start, policy step
        self.push_f = np.zeros((n, 3))             # current push force (world)
        self.track = np.zeros(n)
        self.last_ctrl = np.zeros((n, m.nu))       # motor commands sent last step (viewer)
        self.reward = np.zeros(n)                  # last step reward (viewer)
        self.vloss = 0.0                           # last PPO value loss, set by main (viewer)
        self.pan_locked = False                    # viewer: True = pan fixed on bike, spin free (--play)
        self.cache = {}                            # per-state results (rotation, path geometry): cleared when S changes

    def place(self, roll, steer):
        """State with base rolled and steer turned, tires just above the floor."""
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        d.qpos[3:7] = [np.cos(roll / 2), np.sin(roll / 2), 0, 0]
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
        cfg = self.path_cfg
        self.on_path[i] = r.random() >= cfg[3]
        if self.on_path[i]:
            squig = r.random() < self.squig_frac
            self.path_p[i], self.path_h[i], self.path_k[i], self.path_v[i] = (
                squiggle_path(r, cfg[0], cfg[1], SQUIG_R) if squig else self.path_fn(r, *cfg[:3]))
        self.pidx[i], self.ie[i] = 0, 0.0
        self.cmd[i] = [min(self.path_v[i, 0], self.v_cap[i]), 0.0] if self.on_path[i] else 0.0
        roll0, steer0 = r.uniform(-INIT_ROLL, INIT_ROLL), r.uniform(-INIT_STEER, INIT_STEER)
        self.S[i] = self.place(roll0, steer0)
        self.roll_est[i], self.rate_f[i], self.steer_f[i], self.eroll_lp[i] = roll0, 0.0, steer0, 0.0
        v = r.uniform(0.0, 1.0) * self.cmd[i, 0]   # start moving, up to commanded speed
        nq = self.m.nq
        self.S[i, 1 + nq + 0] = v                  # base vx (world)
        self.S[i, 1 + nq + self.v_rear] = v / R_WHEEL
        self.S[i, 1 + nq + self.v_front] = v / R_WHEEL
        self.S[i, 1 + nq + self.v_gyro] = r.uniform(-INIT_GYRO, INIT_GYRO)
        self.t[i], self.prev[i], self.applied[i] = t0, 0.0, 0.0
        if i == 0:
            self.trail = []
        self.ref[i], self.roll_ref[i], self.integ[i] = [v, 0.0], 0.0, 0.0
        self.push_t[i], self.push_f[i] = t0 + r.integers(*PUSH_GAP), 0.0
        self.cache = {}

    def rot(self, qpos):
        """Base rotation matrices of the current state (cached until S changes)."""
        if "R" not in self.cache:
            self.cache["R"] = quat_to_mat(qpos[:, 3:7])
        return self.cache["R"]

    def path_geom(self, qpos):
        """Nearest path point (searched near last), cross-track e (+ = left), heading error, path ahead in bike frame.
        Zero when not on a path. Cached until S changes."""
        if "geom" in self.cache:
            return self.cache["geom"]
        r, pos = np.arange(self.n), qpos[:, :2]
        R = self.rot(qpos)
        yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
        win = np.clip(self.pidx[:, None] + np.arange(-5, 40), 0, PATH_LEN - 1)
        self.pidx = win[r, np.argmin(np.sum((self.path_p[r[:, None], win] - pos[:, None]) ** 2, -1), 1)]
        th = self.path_h[r, self.pidx]
        d = pos - self.path_p[r, self.pidx]
        e = np.cos(th) * d[:, 1] - np.sin(th) * d[:, 0]
        psi = np.angle(np.exp(1j * (yaw - th)))
        k = np.minimum(self.pidx[:, None] + (PREVIEW / PATH_DS).astype(int), PATH_LEN - 1)
        p = self.path_p[r[:, None], k] - pos[:, None]
        c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
        ahead = np.concatenate([c * p[..., 0] + s * p[..., 1], -s * p[..., 0] + c * p[..., 1]], axis=1)
        on = self.on_path
        self.cache["geom"] = np.where(on, e, 0.0), np.where(on, psi, 0.0), np.where(on[:, None], ahead, 0.0)
        return self.cache["geom"]

    def marks(self, scn):
        """Viewer overlay for env 0: blue trail, red path from start to REF_T s ahead."""
        if self.t[0] % 5 == 0:
            self.trail = (self.trail + [np.r_[self.S[0, 1:3], 0.01]])[-TRAIL_LEN:]
        end = min(self.pidx[0] + int(max(self.ref[0, 0], 1.0) * REF_T / PATH_DS), PATH_LEN - 1)
        idx = np.arange(max(0, end - 3 * TRAIL_LEN), end + 1, 3)
        ref = list(np.c_[self.path_p[0, idx], np.full(len(idx), 0.01)]) if self.on_path[0] else []
        draw_marks(scn, self.trail, ref)

    def follow(self, qpos, qvel, dt):
        """Path layer: w = v kappa(ahead) - 3 wn psi - (3 wn^2 e + wn^3 ie) / v -> (s + wn)^3 on e; v from path profile.
        Sets cmd on path envs, returns cross-track e."""
        e, psi, _ = self.path_geom(qpos)
        v = self.errors(qpos, qvel)[4]
        r = np.arange(self.n)
        j = np.minimum(self.pidx + (np.maximum(v, 0) * PREVIEW_T / PATH_DS).astype(int), PATH_LEN - 1)
        self.ie = np.clip(self.ie + dt * e, -IE_MAX, IE_MAX)
        wn = np.clip(v / L_TRACK, 0.02, WN_TRACK)
        w = v * self.path_k[r, j] - 3 * wn * psi - (3 * wn ** 2 * e + wn ** 3 * self.ie) / np.maximum(v, 1.0)
        cmd = np.stack([np.minimum(self.path_v[r, j], self.v_cap), np.clip(w, -W_TRACK, W_TRACK)], axis=1)
        self.cmd[self.on_path] = cmd[self.on_path]
        return e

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
        e, psi, ahead = self.path_geom(qpos)
        return np.concatenate([
            np.stack([e_roll, e_rate, e_v, e_w], axis=1),
            self.integ,
            v[:, None],                                           # gain scheduling: speed
            np.sin(steer)[:, None], np.cos(steer)[:, None],       # steer angle, continuous
            qvel[:, [self.v_steer]],
            qvel[:, [self.v_gyro]] / GYRO_MAX,                    # gyro momentum, ~[-1, 1]
            self.prev,
            self.ref,                                             # feedforward
            np.stack([e, psi], axis=1), ahead,                    # path: cross-track, heading error, points ahead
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
        fade = np.clip((v - V_STEER[0]) / (V_STEER[1] - V_STEER[0]), 0, 1)   # 0 standstill, 1 moving
        # Rear: speed PI around reference feedforward
        rear = (self.ref[:, 0] - KP_V * e_v - KI_V * self.integ[:, 0]) / R_WHEEL
        # Gyro: roll PD + drain own speed. Moving: stiffness handed to steering, and steady roll error
        # washed out (high-pass), so no constant torque that would park the gyro at a high speed.
        self.eroll_lp += dt / (TAU_WASH + dt) * (e_roll - self.eroll_lp)
        e_gyro = e_roll - fade * self.eroll_lp
        tau = (1 - GYRO_FADE * fade) * KP_ROLL * e_gyro + KD_ROLL * e_rate - fade * K_DUMP * w_g
        # Steer: into the fall (PID on roll), gain ~ 1/v^2 (centrifugal ~ v^2), plus coordinated-turn feedforward
        vs = np.maximum(v, V_STEER[0])
        k = np.minimum(K_STEER * G * L_WB / vs ** 2, K_STEER_MAX)
        steer = fade * (-k * (e_roll + KD_STEER * e_rate + KI_STEER * self.integ[:, 1]) + L_WB * self.ref[:, 1] / vs)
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
        ctrl[:, 0, self.steer] = q + np.angle(np.exp(1j * (target - q)))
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
        e_path = self.follow(qpos, qvel, dt)                  # path -> cmd
        v = self.errors(qpos, qvel)[4]
        fade = np.clip((v - V_STEER[0]) / (V_STEER[1] - V_STEER[0]), 0, 1)
        vp = np.maximum(v, 0.1)
        w_max = fade * np.minimum(vp * DELTA_FF_MAX / L_WB, G * np.tan(LEAN_MAX) / vp)   # steer limit, lean limit
        target = np.stack([self.cmd[:, 0], np.clip(self.cmd[:, 1], -w_max, w_max)], axis=1)
        self.ref += dt / np.array([TAU_V, TAU_W]) * (target - self.ref)
        e_w = self.errors(qpos, qvel)[3]
        roll_ref = (-fade * np.arctan(self.ref[:, 0] * self.ref[:, 1] / G)          # turn lean only if steering can turn
                    + fade * WC_YAW * np.maximum(v, V_STEER[1]) / G * e_w       # too much left yaw -> lean right
                    - (1 - fade) * K_MOM * qvel[:, self.v_gyro])               # standstill: lean drains gyro
        roll_ref = np.clip(roll_ref, -0.35, 0.35)
        roll_ref_rate = (roll_ref - self.roll_ref) / dt
        self.roll_ref = roll_ref

        e_roll, e_rate, e_v, e_w, _ = self.errors(qpos, qvel)
        e_rate = e_rate - roll_ref_rate
        self.integ += dt * np.stack([e_v, e_roll], axis=1)
        self.integ = np.clip(self.integ, -np.array([I_V_MAX, I_ROLL_MAX]), [I_V_MAX, I_ROLL_MAX])

        s = e_rate + LAMBDA * e_roll                          # roll sliding surface: damped decay
        cost = (
            (s / SIG_S) ** 2 +
            (e_v / SIG_V) ** 2 +
            (e_w / SIG_W) ** 2 +
            (e_path / SIG_E) ** 2 +
            Q_GYRO * (qvel[:, self.v_gyro] / SIG_GYRO) ** 2 +   # momentum management
            R_EFFORT * np.sum(a ** 2, axis=1) +
            R_RATE * np.sum((a - self.prev) ** 2, axis=1)
        )
        reward = np.exp(-cost)
        self.track = np.exp(-(e_path / SIG_E) ** 2)
        self.err = np.abs(np.stack([e_path, e_v, e_w, e_roll + self.roll_ref], axis=1))   # stats: m, m/s, rad/s, rad
        self.lost = np.abs(e_path) > E_LOST
        self.reward = reward
        self.prev = a
        fell = (np.abs(e_roll + self.roll_ref) > FALL_ROLL) | self.lost   # rolled past FALL_ROLL, or lost path
        return reward, fell, self.t >= EP_STEPS

    def show(self, viewer):
        qpos = self.S[0, 1:1 + self.m.nq]
        tilt = np.degrees(np.arcsin(np.clip(quat_to_mat(qpos[None, 3:7])[0, 2, 1], -1, 1)))
        with viewer.lock():
            mj.mj_setState(self.m, self.view_d, self.S[0], STATE)
            self.view_d.ctrl[:] = self.last_ctrl[0]
            mj.mj_forward(self.m, self.view_d)
            gyro_tau = self.view_d.actuator_force[self.gyro]      # torque on gyro wheel
            # Free cam follows bike: pan offset kept, turns with camera azimuth
            pos, az = qpos[:3].copy(), np.radians(viewer.cam.azimuth)
            if getattr(self, "cam_pos", None) is None or self.pan_locked:   # look right of bike, bike sits on left
                right = np.array([np.sin(az), -np.cos(az), 0.0])
                viewer.cam.lookat[:] = pos + CAM_SHIFT * viewer.cam.distance * right
            else:
                off = viewer.cam.lookat - self.cam_pos
                da = az - self.cam_az
                off[:2] = [np.cos(da) * off[0] - np.sin(da) * off[1], np.sin(da) * off[0] + np.cos(da) * off[1]]
                viewer.cam.lookat[:] = pos + off
            self.cam_pos, self.cam_az = pos, az
        qvel, c = self.S[0, 1 + self.m.nq:], self.last_ctrl[0]
        wrap = lambda a: np.degrees(np.angle(np.exp(1j * a)))   # rad -> deg, +-180
        R = quat_to_mat(qpos[None, 3:7])[0]
        yaw = np.arctan2(R[1, 0], R[0, 0])
        vx = np.cos(yaw) * qvel[0] + np.sin(yaw) * qvel[1]
        yaw_rate = np.degrees(R[2] @ qvel[3:6])
        plots = [   # (title, [(line, value)]): measured vs commanded, like a scope
            ("x (m)", [("x", qpos[0])]),
            ("y (m)", [("y", qpos[1])]),
            ("tilt (deg)", [("tilt", tilt)]),
            ("steer_pos (deg)", [("pos", wrap(qpos[self.q_steer])), ("ctrl", wrap(c[self.steer]))]),
            ("wheel_spd (rpm)", [("spd", qvel[self.v_rear] * RPM), ("ctrl", c[self.rear] * RPM)]),
            ("gyro_trq (N-m)", [("trq", gyro_tau), ("ctrl", c[self.gyro])]),
            ("gyro_spd (rpm)", [("spd", qvel[self.v_gyro] * RPM)]),
            ("vx (mph)", [("vx", vx * MPH), ("cmd", self.cmd[0, 0] * MPH)]),
            ("yaw rate (deg/s)", [("rate", yaw_rate), ("cmd", np.degrees(self.cmd[0, 1]))]),
            ("survival time (s)", [("t", self.t[0] * DECIMATION * self.m.opt.timestep)]),   # algorithm row
            ("reward", [("r", self.reward[0])]),
            ("vloss", [("v", self.vloss)]),
        ]
        if getattr(self, "figs", None) is None:
            self.hist = np.zeros((len(plots), 2, SCOPE_LEN))
            self.alg = []                                # algorithm row: full history since viewer start
            self.figs = []
            for title, lines in plots:
                f = mj.MjvFigure()
                mj.mjv_defaultFigure(f)
                f.title, f.flg_extend = title, 0          # 0: y range stays fixed
                f.range[0] = [-SCOPE_LEN * DECIMATION * self.m.opt.timestep, 0]   # x: last seconds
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
        dt = DECIMATION * self.m.opt.timestep
        t = np.linspace(-SCOPE_LEN, 0, SCOPE_LEN) * dt
        n_alg = 3                                        # last row: x from 0, growing
        self.alg_t = getattr(self, "alg_t", -dt) + dt    # time since viewer start
        self.alg.append([self.alg_t] + [l[0][1] for _, l in plots[-n_alg:]])
        if len(self.alg) > 1000:                         # keep <= 1000 points: drop every other
            self.alg = self.alg[::2]
        A = np.array(self.alg)
        vp = viewer.viewport
        if vp is not None:
            w, h = vp.width // 6, vp.height // 4             # 3 x 4 grid, right half (bike stays visible left)
            panes = []
            for k, (f, (_, lines)) in enumerate(zip(self.figs, plots)):
                for i, (name, v) in enumerate(lines):
                    f.linename[i] = f"{name} {f4(v)}"                # live value in legend, under title
                    if k >= len(plots) - n_alg:                      # growing history
                        j = k - (len(plots) - n_alg) + 1
                        f.linedata[i, 0:2 * len(A):2] = A[:, 0]
                        f.linedata[i, 1:2 * len(A):2] = A[:, j]
                        f.linepnt[i] = len(A)
                        f.range[0] = [0, max(A[-1, 0], 1.0)]
                        f.linedata[2, :4] = [0, 0, f.range[0][1], 0]
                        continue
                    self.hist[k, i, -1] = v
                    f.linedata[i, 0:2 * SCOPE_LEN:2] = t
                    f.linedata[i, 1:2 * SCOPE_LEN:2] = self.hist[k, i]
                    f.linepnt[i] = SCOPE_LEN
                col, row = k % 3, k // 3
                rect = mj.MjrRect(vp.left + vp.width - (3 - col) * w, vp.bottom + vp.height - (row + 1) * h, w, h)
                panes.append((rect, f))
            viewer.set_figures(panes)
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
    stats = {"falls": 0, "lost": 0, "timeouts": 0, "ep_steps": [], "track": 0.0, "err": np.zeros(4), "err_max": 0.0}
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
        stats["track"] += env.track.mean() / T
        stats["err"] += env.err.mean(0) / T
        stats["err_max"] = max(stats["err_max"], env.err[:, 0].max())
        stats["lost"] += int(env.lost.sum())
        stats["falls"] += int((fell & ~env.lost).sum())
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


def open_viewer(env, **kw):
    """Passive viewer: side menus closed, Body Tree on."""
    viewer = mujoco.viewer.launch_passive(env.m, env.view_d, show_left_ui=False, show_right_ui=False, **kw)
    with viewer.lock():
        viewer.opt.flags[mj.mjtVisFlag.mjVIS_BODYBVH] = 1
    return viewer


def draw_marks(scn, trail, ref):
    """Viewer overlay: blue trail line, red reference ahead."""
    scn.ngeom = 0
    for pts, rgba in ((trail, [0.1, 0.5, 1, 1]), (ref, [1, 0.1, 0.1, 1])):
        for a, b in zip(pts, pts[1:]):
            g = scn.geoms[scn.ngeom]
            mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.zeros(9), np.array(rgba, np.float32))
            mj.mjv_connector(g, mj.mjtGeom.mjGEOM_LINE, 3, a, b)
            scn.ngeom += 1


def play(ckpt, classical=False, track=False, squiggle=False):
    """Watch policy (mean action), one bike, real time, on a random city path (--track: oval). W/S speed cap, Space push."""
    agent, norm = Agent(), Norm()
    if not classical:
        load(ckpt, agent, norm)
    env = VecEnv(1, np.random.default_rng())
    env.pushes = True
    env.pan_locked = True                  # mouse spins camera, pan stays fixed on bike
    env.path_cfg = (*SQUIG_PLAY_V, SQUIG_R, 0.0) if squiggle else PLAY_CFG   # always on a path
    env.path_fn = oval_path if track else squiggle_path if squiggle else lambda *a: random_path(*a, **PLAY_PATH)
    env.squig_frac = 0.0                   # path type set by flags above
    env.v_cap[0] = V_TRACK if track else V_CAP_MAX
    env.reset(0)
    push = [False]

    def on_key(k):
        if k == 32:                        # space: push
            push[0] = True

    viewer = open_viewer(env, key_callback=on_key)
    viewer.cam.distance, viewer.cam.elevation = 15, -35
    dt = DECIMATION * env.m.opt.timestep
    try:
        while viewer.is_running():
            t0 = time.perf_counter()
            if env.view_d.time < env.S[0, 0] - 1e-6:   # viewer Reset button zeroed its time
                env.reset(0)
            down = ctypes.windll.user32.GetAsyncKeyState   # held W/S move the speed cap, release keeps it
            rate = sum(r for k, r in KEY_RATE.items() if down(k) & 0x8000)
            env.v_cap[0] = np.clip(env.v_cap[0] + rate * dt, 0.0, V_CAP_MAX)
            if push[0]:
                env.push_t[0] = env.t[0]
            elif not env.push_f[0].any():
                env.push_t[0] = 1 << 30           # push only on space
            push[0] = False
            with torch.no_grad():
                a = np.zeros((1, ACT_DIM)) if classical else agent.pi(norm(env.obs(), update=False)).numpy()
            _, fell, _ = env.step(a)
            qpos, qvel = env.qpos_qvel()
            R = quat_to_mat(qpos[:, 3:7])[0]
            yaw = np.arctan2(R[1, 0], R[0, 0])
            vx = np.cos(yaw) * qvel[0, 0] + np.sin(yaw) * qvel[0, 1]
            with viewer.lock():   # W/S/A/D are also viewer toggles: hold them at default
                viewer.opt.flags[mj.mjtVisFlag.mjVIS_STATIC] = 1          # D: world
                viewer.opt.flags[mj.mjtVisFlag.mjVIS_AUTOCONNECT] = 0     # A
                viewer.user_scn.flags[mj.mjtRndFlag.mjRND_WIREFRAME] = 0  # W
                viewer.user_scn.flags[mj.mjtRndFlag.mjRND_SHADOW] = 1     # S
            if env.t[0] % 10 == 0:   # 10 Hz
                e = env.path_geom(qpos)[0][0]
                roll = np.degrees(np.arcsin(np.clip(R[2, 1], -1, 1)))
                line = (f"cap {env.v_cap[0] * MPH:4.1f}mph cmd vx{env.cmd[0, 0] * MPH:+.1f}mph w{env.cmd[0, 1]:+.2f}"
                        f" | vx{vx * MPH:+.2f}mph w{R[2] @ qvel[0, 3:6]:+.2f} e{e:+.2f}m"
                        f" roll{roll:+5.1f} steer{np.degrees(qpos[0, env.q_steer]):+5.0f}"
                        f" gyro{qvel[0, env.v_gyro]:+6.0f} t{env.t[0]}")
                print("\r" + line[:shutil.get_terminal_size().columns - 1], end="", flush=True)
            with viewer.lock():
                env.marks(viewer.user_scn)
            if fell[0] or env.t[0] >= PLAY_STEPS:
                env.reset(0)
            env.show(viewer)
            time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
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
    p.add_argument("--classical", action="store_true", help="--play with baseline only, no policy")
    p.add_argument("--track", action="store_true", help="--play: oval race track instead of random paths")
    p.add_argument("--squiggle", action="store_true", help="--play: crazy random squiggle over the 50 x 50 m floor")
    p.add_argument("--load", help="checkpoint to resume / play (default city.pt)")
    args = p.parse_args()

    path = os.path.join(HERE, "city.pt")
    torch.set_num_threads(1)   # tiny batches: extra torch threads only cost time
    if args.play:
        return play(args.load or path, args.classical, args.track, args.squiggle)
    torch.manual_seed(0)
    env = VecEnv(N_ENVS, np.random.default_rng(0))
    agent, norm = Agent(), Norm()
    if args.load:
        load(args.load, agent, norm)
    opt = torch.optim.Adam(agent.parameters(), lr=LR)

    viewer = None
    if args.view_train:   # shows env 0
        viewer = open_viewer(env)
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 15, 135, -35

    def save():   # write then swap: Ctrl+C mid-save can't corrupt city.pt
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
                env.path_cfg = CURRICULUM[k][1:] if k < len(CURRICULUM) else CITY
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
            env.vloss = v_loss
            torch.set_num_threads(1)
            if it % SAVE_EVERY == 0:
                save()
            t2 = time.time()
            ep = np.mean(s["ep_steps"]) * DECIMATION * env.m.opt.timestep if s["ep_steps"] else 0.0
            ends = s["falls"] + s["lost"] + s["timeouts"]
            success = 100.0 * s["timeouts"] / ends if ends else 0.0   # episodes ended this iter that lasted full 20 s
            e_p, e_v, e_w, roll = s["err"]
            print(f"it {it:4d} st{stage} {t2 - t0:3.1f}s | rew {s['reward']:5.3f}"
                  f" | path {e_p:4.2f}m max {s['err_max']:4.2f} | spd {e_v * MPH:4.2f}mph yaw {np.degrees(e_w):4.1f}d/s"
                  f" lean {np.degrees(roll):4.1f}d"
                  f" | fell {s['falls']:3d} lost {s['lost']:3d} done {s['timeouts']:3d} ok {success:3.0f}% ep {ep:4.1f}s"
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
