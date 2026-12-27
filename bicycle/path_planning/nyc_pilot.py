"""MPPI rides aggressively through NYC traffic: never waits for lights, threads any gap it fits,
uses sidewalks too (only corners are level with road, so it switches there). Rides until window closes.

    python ../balance_control/balance.py --play --nyc --mppi     # blue band: plan for next 3 s. Space push, H plots
"""
import numpy as np

import nyc
import planner
from planner import DELAY, DS, DT, HOLD, T, TAU_W, V_MAX, max_yaw

EDGE = 6.2                                 # m from avenue center: parked cars start beyond
WALK = nyc.AVE + 0.5, nyc.AVE + nyc.WALK - 0.4   # m from avenue center: sidewalk, inner and outer side
CORNER = nyc.ST + nyc.FLAT - 1.0           # m from cross street center: no curb here, road <-> sidewalk
BIKE_W, BIKE_L = 0.2, 1.0                  # m, bike half width, half length (bike rides mostly north)
MARGIN, HEADWAY = 0.25, 1.0                # m wanted gap, s wanted behind vehicle ahead: room to swing out
ACCEL, BRAKE, TAU_V = 2.0, 3.5, 0.5        # m/s^2 speed command limits, s bike speed lag
K, SIGMA = 300, (0.5, 0.08)                # samples around chosen slide, noise (m/s, rad/s)
LAM = 5.0                                  # temperature: low = copy best sample
A_STOP = 1.0                               # m/s^2, gentle braking to goal
AHEAD, BEHIND = 45.0, 25.0                 # m, traffic MPPI looks at
YIELD = 0.6                                # m: vehicle behind, overlapping bike by this much sideways, waits (same in nyc.World)
C_GO, C_SIDE, C_TURN = 1.0, 0.3, 0.5       # cost per step: (missing speed)^2, (sideways speed)^2, (yaw rate)^2
C_NEAR = 100.0                             # cost per step: (m inside MARGIN)^2, same at any speed: shoots through gaps
C_LEAN, C_JERK = 0.5, 400.0                # cost: braking while leaned (makes bike fall), (yaw command change)^2
LATER = 40                                 # steps after horizon: ending up behind slower vehicle costs this much longer
C_FOLLOW = 160.0                           # cost per step: inside HEADWAY
C_HIT, C_OFF = 1e4, 1e3                    # cost per step: touch someone, over curb or into parked cars
W_MEAS = 0.2                               # trust in measured yaw rate; rest from bike model: else MPPI chases bike's wobble
# Slides: "go to this x, then straight, at this speed change" plans. Best one is kept until another is clearly better: no wavering
SLIDE_X, SLIDE_V = (a.ravel() for a in np.meshgrid(np.r_[np.linspace(-13, 13, 53), -3.3, 3.3], (-4.0, -1.5, 0.0, 9.0)))   # m, m/s
SLIDE_YAW, SLIDE_X_GAIN = 1.5, 0.5         # 1/s: how hard slides steer
SWITCH = 50.0                              # cost another x must save to change plan
TIMES = DT * np.arange(1, T + 1)           # s, from now


class TrafficMPPI(planner.MPPI):
    """Bike state + moving boxes -> (speed, yaw rate) command. Rollout (bike model) comes from planner."""

    def __init__(self, world):
        self.world = world
        y = np.arange(nyc.START[1], nyc.GOAL or nyc.Y1, DS)
        self.path, self.i = np.c_[np.zeros(len(y)), y], 0       # red line: avenue center, only drawn
        self.U = np.zeros((T, 2))
        self.sent, self.w = np.zeros(DELAY), 0.0
        self.x = nyc.START[0]                                  # chosen slide goes here
        self.xy = np.zeros((0, 2))
        self.rng = np.random.default_rng()

    def boxes(self, state):
        """Traffic near bike: rows (x, y, vx, vy, half x, half y), grown by bike size."""
        w = self.world
        x, y, along_x = w.pos[:, 0], w.pos[:, 1] - state[1], abs(np.cos(w.yaw)) > 0.5
        hx = np.where(along_x, w.half, w.wide) + BIKE_W
        hy = np.where(along_x, w.wide, w.half) + BIKE_L
        near = (y - hy < AHEAD) & (y + hy > -BEHIND) & (abs(x) - hx - abs(w.vel[:, 0]) * TIMES[-1] < WALK[1])
        waits = (np.arange(len(x)) < len(w.group["ave"])) & (y + w.half < 0) & (abs(x - state[0]) < w.wide + YIELD)   # behind us: it brakes, not we
        return np.c_[w.pos[:, :2], w.vel, hx, hy][near & ~waits]

    def slides(self, state):
        """(n, T, 2) commands of all slides. Steers on where bike will be once commands already sent have acted."""
        n = len(SLIDE_X)
        x, _, yaw, v, w = (np.full(n, s) for s in state)
        goal_v, u = np.clip(v + SLIDE_V, 0, V_MAX), np.zeros((n, T, 2))
        sent = np.tile(self.sent, (n, 1))                      # not acting yet
        for t in range(T):
            v = v + DT / TAU_V * (goal_v - v)
            lag, lim = np.interp(v, *TAU_W), max_yaw(v)
            yaw_soon = yaw + w * lag + sent.sum(axis=1) * DT
            x_soon = x + v * np.cos((yaw + yaw_soon) / 2) * (DELAY * DT + lag)
            turn = np.clip(SLIDE_X_GAIN * (x_soon - SLIDE_X) / np.maximum(v, 1), -0.4, 0.4)   # wanted heading, left of north
            u[:, t] = np.c_[goal_v, np.clip(SLIDE_YAW * (turn - (yaw_soon - np.pi / 2)), -lim, lim)]
            w = w + DT / lag * (np.clip(sent[:, 0], -lim, lim) - w)
            sent = np.c_[sent[:, 1:], u[:, t, 1]]
            yaw = yaw + w * DT
            x = x + v * np.cos(yaw) * DT
        return u

    def cost(self, state, u, boxes):
        """(n,) cost of each command sequence, (n,) True if it hits someone."""
        P, W = self.rollout(state, u)
        x, y = P[..., 0], P[..., 1]
        V = np.diff(P, axis=1, prepend=np.tile(state[:2], (len(u), 1, 1))) / DT
        speed = np.linalg.norm(V, axis=2)
        brake = np.maximum(-np.diff(speed, axis=1, prepend=abs(state[3])) / DT, 0)
        c = C_GO * (V_MAX - V[..., 1]) ** 2 + C_SIDE * V[..., 0] ** 2 + C_TURN * W ** 2 + C_LEAN * (speed * W * brake) ** 2
        ax = abs(x)
        corner = abs(y - nyc.BLOCK * np.round(y / nyc.BLOCK)) < CORNER
        out = np.where(corner, ax - WALK[1], np.minimum(ax - EDGE, np.maximum(WALK[0] - ax, ax - WALK[1])))   # m off road and off sidewalk
        c += C_OFF * (out > 0) * (1 + out)
        hit, stuck = np.zeros(len(u), bool), np.zeros(len(u))
        for bx, by, vx, vy, hx, hy in boxes:                   # each keeps its speed for next 3 s
            to_y = by + vy * TIMES - y
            dx, dy = abs(bx + vx * TIMES - x) - hx, abs(to_y) - hy
            gap = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0)
            c += C_NEAR * np.maximum(MARGIN - gap, 0) ** 2 + C_HIT * (gap < 0)
            c += C_FOLLOW * ((dx < 0) & (to_y > hy)) * np.maximum(1 - dy / (HEADWAY * speed + 0.1), 0) ** 2   # tailing it
            if abs(vx) < 0.5:                                  # behind it at end of plan: speed lost later, less if far
                lost = max(V_MAX - vy, 0) ** 2 * np.clip(1 - dy[:, -1] / AHEAD, 0, 1)
                stuck = np.maximum(stuck, lost * ((dx[:, -1] < 0) & (to_y[:, -1] > hy)))
            hit |= (gap < 0).any(axis=1)
        jerk = np.diff(u[..., 1], axis=1, prepend=self.sent[-1]) ** 2
        return c.sum(axis=1) + C_JERK * jerk.sum(axis=1) + C_GO * LATER * stuck, hit

    def plan(self, state):
        """state: x, y, yaw, v, yaw rate."""
        self.i = int(np.clip((state[1] - nyc.START[1]) / DS, 0, len(self.path) - 1))
        state = np.r_[state[:4], W_MEAS * state[4] + (1 - W_MEAS) * self.w]
        boxes, v = self.boxes(state), max(state[3], 0)
        lo = np.maximum(v - BRAKE * (TAU_V + TIMES), 0)         # hardest brake
        hi = np.minimum(v + ACCEL * (1 + TIMES), V_MAX)         # strongest throttle
        if nyc.GOAL:                                           # slow down to stand at goal
            hi = np.minimum(hi, np.sqrt(2 * A_STOP * np.maximum(nyc.GOAL - state[1] - v * TIMES, 0)))

        def limit(u):
            u[..., 0] = np.clip(u[..., 0], lo, hi)
            lim = max_yaw(u[..., 0])
            u[..., 1] = np.clip(u[..., 1], -lim, lim)
            return u

        # 1. Which way: best slide, but stay with chosen x unless another is clearly better
        slides = limit(self.slides(state))
        S = self.cost(state, slides, boxes)[0]
        best, same = S.argmin(), np.where(SLIDE_X == SLIDE_X[abs(SLIDE_X - self.x).argmin()], S, np.inf).argmin()
        if S[best] > S[same] - SWITCH:
            best = same
        self.x = SLIDE_X[best]
        # 2. MPPI polishes it
        u = slides[best] + self.rng.normal(0, SIGMA, (K, T // HOLD, 2)).repeat(HOLD, axis=1)
        u[0] = slides[best]                                    # always try: slide itself, old plan, brake on slide, brake straight
        u[1] = self.U
        u[2] = np.c_[lo, slides[best][:, 1]]
        u[3] = np.c_[lo, np.zeros(T)]
        u = limit(u)
        S = self.cost(state, u, boxes)[0]
        w = np.exp(-(S - S.min()) / LAM)
        self.U = np.einsum("k,ktu->tu", w / w.sum(), u)
        if self.cost(state, self.U[None], boxes)[0][0] > S.min() + LAM * 4:   # blend is bad: take best one
            self.U = u[S.argmin()].copy()
        P, W = self.rollout(state, self.U[None])
        self.xy, self.w = P[0], W[0, 0]
        cmd = self.U[0].copy()
        self.U = np.r_[self.U[1:], self.U[-1:]]                # warm start
        self.sent = np.r_[self.sent[1:], cmd[1]]
        return cmd


class Pilot(planner.Pilot):
    """Drives balance.play at 10 Hz. Drawing comes from planner."""

    def __init__(self, world):
        self.world, self.dir = world, 1

    def __call__(self, env):
        qpos, qvel = (a[0] for a in env.qpos_qvel())
        R = planner.balance.quat_to_mat(qpos[None, 3:7])[0]
        yaw = np.arctan2(R[1, 0], R[0, 0])
        self.env, self.ahead = env, np.array([np.cos(yaw), np.sin(yaw)])
        if env.t[0] == 0:                                      # new ride: traffic is placed right after this call
            self.mppi, self.arrived = TrafficMPPI(self.world), False
            if nyc.GOAL:
                env.stops = np.array([[0, nyc.GOAL]])          # dot on minimap
            return np.zeros(2)
        cmd = self.mppi.plan(np.array([*qpos[:2], yaw, self.ahead @ qvel[:2], R[2] @ qvel[3:6]]))
        if nyc.GOAL and not self.arrived and nyc.GOAL - qpos[1] < 1.0:
            self.arrived = True
            print(f"\nMPPI arrived in {env.S[0, 0]:.0f} s")
        if self.arrived:                                       # stand, no plan
            self.mppi.xy, cmd = self.mppi.xy[:0], np.zeros(2)
        env.route = self.mppi.path[self.mppi.i:]               # what is left (minimap)
        return cmd
