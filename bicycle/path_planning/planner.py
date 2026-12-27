"""Bike rides itself: A* finds streets from bike to goal, MPPI follows them and dodges parked cars.

    python planner.py                      # Lenore -> end of Salem Ct -> back to Lenore. Red line: A* route, blue band: MPPI plan. Space: push
"""
import heapq
import os
import sys
from collections import defaultdict

import numpy as np

import neighborhood_lenore as hood

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "balance_control"))
import balance

GOAL = hood.px((692, 330))                 # on Lenore, a bit south of start, world m
STOPS = ["salem_ct_end", "goal"]           # visited in order, 3-point turn where route turns back
CARS = [("lenore", 35, 3.0), ("graham", 443, 2.5), ("fenton", 45, -3.0)]   # (road, m along, m left of centerline)

LANE, DS = 2.0, 0.25                       # m: right of centerline, route point spacing
LEFT_R, RIGHT_R = 8.0, 5.5                 # m, corner radius (right turn is near curb: tighter)
TURN_ROOM = 7.0                            # m before street end: start 3-point turn
TURN_V, TURN_VR, TURN_W = 2.0, 1.2, 0.6    # 3-point turn: forward, reverse speed (m/s), yaw rate forward (rad/s)
TURN_UP, TURN_R = 0.8, 4.0                 # s to get upright before stopping, m turn radius it reaches
CURB_GAP, FRONT, REAR = 0.5, 0.6, 0.45     # m: wheels stay this far from curb, wheel contacts from bike center
A_TURN, A_SPEED = 1.6, 1.0                 # m/s^2: slow down in corners to this side accel, speed change along route
K, T, DT = 500, 30, 0.1                    # MPPI: samples, steps, s per step (3 s horizon)
HOLD = 5                                   # steps each noise value is held: real swerves, not jitter
SIGMA, LAM = (0.5, 0.25), 5.0              # noise (m/s, rad/s), temperature: low = copy best sample
SIGMA_LAT = 1.0                            # m/s^2: yaw noise shrinks with speed to this side accel
V_REF, V_MAX = 11.2, 11.2                  # m/s (25 mph), on clear straights
V_CAR, CAR_ZONE = 4.0, 10.0                # m/s near parked cars, m of route around them
TAU_V, TAU_W = 0.5, ((4, 7), (0.2, 0.5))   # s, bike lag to speed command, to yaw rate command at (4, 7) m/s (measured in sim)
DELAY, GAIN_W = 4, 1.0                     # steps before yaw command acts (bike must lean first), yaw rate / command (measured)
LEAN = np.radians(15)                      # rad, planned turn lean, below balance.LEAN_MAX
CAR_R, BIKE_R, MARGIN = 1.2, 0.2, 0.7      # m: car = 3 circles, bike half width, wanted gap
C_HIT, C_OFF, C_TURN = 1e4, 100.0, 0.5     # cost per step: hit car, off road, (yaw rate)^2
C_NEAR, C_JERK = 100.0, 10.0               # cost: (m inside MARGIN)^2 per step, (yaw command change)^2
BAND_START, BAND_W = 1.0, 0.2              # m, blue band: start ahead of bike center (front wheel), width
BASE_H = 0.243                             # m, bike base above tire bottom
ACCEL = 1.5                                # m/s, m/s^2: speed command at most this far above speed, growing
STOP_DIST = 2.0                            # m of route left: brake


def street_graph(start, goal):
    """Node positions, edges {node: [(neighbor, m)]}. Side street name = its Graham junction."""
    pos, graph = {}, defaultdict(list)
    for name in hood.ROADS:
        a, u, _, L, _ = hood.road(name)
        if name == "graham":
            on = {"graham_w": 0, "graham_e": L, **{r: (hood.road(r)[0] - a) @ u for r in hood.ROADS if r != name}}
        else:
            on = {name: 0, name + "_end": L}
        for key, p in (("start", start), ("goal", goal)):      # snap to nearest street
            if name == min(hood.ROADS, key=lambda r: hood.dist(p, r, True)):
                on[key] = np.clip((p - a) @ u, 0, L)
        nodes = sorted(on, key=on.get)
        pos.update({n: a + on[n] * u for n in nodes})
        for n, m in zip(nodes, nodes[1:]):
            graph[n].append((m, on[m] - on[n]))
            graph[m].append((n, on[m] - on[n]))
    return pos, graph


def astar(pos, graph, start="start", goal="goal"):
    """Shortest node list start -> goal."""
    h = lambda n: np.linalg.norm(pos[n] - pos[goal])
    g, parent, queue = {start: 0}, {}, [(h(start), start)]
    while queue:
        _, n = heapq.heappop(queue)
        if n == goal:
            path = [n]
            while n in parent:
                n = parent[n]
                path.append(n)
            return path[::-1]
        for nb, cost in graph[n]:
            if g[n] + cost < g.get(nb, np.inf):
                g[nb], parent[nb] = g[n] + cost, n
                heapq.heappush(queue, (g[nb] + h(nb), nb))
    raise ValueError("no route")


def arc(p, th, turn, R):
    """Points on circle from p, heading th (rad), turning by turn (rad, + = left)."""
    s, a = np.sign(turn), th + np.linspace(0, turn, 100)
    return p + s * R * np.array([-np.sin(th), np.cos(th)]) + s * R * np.c_[np.sin(a), -np.cos(a)]


def lane_path(p):
    """Street centerline nodes (n, 2) -> right lane, round corners, a point every DS m."""
    unit = lambda d: d / np.linalg.norm(d)
    keep = [i for i in range(1, len(p) - 1) if unit(p[i] - p[i - 1]) @ unit(p[i + 1] - p[i]) < 1 - 1e-6]   # corners only
    p = p[[0, *keep, len(p) - 1]]
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    u = np.diff(p, axis=0) / seg[:, None]
    r = np.c_[u[:, 1], -u[:, 0]]                               # right of travel
    out = [p[:1] + LANE * r[0]]
    for i in range(1, len(p) - 1):
        u1, u2, r1, r2 = u[i - 1], u[i], r[i - 1], r[i]
        th = np.arctan2(u1[1], u1[0])
        turn = np.arctan2(u1[0] * u2[1] - u1[1] * u2[0], u1 @ u2)   # + = left
        c = p[i] + LANE * (r1 + r2) / (1 + r1 @ r2)            # where both lanes meet
        d = min((LEFT_R if turn > 0 else RIGHT_R) * np.tan(abs(turn) / 2), min(seg[i - 1], seg[i]) / 2)   # close corners: tighter
        out.append(arc(c - d * u1, th, turn, d / np.tan(abs(turn) / 2)))
    p = np.concatenate(out + [p[-1:] + LANE * r[-1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    q = np.arange(0, s[-1], DS)
    return np.c_[np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])]


def route_time(p, cars):
    """Time to reach each route point: V_REF on straights, slower in corners and near cars, gentle speed changes."""
    d = np.gradient(p, axis=0)
    curv = np.abs(np.gradient(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))) / DS
    curv = np.convolve(curv, np.ones(9) / 9, "same")
    v = np.minimum(V_REF, np.sqrt(A_TURN / np.maximum(curv, 1e-6)))
    near = np.min([np.linalg.norm(p - c, axis=1) for c in cars], axis=0) < CAR_ZONE
    v[near] = np.minimum(v[near], V_CAR)
    v[0] = TURN_V                                              # leg starts and ends in 3-point turn
    v[-int(TURN_ROOM / DS):] = TURN_V
    for i in range(1, len(v)):
        v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * A_SPEED * DS))
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * A_SPEED * DS))
    return np.cumsum(DS / v)


def car_circles():
    """Parked cars as circles (x, y): ground truth for now, camera later."""
    out = []
    for name, t, side in CARS:
        a, u, n, _, _ = hood.road(name)
        out += [a + (t + s) * u + side * n for s in (-1.5, 0, 1.5)]
    return np.array(out)


def max_yaw(v):
    """Highest yaw rate at speed v: steer limit when slow, lean limit when fast."""
    v = np.maximum(v, 0.1)
    return np.minimum(v * balance.DELTA_FF_MAX / balance.L_WB, balance.G * np.tan(LEAN) / v)


class MPPI:
    """Bike state + route + obstacles -> (speed, yaw rate) command."""

    def __init__(self, path, obs):
        self.path, self.obs, self.i = path, obs, 0
        self.time = route_time(path, obs)                           # s, when bike should pass each route point
        self.U = np.tile([TURN_V, 0.0], (T, 1))                 # current plan
        self.sent = np.zeros(DELAY)                            # yaw commands sent, not acting yet
        self.xy = np.zeros((0, 2))                             # planned positions, next 3 s (viewer)
        self.rng = np.random.default_rng()

    def rollout(self, state, u):
        """Commands (K, T, 2) -> positions (K, T, 2), yaw rates (K, T). Lagged unicycle, yaw delayed, turn limited by steer and lean."""
        x, y, yaw, v, w = np.tile(state, (len(u), 1)).T
        P, W = np.zeros(u.shape), np.zeros(u.shape[:2])
        wc = np.c_[np.tile(self.sent, (len(u), 1)), u[:, :-DELAY, 1]]   # yaw command acting at each step
        for t in range(T):
            v = v + DT / TAU_V * (u[:, t, 0] - v)
            lim = max_yaw(v)
            w = w + DT / np.interp(v, *TAU_W) * (GAIN_W * np.clip(wc[:, t], -lim, lim) - w)
            yaw = yaw + w * DT
            x, y = x + v * np.cos(yaw) * DT, y + v * np.sin(yaw) * DT
            P[:, t], W[:, t] = np.stack([x, y], axis=1), w
        return P, W

    def cost(self, state, u, ref):
        """(K,) cost of each command sequence, (K,) True if it hits a car."""
        P, W = self.rollout(state, u)
        reach = V_MAX * T * DT + 5                             # m: ignore things farther away
        gap = np.full(P.shape[:2], np.inf)                     # m, bike to nearest car
        for o in self.obs:
            if np.linalg.norm(o - state[:2]) < reach:
                gap = np.minimum(gap, np.linalg.norm(P - o, axis=2) - CAR_R - BIKE_R)
        hit = gap < 0
        off = np.ones(P.shape[:2], bool)
        for name in hood.ROADS:
            if hood.dist(state[:2], name, True) > reach:
                continue
            a, d, _, L, width = hood.road(name)
            t = np.clip((P - a) @ d, 0, L)
            off &= np.linalg.norm(P - a - t[..., None] * d, axis=2) > width / 2 - 0.4
        c = ((P - ref) ** 2).sum(axis=2) + C_TURN * W ** 2 + C_HIT * hit + C_OFF * off + C_NEAR * np.maximum(MARGIN - gap, 0) ** 2
        jerk = np.diff(u[..., 1], axis=1, prepend=self.sent[-1]) ** 2
        return c.sum(axis=1) + C_JERK * jerk.sum(axis=1), hit.any(axis=1)

    def plan(self, state):
        """state: x, y, yaw, v, yaw rate."""
        near = self.path[self.i:self.i + 40]                   # look ahead only: progress never jumps
        self.i += np.argmin(np.linalg.norm(near - state[:2], axis=1))
        if (len(self.path) - self.i) * DS < STOP_DIST:
            self.xy = self.xy[:0]
            return np.zeros(2)
        idx = np.searchsorted(self.time, self.time[self.i] + DT * np.arange(1, T + 1))
        ref = self.path[np.minimum(idx, len(self.path) - 1)]   # where bike should be at each step

        sigma = SIGMA[0], min(SIGMA[1], SIGMA_LAT / max(state[3], 0.1))
        noise = self.rng.normal(0, sigma, (K, T // HOLD, 2)).repeat(HOLD, axis=1)
        u = self.U + noise
        u[..., 0] = np.clip(u[..., 0], 0, np.minimum(V_MAX, max(state[3], 0) + ACCEL * (1 + DT * np.arange(T))))   # no throttle slam
        lim = max_yaw(u[..., 0])                               # without this plan drifts past limit for free, can't come back
        u[..., 1] = np.clip(u[..., 1], -lim, lim)
        S, hit = self.cost(state, u, ref)
        w = np.exp(-(S - S.min()) / LAM)
        self.U = np.einsum("k,ktu->tu", w / w.sum(), u)
        if self.cost(state, self.U[None], ref)[1][0]:          # blend of left + right swerve can hit: take best sample
            self.U = u[S.argmin()]
        self.xy = self.rollout(state, self.U[None])[0][0]
        cmd = self.U[0].copy()
        if hit.all():                                          # no way through: brake
            cmd[0] = 0.0
            self.xy = self.xy[:0]
        self.U = np.r_[self.U[1:], self.U[-1:]]                # warm start
        self.sent = np.r_[self.sent[1:], cmd[1]]
        return cmd


class ThreePointTurn:
    """Turn around inside the road: forward left, reverse straight, forward left (more strokes if needed).
    Before each stop bike gets upright first: braking while leaned = fall. Reverse is straight: only gyro balances there."""

    def __init__(self, end, u, half_width):
        self.end, self.n, self.th = end, np.array([-u[1], u[0]]), np.arctan2(u[1], u[0])
        self.edge = half_width - CURB_GAP
        self.dir, self.phase, self.t = 1, "go", 0.0            # dir: +1 forward, -1 reverse; phase: go, upright, stop

    def plan(self, state, roll, gyro):
        """(speed, yaw rate) command, None when turned around."""
        y = (state[:2] - self.end) @ self.n                    # m left of centerline
        turned = np.mod(state[2] - self.th + np.pi / 2, 2 * np.pi) - np.pi / 2   # rad, 0 = arriving, pi = leaving
        v, s = abs(state[3]), np.sin(turned)
        self.t += DT
        nearly = turned > np.radians(150)
        if self.phase == "go":
            if self.dir > 0 and nearly:
                return None
            stop = v * (TURN_UP + 0.6)                         # m until standing
            if self.dir > 0:
                fits = y + TURN_R * (1 + np.cos(turned)) < self.edge - 0.1   # rest of turn stays on road
                end = not fits and y + s * (FRONT + stop) > self.edge
            else:
                end = nearly or y - s * (REAR + stop) < -self.edge
            if end:
                self.phase, self.t = "upright", 0.0
        elif self.phase == "upright" and self.t > TURN_UP:
            self.phase, self.t = "stop", 0.0
        elif self.phase == "stop" and self.t > 0.8 and v < 0.15 and abs(roll) < np.radians(1.5) and abs(gyro) < 25:
            self.phase, self.dir = "go", -self.dir
        speed = 0.0 if self.phase == "stop" else TURN_V if self.dir > 0 else -TURN_VR
        return np.array([speed, TURN_W if self.phase == "go" and self.dir > 0 else 0.0])


class Pilot:
    """Drives balance.play at 10 Hz: A* route at every reset, MPPI along each leg, 3-point turn where route turns back."""

    def __init__(self, stops=STOPS):
        self.stops = stops

    def start(self, env, xy):
        """New route: legs (one MPPI each) with turns between them."""
        pos, graph = street_graph(xy, GOAL)
        nodes = ["start"]
        for stop in self.stops:                                # A* leg by leg
            nodes += astar(pos, graph, nodes[-1], stop)[1:]
        print("\nroute:", " -> ".join(nodes))
        env.stops = np.array([pos[n] for n in self.stops])
        back = [i for i in range(1, len(nodes) - 1) if nodes[i - 1] == nodes[i + 1]]
        cuts = [0, *back, len(nodes) - 1]
        self.legs = [MPPI(lane_path(np.array([pos[n] for n in nodes[a:b + 1]])), car_circles()) for a, b in zip(cuts, cuts[1:])]
        self.turns = []
        for i in back:
            end, d = pos[nodes[i]], pos[nodes[i]] - pos[nodes[i - 1]]
            name = min(hood.ROADS, key=lambda r: hood.dist(end, r, True))
            self.turns.append(ThreePointTurn(end, d / np.linalg.norm(d), hood.ROADS[name][2] / 2))
        self.leg, self.turning = 0, False

    def __call__(self, env):
        qpos, qvel = (a[0] for a in env.qpos_qvel())
        R = balance.quat_to_mat(qpos[None, 3:7])[0]
        yaw = np.arctan2(R[1, 0], R[0, 0])
        self.env, self.ahead = env, np.array([np.cos(yaw), np.sin(yaw)])
        if env.t[0] == 0:
            self.start(env, qpos[:2])
        v = np.cos(yaw) * qvel[0] + np.sin(yaw) * qvel[1]
        state = np.array([*qpos[:2], yaw, v, R[2] @ qvel[3:6]])
        cmd, self.dir = None, 1
        m = self.mppi = self.legs[self.leg]
        if self.leg < len(self.turns) and (len(m.path) - m.i) * DS < TURN_ROOM:
            self.turning = True
        if self.turning:
            turn = self.turns[self.leg]
            cmd = turn.plan(state, np.arcsin(np.clip(R[2, 1], -1, 1)), qvel[env.v_gyro])
            if cmd is None:                                    # turned around: next leg
                self.leg, self.turning = self.leg + 1, False
                m = self.mppi = self.legs[self.leg]
                m.sent[:] = TURN_W
            else:
                self.dir = turn.dir
                a = yaw + cmd[1] * DT * np.arange(15)          # band: next 1.5 s of this stroke
                m.xy = qpos[:2] + self.dir * BAND_START * self.ahead + np.cumsum(cmd[0] * DT * np.c_[np.cos(a), np.sin(a)], axis=0)
        if cmd is None:
            cmd = m.plan(state)
        env.route = np.concatenate([m.path[m.i:]] + [l.path for l in self.legs[self.leg + 1:self.leg + 2]])   # what is left (minimap)
        return cmd

    def draw(self, scn):
        """Red line: A* route. Blue band at tire bottom: MPPI plan, next 3 s. Longer = faster, bends with yaw, none = braking."""
        i = self.mppi.i
        route = self.mppi.path[max(i - 40, 0):i + 600:8]        # near part only: drawing is slow
        balance.draw_trail(scn, np.c_[route, np.full(len(route), 0.02)], (1, 0.1, 0.1, 1))
        ahead = self.dir * self.ahead                          # reversing: band behind bike
        front = self.env.S[0, 1:3] + BAND_START * ahead
        p = self.mppi.xy[(self.mppi.xy - front) @ ahead > 0.5]
        if len(p) == 0:
            return
        p = np.r_[[front], p]
        t = np.gradient(p, axis=0)
        side = BAND_W / 2 * np.c_[-t[:, 1], t[:, 0]] / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
        left, right = p + side, p - side
        up = self.env.rot(self.env.qpos_qvel()[0])[0, 2]       # world z of bike axes
        z = self.env.S[0, 3] + self.dir * BAND_START * up[0] - BASE_H * up[2] + 0.03   # tire bottom, pitch + lean included
        mj = balance.mj
        for i in range(len(p) - 1):                            # flat strip: triangles share edges, so no seams
            for o, a, b in ((right[i], right[i + 1], left[i]), (left[i + 1], left[i], right[i + 1])):
                x, y = a - o, b - o                            # triangle o, o + x, o + y
                g = scn.geoms[scn.ngeom]
                mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_TRIANGLE, np.ones(3), np.array([*o, z]),
                                np.array([x[0], y[0], 0, x[1], y[1], 0, 0, 0, 1.0]), np.array([0.05, 0.35, 1, 0.5], np.float32))
                g.emission, g.specular = 0.6, 0                # flat color, no shine
                scn.ngeom += 1


if __name__ == "__main__":
    scene = hood.build(CARS, os.path.join(HERE, "neighborhood_lenore_cars.xml"))
    balance.play(None, scene=scene, pilot=Pilot())
