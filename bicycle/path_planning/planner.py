"""Bike rides itself: A* finds streets from bike to goal, MPPI follows them and dodges parked cars.

    python planner.py                      # Lenore -> Fenton. Red line: A* route, blue arrow: MPPI plan. Space: push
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

GOAL = hood.px((557, 330))                 # on Fenton, world m
CARS = [("lenore", 35, 3.0), ("graham", 443, 2.5), ("fenton", 45, -3.0)]   # (road, m along, m left of centerline)

LANE, TURN_R, DS = 2.0, 8.0, 0.25          # m: right of centerline, corner radius, route point spacing
K, T, DT = 500, 30, 0.1                    # MPPI: samples, steps, s per step (3 s horizon)
HOLD = 5                                   # steps each noise value is held: real swerves, not jitter
SIGMA, LAM = (0.5, 0.25), 5.0              # noise (m/s, rad/s), temperature: low = copy best sample
V_REF, V_MAX = 4.0, 5.0                    # m/s
TAU_V, TAU_W = 0.5, 0.2                    # s, bike lag to speed / yaw rate command (measured in sim)
DELAY, GAIN_W = 4, 1.0                     # steps before yaw command acts (bike must lean first), yaw rate / command (measured)
LEAN = np.radians(15)                      # rad, planned turn lean, below balance.LEAN_MAX
CAR_R, BIKE_R, MARGIN = 1.2, 0.2, 0.7      # m: car = 3 circles, bike half width, wanted gap
C_HIT, C_OFF, C_TURN = 1e4, 100.0, 0.5     # cost per step: hit car, off road, (yaw rate)^2
C_NEAR, C_JERK = 100.0, 10.0               # cost: (m inside MARGIN)^2 per step, (yaw command change)^2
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


def lane_path(p):
    """Street centerline corners (n, 2) -> right lane, round corners, a point every DS m."""
    u = np.diff(p, axis=0)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    r = np.c_[u[:, 1], -u[:, 0]]                               # right of travel
    out = [p[:1] + LANE * r[0]]
    for c, u1, u2, r1, r2 in zip(p[1:-1], u, u[1:], r, r[1:]):
        c = c + LANE * (r1 + r2) / (1 + r1 @ r2)               # where both lanes meet
        turn = np.arctan2(u1[0] * u2[1] - u1[1] * u2[0], u1 @ u2)   # + = left
        R = np.sign(turn) * TURN_R
        center = c - TURN_R * np.tan(abs(turn) / 2) * u1 - R * r1
        th = np.arctan2(u1[1], u1[0]) + np.linspace(0, turn, 20)
        out.append(center + R * np.c_[np.sin(th), -np.cos(th)])
    p = np.concatenate(out + [p[-1:] + LANE * r[-1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    q = np.arange(0, s[-1], DS)
    return np.c_[np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])]


def car_circles():
    """Parked cars as circles (x, y): ground truth for now, camera later."""
    out = []
    for name, t, side in CARS:
        a, u, n, _, _ = hood.road(name)
        out += [a + (t + s) * u + side * n for s in (-1.5, 0, 1.5)]
    return np.array(out)


class MPPI:
    """Bike state + route + obstacles -> (speed, yaw rate) command."""

    def __init__(self, path, obs):
        self.path, self.obs, self.i = path, obs, 0
        self.U = np.tile([V_REF, 0.0], (T, 1))                 # current plan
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
            vp = np.maximum(v, 0.1)
            lim = np.minimum(vp * balance.DELTA_FF_MAX / balance.L_WB, balance.G * np.tan(LEAN) / vp)
            w = w + DT / TAU_W * (GAIN_W * np.clip(wc[:, t], -lim, lim) - w)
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
        idx = self.i + (V_REF * DT / DS * np.arange(1, T + 1)).astype(int)
        ref = self.path[np.minimum(idx, len(self.path) - 1)]   # where bike should be at each step

        noise = self.rng.normal(0, SIGMA, (K, T // HOLD, 2)).repeat(HOLD, axis=1)
        u = self.U + noise
        u[..., 0] = np.clip(u[..., 0], 0, V_MAX)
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


class Pilot:
    """Drives balance.play: new A* route at every reset, MPPI command at 10 Hz."""

    def __call__(self, env):
        qpos, qvel = (a[0] for a in env.qpos_qvel())
        R = balance.quat_to_mat(qpos[None, 3:7])[0]
        yaw = np.arctan2(R[1, 0], R[0, 0])
        if env.t[0] == 0:
            pos, graph = street_graph(qpos[:2], GOAL)
            nodes = astar(pos, graph)
            print("\nroute:", " -> ".join(nodes))
            self.mppi = MPPI(lane_path(np.array([pos[n] for n in nodes])), car_circles())
        v = np.cos(yaw) * qvel[0] + np.sin(yaw) * qvel[1]
        return self.mppi.plan(np.array([*qpos[:2], yaw, v, R[2] @ qvel[3:6]]))

    def draw(self, scn):
        """Red line: A* route. Blue arrow on floor: MPPI plan, bends with it (none = braking)."""
        flat = lambda p, z: np.c_[p, np.full(len(p), z)]
        balance.draw_trail(scn, flat(self.mppi.path[::8], 0.02), (1, 0.1, 0.1, 1))
        mj, p = balance.mj, flat(self.mppi.xy[1::4], 0.04)
        for i in range(len(p) - 1):
            tip = i == len(p) - 2
            kind, width = (mj.mjtGeom.mjGEOM_ARROW, 0.12) if tip else (mj.mjtGeom.mjGEOM_CAPSULE, 0.06)
            g = scn.geoms[scn.ngeom]
            mj.mjv_initGeom(g, kind, np.zeros(3), np.zeros(3), np.zeros(9), np.array([0.1, 0.4, 1, 1], np.float32))
            mj.mjv_connector(g, kind, width, p[i], p[i + 1])
            scn.ngeom += 1


if __name__ == "__main__":
    scene = hood.build(CARS, os.path.join(HERE, "neighborhood_lenore_cars.xml"))
    balance.play(None, scene=scene, pilot=Pilot())
