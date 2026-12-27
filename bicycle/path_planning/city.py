"""Real city for navigation: OpenStreetMap roads -> A* bike route -> streets, buildings, traffic around the bike.
Simple boxes on flat ground, made for testing the controller (SiL). Coordinates: m, x east, y north, start = origin.

    route = Route(start, end)              # (name, lat, lon) each. Downloads, takes some seconds
    world = World(route, cars, people)     # like nyc.World, lives in the same MuJoCo scene (nyc.xml)
"""
import hashlib
import json
import os
import urllib.parse
import urllib.request
from collections import defaultdict

import mujoco as mj
import numpy as np

import neighborhood_lenore as hood
import nyc
import osm
import planner
from planner import DS, DT, T

SERVERS = "https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"
FAR, PAD = 40e3, 1000.0                    # m: longest trip (straight line), map kept around start and end
ROAD = {                                   # kind: (cost per m, width m). Cost 1 = best to ride, never below 1
    "cycleway": (1.0, 8), "path": (1.1, 8), "footway": (1.2, 8),   # paths: only if bikes are allowed
    "living_street": (1.1, 9), "residential": (1.1, 9), "unclassified": (1.3, 9),
    "tertiary": (1.4, 12), "secondary": (2.0, 14), "primary": (3.0, 16),
}
PATHS = "cycleway", "path", "footway"      # no cars here
LANE_BONUS = 0.7                           # cost factor of road with bike lane
SMOOTH = 5.0                               # m, route is averaged over this length
R_MIN = 3.5                                # m, tightest turn of route
SEG = 60.0                                 # m, longer road pieces are cut: drawn by distance

BIKE_LANE, CAR_LANE, ONCOMING = 3.3, 1.2, -1.8     # m right of road center
VIEW = 130.0                               # m around bike that is drawn
SHOWN = 300                                # most boxes drawn of each kind
NEAR_BUILDING = 45                         # m from route: buildings loaded
WINDOW = -80.0, 200.0                      # m of route behind / ahead of bike where traffic lives
CAR_V, WALK_V = (7.0, 12.0), (1.0, 1.6)    # m/s
A_CAR = 2.5                                # m/s^2, cars slow down in corners to this side accel
ARRIVED = 4.0                              # m of route left
MARGIN = 0.45                              # m, gap MPPI wants to cars (trip.py sets it)
BIKE_W, BIKE_L = 0.2, 1.0                  # m, bike half width, half length
SIDE = -1.0, 5.0                           # m right / left of route MPPI may use
GROUND, ASPHALT = (0.30, 0.36, 0.28, 1), (0.2, 0.2, 0.2, 1)


# ---------------------------------------------------------------- map data

def overpass(query):
    """OpenStreetMap elements. Same question again: from disk."""
    path = os.path.join(osm.CACHE, hashlib.md5(query.encode()).hexdigest() + ".json")
    if not os.path.exists(path):
        for url in SERVERS:
            try:
                body = urllib.parse.urlencode({"data": query}).encode()
                with urllib.request.urlopen(urllib.request.Request(url, body, osm.AGENT), timeout=120) as r:
                    data = r.read()
                if json.loads(data).get("remark"):         # server gave up halfway
                    raise OSError("map server busy")
                break
            except (OSError, ValueError) as e:
                error = e
        else:
            raise OSError(f"map download failed: {error}")
        os.makedirs(osm.CACHE, exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
    with open(path, encoding="utf-8") as f:
        return json.load(f)["elements"]


def ride_cost(tags):
    """(cost per m, width) of a way, None if bikes can't use it."""
    kind = tags["highway"].removesuffix("_link")
    bike = tags.get("bicycle")
    if bike == "no" or tags.get("access") in ("no", "private") and bike not in ("yes", "designated"):
        return None
    if kind in ("path", "footway") and bike not in ("yes", "designated"):
        return None
    cost, width = ROAD[kind]
    if any(k.startswith("cycleway") and v not in ("no", "none", "separate") for k, v in tags.items()):
        cost = max(1.0, cost * LANE_BONUS)
    return cost, width


def one_way(tags):
    """1: only along way, -1: only against, 0: both."""
    if tags.get("oneway:bicycle") == "no":
        return 0
    if tags.get("oneway") == "-1":
        return -1
    return int(tags.get("oneway") in ("yes", "true", "1") or tags.get("junction") == "roundabout")


def simplify(p, tol=1.0, gap=4.0):
    """Fewer points: line moves at most tol m, points at least gap m apart."""
    keep, todo = {0, len(p) - 1}, [(0, len(p) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        u = p[b] - p[a]
        t = np.clip((p[a + 1:b] - p[a]) @ u / max(u @ u, 1e-9), 0, 1)
        d = np.linalg.norm(p[a + 1:b] - p[a] - t[:, None] * u, axis=1)
        if d.max() > tol:
            k = a + 1 + int(d.argmax())
            keep.add(k)
            todo += [(a, k), (k, b)]
    out = [p[0]]
    for k in sorted(keep)[1:-1]:
        if min(np.linalg.norm(p[k] - out[-1]), np.linalg.norm(p[k] - p[-1])) > gap:
            out.append(p[k])
    return np.array(out + [p[-1]])


def average(p):
    """Running average over SMOOTH m, ends stay."""
    n = int(SMOOTH / DS) // 2
    q = np.r_[np.repeat(p[:1], n, 0), p, np.repeat(p[-1:], n, 0)]
    return np.stack([np.convolve(c, np.ones(2 * n + 1) / (2 * n + 1), "valid") for c in q.T], axis=1)


def smooth(p):
    """Round off kinks where short road pieces meet, more where still too tight to ride. A point every DS m again."""
    p = average(average(p))
    for _ in range(60):
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        at = np.arange(0, s[-1], DS)
        p = np.c_[np.interp(at, s, p[:, 0]), np.interp(at, s, p[:, 1])]
        tight = abs(np.gradient(headings(p))) / DS > 1 / R_MIN
        if not tight.any():
            break
        w = average(np.convolve(tight, np.ones(61), "same")[:, None].clip(0, 1))   # around tight spots, fading out
        p = p + w * (average(p) - p)
    return p


def closest(path, p, step=20):
    """Index of path point closest to p: rough look at every step-th point, then all around the best."""
    i = max(int(((path[::step] - p) ** 2).sum(axis=1).argmin()) * step - step, 0)
    return i + int(((path[i:i + 2 * step + 1] - p) ** 2).sum(axis=1).argmin())


def headings(p):
    d = np.gradient(p, axis=0)
    return np.unwrap(np.arctan2(d[:, 1], d[:, 0]))


class Route:
    """Best bike route from start to end. path: what bike follows, mid: road center, both a point every DS m."""

    def __init__(self, start, end):
        self.start, self.end = start[0], end[0]
        self.origin = np.array(start[1:])
        self.scale = np.array([111132.0, 111320.0 * np.cos(np.radians(start[1]))])   # m per degree lat, lon
        goal = self.xy(*end[1:])
        if not 50 < np.linalg.norm(goal) < FAR:
            raise ValueError(f"start and end must be 50 m to {FAR / 1000:.0f} km apart")
        nodes, segs = self.search(goal)
        line = simplify(nodes)
        self.path, self.mid = (smooth(planner.lane_path(line, lane)) for lane in (BIKE_LANE, 0.0))
        self.yaw, self.mid_yaw = headings(self.path), headings(self.mid)
        self.km = len(self.path) * DS / 1000
        self.line = [self.lat_lon(q) for q in line]                # for map
        # Road width, cars allowed at each point of mid: from map edge at same share of the way
        at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(nodes, axis=0), axis=1))]
        i = np.clip(np.searchsorted(at / at[-1], np.linspace(0, 1, len(self.mid)), "right") - 1, 0, len(segs) - 1)
        self.width, self.cars = segs[i, 0], segs[i, 1] > 0
        self.load_buildings(line)

    def xy(self, lat, lon):
        return ((np.array([lat, lon]) - self.origin) * self.scale)[::-1]

    def lat_lon(self, p):
        return tuple(np.asarray(p)[::-1] / self.scale + self.origin)

    def search(self, goal):
        """A* on all roads around start and end -> route nodes (n, 2), (width, cars allowed) of the n - 1 edges."""
        lo, hi = np.minimum(goal, 0) - PAD, np.maximum(goal, 0) + PAD
        box = ",".join(f"{v:.4f}" for v in (*self.lat_lon(lo), *self.lat_lon(hi)))
        ways = overpass(f'[out:json][timeout:90];way[highway~"^({"|".join(ROAD)})(_link)?$"]({box});out geom;')
        pos, graph, edges, info = {}, defaultdict(list), [], {}
        for w in ways:
            ride = ride_cost(w["tags"])
            if ride is None:
                continue
            (cost, width), way = ride, one_way(w["tags"])
            car = w["tags"]["highway"] not in PATHS
            for n, g in zip(w["nodes"], w["geometry"]):
                if n not in pos:
                    pos[n] = self.xy(g["lat"], g["lon"])
            for a, b in zip(w["nodes"], w["nodes"][1:]):
                m = np.linalg.norm(pos[a] - pos[b])
                if way >= 0:
                    graph[a].append((b, m * cost))
                if way <= 0:
                    graph[b].append((a, m * cost))
                edges.append((a, b, way, cost))
                info[a, b] = info[b, a] = width, car
        if not edges:
            raise ValueError("no roads found there")
        A, B = (np.array([pos[e[k]] for e in edges]) for k in (0, 1))
        self.streets(A, B, np.array([info[e[:2]][0] for e in edges], float))
        # Start, end: closest point on a road that belongs to the main network
        main = self.main_network(edges)
        ok = np.array([e[0] in main for e in edges])
        for node, p in ((-1, np.zeros(2)), (-2, goal)):
            u = B - A
            t = np.clip(((p - A) * u).sum(1) / np.maximum((u ** 2).sum(1), 1e-9), 0, 1)
            q = A + t[:, None] * u
            k = np.where(ok, np.linalg.norm(q - p, axis=1), np.inf).argmin()
            a, b, way, cost = edges[k]
            pos[node] = q[k]
            for n, along in ((a, -1), (b, 1)):                     # along: riding away from node goes this way
                m = np.linalg.norm(pos[n] - q[k]) * cost
                if node == -1 and way * along >= 0:
                    graph[node].append((n, m))
                if node == -2 and way * along <= 0:
                    graph[n].append((node, m))
                info[node, n] = info[n, node] = info[a, b]
        nodes = planner.astar(pos, graph, -1, -2)
        nodes = [n for i, n in enumerate(nodes) if i == 0 or np.linalg.norm(pos[n] - pos[nodes[i - 1]]) > 1e-3]
        segs = [info.get(e, (9, True)) for e in zip(nodes, nodes[1:])]
        return np.array([pos[n] for n in nodes]), np.array(segs, float)

    @staticmethod
    def main_network(edges):
        """Largest set of connected nodes."""
        near, best, seen = defaultdict(list), set(), set()
        for a, b, *_ in edges:
            near[a].append(b)
            near[b].append(a)
        for n in near:
            if n not in seen:
                group, todo = {n}, [n]
                while todo:
                    new = [k for k in near[todo.pop()] if k not in group]
                    group.update(new)
                    todo += new
                seen |= group
                best = max(best, group, key=len)
        return best

    def streets(self, A, B, width):
        """Roads as boxes: center, yaw, half size (length, width, height), z."""
        n = np.maximum(np.ceil(np.linalg.norm(B - A, axis=1) / SEG), 1).astype(int)   # pieces per road
        k = np.repeat(np.arange(len(A)), n)
        i = np.arange(len(k)) - np.repeat(np.cumsum(n) - n, n)
        d = (B - A)[k] / n[k][:, None]
        half = np.linalg.norm(d, axis=1) / 2 + width[k] / 4        # overlap: no holes in bends
        self.ends = np.stack([A[k] + i[:, None] * d, A[k] + (i + 1)[:, None] * d], axis=1)
        self.road_w = width[k]
        self.roads = Boxes(self.ends.mean(axis=1), np.arctan2(d[:, 1], d[:, 0]),
                           np.c_[half, width[k] / 2, np.full(len(k), 0.005)], np.full(len(k), 0.005), [ASPHALT])

    def load_buildings(self, line):
        """Footprints along route as turned boxes."""
        around = ",".join(f"{v:.5f}" for q in simplify(line, 15.0) for v in self.lat_lon(q))
        try:
            ways = overpass(f"[out:json][timeout:90];way[building](around:{NEAR_BUILDING},{around});out geom;")
        except OSError as e:
            print(f"\nno buildings: {e}")
            ways = []
        out = []
        for w in ways:
            p = np.array([self.xy(g["lat"], g["lon"]) for g in w["geometry"]])
            d = np.diff(p, axis=0)
            if len(d) < 3:
                continue
            u = d[np.linalg.norm(d, axis=1).argmax()]
            yaw = np.arctan2(u[1], u[0])
            R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            q = p @ R                                              # in building's own axes
            half = np.ptp(q, axis=0) / 2
            out.append([*R @ ((q.min(0) + q.max(0)) / 2), yaw, *half, self.height(w["tags"], 4 * half.prod()) / 2])
        out = np.array(out).reshape(-1, 6)
        self.houses = Boxes(out[:, :2], out[:, 2], out[:, 3:], out[:, 5], hood.HOUSE_RGBA)

    @staticmethod
    def height(tags, area):
        """m. Unknown: guess from footprint: garage, house, shop."""
        for key, k in (("height", 1.0), ("building:levels", 3.2)):
            try:
                return max(2.5, k * float(tags[key].split()[0]))
            except (KeyError, ValueError, IndexError):
                pass
        return 3.0 if area < 60 else 6.0 if area < 400 else 8.0


class Boxes:
    """Many boxes, only the ones near the bike are drawn."""

    def __init__(self, xy, yaw, half, z, colors):
        c, s, o = np.cos(yaw), np.sin(yaw), np.zeros(len(yaw))
        self.xy, self.half, self.pos = xy, half, np.c_[xy, z]
        self.mat = np.stack([c, -s, o, s, c, o, o, o, o + 1], axis=1)
        self.rgba = np.array(colors, np.float32)[np.arange(len(yaw)) % len(colors)]
        self.near = np.zeros(0, int)

    def look(self, p):
        """Choose what to draw around p."""
        d = np.linalg.norm(self.xy - p, axis=1) - self.half[:, 0]
        i = np.flatnonzero(d < VIEW)
        self.near = i[np.argsort(d[i])[:SHOWN]]

    def draw(self, scn):
        for i in self.near:
            mj.mjv_initGeom(scn.geoms[scn.ngeom], mj.mjtGeom.mjGEOM_BOX, self.half[i], self.pos[i], self.mat[i], self.rgba[i])
            scn.ngeom += 1


# ---------------------------------------------------------------- traffic

class World:
    """Cars both ways on the route, people on its sidewalks, all in a window around the bike. Same use as nyc.World."""

    def __init__(self, route, cars, people, name):
        self.route, self.name = route, name                        # name: who rides env 0
        self.rng, self.others, self.time, self.arrived = np.random.default_rng(), [], 0.0, set()
        r = self.rng
        self.kind = [nyc.MIX_ST[i % len(nyc.MIX_ST)] for i in range(cars)]
        self.names = [f"mv_street_{i}" for i in range(cars)] + [f"mv_walk_{i}" for i in range(people)]
        self.half, self.wide = np.array([nyc.half_size(k) for k in self.kind]).T
        self.car = np.arange(cars + people) < cars
        body = nyc.half_size("person")
        self.size = np.r_[np.c_[self.half, self.wide], np.tile(body, (people, 1))]   # half length, half width, cars then people
        n = cars + people
        self.dir = np.where(np.arange(n) % 2, 1, -1)
        self.v = np.where(self.car, 0.0, r.uniform(*WALK_V, n))
        self.want = r.uniform(*CAR_V, cars)
        lo, hi = WINDOW
        self.s = lo + (np.arange(n) // 2 + r.uniform(0, 0.3, n)) * (hi - lo) / np.where(self.car, (cars + 1) // 2, (people + 1) // 2)
        self.foot = r.uniform(0.8, 1.8, n) * r.choice([-1, 1], n)  # m from curb, side of road
        curv = np.abs(np.gradient(route.mid_yaw)) / DS
        self.v_max = np.sqrt(A_CAR / np.maximum(np.convolve(curv, np.ones(40) / 40, "same"), 1e-3))
        self.placed = False
        self.map = osm.Gps(self.lat_lon(np.r_[route.path[::20], route.path[-1:]]))

    def lat_lon(self, p):
        """(n, 2) m -> (n, 2) lat, lon"""
        return p[:, ::-1] / self.route.scale + self.route.origin

    def gps(self, w, h):
        """Map image for viewer: route, bikes, distance left."""
        env = self.env
        R = env.rot(env.qpos_qvel()[0])[0]
        spots = self.lat_lon(np.array([e.S[0, 1:3] for e in (env, *self.others)]))
        left = (len(self.route.path) - self.nearest(env)) * DS / 1000
        return self.map.image(w, h, spots[0], np.arctan2(R[1, 0], R[0, 0]), spots[1:], f"{left:.1f} km left")

    def prepare(self, env):
        """Physics: bare scene, only ground and our movers, fast. Viewer keeps big scene: hide fake New York in it."""
        nyc.N_CARS = nyc.N_SCOOT = nyc.N_PED = 0
        nyc.N_CROSS, nyc.N_WALK = len(self.want), len(self.names) - len(self.want)
        env.load(nyc.build(bare=True))
        m = env.view_m
        floor = m.geom("floor").id
        fixed = (m.body_weldid[m.geom_bodyid] == 0) & (m.body_mocapid[m.geom_bodyid] < 0) & (np.arange(m.ngeom) != floor)
        m.geom_contype[:] = m.geom_conaffinity[:] = 0              # viewer needs no contacts
        env.groups = np.where(fixed, 5, m.geom_group if getattr(env, "groups", None) is None else env.groups)
        m.geom_size[floor, :2] = 0                                 # endless ground
        m.geom_rgba[floor] = GROUND
        env.view_d.mocap_pos[:, 2] = -100                          # movers we don't use: under ground
        self.bodies = np.array([env.m.body(name).id for name in self.names])
        self.mocap = np.array([m.body(name).mocapid[0] for name in self.names])

    def place(self, env, i):
        """Next reset puts bike here: point i of route."""
        yaw = self.route.yaw[i]
        env.m.qpos0[:2], env.m.qpos0[3:7] = self.route.path[i], [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    def nearest(self, env):
        """Point of route closest to bike."""
        return closest(self.route.path, env.S[0, 1:3])

    def at(self, s):
        """Road center, heading at s m along route."""
        x = np.clip(s / DS, 0, len(self.route.mid) - 1.001)
        i = x.astype(int)
        t = x - i
        between = lambda q: q[i].T * (1 - t) + q[i + 1].T * t
        return between(self.route.mid).T, between(self.route.mid_yaw)

    def think(self, env):
        """10 Hz: speeds, bike progress."""
        r, spots = self.route, []
        for name, e in ((self.name, env), *(("MPPI", o) for o in self.others)):
            i = self.nearest(e)
            if e.t[0] > 100:
                self.place(e, i)                                   # fell: goes on from here
            if (len(r.path) - i) * DS < ARRIVED and name not in self.arrived:
                self.arrived.add(name)
                print(f"\n{name} arrived in {self.time:.0f} s")
            mid = closest(r.mid, e.S[0, 1:3])
            side = np.array([np.sin(r.mid_yaw[mid]), -np.cos(r.mid_yaw[mid])]) @ (e.S[0, 1:3] - r.mid[mid])
            spots.append((mid * DS, side))                         # m along road, m right of center
            e.route = r.path[i:]                                   # minimap
            e.stops = r.path[-1:]
        lo, hi = WINDOW
        s0 = self.s0 = spots[0][0]
        self.s = s0 + lo + (self.s - s0 - lo) % (hi - lo)          # leaves window: comes back at other end
        n = len(self.want)
        s, d, gap = self.s[:n], self.dir[:n], np.full(n, np.inf)
        for way in (-1, 1):                                        # follow car ahead
            i = np.flatnonzero(d == way)
            i = i[np.argsort(way * s[i])]
            gap[i[:-1]] = way * (s[i[1:]] - s[i[:-1]]) - self.half[i[1:]] - self.half[i[:-1]]
        lane = np.where(d > 0, CAR_LANE, ONCOMING)
        for sb, side in spots:                                     # brake for bikes in own lane
            ahead = d * (sb - s) - self.half
            gap = np.where((ahead > 0) & (abs(side - lane) < self.wide + 0.6), np.minimum(gap, ahead - BIKE_L), gap)
        k = np.clip((s + d * 8) / DS, 0, len(r.mid) - 1).astype(int)
        self.v[:n] = nyc.World.drive(self.v[:n], np.minimum(self.want, self.v_max[k]), gap, 0.1)
        if env.t[0] % 50 == 0:                                     # what is drawn
            p = env.S[0, 1:3]
            r.roads.look(p)
            r.houses.look(p)
            env.roads = [(r.ends[i], r.road_w[i]) for i in r.roads.near]

    def step(self, env):
        if not self.placed:
            self.placed, self.s = True, self.s + self.nearest(env) * DS
        if env.t[0] % 10 == 0:
            self.think(env)
        self.time += 0.01
        self.s = self.s + self.dir * self.v * 0.01
        mid, yaw = self.at(self.s)
        i = np.clip(self.s / DS, 0, len(self.route.mid) - 1).astype(int)
        right = np.where(self.car, np.where(self.dir > 0, CAR_LANE, ONCOMING),
                         np.sign(self.foot) * (self.route.width[i] / 2 + abs(self.foot)))
        z = np.where((self.s > 0) & (self.s < len(self.route.mid) * DS) & (self.route.cars[i] | ~self.car), 0.0, -100.0)
        self.pos = np.c_[mid + right[:, None] * np.c_[np.sin(yaw), -np.cos(yaw)], z]
        self.yaw = yaw + np.where(self.dir > 0, 0, np.pi)
        quat = np.c_[np.cos(self.yaw / 2), np.zeros((len(yaw), 2)), np.sin(self.yaw / 2)]
        env.m.body_pos[self.bodies], env.m.body_quat[self.bodies] = self.pos, quat              # physics
        env.view_d.mocap_pos[self.mocap], env.view_d.mocap_quat[self.mocap] = self.pos, quat    # viewer

    def draw(self, scn):
        self.route.roads.draw(scn)
        self.route.houses.draw(scn)


class CityMPPI(planner.MPPI):
    """Follows route, dodges moving cars and people. Everything but cost comes from planner."""

    def __init__(self, world):
        self.world = world
        super().__init__(world.route.path, np.full((1, 2), 1e9))   # parked cars: none

    def movers(self, state):
        """Cars, people near bike: (x, y, yaw, speed, half length, half width). Not the ones behind: they brake for us."""
        w = self.world
        rel = w.pos[:, :2] - state[:2]
        ahead = rel @ [np.cos(state[2]), np.sin(state[2])]
        near = (np.linalg.norm(rel, axis=1) < 50) & (w.pos[:, 2] > -1) & ((ahead > -w.size[:, 0]) | (w.dir < 0))
        return np.c_[w.pos[:, :2], w.yaw, w.v, w.size][near]

    def cost(self, state, u, ref):
        """(K,) cost of each command sequence, (K,) True if it hits someone."""
        P, W = self.rollout(state, u)
        t, gap = DT * np.arange(1, T + 1), np.full(P.shape[:2], np.inf)
        for x, y, yaw, v, L, H in self.movers(state):               # each keeps speed and heading for 3 s
            c, s = np.cos(yaw), np.sin(yaw)
            dx, dy = P[..., 0] - x - v * c * t, P[..., 1] - y - v * s * t
            a, b = abs(c * dx + s * dy) - L - BIKE_L, abs(c * dy - s * dx) - H - BIKE_W
            gap = np.minimum(gap, np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0))
        hit = gap < 0
        h = self.world.route.yaw[np.minimum(self.i + np.searchsorted(self.time[self.i:], self.time[self.i] + t), len(self.path) - 1)]
        left = (P[..., 1] - ref[:, 1]) * np.cos(h) - (P[..., 0] - ref[:, 0]) * np.sin(h)     # m left of route
        off = (left < SIDE[0]) | (left > SIDE[1])
        c = (((P - ref) ** 2).sum(axis=2) + planner.C_TURN * W ** 2 + planner.C_HIT * hit + planner.C_OFF * off
             + planner.C_NEAR * np.maximum(MARGIN - gap, 0) ** 2)
        jerk = np.diff(u[..., 1], axis=1, prepend=self.sent[-1]) ** 2
        return c.sum(axis=1) + planner.C_JERK * jerk.sum(axis=1), hit.any(axis=1)
