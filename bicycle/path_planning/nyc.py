"""nyc: simple Manhattan avenue with moving traffic. One-way avenue north (+y), cross streets, lights, crosswalks,
cars, vans, trucks, buses, scooters, people. Plain gray boxes: made for controls, not looks.

    python ../balance_control/balance.py --play --nyc     # W throttle, S brake, A/D turn, Space push
    python ../balance_control/balance.py --play --nyc --mppi   # rides itself (nyc_pilot.py)

Traffic lives in a window around the bike: who leaves it comes back on the other side, so streets stay busy with few bodies.
Avenue never ends: far north, bike and traffic jump back 6 blocks, where street looks the same.
"""
import os
import xml.etree.ElementTree as ET

import numpy as np

import vehicles

HERE = os.path.dirname(os.path.abspath(__file__))
BIKE = os.path.join(HERE, "..", "hardware", "scene.xml")
OUT = os.path.join(HERE, "nyc.xml")
BARE = os.path.join(HERE, "nyc_bare.xml")

BLOCK, N = 80.0, 11                        # m between cross streets, number of cross streets (at y = 0, 80, ..)
Y0, Y1 = -250.0, (N - 1) * BLOCK + 300     # m, avenue ends
LANES = (-4.95, -1.65, 1.65, 4.95)         # m, avenue lane centers
SCOOT = (-6.5, 6.5)                        # m, scooters ride between traffic and parked cars
AVE, ST, WALK = 9.0, 5.0, 4.5              # m: half avenue, half cross street, sidewalk width
CURB, CROSS = 0.15, 7.0                    # m: curb height, crosswalk center from street center
FLAT, RAMP = 5.0, 4.0                      # m: corners at road level this far past cross street, then ramp up to sidewalk
LOOP, LOOP_Y = 6, 600.0                    # blocks jumped back, m where it happens
START = (3.3, 25.0)                        # bike: on lane line, like the video
TRACK = (0.0, -700.0)                      # oval of balance.py --play, far from city: bike laps it behind menu (trip.py)

GREEN, YELLOW, CYCLE = 18.0, 3.0, 47.0     # s, avenue light; rest is red (cross street goes)
DELAYS = (0, 28, 9, 37, 18, 33)            # s, light delay per street, repeats every LOOP blocks. Scrambled: no green wave
N_CARS, N_SCOOT, N_CROSS, N_WALK, N_PED = 60, 12, 48, 24, 24   # avenue, scooters, cross street, sidewalk, crosswalk
ST_LANES = (-2.2, 2.2)                     # m, cross street lane centers, both same direction
NEW_SPEED = 6.0                            # s, average time until driver picks another speed
CHANGE, CHANGE_STUCK = 12.0, 2.5           # s, average time until driver tries a lane change: free road, stuck behind someone
SIDE_V, DRIFT_V = 1.2, 0.2                 # m/s, sideways speed in lane change, when drifting inside lane
WOBBLE, WOBBLE_T = 0.12, 2.0               # speed never steady: spread (fraction of speed), s it lasts
SIT = 0.5                                  # how far off lane center vehicles sit: 1 = up to lane line
SOLID = dict(contype="1", conaffinity="2")   # tires hit it
STREETS = np.arange(N) * BLOCK

GRAY, LIGHT, DARK = (0.5, 0.5, 0.5), (0.8, 0.8, 0.8), (0.2, 0.2, 0.2)
OTHER = {"bus": (12.0, 1.25, 3.0), "scooter": (1.6, 0.25, 0.9), "person": (0.5, 0.2, 1.7)}   # length, half width, height (m)
MIX = ["car med", "semi large", "car small", "van med", "truck med", "car large", "van small", "bus", "car med", "truck large",
       "van large", "car small", "semi med", "car large", "truck small", "car med", "semi small"]        # avenue
MIX_ST = ["car med", "van med", "car small", "truck small", "car large", "van small", "truck med"]       # cross streets: short only


# ---------------------------------------------------------------- scene

def geom(parent, kind, size, pos, rgb, **kw):
    ET.SubElement(parent, "geom", type=kind, size=" ".join(f"{s:.3f}" for s in np.atleast_1d(size)),
                  pos=" ".join(f"{p:.3f}" for p in pos), rgba=" ".join(f"{c:.2f}" for c in rgb) + " 1", **kw)


def box(parent, x, y, z, rgb, **kw):
    """Box from (lo, hi) ranges."""
    r = np.array([x, y, z], float)
    geom(parent, "box", (r[:, 1] - r[:, 0]) / 2, r.mean(1), rgb, **kw)


def mover(parent, kind, **attrs):
    """Add body: vehicle template ("car med"), or bus, scooter, person. Front +x, ground z = 0."""
    if kind not in OTHER:
        return vehicles.vehicle(parent, *kind.split(), **attrs)
    b, (L, W, H) = ET.SubElement(parent, "body", attrs), OTHER[kind]
    box(b, (-L / 2, L / 2), (-W, W), (0.05, H), LIGHT if kind == "person" else GRAY, **SOLID)
    if kind == "scooter":                              # rider
        box(b, (-0.2, 0.2), (-0.2, 0.2), (H, 1.7), LIGHT, **SOLID)


def half_size(kind):
    """(half length, half width), m"""
    if kind in OTHER:
        return OTHER[kind][0] / 2, OTHER[kind][1]
    L, W = vehicles.SIZES[kind.split()[0]][kind.split()[1]][:2]
    return L / 2, W / 2


def walk_height(y):
    """Sidewalk height at y: 0 at corners, ramp, CURB."""
    r = abs(y - STREETS[np.clip(np.round(y / BLOCK).astype(int), 0, N - 1)])
    return np.interp(r, [ST + FLAT, ST + FLAT + RAMP], [0, CURB])


def build_street(wb):
    """Everything that does not move."""
    mid, half = (Y0 + Y1) / 2, (Y1 - Y0) / 2
    asphalt, paint = DARK, LIGHT
    ET.SubElement(wb, "geom", name="floor", type="plane", pos=f"0 {mid} 0", size=f"150 {half + 50} 0.1", rgba="0.3 0.3 0.32 1", **SOLID)
    geom(wb, "box", (half, AVE, 0.01), (0, mid, -0.008), asphalt, euler="0 0 1.5708", name="road_avenue", **SOLID)
    for k, y in enumerate(STREETS):
        geom(wb, "box", (70, ST, 0.01), (0, y, -0.009), asphalt, name=f"road_{k}", **SOLID)
        for s in (-1, 1):                              # zebra bars: across avenue, across street
            for x in np.arange(-AVE + 0.9, AVE, 1.2):
                box(wb, (x - 0.3, x + 0.3), (y + s * CROSS - 1.5, y + s * CROSS + 1.5), (0, 0.004), paint)
            for q in np.arange(-ST + 0.8, ST, 1.2):
                box(wb, (s * (AVE + 2) - 1.5, s * (AVE + 2) + 1.5), (y + q - 0.3, y + q + 0.3), (0, 0.004), paint)
        box(wb, (-6.6, 6.6), (y - CROSS - 2.8, y - CROSS - 2.4), (0, 0.004), paint)   # stop line
    # Blocks between streets: raised sidewalk with ramps, parked cars, lane paint
    edges = np.r_[Y0, STREETS, Y1]
    for n, (a, b) in enumerate(zip(edges, edges[1:])):
        rng = np.random.default_rng(n % LOOP)          # same parked cars every LOOP blocks
        cut = FLAT + RAMP
        top = a + ST + cut if a in STREETS else a, b - ST - cut if b in STREETS else b
        a, b = a + (ST if a in STREETS else 0), b - (ST if b in STREETS else 0)
        for x in (-3.3, 0, 3.3):
            for y in np.arange(a + 8, b - 8, 10):
                box(wb, (x - 0.06, x + 0.06), (y, y + 3), (0, 0.004), paint)
        for s in (-1, 1):
            box(wb, sorted((s * AVE, s * 70)), top, (0, CURB), (0.35, 0.35, 0.35), **SOLID)
            tilt, L = np.arctan(CURB / RAMP), np.hypot(CURB, RAMP)
            for end, up in ((a, 1), (b, -1)):          # ramps: up when leaving street a, down to street b
                if end not in (Y0, Y1):
                    y = end + up * (FLAT + RAMP / 2 + 0.05 * np.sin(tilt))   # a, b are already street edges
                    geom(wb, "box", (30.5, L / 2, 0.05), (s * (AVE + 30.5), y, CURB / 2 - 0.05 * np.cos(tilt)), (0.45, 0.45, 0.45),
                         euler=f"{up * tilt:.5f} 0 0", **SOLID)
            box(wb, (s * 6.6 - 0.05, s * 6.6 + 0.05), (a + 6, b - 6), (0, 0.004), paint)
            for y in np.arange(a + 12, b - 12, 6.5):   # parked cars
                if rng.random() < 0.65:
                    mover(wb, rng.choice(["car small", "car med", "car large", "van small"]), name=f"parked_{len(wb)}",
                          pos=f"{s * 7.9} {y} 0", euler="0 0 1.5708")


def build_lights(wb):
    """Floating lamps at every crossing: lamp_<ave|st>_<street>_<0 red, 1 yellow, 2 green>."""
    for k, y in enumerate(STREETS):
        d = 1 if k % 2 == 0 else -1                    # cross street traffic direction
        for i in range(3):
            geom(wb, "box", (0.2, 0.2, 0.2), (0, y + ST + 0.6, 6 - 0.6 * i), DARK, name=f"lamp_ave_{k}_{i}")
            geom(wb, "box", (0.2, 0.2, 0.2), (d * (AVE + 0.6), y - ST - 0.6, 5 - 0.6 * i), DARK, name=f"lamp_st_{k}_{i}")


def movers():
    """[(group, kind, body name)] of all moving bodies. Scene may hold more than World uses: names count up per type."""
    ave, st = [MIX[i % len(MIX)] for i in range(N_CARS)], [MIX_ST[i % len(MIX_ST)] for i in range(N_CROSS)]
    return [(group, kind, f"mv_{tag}_{i}") for group, tag, kinds in (
        ("ave", "car", ave), ("ave", "scooter", ["scooter"] * N_SCOOT), ("street", "street", st),
        ("walk", "walk", ["person"] * N_WALK), ("ped", "ped", ["person"] * N_PED)) for i, kind in enumerate(kinds)]


def build(track=False, bare=False):
    """Bike + avenue + traffic -> nyc.xml. track: add oval, bike starts there. bare: no avenue, only ground (light physics)."""
    tree = ET.parse(BIKE)
    root = tree.getroot()
    root.set("model", "nyc")
    root.find("compiler").set("meshdir", "../hardware/meshes")
    ET.SubElement(root.find("visual"), "map", zfar="1000")
    wb = root.find("worldbody")
    for el in list(wb):
        if track and el.get("name") == "track":
            el.set("pos", f"{TRACK[0]} {TRACK[1]} 0")
        elif el.get("name") in ("track", "floor") or el.tag == "light":
            wb.remove(el)
    ET.SubElement(wb, "light", pos="0 0 300", dir="0.4 0.5 -1", directional="true", diffuse="0.5 0.5 0.5", castshadow="false")
    if bare:
        ET.SubElement(wb, "geom", name="floor", type="plane", size="50 50 0.1", **SOLID)
    else:
        build_street(wb)
        build_lights(wb)
    for i, (_, kind, name) in enumerate(movers()):
        mover(wb, kind, name=name, mocap="true", pos=f"{30 + 3 * i} -400 0")
    bike = wb.find("body[@name='base_link']")
    x, y = TRACK if track else START
    bike.set("pos", f"{x} {y} 0.25")
    bike.set("euler", "0 0 0" if track else "0 0 1.5708")
    if track:                              # ground under oval: only drawn, city floor plane is endless for physics
        ET.SubElement(wb, "geom", type="plane", pos=f"{x} {y + 8} 0", size="40 40 0.1", rgba="0.25 0.28 0.30 1", contype="0", conaffinity="0")
    ET.indent(tree)
    out = BARE if bare else OUT
    tree.write(out)
    return out


# ---------------------------------------------------------------- traffic

class World:
    """Moves traffic, people, lights. Call step(env) once per policy step (100 Hz); decisions run at 10 Hz."""

    def __init__(self):
        self.rng, self.bodies = np.random.default_rng(), None
        self.others = []                   # envs of more bikes: traffic brakes for them too (trip.py)

    def reset(self, env):
        """Spread everyone around the bike's start."""
        m, r = env.m, self.rng
        if self.bodies is None:
            mv = movers()
            self.bodies = np.array([m.body(name).id for _, _, name in mv])
            self.mocap = m.body_mocapid[self.bodies]
            self.group = {g: np.array([i for i, (h, _, _) in enumerate(mv) if h == g]) for g in ("ave", "street", "walk", "ped")}
            self.half, self.wide = np.array([half_size(kind) for _, kind, _ in mv]).T
            self.lamps = [(g, k, c, m.geom(f"lamp_{g}_{k}_{c}").id) for g in ("ave", "st") for k in range(N) for c in range(3)]
        n = len(self.bodies)
        self.time = r.uniform(0, CYCLE)
        self.pos, self.vel, self.yaw = np.zeros((n, 3)), np.zeros((n, 2)), np.full(n, np.pi / 2)
        by, a, s, w, p = START[1], *(self.group[g] for g in ("ave", "street", "walk", "ped"))
        # Avenue: lane, y, speed, wanted speed
        lanes = np.r_[np.resize(LANES, N_CARS), np.resize(SCOOT, N_SCOOT)]
        self.pos[a, 0] = lanes
        for x in np.unique(lanes):
            i = a[lanes == x]
            size = 2 * self.half[i]
            free = (340 - size.sum()) / len(i)         # m between bumpers
            end = np.cumsum(size + free)               # middle of gap ahead of each
            near = abs(x - START[0]) < 2.5             # lanes beside bike: put a gap at start
            shift = end[abs(end - 95).argmin()] if near else 95 - r.uniform(0, free)
            self.pos[i, 1] = by - shift + end - (size + free) / 2
        self.lane, self.old = lanes.copy(), lanes.copy()       # lane it goes to, lane it comes from (same: not changing)
        slow = (self.half[a] > 3.5) | (abs(lanes) > 6)         # big ones, scooters
        self.v_range = np.full(len(a), 4.0), np.where(slow, 9.0, 12.0)   # m/s
        self.want, self.v = r.uniform(*self.v_range), np.zeros(len(a))
        self.sit = r.uniform(-1, 1, len(a))                    # place in lane
        self.wob, self.wob_s = np.zeros(len(a)), np.zeros(N_CROSS)
        # Cross streets: vehicles shared over 4 streets near bike, 2 lanes each
        i, per = np.arange(N_CROSS), N_CROSS // 4
        k0 = int(START[1] // BLOCK)                            # street behind bike
        self.k_s, self.lane_s, self.v_s = i // per + min(k0, N - 4), i % 2, np.zeros(N_CROSS)
        self.s_s, self.want_s = -20.0 - 10 * (i % per // 2), r.uniform(5, 10, N_CROSS)
        self.sit_s = r.uniform(-0.4, 0.4, N_CROSS)             # m off lane center
        # Sidewalk people
        self.dir_w = r.choice([-1, 1], N_WALK)
        self.pos[w, 0] = r.choice([-1, 1], N_WALK) * (AVE + r.uniform(1.8, WALK - 0.5, N_WALK))
        self.pos[w, 1], self.v_w = by + r.uniform(-50, 120, N_WALK), r.uniform(1.0, 1.6, N_WALK)
        # Crosswalk people: shared over 3 streets
        self.k_p, self.side = np.arange(N_PED) * 3 // N_PED + min(k0, N - 3), r.choice([-1, 1], N_PED)
        self.x_p, self.off_p = self.side * (AVE + 0.7), r.choice([-1, 1], N_PED) * CROSS + r.uniform(-1.2, 1.2, N_PED)
        self.v_p, self.go = r.uniform(1.3, 1.7, N_PED), np.zeros(N_PED, bool)

    def phase(self):
        """s since avenue turned green, per street."""
        return (self.time - np.resize(DELAYS, N)) % CYCLE

    def think(self, env, dt=0.1):
        """Speeds: follow car ahead, stop at red, don't run over bike."""
        bx, by = env.S[0, 1:3]                                 # traffic window follows this bike
        bikes = [e.S[0, 1:3] for e in (env, *self.others)]
        ph = self.phase()
        red_start, st_end = GREEN + YELLOW, CYCLE - 2.0
        # ---- avenue
        a = self.group["ave"]
        x, y, L = self.pos[a, 0], self.pos[a, 1], self.half[a]
        self.want = np.where(self.rng.random(len(a)) < dt / NEW_SPEED, self.rng.uniform(*self.v_range), self.want)
        self.wob = self.wobble(self.wob, dt)
        new = (self.rng.random(len(a)) < dt / NEW_SPEED) & (self.lane == self.old)
        self.sit = np.where(new, self.rng.uniform(-1, 1, len(a)), self.sit)
        off = self.offset(a)
        there = abs(self.lane - x) < abs(off) + 0.02           # lane change done
        self.old[there] = self.lane[there]
        gap = np.full(len(a), np.inf)
        for lane in (*LANES, *SCOOT):
            i = np.flatnonzero(self.lane == lane)
            for j in i[(y[i] < by - 105) | (y[i] > by + 250)]:   # left window: other side, behind or ahead of everyone
                first, last = i[y[i].argmax()], i[y[i].argmin()]
                y[j] = max(by + 235, y[first] + L[first] + L[j] + 6) if y[j] < by else min(by - 95, y[last] - L[last] - L[j] - 6)
                x[j] = self.old[j] = lane
        for lane in (*LANES, *SCOOT):                          # while changing, vehicle blocks both lanes
            i = np.flatnonzero((self.lane == lane) | (self.old == lane))
            i = i[np.argsort(y[i])]
            gap[i[:-1]] = np.minimum(gap[i[:-1]], y[i[1:]] - L[i[1:]] - y[i[:-1]] - L[i[:-1]])
        self.change_lanes(x, y, gap, bikes, dt)
        for px, py in bikes:
            behind = (abs(x - px) < self.wide[a] + 0.6) & (y + L < py)   # behind bike, no room to pass
            gap = np.where(behind, np.minimum(gap, py - 1.0 - y - L), gap)
        front, line = y + L, STREETS - CROSS - 3.0
        k = np.searchsorted(line, front - 0.5)                 # next stop line
        ok = k < N
        k = np.minimum(k, N - 1)
        dist = line[k] - front
        stop = ok & ((ph[k] > red_start) | ((ph[k] > GREEN) & (dist > self.v ** 2 / 8)))
        gap = np.where(stop, np.minimum(gap, dist + 1.5), gap)
        self.v = self.drive(self.v, self.want * (1 + self.wob), gap, dt)
        side = np.minimum(np.where(self.lane == self.old, DRIFT_V, SIDE_V), 0.3 * self.v)                # standing vehicle can't move sideways
        self.pos[a, 0], self.pos[a, 1] = x, y
        self.vel[a, 0], self.vel[a, 1] = np.clip((self.lane + self.offset(a) - x) / dt, -side, side), self.v
        # ---- cross streets, one-way, direction alternates
        s, L = self.group["street"], self.half[self.group["street"]]
        self.k_s = np.where((STREETS[self.k_s] < by - 60) & (self.k_s + 4 < N), self.k_s + 4, self.k_s)
        gap = np.full(len(s), np.inf)
        lane = 2 * self.k_s + self.lane_s
        for q in np.unique(lane):
            i = np.flatnonzero(lane == q)
            for j in i[self.s_s[i] > 66]:
                self.s_s[j] = min(-62, self.s_s[i].min() - 14)
            i = i[np.argsort(self.s_s[i])]
            gap[i[:-1]] = self.s_s[i[1:]] - L[i[1:]] - self.s_s[i[:-1]] - L[i[:-1]]
        d = np.where(self.k_s % 2 == 0, 1, -1)
        dist = -(AVE + 4.5) - self.s_s - L
        green = (ph[self.k_s] > red_start + 2) & (ph[self.k_s] < st_end - YELLOW)
        gap = np.where(~green & (dist > -0.5), np.minimum(gap, dist + 1.5), gap)
        y = STREETS[self.k_s] + np.take(ST_LANES, self.lane_s) + self.sit_s
        for px, py in bikes:
            to_bike = d * px - 1.0 - self.s_s - L              # bike in its way
            gap = np.where((abs(py - y) < 2.5) & (to_bike > -1), np.minimum(gap, to_bike), gap)
        self.wob_s = self.wobble(self.wob_s, dt)
        self.want_s = np.where(self.rng.random(len(s)) < dt / NEW_SPEED, self.rng.uniform(5, 10, len(s)), self.want_s)
        self.v_s = self.drive(self.v_s, self.want_s * (1 + self.wob_s), gap, dt)
        self.vel[s, 0], self.yaw[s] = d * self.v_s, np.where(d > 0, 0, np.pi)
        self.pos[s, 0], self.pos[s, 1] = d * self.s_s, y
        self.s_s = self.s_s + self.v_s * dt
        # ---- sidewalk people: wait at cross street until avenue is green
        w = self.group["walk"]
        y = self.pos[w, 1]
        y = np.where(y < by - 60, y + 180, np.where(y > by + 125, y - 180, y))
        k = np.clip(np.round(y / BLOCK).astype(int), 0, N - 1)
        edge = STREETS[k] - self.dir_w * (ST + 0.4)            # curb this person would step off
        at = (edge - y) * self.dir_w
        wait = (at > -0.1) & (at < 0.4) & (ph[k] > GREEN - 6)
        self.vel[w, 1], self.pos[w, 1] = np.where(wait, 0, self.dir_w * self.v_w), y
        self.pos[w, 2] = walk_height(y)
        # ---- crosswalk people: cross avenue on its red
        p = self.group["ped"]
        self.k_p = np.where((STREETS[self.k_p] < by - 40) & (self.k_p + 3 < N), self.k_p + 3, self.k_p)
        self.go |= (ph[self.k_p] > red_start + 1) & (ph[self.k_p] < red_start + 5) & (self.rng.random(len(p)) < 0.1)
        self.x_p = self.x_p - np.where(self.go, self.side * self.v_p * dt, 0)
        there = self.go & (self.x_p * self.side < -(AVE + 0.7))
        self.go, self.side = self.go & ~there, np.where(there, -self.side, self.side)
        self.vel[p, 0] = np.where(self.go, -self.side * self.v_p, 0)
        self.pos[p] = np.c_[self.x_p, STREETS[self.k_p] + self.off_p, np.zeros(len(p))]
        # ---- lamps
        ave = np.where(ph > red_start, 0, np.where(ph > GREEN, 1, 2))
        st = np.where((ph > red_start + 2) & (ph < st_end - YELLOW), 2, np.where((ph >= st_end - YELLOW) & (ph < st_end), 1, 0))
        on = [(1, 0.1, 0.05, 1), (1, 0.8, 0.1, 1), (0.1, 1, 0.3, 1)]
        for g, k, c, i in self.lamps:
            env.m.geom_rgba[i] = on[c] if (ave if g == "ave" else st)[k] == c else (0.12, 0.12, 0.12, 1)

    def wobble(self, w, dt):
        """Smooth random speed error, one per vehicle."""
        k = dt / WOBBLE_T
        return w * (1 - k) + WOBBLE * np.sqrt(2 * k) * self.rng.normal(size=len(w))

    def offset(self, a):
        """m off lane center. Outer lanes: only inward. Scooters: only outward. So nobody overlaps."""
        side, outer = np.sign(self.lane), abs(self.lane)
        off = self.sit * np.where(outer > 6, 0.1, SIT * (1.65 - self.wide[a]))
        return np.where(outer > 6, side * abs(off), np.where(outer > 4, -side * abs(off), off))

    def change_lanes(self, x, y, gap, bikes, dt):
        """Random drivers move one lane over if there is room. Stuck ones try more often."""
        v, L, wide = self.v, self.half[:len(y)], self.wide[:len(y)]
        tries = self.rng.random(len(y)) < dt / np.where(gap < 8, CHANGE_STUCK, CHANGE)
        for j in np.flatnonzero(tries & (self.lane == self.old) & (abs(self.lane) < 6) & (v > 2)):
            k = LANES.index(self.lane[j]) + self.rng.choice([-1, 1])
            if not 0 <= k < len(LANES):
                continue
            o = np.flatnonzero((self.lane == LANES[k]) | (self.old == LANES[k]))
            closing = np.where(y[o] < y[j], v[o] - v[j], v[j] - v[o])
            room = abs(y[o] - y[j]) - L[o] - L[j] > 3 + 1.5 * np.maximum(closing, 0)
            lo, hi = sorted((x[j], LANES[k]))
            bike = any(abs(py - y[j]) < L[j] + 6 and lo - wide[j] - 0.6 < px < hi + wide[j] + 0.6 for px, py in bikes)   # bike beside it: don't
            if room.all() and not bike:
                self.lane[j] = LANES[k]

    @staticmethod
    def drive(v, want, gap, dt):
        """New speed: want, or what still stops 1.5 m before gap ends."""
        goal = np.minimum(want, np.sqrt(5.0 * np.maximum(gap - 1.5, 0)))
        return np.maximum(v + np.clip(goal - v, -7 * dt, 2.0 * dt), 0)

    def jump_back(self, env):
        """Move bike and traffic LOOP blocks south. Lights keep their phase."""
        d = LOOP * BLOCK
        for e in (env, *self.others):
            e.S[0, 2] -= d
        env.trail = [p - [0, d, 0] for p in env.trail]
        self.pos[:, 1] -= d
        self.k_s, self.k_p = self.k_s - LOOP, self.k_p - LOOP

    def step(self, env):
        dt = 0.01
        if env.t[0] == 0 or self.bodies is None:
            self.reset(env)
        if env.t[0] % 10 == 0:
            self.think(env)
        if env.t[0] % 10 == 9 and env.S[0, 2] > LOOP_Y:
            self.jump_back(env)
        self.time += dt
        self.pos[:, :2] += self.vel * dt
        quat = np.c_[np.cos(self.yaw / 2), np.zeros((len(self.yaw), 2)), np.sin(self.yaw / 2)]
        env.m.body_pos[self.bodies], env.m.body_quat[self.bodies] = self.pos, quat              # physics: rollout reads mocap pose from model
        env.view_d.mocap_pos[self.mocap], env.view_d.mocap_quat[self.mocap] = self.pos, quat    # viewer
