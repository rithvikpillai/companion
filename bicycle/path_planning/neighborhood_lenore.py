"""neighborhood_lenore: Graham Rd + side streets (Salem .. Lenore), simple blocks only.
Roads, raised sidewalks, houses (static); floating stop signs + traffic light (decision assets). Bike at Lenore Ave.
Traced from Google Maps screenshot: pixel coords below, 200 ft bar ~85 px. World: x east, y north, origin Graham / Lenore.

    python neighborhood_lenore.py           # write neighborhood_lenore.xml, drive it: W throttle, S brake, A/D turn, Space push
"""
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BIKE = os.path.join(HERE, "..", "hardware", "scene.xml")
OUT = os.path.join(HERE, "neighborhood_lenore.xml")

M_PER_PX = 0.72                            # m per map pixel (200 ft = 61 m ~ 85 px)
ORIGIN_PX = (690, 193)                     # Graham / Lenore intersection, map pixels
SIDEWALK_W, CURB_H = 1.6, 0.15             # m, sidewalk width, curb height
LOT, SETBACK = 20.0, 6.0                   # m, house spacing along street, gap sidewalk -> house
HOUSE_W, HOUSE_D, HOUSE_H = (9, 13), (9, 13), (2.8, 3.4)   # m ranges: along street, deep, tall (~10 ft)
HOUSE_RGBA = [(0.85, 0.80, 0.70, 1), (0.75, 0.78, 0.82, 1), (0.80, 0.70, 0.62, 1), (0.92, 0.92, 0.88, 1)]
STATIC = dict(contype="1", conaffinity="2")   # collides with tires, like the floor
FLOAT = dict(contype="0", conaffinity="0")    # visual only


def graham_py(x):
    """Graham Rd centerline, map pixel y at pixel x (straight fit through Salem and Lenore)."""
    return 296 + (x - 145) * (193 - 296) / (690 - 145)


ROADS = {                                  # name: (start px, end px, width m); side streets start on Graham centerline
    "graham": ((20, graham_py(20)), (890, graham_py(890)), 10.0),
    "west": ((15, graham_py(15)), (15, 490), 8.0),
    "salem_ct": ((78, graham_py(78)), (78, 65), 8.0),
    "salem": ((145, graham_py(145)), (145, 465), 8.0),
    "dixie_n": ((262, graham_py(262)), (262, 215), 8.0),
    "dixie": ((282, graham_py(282)), (282, 462), 8.0),
    "winston": ((420, graham_py(420)), (420, 457), 8.0),
    "fenton": ((557, graham_py(557)), (557, 452), 8.0),
    "lenore": ((692, graham_py(692)), (692, 450), 8.0),
}
STOP_SIGNS = ["salem", "winston", "fenton", "lenore"]   # yellow marks: stop where street meets Graham
TRAFFIC_LIGHTS = ["dixie"]                               # blue mark
BIKE_START_PX, BIKE_LANE = (692, 280), 2.0               # green dot; m right of centerline (heading north)


def px(p):
    """Map pixel -> world m."""
    return np.array([(p[0] - ORIGIN_PX[0]) * M_PER_PX, (ORIGIN_PX[1] - p[1]) * M_PER_PX])


def road(name):
    """(start, unit dir, left normal, length, width) in world m."""
    a, b, w = ROADS[name]
    a, b = px(a), px(b)
    L = np.linalg.norm(b - a)
    u = (b - a) / L
    return a, u, np.array([-u[1], u[0]]), L, w


def dist(p, name, clamp):
    """Distance from p to road centerline. clamp False: perpendicular only, inf past the ends."""
    a, u, n, L, _ = road(name)
    t = (p - a) @ u
    if clamp:
        return np.linalg.norm(p - a - np.clip(t, 0, L) * u)
    return abs((p - a) @ n) if 0 <= t <= L else np.inf


def box(parent, name, center, half, yaw, z, rgba, **kw):
    """Box geom: center (x, y), half sizes (along, across, up), yaw rad, center height z."""
    ET.SubElement(parent, "geom", name=name, type="box", pos=f"{center[0]:.3f} {center[1]:.3f} {z:.3f}",
                  size=" ".join(f"{h:.3f}" for h in half), euler=f"0 0 {yaw:.4f}",
                  rgba=" ".join(map(str, rgba)), **kw)


def build_roads(wb):
    """Asphalt slabs (top 2 mm above grass) + sidewalks both sides, cut where another road (+ its sidewalk) crosses."""
    for name in ROADS:
        a, u, n, L, w = road(name)
        yaw = np.arctan2(u[1], u[0])
        box(wb, f"road_{name}", a + u * L / 2, (L / 2, w / 2, 0.01), yaw, -0.008, (0.22, 0.22, 0.24, 1), **STATIC)
        for side in (-1, 1):
            off = side * (w + SIDEWALK_W) / 2 * n
            ts = np.arange(0, L, 0.5)
            free = [all(dist(a + off + t * u, o, False) > ROADS[o][2] / 2 + SIDEWALK_W for o in ROADS if o != name)
                    for t in ts]
            k = 0
            for i in range(1, len(ts) + 1):            # runs of free samples -> one box each
                if i == len(ts) or free[i] != free[k]:
                    if free[k] and i - k > 1:
                        t0, t1 = ts[k], ts[i - 1]
                        box(wb, f"walk_{name}_{side:+d}_{k}", a + off + u * (t0 + t1) / 2,
                            ((t1 - t0) / 2 + 0.25, SIDEWALK_W / 2, CURB_H / 2), yaw, CURB_H / 2,
                            (0.70, 0.70, 0.68, 1), **STATIC)
                    k = i


def build_houses(wb, rng):
    """Houses along both sides of every side street, facing it; skipped if they would sit on a road or sidewalk."""
    placed = []
    for name in ROADS:
        if name == "graham":
            continue
        a, u, n, L, w = road(name)
        yaw = np.arctan2(u[1], u[0])
        for side in (-1, 1):
            for t in np.arange(LOT / 2, L, LOT):
                hw, hd, hh = rng.uniform(*HOUSE_W) / 2, rng.uniform(*HOUSE_D) / 2, rng.uniform(*HOUSE_H)
                c = a + t * u + side * (w / 2 + SIDEWALK_W + SETBACK + hd) * n
                pts = [c + i * hw * u + j * hd * n for i in (-1, 0, 1) for j in (-1, 0, 1)]
                if any(dist(p, o, True) < ROADS[o][2] / 2 + SIDEWALK_W + 1 for p in pts for o in ROADS):
                    continue
                if any(np.linalg.norm(c - q) < 14 for q in placed):
                    continue
                placed.append(c)
                rgba = HOUSE_RGBA[rng.integers(len(HOUSE_RGBA))]
                box(wb, f"house_{len(placed)}", c, (hw, hd, hh / 2), yaw, hh / 2, rgba, **STATIC)


def build_signals(wb):
    """Floating stop signs (red disc, faces traffic heading to Graham, on its right) and traffic lights (over junction)."""
    _, _, _, _, w_g = road("graham")
    for name in STOP_SIGNS:
        a, u, _, _, w = road(name)
        right = np.array([-u[1], u[0]])            # traffic heads -u (toward Graham): its right is u rotated +90
        p = a + u * (w_g / 2 + SIDEWALK_W + 1.5) + right * (w / 2 + SIDEWALK_W / 2)
        body = ET.SubElement(wb, "body", name=f"stop_{name}", pos=f"{p[0]:.3f} {p[1]:.3f} 2.2")
        ET.SubElement(body, "geom", type="cylinder", size="0.38",
                      fromto=f"0 0 0 {0.03 * u[0]:.4f} {0.03 * u[1]:.4f} 0", rgba="0.85 0.05 0.05 1", **FLOAT)
    for name in TRAFFIC_LIGHTS:
        a = road(name)[0]
        body = ET.SubElement(wb, "body", name=f"light_{name}", pos=f"{a[0]:.3f} {a[1]:.3f} 5.5")
        ET.SubElement(body, "geom", type="box", size="0.2 0.2 0.6", rgba="0.1 0.1 0.1 1", **FLOAT)
        for z, rgba in ((0.35, "0.9 0.1 0.1 1"), (0, "0.95 0.75 0.1 1"), (-0.35, "0.1 0.85 0.2 1")):
            ET.SubElement(body, "geom", type="sphere", size="0.24", pos=f"0 0 {z}", rgba=rgba, **FLOAT)


def build_cars(wb, cars):
    """Parked cars: (road, m along, m left of centerline)."""
    for i, (name, t, side) in enumerate(cars):
        a, u, n, _, _ = road(name)
        box(wb, f"car_{i}", a + t * u + side * n, (2.25, 0.9, 0.7), np.arctan2(u[1], u[0]), 0.7, (0.75, 0.15, 0.12, 1), **STATIC)


def build(cars=(), out=OUT):
    """Bike scene (track removed) + neighborhood + parked cars -> out."""
    tree = ET.parse(BIKE)
    root = tree.getroot()
    root.set("model", "neighborhood_lenore")
    root.find("compiler").set("meshdir", "../hardware/meshes")
    ET.SubElement(root.find("visual"), "map", zfar="1000")      # x extent: see whole neighborhood
    wb = root.find("worldbody")
    for el in list(wb):
        if el.get("name") in ("track", "floor") or el.tag == "light":
            wb.remove(el)
    ET.SubElement(wb, "light", pos="0 0 200", dir="0.3 0.5 -1", directional="true", diffuse="0.5 0.5 0.5")
    pts = np.array([px(p) for a, b, _ in ROADS.values() for p in (a, b)])
    c, half = (pts.min(0) + pts.max(0)) / 2, (pts.max(0) - pts.min(0)) / 2 + 60
    ET.SubElement(wb, "geom", name="floor", type="plane", pos=f"{c[0]:.1f} {c[1]:.1f} 0",
                  size=f"{half[0]:.1f} {half[1]:.1f} 0.1", rgba="0.45 0.62 0.38 1", **STATIC)
    build_roads(wb)
    build_houses(wb, np.random.default_rng(0))
    build_signals(wb)
    build_cars(wb, cars)
    bike = wb.find("body[@name='base_link']")                  # heading north (+y), right lane
    p = px(BIKE_START_PX) + [BIKE_LANE, 0]
    bike.set("pos", f"{p[0]:.3f} {p[1]:.3f} 0.25")
    bike.set("euler", "0 0 1.5708")
    ET.indent(tree)
    tree.write(out)
    return out


def main():
    """Build, then drive with balance.py's classical controller: W throttle, S brake, A/D turn, Space push."""
    sys.path.insert(0, os.path.join(HERE, "..", "balance_control"))
    import balance
    balance.play(None, scene=build())


if __name__ == "__main__":
    main()
