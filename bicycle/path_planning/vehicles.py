"""Template vehicles: car, truck, semi, van in small, med, large. Plain boxes + 4 wheels, tires can hit them.

    python vehicles.py                                                  # writes vehicle_assets/<kind>_<size>.xml and all.xml
    python -m mujoco.viewer --mjcf=vehicle_assets/all.xml               # look at all 12

Body frame: front +x, left +y, ground z = 0, origin at center of footprint.
"""
import os
import xml.etree.ElementTree as ET

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vehicle_assets")

# length, width, height, wheel radius (m)
SIZES = {
    "car":   {"small": (3.7, 1.65, 1.50, 0.30), "med": (4.6, 1.80, 1.45, 0.33), "large": (5.2, 2.00, 1.85, 0.38)},    # hatch, sedan, big SUV
    "van":   {"small": (4.5, 1.80, 1.90, 0.32), "med": (5.5, 2.00, 2.30, 0.35), "large": (7.0, 2.05, 2.80, 0.36)},    # city, cargo, long high-roof
    "truck": {"small": (6.0, 2.10, 2.70, 0.38), "med": (8.0, 2.40, 3.30, 0.45), "large": (10.5, 2.50, 3.80, 0.50)},   # box trucks
    "semi":  {"small": (12.0, 2.50, 3.90, 0.50), "med": (17.0, 2.60, 4.10, 0.50), "large": (21.5, 2.60, 4.10, 0.50)}, # 28, 40, 53 ft trailer class
}
# Boxes (back, front, bottom, top) and (rear, front) wheels, as fractions of length (0 = rear bumper) and height
SHAPES = {
    "car":   ([(0, 1, 0.15, 0.6), (0.12, 0.72, 0.6, 1)], (0.19, 0.81)),                             # body, cabin
    "van":   ([(0, 0.82, 0.12, 1), (0.82, 1, 0.12, 0.55)], (0.2, 0.84)),                            # body, nose
    "truck": ([(0, 0.74, 0.12, 1), (0.76, 1, 0.12, 0.72)], (0.2, 0.86)),                            # cargo, cab
    "semi":  ([(0, 0.76, 0.12, 1), (0.79, 0.92, 0.12, 0.95), (0.92, 1, 0.12, 0.5)], (0.1, 0.92)),   # trailer, cab, hood
}


def vehicle(parent, kind, size, **attrs):
    """Add vehicle body to XML element parent. attrs: body attributes (name, pos, euler, mocap)."""
    L, W, H, r = SIZES[kind][size]
    boxes, wheels = SHAPES[kind]
    b = ET.SubElement(parent, "body", {"name": f"{kind}_{size}", **attrs})
    for x0, x1, z0, z1 in boxes:
        ET.SubElement(b, "geom", type="box", size=f"{(x1 - x0) * L / 2:.3f} {W / 2:.3f} {(z1 - z0) * H / 2:.3f}",
                      pos=f"{((x0 + x1) / 2 - 0.5) * L:.3f} 0 {(z0 + z1) / 2 * H:.3f}", rgba="0.5 0.5 0.5 1", contype="1", conaffinity="2")
    for x in wheels:
        for side in (-1, 1):
            ET.SubElement(b, "geom", type="cylinder", size=f"{r:.3f} {0.35 * r:.3f}", quat="1 1 0 0",
                          pos=f"{(x - 0.5) * L:.3f} {side * (W / 2 + 0.02 - 0.35 * r):.3f} {r:.3f}", rgba="0.1 0.1 0.1 1", contype="1", conaffinity="2")
    return b


def write(name, items):
    """items: [(kind, size, pos)] -> vehicle_assets/<name>.xml"""
    root = ET.Element("mujoco", model=name)
    wb = ET.SubElement(root, "worldbody")
    for kind, size, pos in items:
        vehicle(wb, kind, size, pos=pos)
    ET.indent(root)
    ET.ElementTree(root).write(os.path.join(OUT, f"{name}.xml"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for kind in SIZES:
        for size in SIZES[kind]:
            write(f"{kind}_{size}", [(kind, size, "0 0 0")])
    write("all", [(kind, size, f"{x} {-4 * i} 0") for i, kind in enumerate(SIZES) for size, x in zip(SIZES[kind], (0, 18, 40))])
