"""Generate scene.xml (MuJoCo) and robot.urdf from one set of parameters.

  python tools/generate_model.py            # writes ../scene.xml and ../robot.urdf

Leg layout (per side, from the torso outward), modeled on a humanoid lower
body with the ankle and foot replaced by a wheel:

  torso cylinder (axis y; holds both hip pitch motors)
    -> hip pitch joint (axis y) at the torso cylinder's end, on its axis
       -> large hip roll motor (axis x), outboard of the torso
          -> hip roll joint (axis x)
             -> hip yaw motor below it (axis z)
                -> hip yaw joint (axis z): spins the whole leg
                   -> thigh with the knee motor at its end
                      -> knee joint (axis y)
                         -> shin (offset to the EXTERIOR side of the thigh)
                            -> wheel (on the INTERIOR side of the shin)

Thigh and shin sit side by side, so the knee can fold far past where in-line
links would collide. The wheel is on the inside of the shin and, folded,
tucks in on the inside of the thigh. The sides are set by shin_side and
wheel_side. All joint ranges are symmetric about 0 (0 = straight leg); hip
yaw is continuous.

Edit PARAMS and re-run; tests/test_model.py checks the result.
"""
import os

import mujoco as mj
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PARAMS = {
    # Torso: one cylinder lying across the robot (axis y), holding both hip
    # pitch motors on its axis. Its radius sets the hip height in the fold.
    "torso_radius": 0.09,
    "base_mass": 4.0,
    "hip_y": 0.12,                     # hip pitch joint at the torso's end (0.24 m long)
    "hip_z": -0.045,                   # ... and this far below the torso axis (bottom 25%)
    # Hip roll motor (axis x), outboard of the hip pitch joint
    "roll_offset_y": 0.055,            # thigh plane = hip_y + roll_offset_y
    "roll_radius": 0.05, "roll_half_len": 0.05, "roll_mass": 0.25,
    # Hip yaw motor (axis z) below the roll axis
    "yaw_drop": 0.09,                  # yaw joint below the roll axis (along the thigh)
    "yaw_radius": 0.04, "yaw_half_len": 0.03, "yaw_mass": 0.15,
    # Thigh: from the yaw joint to the knee; hip pitch axis -> knee = yaw_drop + thigh_len
    "thigh_len": 0.21,
    "thigh_half": (0.03, 0.025),       # box half-sizes x, y
    "thigh_top_gap": 0.03,             # box starts this far below the yaw joint
    "thigh_mass": 0.45,
    "knee_radius": 0.045, "knee_half_len": 0.03, "knee_mass": 0.15,
    # Shin: beside the thigh (shin_side +1 = exterior, -1 = interior)
    "shin_side": +1,
    "shin_offset_y": 0.055,            # |shin plane - thigh plane|
    "shin_len": 0.30,
    "shin_half": (0.025, 0.025),
    "shin_mass": 0.5,
    # Wheel: beside the shin (wheel_side -1 = interior, +1 = exterior)
    "wheel_side": -1,
    "wheel_offset_y": 0.06,            # |wheel plane - shin plane|: just clears the shin
    "wheel_radius": 0.08, "wheel_half_width": 0.03, "wheel_mass": 0.3,
    # Joints (symmetric ranges about 0 = straight leg)
    # None = continuous (no limit)
    "range": {"hip_pitch": 2.9, "hip_roll": 0.6, "hip_yaw": None, "knee": 2.9},
    "damping": 1.0, "wheel_damping": 0.02, "armature": 0.005,
    "timestep": 0.0025,                # physics step (s); policy = DECIMATION steps
    # Actuator limits: placeholders until the motors are chosen
    "torque": {"hip_pitch": 30.0, "hip_roll": 30.0, "hip_yaw": 15.0, "knee": 30.0,
               "wheel": 3.0},
    "velocity": {"leg": 4.0, "wheel": 50.0},  # URDF only
}

LEG_JOINT_ORDER = ["hip_pitch", "hip_roll", "hip_yaw", "knee"]

# Compact transport fold per leg (LEG_JOINT_ORDER, rad): each thigh points up
# beside the torso and the shin folds down alongside it, wheel at the bottom.
# A mechanical design check only (tests/test_model.py); training starts standing.
FOLD_POSE = (-2.8084, 0.0, 0.0, 2.6)

# Collision groups (contype bits); a pair collides if
# (contype_a & conaffinity_b) || (contype_b & conaffinity_a).
FLOOR, BODY, UPPER, WHEEL, SHIN = 1, 2, 4, 8, 16
GROUPS = {
    # name: (contype, conaffinity)
    "floor": (FLOOR, BODY | UPPER | WHEEL | SHIN),
    "body": (BODY, FLOOR | UPPER | WHEEL | SHIN),
    "upper": (UPPER, FLOOR | BODY | WHEEL | SHIN),  # hip motors, thigh, knee motor
    "wheel": (WHEEL, FLOOR | BODY | UPPER | SHIN),
    "shin": (SHIN, FLOOR | BODY | UPPER | WHEEL),
}
# Upper-leg parts don't collide with each other (they are rigidly chained),
# nor shins with shins or wheels with wheels. MuJoCo also excludes every
# parent-child body pair (e.g. thigh-shin, shin-wheel), which are joined.

COLORS = {"body": "0.22 0.26 0.30 1", "motor": "0.12 0.14 0.16 1",
          "blue": "0.42 0.57 0.80 1", "dark": "0.15 0.16 0.18 1",
          "rubber": "0.08 0.08 0.09 1"}

ROT_X = "1.57079632679 0 0"   # cylinder axis z -> y
ROT_Y = "0 1.57079632679 0"   # cylinder axis z -> x


def _f(*xs):
    return " ".join(f"{x:.6g}" for x in xs)


def leg_bodies(p, side):
    """Nested body description for one leg. side = +1 (left) or -1 (right)."""
    s = side
    name = "left" if s > 0 else "right"
    T = p["hip_y"] + p["roll_offset_y"]  # thigh plane (|y|)
    thigh_top = -p["thigh_top_gap"]
    thigh_bot = -(p["thigh_len"])
    thigh_c = (thigh_top + thigh_bot) / 2
    thigh_hl = (thigh_top - thigh_bot) / 2
    return {
        "name": f"{name}_hip_pitch_link", "pos": (0, s * p["hip_y"], p["hip_z"]),
        "joint": (f"{name}_hip_pitch", "0 1 0", "hip_pitch"),
        "geoms": [dict(name=f"{name}_hip_roll_motor", type="cylinder",
                       size=(p["roll_radius"], p["roll_half_len"]),
                       pos=(0, s * p["roll_offset_y"], 0), euler=ROT_Y,
                       mass=p["roll_mass"], group="upper", rgba=COLORS["dark"])],
        "child": {
            "name": f"{name}_hip_roll_link", "pos": (0, s * p["roll_offset_y"], 0),
            "joint": (f"{name}_hip_roll", "1 0 0", "hip_roll"),
            "geoms": [dict(name=f"{name}_hip_yaw_motor", type="cylinder",
                           size=(p["yaw_radius"], p["yaw_half_len"]),
                           pos=(0, 0, -p["yaw_drop"]), mass=p["yaw_mass"],
                           group="upper", rgba=COLORS["motor"])],
            "child": {
                "name": f"{name}_thigh", "pos": (0, 0, -p["yaw_drop"]),
                "joint": (f"{name}_hip_yaw", "0 0 1", "hip_yaw"),
                "geoms": [
                    dict(name=f"{name}_thigh_geom", type="box",
                         size=(*p["thigh_half"], thigh_hl), pos=(0, 0, thigh_c),
                         mass=p["thigh_mass"], group="upper", rgba=COLORS["blue"]),
                    dict(name=f"{name}_knee_motor", type="cylinder",
                         size=(p["knee_radius"], p["knee_half_len"]),
                         pos=(0, 0, -p["thigh_len"]), euler=ROT_X,
                         mass=p["knee_mass"], group="upper", rgba=COLORS["motor"]),
                ],
                "child": {
                    "name": f"{name}_shin",
                    "pos": (0, s * p["shin_side"] * p["shin_offset_y"], -p["thigh_len"]),
                    "joint": (f"{name}_knee", "0 1 0", "knee"),
                    "geoms": [dict(name=f"{name}_shin_geom", type="box",
                                   size=(*p["shin_half"], p["shin_len"] / 2),
                                   pos=(0, 0, -p["shin_len"] / 2), mass=p["shin_mass"],
                                   group="shin", rgba=COLORS["dark"])],
                    "child": {
                        "name": f"{name}_wheel",
                        "pos": (0, s * p["wheel_side"] * p["wheel_offset_y"], -p["shin_len"]),
                        "joint": (f"{name}_wheel", "0 1 0", "wheel"),
                        "geoms": [dict(name=f"{name}_wheel_geom", type="cylinder",
                                       size=(p["wheel_radius"], p["wheel_half_width"]),
                                       euler=ROT_X, mass=p["wheel_mass"],
                                       group="wheel", rgba=COLORS["rubber"])],
                    },
                },
            },
        },
    }, T


def _mjcf_body(b, p, ind):
    pad = "  " * ind
    out = [f'{pad}<body name="{b["name"]}" pos="{_f(*b["pos"])}">']
    jname, axis, kind = b["joint"]
    if kind == "wheel":
        out.append(f'{pad}  <joint name="{jname}" type="hinge" axis="{axis}" '
                   f'damping="{p["wheel_damping"]}"/>')
    else:
        r = p["range"][kind]
        rng = "" if r is None else f' range="{-r} {r}"'
        out.append(f'{pad}  <joint name="{jname}" type="hinge" axis="{axis}"{rng}/>')
    for g in b["geoms"]:
        ct, ca = GROUPS[g["group"]]
        attrs = [f'name="{g["name"]}"', f'type="{g["type"]}"', f'size="{_f(*g["size"])}"']
        if "pos" in g:
            attrs.append(f'pos="{_f(*g["pos"])}"')
        if "euler" in g:
            attrs.append(f'euler="{g["euler"]}"')
        attrs += [f'mass="{g["mass"]}"', f'contype="{ct}"', f'conaffinity="{ca}"',
                  f'rgba="{g["rgba"]}"']
        out.append(f'{pad}  <geom {" ".join(attrs)}/>')
    if "child" in b:
        out += _mjcf_body(b["child"], p, ind + 1)
    out.append(f"{pad}</body>")
    return out


def build_mjcf(p):
    legs = [leg_bodies(p, s)[0] for s in (+1, -1)]
    # Default pose: legs straight, wheels 5 mm above the floor
    straight = (p["yaw_drop"] + p["thigh_len"] + p["shin_len"] + p["wheel_radius"]
                - p["hip_z"] + 0.005)
    joints = [f"{side}_{j}" for side in ("left", "right") for j in LEG_JOINT_ORDER]
    wheels = ["left_wheel", "right_wheel"]
    acts = "\n".join(
        f'    <motor name="{j}_motor" joint="{j}" ctrlrange="{-p["torque"][j.split("_", 1)[1]]} '
        f'{p["torque"][j.split("_", 1)[1]]}" ctrllimited="true"/>' for j in joints)
    acts += "\n" + "\n".join(
        f'    <motor name="{w}_motor" joint="{w}" ctrlrange="{-p["torque"]["wheel"]} '
        f'{p["torque"]["wheel"]}" ctrllimited="true"/>' for w in wheels)
    fct, fca = GROUPS["floor"]
    bct, bca = GROUPS["body"]
    body_lines = []
    for leg in legs:
        body_lines += _mjcf_body(leg, p, 3)
    return f'''<mujoco model="companion_biped">
  <!-- GENERATED by tools/generate_model.py: edit PARAMS there, not this file. -->
  <compiler angle="radian"/>
  <option gravity="0 0 -9.81" timestep="{p["timestep"]}" integrator="implicitfast"/>
  <statistic center="0 0 0.35" extent="1.2"/>
  <visual>
    <global azimuth="135" elevation="-20" offwidth="1920" offheight="1080"/>
    <headlight ambient="0.4 0.4 0.4" diffuse="0.8 0.8 0.8"/>
  </visual>
  <!-- Collision groups: floor 1, body 2, upper leg 4, wheel 8, shin 16 (see generator). -->
  <default>
    <joint damping="{p["damping"]}" armature="{p["armature"]}"/>
  </default>
  <!-- ctrlrange values are placeholders until the motors are chosen. -->
  <actuator>
{acts}
  </actuator>
  <sensor>
    <gyro name="imu_gyro" site="imu"/>
  </sensor>
  <worldbody>
    <light pos="0 -1 2" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="4 4 0.1" contype="{fct}" conaffinity="{fca}" rgba="0.25 0.28 0.30 1"/>
    <body name="base" pos="0 0 {straight:.4f}">
      <freejoint/>
      <geom name="torso" type="cylinder" size="{_f(p["torso_radius"], p["hip_y"])}" euler="{ROT_X}" mass="{p["base_mass"]}" contype="{bct}" conaffinity="{bca}" rgba="{COLORS["body"]}"/>
      <site name="imu" pos="0 0 0" size="0.01" rgba="1 0 0 1"/>
{chr(10).join(body_lines)}
    </body>
  </worldbody>
</mujoco>
'''


def build_urdf(p, model):
    """URDF with inertials taken from the compiled MJCF, so both match."""
    def inertial(bname):
        b = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, bname)
        R = np.zeros(9)
        mj.mju_quat2Mat(R, model.body_iquat[b])
        R = R.reshape(3, 3)
        I = R @ np.diag(model.body_inertia[b]) @ R.T
        return (f'    <inertial><origin xyz="{_f(*model.body_ipos[b])}"/>'
                f'<mass value="{model.body_mass[b]:.6g}"/>'
                f'<inertia ixx="{I[0,0]:.6g}" ixy="{I[0,1]:.6g}" ixz="{I[0,2]:.6g}" '
                f'iyy="{I[1,1]:.6g}" iyz="{I[1,2]:.6g}" izz="{I[2,2]:.6g}"/></inertial>')

    def shape(g):
        if g["type"] == "box":
            return f'<box size="{_f(*[2 * x for x in g["size"]])}"/>'
        return f'<cylinder radius="{g["size"][0]:.6g}" length="{2 * g["size"][1]:.6g}"/>'

    def rpy(g):
        return {ROT_X: "1.57079632679 0 0", ROT_Y: "0 1.57079632679 0"}.get(g.get("euler"), "0 0 0")

    def link(name, geoms):
        out = [f'  <link name="{name}">', inertial(name)]
        for g in geoms:
            o = f'<origin xyz="{_f(*g.get("pos", (0, 0, 0)))}" rpy="{rpy(g)}"/>'
            out.append(f'    <visual>{o}<geometry>{shape(g)}</geometry></visual>')
            out.append(f'    <collision>{o}<geometry>{shape(g)}</geometry></collision>')
        out.append("  </link>")
        return out

    base_geoms = [dict(type="cylinder", size=(p["torso_radius"], p["hip_y"]), euler=ROT_X)]
    lines = ['<?xml version="1.0"?>',
             "<!-- GENERATED by tools/generate_model.py from the same PARAMS as scene.xml. -->",
             '<robot name="companion_biped">',
             '  <mujoco><compiler discardvisual="false" fusestatic="false"/></mujoco>']
    lines += link("base", base_geoms)

    def walk(parent, b):
        nonlocal lines
        lines += link(b["name"], b["geoms"])
        jname, axis, kind = b["joint"]
        if kind == "wheel":
            lim = (f'<limit effort="{p["torque"]["wheel"]}" velocity="{p["velocity"]["wheel"]}"/>'
                   f'<dynamics damping="{p["wheel_damping"]}"/>')
            jtype = "continuous"
        elif p["range"][kind] is None:
            lim = (f'<limit effort="{p["torque"][kind]}" velocity="{p["velocity"]["leg"]}"/>'
                   f'<dynamics damping="{p["damping"]}"/>')
            jtype = "continuous"
        else:
            r = p["range"][kind]
            lim = (f'<limit lower="{-r}" upper="{r}" effort="{p["torque"][kind]}" '
                   f'velocity="{p["velocity"]["leg"]}"/><dynamics damping="{p["damping"]}"/>')
            jtype = "revolute"
        lines.append(f'  <joint name="{jname}" type="{jtype}"><parent link="{parent}"/>'
                     f'<child link="{b["name"]}"/><origin xyz="{_f(*b["pos"])}"/>'
                     f'<axis xyz="{axis}"/>{lim}</joint>')
        if "child" in b:
            walk(b["name"], b["child"])

    for s in (+1, -1):
        walk("base", leg_bodies(p, s)[0])
    lines.append("</robot>")
    return "\n".join(lines) + "\n"


def write(p=PARAMS, root=ROOT):
    mjcf = build_mjcf(p)
    model = mj.MjModel.from_xml_string(mjcf)
    with open(os.path.join(root, "scene.xml"), "w", encoding="utf-8", newline="\n") as f:
        f.write(mjcf)
    with open(os.path.join(root, "robot.urdf"), "w", encoding="utf-8", newline="\n") as f:
        f.write(build_urdf(p, model))
    return model


if __name__ == "__main__":
    m = write()
    print(f"wrote scene.xml and robot.urdf: {m.nbody - 1} bodies, {m.njnt} joints, "
          f"{m.nu} actuators, total mass {m.body_mass.sum():.2f} kg")
