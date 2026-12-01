"""MuJoCo backend for the wheeled biped: load, reset, actuate, sense.

Knows nothing about commands, rewards or episodes (see env.py).
"""
import math

import mujoco as mj
import numpy as np

import config

_DOWN = np.array([0.0, 0.0, -1.0])


def _id(model, kind, name):
    i = mj.mj_name2id(model, kind, name)
    if i < 0:
        raise ValueError(f"{kind.name} {name!r} not found in the model")
    return i


class Robot:
    """One MuJoCo scene. `time` is simulated seconds since reset;
    `total_steps` counts physics steps since construction."""

    def __init__(self, path=config.SCENE_PATH):
        m = self.model = mj.MjModel.from_xml_path(path)
        self.data = mj.MjData(m)
        self.dt = float(m.opt.timestep)
        self.control_dt = self.dt * config.DECIMATION
        JOINT, BODY, GEOM = mj.mjtObj.mjOBJ_JOINT, mj.mjtObj.mjOBJ_BODY, mj.mjtObj.mjOBJ_GEOM

        leg = [_id(m, JOINT, n) for n in config.LEG_JOINTS]
        wheel = [_id(m, JOINT, n) for n in config.WHEEL_JOINTS]
        self.leg_qpos = m.jnt_qposadr[leg]
        self.leg_dof = m.jnt_dofadr[leg]
        self.wheel_dof = m.jnt_dofadr[wheel]
        # Actuators are found by the joint they drive, not by ctrl order;
        # torque limits are their ctrlrange.
        self.leg_act = np.array([self._actuator(j) for j in leg])
        self.wheel_act = np.array([self._actuator(j) for j in wheel])
        self.leg_tau_max = m.actuator_ctrlrange[self.leg_act, 1].copy()
        self.wheel_tau_max = m.actuator_ctrlrange[self.wheel_act, 1].copy()

        # Leg joint limits (symmetric about 0 = straight; inf if continuous)
        lo, hi = m.jnt_range[leg, 0], m.jnt_range[leg, 1]
        if not np.allclose(lo, -hi):
            raise ValueError("leg joint ranges must be symmetric about 0")
        self.q_max = np.where(m.jnt_limited[leg].astype(bool), hi, np.inf)
        self.stand_q = np.tile(config.STAND_POSE, 2)
        if np.any(np.abs(self.stand_q) > self.q_max):
            raise ValueError(f"STAND_POSE {config.STAND_POSE} is outside the joint ranges")

        self.base_body = _id(m, BODY, "base")
        self.wheel_bodies = [_id(m, BODY, n) for n in config.WHEEL_BODIES]
        self.floor_geom = _id(m, GEOM, "floor")
        self.wheel_geoms = [_id(m, GEOM, n) for n in config.WHEEL_GEOMS]
        self.robot_geoms = [g for g in range(m.ngeom) if g != self.floor_geom]

        self.force_scale = float(np.sum(m.body_mass)) * 9.81 / 2.0  # half the weight
        self.original_friction = m.geom_friction[self.floor_geom].copy()
        self.original_body_mass = m.body_mass.copy()
        self.wheel_radius = float(m.geom_size[self.wheel_geoms[0], 0])  # cylinder radius
        self.stand_height, self.track = self._measure_stance()

        self.total_steps = 0
        self.time = 0.0
        # Contact state, aggregated over the substeps of the last step()
        self.wheel_forces = np.zeros(len(self.wheel_geoms))  # last substep
        self.floor_contact = False       # a non-wheel part touched the floor
        self.self_contacts = 0           # max robot-robot contacts
        self.pd_tau_max = np.zeros(len(leg))  # max |unclipped leg PD torque|

    def _actuator(self, joint_id):
        acts = [a for a in range(self.model.nu) if self.model.actuator_trnid[a, 0] == joint_id]
        if len(acts) != 1:
            raise ValueError(f"joint {joint_id} needs exactly one actuator")
        return acts[0]

    # ---- reset -------------------------------------------------------------

    def reset(self, rng=None, joint_noise=0.0, vel_noise=0.0, q=None):
        """Leg pose q (default STAND_POSE) resting on the floor. With an rng:
        domain randomization, joint noise and velocity noise."""
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        m.geom_friction[self.floor_geom] = self.original_friction
        m.body_mass[:] = self.original_body_mass
        q = (self.stand_q if q is None else np.asarray(q, dtype=float)).copy()

        if rng is not None:
            mu = rng.uniform(*config.FRICTION_RANGE)
            m.geom_friction[self.floor_geom] = [
                mu, mu * config.TORSIONAL_FRICTION_RATIO, mu * config.ROLLING_FRICTION_RATIO]
            d.qpos[0] += rng.uniform(-config.BASE_XY_RANGE, config.BASE_XY_RANGE)
            d.qpos[1] += rng.uniform(-config.BASE_XY_RANGE, config.BASE_XY_RANGE)
            m.body_mass[self.base_body] += rng.uniform(*config.ADDED_MASS_RANGE)
            q += rng.uniform(-joint_noise, joint_noise, size=len(q))
        d.qpos[self.leg_qpos] = np.clip(q, -self.q_max, self.q_max)
        self.place_on_floor(config.START_CLEARANCE)
        if rng is not None and vel_noise:
            d.qvel[:] += vel_noise * rng.standard_normal(m.nv)

        mj.mj_forward(m, d)
        self.time = 0.0
        self.floor_contact, self.self_contacts = self._scan_contacts()
        self.pd_tau_max[:] = 0.0

    def lowest_point(self):
        """Signed distance (m) from the floor to the lowest robot geom.
        Needs current kinematics."""
        m, d = self.model, self.data
        return min(mj.mj_geomDistance(m, d, g, self.floor_geom, 2.0, None)
                   for g in self.robot_geoms)

    def place_on_floor(self, clearance):
        """Shift the base vertically so the lowest part is `clearance` above the floor."""
        mj.mj_kinematics(self.model, self.data)
        self.data.qpos[2] += clearance - self.lowest_point()
        mj.mj_kinematics(self.model, self.data)

    def _measure_stance(self):
        """(base height, wheel track) in m with STAND_POSE resting on the floor."""
        d = self.data
        mj.mj_resetData(self.model, d)
        d.qpos[self.leg_qpos] = self.stand_q
        self.place_on_floor(0.0)
        height = float(d.qpos[2])
        track = float(abs(d.xpos[self.wheel_bodies[0]][1] - d.xpos[self.wheel_bodies[1]][1]))
        mj.mj_resetData(self.model, d)
        return height, track

    # ---- actuation ---------------------------------------------------------

    def wheel_targets(self, v, w):
        """Wheel velocities (rad/s, WHEEL_JOINTS order) that roll the base at
        forward speed v (m/s) and yaw rate w (rad/s, counter-clockwise).
        Both wheel axes are +y, so positive spin rolls forward (+x)."""
        half = 0.5 * self.track * w
        return np.array([v - half, v + half]) / self.wheel_radius  # left, right

    def step(self, leg_targets, wheel_vel):
        """DECIMATION physics steps, torques recomputed every step and clipped
        to the limits: leg PD toward leg_targets (rad), wheel velocity servo
        toward wheel_vel (rad/s)."""
        d = self.data
        floor_contact, self_max = False, 0
        pd_max = np.zeros(len(self.leg_dof))
        for _ in range(config.DECIMATION):
            q, qd = d.qpos[self.leg_qpos], d.qvel[self.leg_dof]
            tau_pd = config.LEG_KP * (leg_targets - q) - config.LEG_KD * qd
            pd_max = np.maximum(pd_max, np.abs(tau_pd))
            d.ctrl[self.leg_act] = np.clip(tau_pd, -self.leg_tau_max, self.leg_tau_max)
            wheel_tau = config.WHEEL_KD * (wheel_vel - d.qvel[self.wheel_dof])
            d.ctrl[self.wheel_act] = np.clip(wheel_tau, -self.wheel_tau_max, self.wheel_tau_max)
            mj.mj_step(self.model, d)
            self.time += self.dt
            self.total_steps += 1
            floor, n_self = self._scan_contacts()
            floor_contact |= floor
            self_max = max(self_max, n_self)
        self.floor_contact, self.self_contacts, self.pd_tau_max = floor_contact, self_max, pd_max

    def _scan_contacts(self):
        """One pass over contacts: updates wheel_forces; returns (a non-wheel
        part touches the floor, number of robot-robot contacts)."""
        m, d = self.model, self.data
        forces = np.zeros(len(self.wheel_geoms))
        floor_contact, n_self = False, 0
        f6 = np.zeros(6)
        for i in range(d.ncon):
            con = d.contact[i]
            if con.geom1 == self.floor_geom:
                other = con.geom2
            elif con.geom2 == self.floor_geom:
                other = con.geom1
            else:
                n_self += 1
                continue
            if other in self.wheel_geoms:
                mj.mj_contactForce(m, d, i, f6)
                forces[self.wheel_geoms.index(other)] += abs(f6[0])
            else:
                floor_contact = True
        self.wheel_forces = forces / self.force_scale
        return floor_contact, n_self

    # ---- sensing -----------------------------------------------------------

    def base_rot(self):
        """Base orientation: rotation matrix, base frame -> world."""
        return np.asarray(self.data.xmat[self.base_body]).reshape(3, 3)

    def gravity_body(self):
        """Gravity direction (unit vector) in the base frame."""
        return self.base_rot().T @ _DOWN

    def tilt_deg(self):
        """Angle between the base z axis and vertical (deg)."""
        return math.degrees(math.acos(max(-1.0, min(1.0, -self.gravity_body()[2]))))

    def heading_velocity(self):
        """(forward, lateral) base velocity (m/s) in the heading frame (world
        rotated by the base yaw), and the world-frame yaw rate (rad/s)."""
        d = self.data
        R = self.base_rot()
        fwd = R[0:2, 0]
        norm = float(np.linalg.norm(fwd))
        h = fwd / norm if norm > 1e-6 else np.array([1.0, 0.0])
        v = d.qvel[0:2]                    # free joint: world-frame linear velocity
        wz = float((R @ d.qvel[3:6])[2])   # free joint: body-frame angular velocity
        return float(v @ h), float(v @ np.array([-h[1], h[0]])), wz

    def support_error(self):
        """Horizontal distance (m) of the COM from the line through the wheel centers."""
        d = self.data
        com = d.subtree_com[self.base_body][0:2]
        p0 = d.xpos[self.wheel_bodies[0]][0:2]
        p1 = d.xpos[self.wheel_bodies[1]][0:2]
        line, rel = p1 - p0, com - p0
        length = float(np.linalg.norm(line))
        if length < 1e-9:
            return float(np.linalg.norm(rel))
        return abs(float(line[0] * rel[1] - line[1] * rel[0])) / length
