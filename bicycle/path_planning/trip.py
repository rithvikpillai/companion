"""Window before the ride (balance.py --planner): who drives, test type and its options. Behind it bike laps the oval,
then same viewer starts the test."""
import gc
import tkinter as tk
from tkinter import ttk

import mujoco as mj
import numpy as np

import nyc
import nyc_pilot
import osm
import planner

CONTROLS = PLAY, MPPI, VERSUS = "Play", "Model Predictive Path", "Play vs. MPPI"   # keys, bike itself, race: you + orange MPPI bike
TESTS = {                                  # options each test uses, others are grayed out
    "track": ("Model Speed",),
    "fake nyc": ("Model Speed", "Traffic", "Foot traffic"),                     # endless avenue
    "navigation": ("Start", "End", "Model Speed", "Traffic", "Foot traffic"),   # start -> end
}
# Speed with keys: only top speed counts
SPEED = {                                  # top speed m/s, throttle m/s^2, wanted gap m, s behind vehicle ahead
    "relaxed": (6.0, 1.0, 0.6, 2.0),
    "normal": (8.0, 1.5, 0.45, 1.5),
    "hurry": (9.6, 1.8, 0.35, 1.2),
    "aggressive": (11.2, 2.0, 0.25, 1.0),  # same as --nyc --mppi
}
OVAL = {                                   # MPPI on track: m/s^2 sideways in turns, m/s^2 along straights (turns: 6, 8, 9, 9.5 mph)
    "relaxed": (0.8, 0.6),
    "normal": (1.6, 1.0),
    "hurry": (1.9, 1.3),
    "aggressive": (2.2, 1.6),              # close to planned lean limit, planner.LEAN
}
TRAFFIC = {"low": (24, 6, 16), "medium": (60, 12, 48), "high": (76, 20, 64)}   # avenue, scooters, cross streets (multiple of 8)
PEOPLE = {"low": (8, 6), "medium": (24, 24), "high": (60, 48)}                 # sidewalk, crosswalk
PAST = 25.0                                # m north of cross street: where navigation ends
LAPS = 100                                 # on oval, then bike stops
BESIDE = 0.8                               # m, race: MPPI bike starts this far left of you
ORANGE = (1.0, 0.45, 0.05)                 # MPPI bike in race

PLACES = {                                 # shown at start: name, lat, lon
    "Start": ("Penn Station, New York", 40.7506, -73.9935),
    "End": ("Central Park, New York", 40.7829, -73.9654),
}


def menu(done):
    """Option window on top. Puts {option: choice} in done, None if closed. Caller keeps it alive with update()."""
    root = tk.Tk()
    root.title("Plan ride")
    root.attributes("-topmost", True)
    root.resizable(False, False)
    box = ttk.Frame(root, padding=16)
    box.grid(row=0, column=0, sticky="nsew")
    get, widgets = {}, {}                  # option -> function that reads it, -> what to gray out

    def row(name, widget):
        ttk.Label(box, text=name).grid(row=len(get), column=0, sticky="w", padx=(0, 16), pady=6)
        widget.grid(row=len(get), column=1, sticky="w")

    def radio(name, names, default):
        f, var = ttk.Frame(box), tk.StringVar(root, default)
        row(name, f)
        widgets[name] = [ttk.Radiobutton(f, text=n, value=n, variable=var) for n in names]
        for w in widgets[name]:
            w.pack(side="left", padx=(0, 10))
        get[name] = var.get
        return var

    def search(name):
        w = osm.Search(box, PLACES[name], lambda: osm.lat_lon(city.center), new_place)
        row(name, w)
        get[name], widgets[name] = w.get_place, [w]

    def new_place():                       # pins on map
        note["text"] = ""
        pins = zip("AB", ("#1a9641", "#d7191c"), (get["Start"](), get["End"]()))
        city.show([(s, color, *p[1:]) for s, color, p in pins if p])

    def new_test(*_):                      # gray out what this test ignores, map only for navigation
        for name in TESTS["navigation"]:
            for w in widgets[name]:
                w.state(["!disabled" if name in TESTS[test.get()] else "disabled"])
        city.grid() if test.get() == "navigation" else city.grid_remove()

    def go():
        if test.get() == "navigation" and not (get["Start"]() and get["End"]()):
            note["text"] = "Pick start and end from the list"
            return
        done.append({k: f() for k, f in get.items()})

    radio("Control", CONTROLS, MPPI)
    test = radio("Test type", TESTS, "navigation")
    test.trace_add("write", new_test)
    search("Start")
    search("End")
    radio("Model Speed", SPEED, "normal")
    radio("Traffic", TRAFFIC, "medium")
    radio("Foot traffic", PEOPLE, "medium")
    ttk.Button(box, text="Start ride", command=go).grid(row=len(get), column=0, columnspan=2, sticky="ew", pady=(12, 0))
    note = ttk.Label(box, foreground="#a00")
    note.grid(row=len(get) + 1, column=0, columnspan=2)
    city = osm.Map(root)
    city.grid(row=0, column=1)
    new_place()
    root.protocol("WM_DELETE_WINDOW", lambda: done.append(None))
    return root


class OvalPilot(planner.Pilot):
    """MPPI laps the oval. Drawing comes from planner."""

    def __init__(self):
        self.dir = 1
        x = np.arange(-10, 10, planner.DS)                     # 20 m straights, 8 m turns, a point every ~DS m
        lap = np.concatenate([np.c_[x, 0 * x], planner.arc(np.array([10, 0]), 0, np.pi, 8)[:-1],
                              np.c_[-x, 0 * x + 16], planner.arc(np.array([-10, 16]), np.pi, np.pi, 8)[:-1]])
        self.path = np.tile(np.roll(lap, -len(x) // 2, axis=0), (LAPS, 1)) + nyc.TRACK   # from start line

    def __call__(self, env):
        qpos, qvel = (a[0] for a in env.qpos_qvel())
        R = planner.balance.quat_to_mat(qpos[None, 3:7])[0]
        yaw = np.arctan2(R[1, 0], R[0, 0])
        self.env, self.ahead = env, np.array([np.cos(yaw), np.sin(yaw)])
        if env.t[0] == 0:
            self.mppi = planner.MPPI(self.path, np.full((1, 2), 1e6))   # no obstacles: one far away
        cmd = self.mppi.plan(np.array([*qpos[:2], yaw, self.ahead @ qvel[:2], R[2] @ qvel[3:6]]))
        env.route = self.mppi.path[self.mppi.i:]               # minimap
        return cmd


def set_traffic(traffic, people):
    nyc.N_CARS, nyc.N_SCOOT, nyc.N_CROSS = TRAFFIC[traffic]
    nyc.N_WALK, nyc.N_PED = PEOPLE[people]


class Trip:
    """Pilot and world for balance.play: MPPI laps the oval while menu is open, then the chosen test."""

    def __init__(self):
        self.world, self.ride = nyc.World(), OvalPilot()       # ride: MPPI of current test
        self.root, self.done = None, []
        self.test, self.manual = None, False   # test: None while menu is open. manual: keys drive
        self.rival = None                      # env of MPPI bike in race
        self.v_max = planner.balance.V_THROTTLE                # m/s, W key top speed
        set_traffic("high", "high")        # scene gets bodies for busiest choice, World uses what it needs

    def __call__(self, env):
        """(speed, yaw rate) command, 10 Hz."""
        return self.ride(env)

    def step(self, env):
        """100 Hz: menu, then traffic, MPPI bike."""
        if self.test is None:
            return self.wait(env)
        if self.test != "track":
            self.world.step(env)
        if self.rival:
            self.race(env)
        if self.manual and nyc.GOAL:
            self.guide(env)

    def wait(self, env):
        """Menu on screen until a choice is made."""
        if self.root is None:
            self.root = menu(self.done)
        if env.t[0] % 3 == 0:
            self.root.update()
        if self.done:
            self.root.destroy()
            self.root = None
            gc.collect()                   # free tk here: freed in another thread it crashes
            if self.done[0] is None:
                raise KeyboardInterrupt    # menu closed: play quits
            self.start(env, *self.done[0].values())

    def start(self, env, control, test, start, end, speed, traffic, people):
        """Same window: bike to start of the chosen test."""
        self.test, self.manual = test, control != MPPI
        env.route = np.zeros((0, 2))       # oval off minimap
        self.v_max = SPEED[speed][0]
        print(f"\n{control}, {test}, {speed}")
        if test == "track":
            planner.V_REF, (planner.A_TURN, planner.A_SPEED) = self.v_max, OVAL[speed]
        else:
            self.ride = nyc_pilot.Pilot(self.world)
            set_traffic(traffic, people)
            nyc_pilot.V_MAX, nyc_pilot.ACCEL, nyc_pilot.MARGIN, nyc_pilot.HEADWAY = SPEED[speed]
            if test == "navigation":
                nyc.GOAL = nyc.STREETS[-1] + PAST                  # sim ignores chosen places for now: whole avenue
                print(f"{start[0]} -> {end[0]} (sim: whole fake avenue, {nyc.GOAL - nyc.START[1]:.0f} m)")
            print(f"traffic {traffic}, foot traffic {people}")
            env.m.qpos0[:2], env.m.qpos0[3:7] = nyc.START, [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]   # heading north, also after falls
            env.cam_pos = None             # camera back behind bike
        env.reset(0)
        if control == VERSUS:
            self.add_rival(env)
        if control == MPPI:
            self.ride(env)                 # new route
        self.step(env)                     # places traffic

    def add_rival(self, env):
        """Second bike in its own copy of the scene: same traffic, bikes pass through each other."""
        r = self.rival = planner.balance.VecEnv(1, np.random.default_rng(), nyc.OUT)
        r.auto_cmd = False
        left = np.array([0, BESIDE]) if self.test == "track" else np.array([-BESIDE, 0])
        r.m.qpos0[:7] = env.m.qpos0[:7]
        r.m.qpos0[:2] += left
        r.m.geom_group[r.m.body_rootid[r.m.geom_bodyid] != r.base] = 5   # draw only its bike
        r.reset(0)
        self.world.others = [r]

    def race(self, env):
        """One step of MPPI bike."""
        r, b = self.rival, self.world.bodies
        if env.t[0] == 0:                  # you restart: it restarts too
            r.reset(0)
        if r.t[0] % 10 == 0:
            r.cmd[0] = self.ride(r)
        if self.test != "track":
            r.m.body_pos[b], r.m.body_quat[b] = env.m.body_pos[b], env.m.body_quat[b]
        _, fell, _ = r.step(np.zeros((1, planner.balance.ACT_DIM)))
        if fell[0]:
            r.reset(0)
            r.S[0, 0] = env.S[0, 0]        # race clock goes on

    def guide(self, env):
        """Keys on navigation: route and goal on minimap, arrival time."""
        y = env.S[0, 2]
        if env.t[0] == 0:
            self.arrived, env.stops = False, np.array([[0, nyc.GOAL]])
        if env.t[0] % 10 == 0:
            north = np.arange(y, nyc.GOAL, planner.DS)
            env.route = np.c_[0 * north, north]
        if not self.arrived and nyc.GOAL - y < 1.0:
            self.arrived = True
            print(f"\nyou arrived in {env.S[0, 0]:.0f} s")

    def draw(self, scn):
        if self.rival:
            r, n = self.rival, scn.ngeom
            mj.mj_setState(r.m, r.view_d, r.S[0], planner.balance.STATE)
            mj.mj_kinematics(r.m, r.view_d)
            mj.mjv_addGeoms(r.m, r.view_d, mj.MjvOption(), mj.MjvPerturb(), mj.mjtCatBit.mjCAT_DYNAMIC, scn)
            for i in range(n, scn.ngeom):
                scn.geoms[i].rgba[:3] = ORANGE
        if self.test and (self.rival or not self.manual):
            self.ride.draw(scn)
