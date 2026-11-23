# documentation.md

# use this to document all changes in a format:

**
edit #:
prompt:
code & file additions:
**

## Edit 1

**Prompt:** Build a 6-DoF point-foot biped with a battery/electronics box,
approximately 300 mm leg links, a URDF, and a static MuJoCo visualization.

**Code & file additions:** `robot.urdf` describes the links, joints, visual and
collision shapes, and placeholder inertial properties. `scene.xml` is a
matching, standalone MuJoCo scene. Both are simple conceptual geometry, not
LimX P1 specifications or a manufacturing design. The compact point-foot
layout is inspired by the configuration shown on the
[LimX TRON 1 product page](https://www.limxdynamics.com/zh/products/tron1),
which also features footage of P1.

### Geometry

- The base is a 280 x 360 x 200 mm outer box (20.16 L gross); battery and
  electronics fit depends on actual components, wall thickness and mounting.
- Each leg has hip roll (X), hip pitch (Y), and knee pitch (Y), with 300 mm
  thigh and shin links and an 80 mm diameter spherical rubber nub.
- X is forward, Y is left, Z is up. At zero joint angles, the foot centers
  are 670 mm below the base origin. The scene places the base origin at
  710 mm so the feet just touch the displayed floor.
- Masses, inertias, joint limits and effort/velocity values are illustrative,
  not selected motors or validated mechanical specifications.

### View in MuJoCo

With Python and the official MuJoCo Python package installed, from this folder:

```powershell
python -m pip install mujoco
python -m mujoco.viewer --mjcf=scene.xml
```

The scene deliberately fixes the base, disables gravity and collision, and has
no motors or controller. It is for static visualization, not a walking or
stability simulation; two point feet do not provide static balance. Use the
viewer controls to orbit and zoom. The URDF is a separate description of the
The scene deliberately fixes the base, disables gravity and collision, and has
no motors or controller. It is for static visualization, not a walking or
stability simulation; two point feet do not provide static balance. Use the
viewer controls to orbit and zoom. The URDF is a separate description of the
same geometry, so update both files together when changing the robot.

## Edit 2

**Prompt:** Adjust the simulation to use a simple stepping control policy
(computed in Python), stream joint angles into MuJoCo, and restart the episode
when the base center falls below a y-threshold.

**Code & file additions:** 

- `stepping_control.py`: Standalone module that computes alternating leg-lift
  joint angles over time. Can be run as a script to output angles to stdout or
  imported as a module.
  
- `stream_control.py`: Python simulation loop that launches stepping_control
  as a subprocess, streams joint angle commands into the MuJoCo scene with
  gravity enabled, and restarts the episode when base.qpos[1] falls below
  y = -0.5. Each episode runs up to 100 simulated seconds at 1 kHz (dt=0.001).

- `scene.xml`: Updated to include six motor actuators (one per joint) so that
  the simulation accepts control inputs.

### Running the Simulation

```powershell
cd C:\path\to\companion
python stream_control.py
```

The simulation prints episode numbers, base y-position every 100 steps, and
restarts when the base falls out of bounds. Episodes are identical (deterministic
control, no random seed). The stepping policy is a simple sinusoidal pattern:
one leg swings while the other supports (not a real walking controller).

**Note:** Point feet have no inherent stability. The stepping policy pushes the
base forward and downward; the base falls predictably and episodes restart.
This is intentional. For real walking, the policy would need to track
center-of-mass position, adapt to foot contact, and balance.

## Edit 3

**Prompt:** Make `stream_control.py` open the live MuJoCo viewer so the
stepping, falling, and restart can be watched directly, and trim anything not
needed for that purpose (the static viewer command stays).

**Code & file additions:** `stream_control.py` now uses
`mujoco.viewer.launch_passive(model, data)` to open an interactive window.
Each simulation step is followed by `viewer.sync()` and a short `time.sleep`
so playback runs at roughly real time instead of as fast as possible. The
episode loop now checks `viewer.is_running()` so closing the window stops the
program. Removed the unused `step_control` import, the per-100-step console
print, and the exploratory trajectory-recording/playback scripts from the
previous attempt; those were unnecessary once the live viewer worked.

### Project Summary

- **robot.urdf** – URDF description of the robot (links, joints, inertias, geometry).
- **scene.xml** – MuJoCo scene: gravity, floor, and six motor actuators.
- **stepping_control.py** – Computes alternating leg-lift joint angles and
  prints them to stdout; run standalone or imported as a module.
- **stream_control.py** – Launches `stepping_control.py` as a subprocess,
  feeds its output into the MuJoCo simulation, and displays it live. Restarts
  the episode whenever `data.qpos[1]` (base y-position) drops below -0.5, or
  when the viewer window is closed (program exits).

### Running the Live Stepping Simulation

```powershell
cd C:\path\to\companion
python -m pip install mujoco
python stream_control.py
```

A viewer window opens showing the robot stepping, drifting, and falling;
each fall prints a restart message and the episode begins again from the
upright pose. Close the window to stop the program.

### Viewing the Static Pose

To inspect the robot geometry without any control policy or gravity:

```powershell
python -m mujoco.viewer --mjcf=scene.xml
```

This uses the model's default `gravity="0 0 0"` option and opens a plain,
unanimated viewer for orbiting and zooming.

## Edit 4

**Prompt:** Create an HTML-based web viewer with collapsible sidebars for
camera controls, rendering options, and state display.

**Code & file additions:**

- `viewer.html` – Standalone HTML/CSS/JavaScript web UI featuring:
  - **Left Sidebar (Controls):** Collapsible panel with pause/reset buttons, rendering toggles (grid, inertia, contacts), and camera control sliders (distance, azimuth, elevation).
  - **Right Sidebar (State Info):** Collapsible panel showing base position (X, Y, Z) and joint angles in real-time.
  - **Canvas Area:** Central viewport displaying live MuJoCo renders via WebSocket.
  - **Top Bar:** Displays episode number and simulation time.
  - **Status Bar:** Shows connection status and frame rate.
  - Both sidebars collapse/expand with toggle buttons; all controls send updates via WebSocket or REST API.

- `web_server.py` – Flask + Flask-Sock backend that runs the full stepping simulation:
  - Launches stepping_control.py as subprocess (computes joint angles).
  - Runs stepping simulation in background thread (mj_step loop).
  - Uses MuJoCo's native Renderer to generate frames (~15 Hz).
  - Renders with live camera config and render option updates.
  - Streams rendered frames to browsers via WebSocket `/ws-frame`.
  - Streams simulation state to browsers via WebSocket `/ws` (~30 Hz).
  - Accepts pause/reset/camera/render commands from the UI via REST API.
  - Two separate WebSocket streams: `/ws` for state data and `/ws-frame` for PNG frames.

- `scene.xml` – Updated with offscreen framebuffer size:
  - `<visual>` section now includes `offwidth="800" offheight="600"` to match the renderer output dimensions.
  - Prevents framebuffer size mismatch errors during rendering.

### Running the Web Viewer

```powershell
cd C:\path\to\companion
python -m pip install flask flask-sock mujoco pillow
python web_server.py
```

Open a browser and navigate to `http://localhost:5000`. The left sidebar can
toggle controls on/off (camera sliders, render options). The right sidebar shows
live state updates. Both are independently collapsible. The central viewport
displays the live MuJoCo simulation rendering updated at ~15 FPS.

**Reset Behavior:**
- Press "Reset" button in left sidebar to restart the episode.
- Robot returns to home position: base at (0, 0, 0.71), all joints at 0.
- Base orientation resets to identity quaternion (upright).
- All velocities cleared.
- Episode counter increments.

**Rendering Details:**
- Frames are rendered server-side using MuJoCo's native Renderer (800×600 pixels).
- Camera settings (distance, azimuth, elevation) are updated each frame via sidebar sliders.
- Frames are converted to PNG and encoded as base64 for transport over WebSocket.
- State updates stream independently at higher frequency (~30 Hz) for smooth display of joint angles and position.
- The simulation runs at 1 kHz internally; rendering and streaming run at reduced rates for efficiency.
