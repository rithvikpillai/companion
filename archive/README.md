# Biped Stepping Simulator

A simple 6-DoF point-foot bipedal robot simulator with web-based visualization in MuJoCo.

## Quick Start

### Web Viewer (Recommended - View in Browser)

```powershell
python web_server.py
```

Then open: **http://localhost:5000**

Features:
- Live MuJoCo viewport rendering (~15 FPS)
- Collapsible sidebars for camera control and state monitoring
- Camera sliders: Distance, Azimuth (rotation), Elevation
- Rendering toggles: Grid, Inertia, Contact visualization
- Real-time joint angles and base position display
- Pause/Reset buttons

### Native Viewer (Original - Local Only)

```powershell
python stream_control.py
```

Opens the native MuJoCo viewer window directly (no web overhead).

## Setup

One-time setup:

```powershell
python -m pip install mujoco flask flask-sock pillow
```

## Project Structure

| File | Purpose |
|------|---------|
| **scene.xml** | MuJoCo model: robot structure, gravity, actuators, floor |
| **robot.urdf** | Alternative URDF description of the robot |
| **stepping_control.py** | Control policy: computes joint angles, prints to stdout |
| **stream_control.py** | Native viewer: runs stepping control + MuJoCo viewer window |
| **web_server.py** | Flask server: runs sim + renders frames + streams via WebSocket |
| **viewer.html** | Web UI: sidebars, camera controls, state display, frame viewport |
| **docs.md** | Detailed design documentation and change history |

## Robot Specs

- **Base:** 280 × 360 × 200 mm box (battery/electronics container)
- **Legs:** 2 legs × 3 joints (hip roll, hip pitch, knee pitch) = 6 DoF total
- **Link Length:** ~300 mm per leg segment
- **Feet:** 80 mm diameter spherical rubber nubs
- **Control:** Alternating sinusoidal leg-lift stepping policy (not walking)

## How It Works

1. **stepping_control.py** computes joint angles on a 2-second cycle:
   - Left leg lifts while right leg supports (first half)
   - Legs swap (second half)
   - Repeats indefinitely

2. **Physics Simulation:**
   - Base is free to move (6 DOF via freejoint)
   - Gravity pulls the base downward
   - Base eventually falls when y < -0.5
   - Episode restarts automatically

3. **Visualization:**
   - **Web Viewer:** Server renders frames + streams state via WebSocket (best for monitoring)
   - **Native Viewer:** Direct MuJoCo window (fastest, no network overhead)

## Customization

### Camera Control

Adjust via sidebar sliders in web viewer, or in `stream_control.py`:
```python
viewer.cam.azimuth = 135
viewer.cam.elevation = -20
viewer.cam.distance = 4.0
```

### Stepping Policy

In **stepping_control.py**, modify the `step_control(t)` function to change joint angles.

### Physics Parameters

In **scene.xml**, adjust:
- Gravity: `<option gravity="0 0 -9.81"/>`
- Actuator gains: `<general ctrllimited="true" ctrlrange="-1 1"/>`
- Body masses and inertias: `<inertial mass="1.0" diaginv="..."/>`

## Notes

- Point feet cannot balance statically → base always falls eventually
- Stepping policy is deterministic (no randomness, no feedback control)
- For real walking, would need center-of-mass tracking and contact-based feedback
- Web viewer renders at ~15 FPS; state updates at ~30 FPS
- Native viewer runs at full sim speed (~1 kHz internally)

## Documentation

See **docs.md** for detailed design decisions, geometry specs, and historical changes.
See **WEB_VIEWER_QUICKSTART.md** for web viewer usage guide.
