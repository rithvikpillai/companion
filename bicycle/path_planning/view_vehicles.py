"""Show all vehicle templates.    python view_vehicles.py [name]     # name: all (default), car_med, semi_large, .."""
import os
import sys

import mujoco
import mujoco.viewer

name = sys.argv[1] if len(sys.argv) > 1 else "all"
spec = mujoco.MjSpec.from_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "vehicle_assets", f"{name}.xml"))
spec.visual.headlight.ambient = [0.4, 0.4, 0.4]
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[100, 100, 1], rgba=[0.8, 0.8, 0.8, 1])   # floor
model = spec.compile()

if __name__ == "__main__":
    mujoco.viewer.launch(model)
