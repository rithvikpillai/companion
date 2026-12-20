"""Export walk.pt policy to policy.h for Arduino (weights in PROGMEM, obs norm folded into layer 0).

    python export.py [walk.pt]

Arduino per policy step (50 Hz): obs[N_OBS] = gravity(3), gyro(3), prev action(10), cmd(3), sin, cos
(same order as walk.py obs). h = relu(W0 obs + B0); h = relu(W1 h + B1); a = clip(W2 h + B2, -1, 1);
target = STAND + SCALE * a. Weights are row-major [out][in]; read with pgm_read_float.
"""
import os
import sys

import numpy as np
import torch

import walk

HERE = os.path.dirname(os.path.abspath(__file__))


def array(name, x, kind="float"):
    vals = ", ".join(f"{v:.7g}f" if kind == "float" else f"{v:.7g}" for v in np.ravel(x))
    return f"const {kind} {name}[] PROGMEM = {{{vals}}};\n"


def main():
    ck = torch.load(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "walk.pt"), weights_only=False)
    sd = {k[3:]: v.numpy().astype(np.float64) for k, v in ck["agent"].items() if k.startswith("pi.")}
    std = np.sqrt(ck["var"] + 1e-8)
    W0, B0 = sd["0.weight"] / std, sd["0.bias"] - sd["0.weight"] @ (ck["mean"] / std)   # fold (x - mean) / std
    layers = [(W0, B0), (sd["2.weight"], sd["2.bias"]), (sd["4.weight"], sd["4.bias"])]

    out = ["#include <avr/pgmspace.h>\n\n",
           f"#define N_OBS {walk.OBS_DIM}\n#define N_HID {walk.HIDDEN}\n#define N_ACT {walk.ACT_DIM}\n\n",
           array("STAND", walk.STAND), array("SCALE", walk.SCALE)]
    for i, (w, b) in enumerate(layers):
        out += [array(f"W{i}", w), array(f"B{i}", b)]
    with open(os.path.join(HERE, "policy.h"), "w") as f:
        f.writelines(out)
    print("policy.h:", sum(w.size + b.size for w, b in layers), "floats")


if __name__ == "__main__":
    main()
