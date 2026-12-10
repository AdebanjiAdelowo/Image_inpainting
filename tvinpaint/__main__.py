"""Command line entry point:  python -m tvinpaint [--iters N] [--legacy] [--out FILE]

Inpaints `u0.png` where `lossregion.png` is white (255 = unknown, 0 = known), the same inputs as
the notebooks, and writes the reconstruction as an 8-bit PNG (greyscale by default or RGB with --colour).

Default: the verified solver; the written image satisfies u = f on the known pixels exactly.
--legacy: reproduces the historical notebooks (forward sweep, raw Douglas-Rachford iterate).
"""
import argparse
import os
import time

import numpy as np
from PIL import Image

from .data import REPO_DIR, canonical_image_and_mask
from .operators import tv_energy
from .solver import pdr_inpaint


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tvinpaint", description=__doc__.split("\n")[0])
    ap.add_argument("--image", default=os.path.join(REPO_DIR, "u0.png"))
    ap.add_argument("--mask", default=os.path.join(REPO_DIR, "lossregion.png"))
    ap.add_argument("--iters", type=int, default=200, help="Douglas-Rachford iterations (default 200)")
    ap.add_argument("--legacy", action="store_true", help="reproduce the historical notebook result")
    ap.add_argument("--colour", "--color", action="store_true", help="reconstruct RGB with vectorial TV")
    ap.add_argument("--noise-weight", type=float, help="quadratic fidelity weight for noisy known pixels")
    ap.add_argument("--multigrid", action="store_true", help="use symmetric multigrid V-cycles")
    ap.add_argument("--adaptive", action="store_true", help="adapt the coupling step early in the run")
    ap.add_argument("--out", default="reconstruction.png")
    a = ap.parse_args(argv)

    if a.legacy and (a.colour or a.noise_weight is not None or a.multigrid or a.adaptive):
        ap.error("--legacy cannot be combined with optional solver modes")

    defaults = (os.path.join(REPO_DIR, "u0.png"), os.path.join(REPO_DIR, "lossregion.png"))
    if (a.image, a.mask) == defaults and not a.colour:
        f, hole = canonical_image_and_mask()
    else:
        with Image.open(a.image) as image:
            f = np.asarray(image.convert("RGB") if a.colour else image, dtype=np.float64)
        if not a.colour and f.ndim == 3:
            f = f[..., 0]
        with Image.open(a.mask) as mask:
            m = np.asarray(mask.convert("L"))
        if m.shape != f.shape[:2] or not np.isin(m, [0, 255]).all():
            ap.error("mask must match the image dimensions and contain only black and white")
        hole = m == 255
    known = ~hole

    t = time.perf_counter()
    try:
        res = pdr_inpaint(f, known, iters=a.iters, legacy=a.legacy, noise_weight=a.noise_weight,
                          multigrid=a.multigrid, adaptive=a.adaptive)
    except ValueError as exc:
        ap.error(str(exc))
    dt = time.perf_counter() - t
    u = res.u_dr if a.legacy else res.u
    Image.fromarray(np.clip(np.round(u), 0, 255).astype(np.uint8)).save(a.out)
    print(f"{'legacy (notebook)' if a.legacy else 'verified'} solver, {a.iters} iterations, {dt:.2f} s")
    if known.any():
        print(f"TV energy {tv_energy(u):.1f}, max |u - f| on known pixels {np.abs(u[known] - f[known]).max():.3g}")
    else:
        print(f"TV energy {tv_energy(u):.1f}, no known pixels in the mask")
    print(f"wrote {a.out}")
    return u


if __name__ == "__main__":
    main()
