"""Reproduce the expanded benchmark or collect separate serial timing results."""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import sys
import time

# Set thread counts before NumPy and SciPy load their native libraries.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy import ndimage
from skimage.transform import resize

from tvinpaint import baselines, data, metrics, pdr_inpaint


def images(shape):
    result = {name: resize(im, shape, preserve_range=True)
              for name, im in data.evaluation_images().items()}
    rows, cols = np.indices(shape, dtype=float)
    y, x = rows / shape[0], cols / shape[1]
    result["steps"] = 30.0 + 70.0 * (x > y) + 60.0 * ((x - 0.6) ** 2 + (y - 0.35) ** 2 < 0.15 ** 2)
    result["repeating"] = 125 + 55 * np.sin(28 * np.pi * x) * np.sin(20 * np.pi * y)
    result["curved"] = 225.0 - 140.0 * ((x - 0.5) ** 2 + (y - 0.5) ** 2 < 0.22 ** 2)
    return result


def mask(shape, area, seed, family):
    rng = np.random.default_rng(seed)
    pixels = round(area * np.prod(shape))
    if family == "dropout":
        order = rng.permutation(np.prod(shape))
    else:
        centres = np.ones(shape, dtype=bool)
        centres.flat[rng.choice(centres.size, size=5, replace=False)] = False
        order = np.argsort(ndimage.distance_transform_edt(centres).ravel(), kind="stable")
    hole = np.zeros(shape, dtype=bool)
    hole.flat[order[:pixels]] = True
    return hole


def reconstruct(f, known, iters):
    yield "harmonic", baselines.harmonic_inpaint(f, known)
    yield "biharmonic", baselines.biharmonic_inpaint(f, known)
    yield "tv", pdr_inpaint(f, known, iters=iters).u


def quality(out, iters):
    rows = []
    for side in (64, 128):
        shape = (side, side)
        for name, truth in images(shape).items():
            for family in ("dropout", "clusters"):
                for area in (0.10, 0.25):
                    for seed in range(5):
                        hole = mask(shape, area, seed, family)
                        known = ~hole
                        f = data.damage(truth, hole)
                        for method, rec in reconstruct(f, known, iters):
                            if not np.isfinite(rec).all() or not np.array_equal(rec[known], f[known]):
                                raise RuntimeError(f"invalid reconstruction for {name}, {method}")
                            rec = np.clip(rec, 0, 255)
                            rows.append(dict(image=name, resolution=side, mask=family, seed=seed,
                                             area=float(hole.mean()), method=method, tv_iters=iters,
                                             psnr=metrics.psnr(rec, truth, hole),
                                             masked_ssim=metrics.masked_ssim(rec, truth, hole),
                                             **metrics.spatial_diagnostics(rec, truth, hole)))
            print(f"{side} × {side}, {name}: complete", flush=True)
    with out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rows written to {out}", flush=True)


def timing(out, repeats, iters):
    f, hole = data.canonical_image_and_mask()
    known = ~hole
    methods = {
        "harmonic": lambda: baselines.harmonic_inpaint(f, known),
        "tv_sgs": lambda: pdr_inpaint(f, known, iters=iters),
        "tv_multigrid": lambda: pdr_inpaint(f, known, iters=iters, multigrid=True),
    }
    get_load = getattr(os, "getloadavg", lambda: None)
    load_before = get_load()
    runs = {name: [] for name in methods}
    for run in methods.values():
        run()  # untimed warm-up
    for repeat in range(repeats):
        order = list(methods)
        for name in order[repeat % len(order):] + order[:repeat % len(order)]:
            start = time.perf_counter()
            methods[name]()
            runs[name].append(time.perf_counter() - start)
    result = dict(platform=platform.platform(), cpu_count=os.cpu_count(),
                  python=platform.python_version(), numpy=np.__version__, shape=f.shape,
                  iterations=iters, repeats=repeats, threads=1,
                  load_before=load_before, load_after=get_load(),
                  timings={name: dict(seconds=values, median=float(np.median(values)),
                                      iqr=float(np.diff(np.percentile(values, [25, 75]))[0]))
                           for name, values in runs.items()})
    with out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(f"Timing written to {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("quality", "timing"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=5, help="timed repeats per method")
    args = parser.parse_args()
    if args.iters < 1 or args.repeats < 1:
        parser.error("--iters and --repeats must be positive")
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    if args.mode == "quality":
        quality(args.out, args.iters)
    else:
        timing(args.out, args.repeats, args.iters)


if __name__ == "__main__":
    main()
