"""Recompute every numerical claim in the README from a benchmark CSV, with spread across seeds.

Added by the December 2026 audit (docs/SCIENTIFIC_AUDIT.md). Reads benchmark_results.csv and
convergence_trace.csv from --res and writes audit_claims.json and audit_spread.md there.

Spread: for synthetic masks each (image, mask) cell has 3 seeds. We report the across-seed sd per
cell, and for the 4-image means the sd of the per-seed 4-image means (n = 3). Paired differences
(TV - baseline) are reported per case with a sign count and a percentile bootstrap 95 % CI over
cases (10,000 resamples, seed 0). Cases are not independent (shared images), so the CI is
descriptive, not a significance test.

Usage:  python benchmark/audit_claims.py [--res benchmark/results]
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

REAL = ["phantom", "camera", "astronaut", "grass"]
MASKS = ["dropout", "blocks8", "scratch", "blocks16", "blocks32", "canonical", "blocks64"]
METHODS = ["harmonic", "biharmonic", "tv_shipped", "tv_corrected", "tv_converged"]


def boot_ci(x, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    means = x[rng.integers(0, x.size, (n, x.size))].mean(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def paired(idx, cases, a, b):
    d = np.array([idx[c][a]["psnr_hole"] - idx[c][b]["psnr_hole"] for c in cases])
    return dict(mean=float(d.mean()), median=float(np.median(d)), sd=float(d.std(ddof=1)),
                min=float(d.min()), max=float(d.max()), n=int(d.size),
                n_a_better=int((d > 0).sum()), ci95_bootstrap=boot_ci(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(a.res, "benchmark_results.csv"))))
    idx = defaultdict(dict)
    for r in rows:
        idx[(r["image"], r["mask"], int(r["seed"]))][r["method"]] = {
            k: float(r[k]) for k in ("psnr_hole", "ssim_hole")}
    cases = sorted(idx)
    real = [c for c in cases if c[0] in REAL]
    out = {"n_cases": len(cases), "n_real_cases": len(real)}

    # README headline table, with spread
    table = {}
    for m in MASKS:
        seeds = sorted({c[2] for c in cases if c[1] == m})
        table[m] = {}
        for meth in METHODS:
            per_seed = [np.mean([idx[(im, m, s)][meth]["psnr_hole"] for im in REAL]) for s in seeds]
            per_cell_sd = [float(np.std([idx[(im, m, s)][meth]["psnr_hole"] for s in seeds], ddof=1))
                           if len(seeds) > 1 else float("nan") for im in REAL]
            table[m][meth] = dict(mean=float(np.mean(per_seed)),
                                  sd_over_seeds=float(np.std(per_seed, ddof=1)) if len(seeds) > 1 else None,
                                  max_within_image_seed_sd=float(np.nanmax(per_cell_sd)) if len(seeds) > 1 else None,
                                  n_seeds=len(seeds))
    out["headline_table_real_images"] = table

    # Findings paragraph
    out["paired_real"] = {
        "converged_minus_harmonic": paired(idx, real, "tv_converged", "harmonic"),
        "converged_minus_biharmonic": paired(idx, real, "tv_converged", "biharmonic"),
        "verified200_minus_harmonic": paired(idx, real, "tv_corrected", "harmonic"),
        "verified200_minus_historical200": paired(idx, real, "tv_corrected", "tv_shipped"),
    }
    out["paired_all"] = {
        "historical_minus_damaged": paired(idx, cases, "tv_shipped", "damaged"),
        "historical_minus_meanfill": paired(idx, cases, "tv_shipped", "meanfill"),
        "verified200_minus_historical200": paired(idx, cases, "tv_corrected", "tv_shipped"),
        "historical_feasible_minus_historical": paired(idx, cases, "tv_shipped_feasible", "tv_shipped"),
    }
    ph = {}
    for m in ["dropout", "scratch", "canonical", "blocks16", "blocks32"]:
        cs = [c for c in cases if c[0] == "phantom" and c[1] == m]
        ph[m] = {"vs_harmonic": float(np.mean([idx[c]["tv_converged"]["psnr_hole"] - idx[c]["harmonic"]["psnr_hole"] for c in cs])),
                 "vs_biharmonic": float(np.mean([idx[c]["tv_converged"]["psnr_hole"] - idx[c]["biharmonic"]["psnr_hole"] for c in cs]))}
    out["phantom_converged_tv_advantage"] = ph
    sm = [c for c in cases if c[0] == "smooth"]
    out["smooth"] = {"converged_minus_harmonic_mean": float(np.mean([idx[c]["tv_converged"]["psnr_hole"] - idx[c]["harmonic"]["psnr_hole"] for c in sm])),
                     "n_beats_harmonic_or_biharmonic": int(sum(idx[c]["tv_converged"]["psnr_hole"] > min(idx[c]["harmonic"]["psnr_hole"], idx[c]["biharmonic"]["psnr_hole"]) for c in sm)),
                     "n": len(sm)}
    geo = {}
    for im in REAL:
        for meth in METHODS:
            d = np.mean([idx[(im, "dropout", s)][meth]["psnr_hole"] for s in (0, 1, 2)]) - \
                np.mean([idx[(im, "blocks64", s)][meth]["psnr_hole"] for s in (0, 1, 2)])
            geo[f"{im}/{meth}"] = float(d)
    out["dropout_minus_blocks64_range"] = [min(geo.values()), max(geo.values())]

    # convergence budget
    trace = list(csv.DictReader(open(os.path.join(a.res, "convergence_trace.csv"))))
    t = defaultdict(dict)
    for r in trace:
        t[(r["image"], r["mask"], int(r["seed"]))][int(r["k"])] = float(r["psnr_hole"])
    loss = {}
    for m in ["blocks16", "canonical", "blocks64"]:
        cs = [c for c in cases if c[1] == m]
        loss[m] = {"verified": float(np.mean([idx[c]["tv_converged"]["psnr_hole"] - idx[c]["tv_corrected"]["psnr_hole"] for c in cs])),
                   "historical": float(np.mean([idx[c]["tv_converged"]["psnr_hole"] - idx[c]["tv_shipped"]["psnr_hole"] for c in cs]))}
    out["loss_at_200_vs_1500"] = loss
    best_earlier = [c for c in cases if max(t[c], key=lambda k: t[c][k]) < 1500]
    out["best_checkpoint_before_1500"] = {"n": len(best_earlier), "of": len(cases),
                                          "mean_gain_db": float(np.mean([max(t[c].values()) - t[c][1500] for c in best_earlier]))}
    json.dump(out, open(os.path.join(a.res, "audit_claims.json"), "w"), indent=1)

    lines = ["# Hole PSNR (dB) on the four real-content images, mean ± sd over seeds", "",
             "sd = sd of the three per-seed 4-image means; [max sd] = largest across-seed sd of a single image. "
             "The canonical mask has one fixed realisation, so it has no seed spread.", "",
             "| mask | " + " | ".join(METHODS) + " |", "|---|" + "---:|" * len(METHODS)]
    for m in MASKS:
        cells = []
        for meth in METHODS:
            e = table[m][meth]
            cells.append(f"{e['mean']:.2f}" if e["sd_over_seeds"] is None else
                         f"{e['mean']:.2f} ± {e['sd_over_seeds']:.2f} [{e['max_within_image_seed_sd']:.2f}]")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines += ["", "## Paired differences in hole PSNR (dB), per case", "",
              "| comparison | cases | mean | median | 95 % bootstrap CI | first better |", "|---|---:|---:|---:|---|---:|"]
    for grp in ("paired_real", "paired_all"):
        for k, v in out[grp].items():
            lines.append(f"| {k} ({'real images' if grp == 'paired_real' else 'all images'}) | {v['n']} | {v['mean']:+.2f} | "
                         f"{v['median']:+.2f} | [{v['ci95_bootstrap'][0]:+.2f}, {v['ci95_bootstrap'][1]:+.2f}] | {v['n_a_better']} |")
    open(os.path.join(a.res, "audit_spread.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps({k: out[k] for k in ("phantom_converged_tv_advantage", "smooth", "dropout_minus_blocks64_range",
                                          "loss_at_200_vs_1500", "best_checkpoint_before_1500")}, indent=1))


if __name__ == "__main__":
    main()
