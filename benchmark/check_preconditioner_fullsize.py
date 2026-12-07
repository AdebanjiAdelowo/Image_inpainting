"""Feasibility of the shipped preconditioner beyond the 6 x 5 unit-test grid.

Bredies & Sun (2015), Def. 2.9: M is feasible for T if M is self-adjoint, positive definite and
M - T is positive semidefinite. M^{-1} is the map b -> sweep(0, b) of the verified solver
(3 symmetric red-black sweeps), T = I + (sigma*tau)^2 K^T K.

(1) Exact dense check on grids up to 40 x 35 (1400 unknowns): asymmetry of M, min eig of M, min eig
    of M - T relative to ||T||.
(2) Full canonical grid 436 x 455 (198,380 unknowns), matrix-free: symmetry of M^{-1} through random
    bilinear forms, and the sign of <z, (M - T) z> / <z, M z> for z = M^{-1} v (so that
    <z, M z> = <z, v> needs no inverse), with 40 rough and smooth probe vectors per step size.
    A probe test cannot prove positive semidefiniteness; on every grid that follows from
    Bredies & Sun, Prop. 2.12 and 2.14, and (1) confirms it exactly on small grids.
Usage:  python benchmark/check_preconditioner_fullsize.py
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from tvinpaint.data import SHAPE
from tvinpaint.operators import neighbor_sum, neighbour_counts, red_black_masks
from tvinpaint.solver import red_black_gauss_seidel


def ops(shape, mu):
    nbr, red, black = neighbour_counts(shape), *red_black_masks(shape)
    Minv = lambda b: red_black_gauss_seidel(np.zeros(shape), 1, mu, b.reshape(shape), 3, nbr, red, black).ravel()
    T = lambda x: (x.reshape(shape) + mu * (nbr * x.reshape(shape) - neighbor_sum(x.reshape(shape)))).ravel()
    return Minv, T


out = {"dense": {}, "fullsize": {}}
for shape in [(12, 11), (20, 18), (40, 35)]:
    for st in (0.5, 1.0, 4.0):
        Minv, T = ops(shape, st ** 2)
        n = shape[0] * shape[1]
        I = np.eye(n)
        Mi = np.stack([Minv(e) for e in I], 1)
        Tm = np.stack([T(e) for e in I], 1)
        M = np.linalg.inv(Mi)
        r = dict(asym=float(np.linalg.norm(M - M.T) / np.linalg.norm(M)),
                 min_eig_M=float(np.linalg.eigvalsh((M + M.T) / 2).min()),
                 min_eig_M_minus_T_rel=float(np.linalg.eigvalsh((M + M.T) / 2 - Tm).min() / np.linalg.norm(Tm, 2)))
        out["dense"][f"{shape[0]}x{shape[1]} sigma_tau={st}"] = r
        print(shape, st, r, flush=True)

rng = np.random.default_rng(0)
n = SHAPE[0] * SHAPE[1]
for st in (0.5, 1.0, 4.0):
    Minv, T = ops(SHAPE, st ** 2)
    asym, worst = 0.0, np.inf
    for _ in range(20):
        x, y = rng.standard_normal(n), rng.standard_normal(n)
        a, b = x @ Minv(y), Minv(x) @ y
        asym = max(asym, abs(a - b) / max(abs(a), abs(b)))
        for v in (y, np.cumsum(np.cumsum(y.reshape(SHAPE), 0), 1).ravel()):   # rough and smooth probes
            z = Minv(v)                                  # z = M^{-1} v, so <z, M z> = <z, v>
            q = (z @ v - z @ T(z)) / (z @ v)              # <z,(M-T)z>/<z,Mz>, must be >= 0
            worst = min(worst, q)
    out["fullsize"][f"sigma_tau={st}"] = dict(rel_asymmetry_of_Minv=asym, min_rel_quadratic_form_M_minus_T=float(worst))
    print("full", st, out["fullsize"][f"sigma_tau={st}"], flush=True)

json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "preconditioner_fullsize.json"), "w"), indent=1)
