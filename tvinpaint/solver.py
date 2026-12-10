"""Preconditioned Douglas-Rachford (Bredies & Sun 2014) for hard-constrained TV inpainting.

Problem:   min_u  ||grad u||_{2,1}   subject to   u = f on the known set.

`pdr_inpaint` is the verified implementation. Its defaults differ from the original notebooks in
three documented ways (docs/Image_Inpainting_Technical_Documentation.md, Sections 7.6.3, 8.7, 9.8):

  sweep       "symmetric" (red-black-red half-sweeps, a self-adjoint and hence feasible
              preconditioner) instead of the notebooks' forward red-black sweep, which is not
              symmetric despite the name `sym_red_black_gauss_seidel`;
  mu_weighted the neighbour weight in the Gauss-Seidel update is mu, as derived from
              (lamda*I - mu*Laplacian) u = b; the notebooks use lamda, which coincides with mu only
              when sigma*tau == 1 (the historical configuration), so results at sigma*tau == 1 are
              unaffected and results elsewhere were wrong;
  result.u    the feasible iterate u_test = P_C(2u - u_bar), which satisfies u == f on the known
              pixels exactly and converges to the same limit (Bredies & Sun, Remark 2.4); the
              notebooks returned the raw Douglas-Rachford iterate, which satisfies the constraint
              only in the limit and is kept here as `result.u_dr`.

`legacy=True` reproduces the notebooks bit for bit (read the historical result from `result.u_dr`).
"""
from dataclasses import dataclass, field

import numpy as np

from .operators import (divergence, gradient, neighbor_sum, neighbour_counts,
                        red_black_masks)


def prox_dual_ball(p, radius):
    """Project the dual field p onto {|p|_2 <= radius} pointwise (prox of F*)."""
    axes = (0, 3) if p.ndim == 4 else 0
    norm = np.maximum(np.sqrt(np.sum(p ** 2, axis=axes, keepdims=p.ndim == 4)) / radius, 1)
    return p / norm


def prox_data(u, f, known):
    """Projection onto {u = f on known}: pin known pixels, leave the hole free (prox of G)."""
    result = u.copy()
    result[known] = f[known]
    return result


def red_black_gauss_seidel(u, lamda, mu, b, n_sweeps, n_nbr, mask_red, mask_black,
                           sweep="symmetric", mu_weighted=True):
    """Red-black Gauss-Seidel for (lamda*I - mu*Laplacian) u = b.

    sweep="forward":   one sweep is red then black (the original notebook sweep; not self-adjoint).
    sweep="symmetric": one sweep is red, black, red (self-adjoint, a feasible preconditioner).
    mu_weighted=False: neighbour weight `lamda` in the update (notebook expression, exact only
                       when lamda == mu).
    """
    weight = mu if mu_weighted else lamda
    u = u.copy()
    denom = lamda + n_nbr * mu
    if u.ndim == 3:
        denom = denom[..., None]
    for _ in range(n_sweeps):
        ns = neighbor_sum(u)
        u_new = (b + weight * ns) / denom
        u[mask_red] = u_new[mask_red]

        ns = neighbor_sum(u)
        u_new = (b + weight * ns) / denom
        u[mask_black] = u_new[mask_black]

        if sweep == "symmetric":
            ns = neighbor_sum(u)
            u_new = (b + weight * ns) / denom
            u[mask_red] = u_new[mask_red]
    return u


@dataclass
class PDRResult:
    u: np.ndarray       # the solution: feasible iterate, u == f on the known pixels exactly
    u_dr: np.ndarray    # raw Douglas-Rachford primal iterate (the original notebook output)
    p: np.ndarray
    u_bar: np.ndarray
    p_bar: np.ndarray
    iters: int
    history: dict = field(default_factory=dict)


def pdr_inpaint(f, known, *, iters=200, n_sweeps=3, sigma=14, tau=None, alpha=1.0, init=None,
                legacy=False, sweep=None, mu_weighted=None, callback=None,
                noise_weight=None, multigrid=False, adaptive=False):
    """Run `iters` preconditioned Douglas-Rachford iterations and return a `PDRResult`.

    f      : image; only the values on `known` are data. The hole values enter only through the
             warm start `init`, which defaults to `f` as in the notebooks (hole = 255 there).
    known  : boolean array, True where f is trusted.
    sigma, tau : the notebook's step parameters. Only sigma*tau enters the linear system and
             alpha/tau is the dual-ball radius; the minimiser does not depend on either.
    legacy : True reproduces the notebooks (forward sweep, lamda-weighted update); take the
             historical result from `result.u_dr`. Cannot be combined with `sweep`/`mu_weighted`.
    sweep, mu_weighted : ablation switches (defaults "symmetric" and True); set only to isolate
             the effect of one correction.
    f may also have shape (rows, cols, 3) for joint vectorial TV.
    noise_weight : positive quadratic fidelity weight. None imposes exact known pixels.
    multigrid : use symmetric V-cycles in place of Gauss-Seidel sweeps.
    adaptive : tune the coupling step during the first 50 iterations, then keep it fixed.
    callback(k, u_dr, u, p) is called after each iteration (k = 1..iters) if given.
    """
    if legacy and (noise_weight is not None or multigrid or adaptive or np.ndim(f) == 3):
        raise ValueError("optional solver modes require legacy=False")
    if adaptive and (sweep == "forward" or mu_weighted is False):
        raise ValueError("adaptive coupling requires the corrected symmetric solver")
    if multigrid and (sweep is not None or mu_weighted is not None):
        raise ValueError("multigrid replaces the Gauss-Seidel settings")
    if legacy:
        if sweep is not None or mu_weighted is not None:
            raise ValueError("legacy=True fixes sweep='forward' and mu_weighted=False")
        sweep, mu_weighted = "forward", False
    else:
        sweep = "symmetric" if sweep is None else sweep
        mu_weighted = True if mu_weighted is None else mu_weighted
    if sweep not in ("forward", "symmetric"):
        raise ValueError("sweep must be 'forward' or 'symmetric'")

    f = np.asarray(f, dtype=np.float64)
    known = np.asarray(known, dtype=bool)
    if f.ndim not in (2, 3) or (f.ndim == 3 and f.shape[2] != 3):
        raise ValueError("f must be a greyscale image or an RGB image")
    shape = f.shape[:2]
    if known.shape != shape or not all(shape) or not np.isfinite(f).all():
        raise ValueError("f must be finite and known must match its spatial dimensions")
    if sigma <= 0 or not np.isfinite(sigma):
        raise ValueError("sigma must be positive and finite")
    tau = 1 / sigma if tau is None else tau
    if tau <= 0 or alpha <= 0 or not np.isfinite(tau) or not np.isfinite(alpha):
        raise ValueError("tau and alpha must be positive and finite")
    if iters < 0 or n_sweeps < 1:
        raise ValueError("iters must be nonnegative and n_sweeps must be positive")
    if noise_weight is not None and (noise_weight <= 0 or not np.isfinite(noise_weight)):
        raise ValueError("noise_weight must be positive and finite")

    step = sigma * tau
    initial_step = step
    mu = step ** 2
    if multigrid:
        from .multigrid import Multigrid

        grid = Multigrid(shape, mu)
    else:
        n_nbr = neighbour_counts(shape)
        mask_red, mask_black = red_black_masks(shape)

    u = (f if init is None else np.asarray(init, dtype=np.float64)).copy()
    if u.shape != f.shape or not np.isfinite(u).all():
        raise ValueError("init must be finite and match f")
    u_bar = u.copy()
    p = np.zeros((2, *f.shape), dtype=np.float64)
    p_bar = p.copy()
    u_test = prox_data(u, f, known) if noise_weight is None else u.copy()
    history = {"coupling_steps": [step]} if adaptive else {}

    for k in range(iters):
        b = u_bar + step * divergence(p_bar)
        if multigrid:
            u = grid.solve(u, b, n_sweeps)
        else:
            u = red_black_gauss_seidel(u, 1, mu, b, n_sweeps, n_nbr, mask_red, mask_black,
                                       sweep=sweep, mu_weighted=mu_weighted)
        p = p_bar + step * gradient(u)
        reflected = 2 * u - u_bar
        if noise_weight is None:
            u_test = prox_data(reflected, f, known)
        else:
            u_test = reflected
            blend = 1 / (1 + step * noise_weight)
            u_test[known] = blend * u_test[known] + (1 - blend) * f[known]
        p_test = prox_dual_ball(2 * p - p_bar, alpha / tau)
        # Keep the original operation order for bit-for-bit historical reproduction.
        u_bar = u_bar + u_test - u
        p_bar = p_bar + p_test - p
        if callback is not None:
            callback(k + 1, u, u_test, p)
        if adaptive and (k + 1) % 10 == 0 and k + 1 <= 50 and k + 1 < iters:
            primal_rms = np.linalg.norm(u_test - u) / np.sqrt(u.size)
            dual_rms = np.linalg.norm(p_test - p) / np.sqrt(p.size)
            primal_scale = max(float(np.max(np.abs(f))), 1.0)
            dual_scale = alpha / tau
            ratio = (primal_rms / primal_scale + 1e-12) / (dual_rms / dual_scale + 1e-12)
            factor = np.clip(np.sqrt(ratio), 0.8, 1.25)
            step = float(np.clip(step * factor, initial_step / 4, initial_step * 4))
            history["coupling_steps"].append(step)
            mu = step ** 2
            if multigrid:
                grid = Multigrid(shape, mu)

    return PDRResult(u=u_test, u_dr=u, p=p, u_bar=u_bar, p_bar=p_bar, iters=iters,
                     history=history)
