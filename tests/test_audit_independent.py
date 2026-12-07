"""Independent checks added by the December 2026 scientific audit (docs/SCIENTIFIC_AUDIT.md).

Everything here is built from first principles and does not reuse the package's operators where
avoidable: the discrete gradient is an explicit sparse matrix, proximal operators are compared with
generic convex solvers (CVXPY), the solver iteration is compared with a textbook transcription of
Bredies & Sun (2015, Table 2.1) using an explicitly extracted preconditioner matrix, and the
TV-inpainting optimum is compared with an interior-point solution (CVXPY + Clarabel).

All tests are deterministic, CPU-only and offline. CVXPY is a dev dependency (`uv sync`); tests that
need it are skipped if it is missing.
"""
import numpy as np
import pytest
import scipy.sparse as sp

from tvinpaint.operators import (divergence, gradient, neighbour_counts, red_black_masks,
                                 tv_energy)
from tvinpaint.solver import pdr_inpaint, prox_data, prox_dual_ball, red_black_gauss_seidel

cp = pytest.importorskip("cvxpy")


# --------------------------------------------------------------------------------------------
# Reference discretisation, written independently of tvinpaint.operators
# --------------------------------------------------------------------------------------------
def K_matrix(M, N):
    """Forward differences with homogeneous Neumann boundary (difference set to 0 on the last
    row for d/dy and the last column for d/dx), stacked as [Dy; Dx] acting on row-major u."""
    def D(n):
        d = sp.diags([-np.ones(n), np.ones(n - 1)], [0, 1], shape=(n, n)).tolil()
        d[n - 1, :] = 0
        return d.tocsr()
    return sp.vstack([sp.kron(D(M), sp.eye(N)), sp.kron(sp.eye(M), D(N))]).tocsr()


def iso_tv(Kmat, u_flat, n):
    g = Kmat @ u_flat
    return float(np.sqrt(g[:n] ** 2 + g[n:] ** 2).sum())


def _small_problem(seed=0, shape=(12, 14)):
    rng = np.random.default_rng(seed)
    f = np.zeros(shape)
    f[:, shape[1] // 2:] = 80.0
    f[3:9, 2:6] += 50.0
    f += rng.integers(0, 6, shape)
    known = rng.random(shape) > 0.35
    known[4:9, 5:10] = False
    f[~known] = 255.0
    return f, known


def _cvxpy_tv_inpaint(f, known):
    """Hard-constrained isotropic TV inpainting solved by an interior-point method."""
    M, N = f.shape
    n = M * N
    K = K_matrix(M, N)
    u = cp.Variable(n)
    g = K @ u
    obj = cp.sum(cp.norm(cp.vstack([g[:n], g[n:]]), 2, axis=0))
    kn = np.flatnonzero(known.ravel())
    prob = cp.Problem(cp.Minimize(obj), [u[kn] == f.ravel()[kn]])
    prob.solve(solver="CLARABEL")
    assert prob.status == "optimal"
    return u.value.reshape(f.shape), prob.value


# --------------------------------------------------------------------------------------------
# 1. Formulation: discrete operators
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("shape", [(5, 6), (9, 4), (1, 7), (8, 1)])
def test_gradient_and_divergence_equal_explicit_matrices(shape):
    """gradient == K u and divergence == -K^T p entry by entry (stronger than the inner-product
    adjoint identity, and it pins the boundary convention, including degenerate 1-pixel grids)."""
    rng = np.random.default_rng(1)
    M, N = shape
    K = K_matrix(M, N)
    u = rng.standard_normal(shape)
    p = rng.standard_normal((2,) + shape)
    g = (K @ u.ravel()).reshape((2,) + shape)
    assert np.abs(gradient(u) - g).max() < 1e-13
    assert np.abs(divergence(p).ravel() + K.T @ p.reshape(2, -1).ravel()).max() < 1e-12


@pytest.mark.parametrize("shape", [(5, 6), (9, 4), (16, 11)])
def test_operator_norm_matches_closed_form(shape):
    """||K||^2 = 4 sin^2(pi(M-1)/2M) + 4 sin^2(pi(N-1)/2N) < 8 (eigenvalues of the Neumann
    Laplacian on a tensor grid)."""
    M, N = shape
    K = K_matrix(M, N).toarray()
    s2 = np.linalg.svd(K, compute_uv=False).max() ** 2
    closed = 4 * np.sin(np.pi * (M - 1) / (2 * M)) ** 2 + 4 * np.sin(np.pi * (N - 1) / (2 * N)) ** 2
    assert s2 == pytest.approx(closed, rel=1e-12)
    assert s2 < 8


def test_tv_energy_is_isotropic_not_anisotropic():
    """A 45-degree ramp separates the two variants: isotropic = sqrt(2) per interior pixel,
    anisotropic = 2."""
    M = N = 6
    u = np.add.outer(np.arange(M), np.arange(N)).astype(float)
    n = M * N
    K = K_matrix(M, N)
    assert tv_energy(u) == pytest.approx(iso_tv(K, u.ravel(), n), rel=1e-14)
    g = K @ u.ravel()
    aniso = np.abs(g).sum()
    assert tv_energy(u) < aniso - 1.0
    assert tv_energy(u) == pytest.approx(np.sqrt(2) * (M - 1) * (N - 1) + (M - 1) + (N - 1))


# --------------------------------------------------------------------------------------------
# 2. Proximal operators against a generic convex solver
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("radius", [0.3, 1.0, 14.0])
def test_prox_dual_ball_matches_cvxpy_projection(radius):
    rng = np.random.default_rng(2)
    v = 3 * radius * rng.standard_normal((2, 4, 5))
    v[:, 0, 0] = 0.0                                    # zero vector: must not divide by zero
    # solve the scale-free problem (unit radius) so the interior-point tolerance is relative
    z = cp.Variable((2, 20))
    prob = cp.Problem(cp.Minimize(cp.sum_squares(z - v.reshape(2, -1) / radius)),
                      [cp.norm(z, 2, axis=0) <= 1])
    prob.solve(solver="CLARABEL")
    ref = radius * z.value.reshape(v.shape)
    assert np.abs(prox_dual_ball(v, radius) - ref).max() < 1e-6 * max(1, radius)


def test_prox_data_matches_cvxpy_projection():
    rng = np.random.default_rng(3)
    f = rng.standard_normal((5, 6))
    known = rng.random((5, 6)) < 0.5
    v = rng.standard_normal((5, 6))
    z = cp.Variable(30)
    kn = np.flatnonzero(known.ravel())
    cp.Problem(cp.Minimize(cp.sum_squares(z - v.ravel())), [z[kn] == f.ravel()[kn]]).solve(
        solver="CLARABEL")
    assert np.abs(prox_data(v, f, known).ravel() - z.value).max() < 1e-7


@pytest.mark.parametrize("gamma", [0.5, 2.0])
def test_prox_of_isotropic_tv_norm_via_moreau_matches_cvxpy(gamma):
    """prox_{gamma ||.||_{2,1}}(v) = v - P_{B_gamma}(v) (Moreau). Checks that the dual projection
    is the conjugate of the *isotropic* norm used in tv_energy."""
    rng = np.random.default_rng(4)
    v = 2 * rng.standard_normal((2, 4, 5))
    z = cp.Variable((2, 20))
    prob = cp.Problem(cp.Minimize(gamma * cp.sum(cp.norm(z, 2, axis=0))
                                  + 0.5 * cp.sum_squares(z - v.reshape(2, -1))))
    prob.solve(solver="CLARABEL")
    ours = v - prox_dual_ball(v, gamma)
    assert np.abs(ours - z.value.reshape(v.shape)).max() < 1e-6


# --------------------------------------------------------------------------------------------
# 3. The iteration is Bredies-Sun PDR, and its preconditioner is feasible
# --------------------------------------------------------------------------------------------
def _explicit_preconditioner(shape, mu, n_sweeps, sweep):
    """M^{-1} such that one call of the inner solver is x -> x + M^{-1}(b - T x), T = I + mu K^T K."""
    n = shape[0] * shape[1]
    nbr, red, black = neighbour_counts(shape), *red_black_masks(shape)
    Minv = np.empty((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        Minv[:, j] = red_black_gauss_seidel(np.zeros(shape), 1, mu, e.reshape(shape), n_sweeps,
                                            nbr, red, black, sweep=sweep).ravel()
    K = K_matrix(*shape).toarray()
    T = np.eye(n) + mu * K.T @ K
    return T, Minv


@pytest.mark.parametrize("sigma_tau", [0.5, 1.0, 2.0, 4.0])
@pytest.mark.parametrize("n_sweeps", [1, 2, 3])
def test_symmetric_sweeps_give_a_feasible_preconditioner(sigma_tau, n_sweeps):
    """Bredies & Sun (2015) Def. 2.9: M self-adjoint, positive definite, M - T positive
    semidefinite. Checked for the shipped n_sweeps=3 and away from sigma*tau = 1."""
    T, Minv = _explicit_preconditioner((6, 5), sigma_tau ** 2, n_sweeps, "symmetric")
    M = np.linalg.inv(Minv)
    assert np.linalg.norm(M - M.T) / np.linalg.norm(M) < 1e-12
    assert np.linalg.eigvalsh((M + M.T) / 2).min() > 0.5
    assert np.linalg.eigvalsh((M + M.T) / 2 - T).min() > -1e-10 * np.linalg.norm(T, 2)


@pytest.mark.parametrize("n_sweeps", [1, 3])
def test_forward_sweep_is_not_a_feasible_preconditioner(n_sweeps):
    """The historical forward sweep violates the hypothesis of the convergence theorem even with
    three sweeps (the historical setting), so historical convergence is empirical, not proven."""
    T, Minv = _explicit_preconditioner((6, 5), 1.0, n_sweeps, "forward")
    M = np.linalg.inv(Minv)
    assert np.linalg.norm(M - M.T) / np.linalg.norm(M) > 1e-2
    assert np.linalg.eigvalsh((M + M.T) / 2 - T).min() < -1e-2 * np.linalg.norm(T, 2)


@pytest.mark.parametrize("sigma,tau,alpha", [(14, 1 / 14, 1.0), (14, 2 / 14, 1.0), (3.0, 0.1, 2.5)])
def test_iteration_equals_textbook_pdr(sigma, tau, alpha):
    """pdr_inpaint(sigma, tau, alpha) is Bredies-Sun PDR (Table 2.1) for
        min_u max_p <K u, p> + delta_C(u) - delta_{B_r}(p),
    with PDR step s = sigma*tau, T = I + s^2 K^T K and dual radius r = alpha/tau. The reference
    below is a line-by-line transcription with explicit matrices and the extracted M."""
    f, known = _small_problem(5, shape=(6, 7))
    shape = f.shape
    n = f.size
    s, r = sigma * tau, alpha / tau
    K = K_matrix(*shape).toarray()
    T, Minv = _explicit_preconditioner(shape, s ** 2, 3, "symmetric")
    x = f.ravel().copy()
    xb = x.copy()
    y = np.zeros(2 * n)
    yb = y.copy()
    kn = known.ravel()

    def P_C(z):
        z = z.copy()
        z[kn] = f.ravel()[kn]
        return z

    def P_B(z):
        q = z.reshape(2, n)
        return (q / np.maximum(np.sqrt((q ** 2).sum(0)) / r, 1)).ravel()

    for _ in range(25):
        b = xb - s * K.T @ yb
        x = x + Minv @ (b - T @ x)
        y = yb + s * K @ x
        xt = P_C(2 * x - xb)
        xb = xb + xt - x
        yb = yb + P_B(2 * y - yb) - y
    res = pdr_inpaint(f, known, iters=25, sigma=sigma, tau=tau, alpha=alpha)
    scale = np.abs(f).max()
    assert np.abs(res.u_dr.ravel() - x).max() < 1e-9 * scale
    assert np.abs(res.u.ravel() - xt).max() < 1e-9 * scale
    assert np.abs(res.p.ravel() - y).max() < 1e-9 * scale
    assert np.abs(res.u_bar.ravel() - xb).max() < 1e-9 * scale
    assert np.abs(res.p_bar.ravel() - yb).max() < 1e-9 * scale


# --------------------------------------------------------------------------------------------
# 4. Convergence diagnostics and agreement with an interior-point reference
# --------------------------------------------------------------------------------------------
def test_agrees_with_cvxpy_reference_optimum():
    """Relative TV-energy gap to the Clarabel optimum below 1e-6 after 1000 iterations; the PDR
    output is exactly feasible, so its energy is a certified upper bound on the optimum."""
    f, known = _small_problem(0)
    u_ref, e_ref = _cvxpy_tv_inpaint(f, known)
    res = pdr_inpaint(f, known, iters=1000)
    e = tv_energy(res.u)
    assert np.array_equal(res.u[known], f[known])
    assert e >= e_ref * (1 - 1e-8)                     # cannot beat the optimum (solver tol 1e-8)
    assert (e - e_ref) / e_ref < 1e-6
    # pixelwise closeness: TV minimisers need not be unique, so only a loose bound is asserted
    assert np.abs(res.u - u_ref).max() < 0.05 * (f[known].max() - f[known].min())


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_energy_gap_kkt_residuals_and_fixed_point_residual_shrink(seed):
    """Along the run: (a) energy of the feasible iterate minus the CVXPY optimum,
    (b) complementarity r*TV(u) - <grad u, p> with p projected onto B_r,
    (c) dual infeasibility max |div p| on the hole (a dual-feasible p has div p = 0 there),
    (d) fixed-point residual ||(u_bar, p_bar)^{k+1} - (u_bar, p_bar)^k||.
    All must fall by at least three orders of magnitude between k = 20 and k = 1000. Together
    (b) and (c) bound the primal-dual gap: r*TV(u) - D(p) = (b) - sum_hole u * div p."""
    f, known = _small_problem(seed)
    _, e_ref = _cvxpy_tv_inpaint(f, known)
    sigma, tau = 14, 1 / 14
    r = 1.0 / tau
    res_hist = {}
    # fixed-point residual at checkpoint k: run to k and to k+1 (the solver is deterministic)
    for k in (20, 100, 1000):
        a = pdr_inpaint(f, known, iters=k, sigma=sigma, tau=tau)
        b = pdr_inpaint(f, known, iters=k + 1, sigma=sigma, tau=tau)
        za = np.concatenate([a.u_bar.ravel(), a.p_bar.ravel()])
        zb = np.concatenate([b.u_bar.ravel(), b.p_bar.ravel()])
        pp = prox_dual_ball(a.p, r)
        res_hist[k] = dict(
            gap=(tv_energy(a.u) - e_ref) / e_ref,
            comp=(r * tv_energy(a.u) - np.sum(gradient(a.u) * pp)) / (r * e_ref),
            dinf=np.abs(divergence(pp)[~known]).max() / r,
            fpr=np.linalg.norm(zb - za) / np.linalg.norm(za),
        )
    for key in ("gap", "comp", "dinf", "fpr"):
        assert res_hist[1000][key] < 1e-3 * res_hist[20][key], (key, res_hist)
        assert res_hist[100][key] < res_hist[20][key], (key, res_hist)
    assert res_hist[1000]["gap"] < 1e-6
    assert res_hist[1000]["comp"] < 1e-6
    assert res_hist[1000]["dinf"] < 1e-5


@pytest.mark.parametrize("sigma_tau", [0.5, 2.0])
def test_cvxpy_agreement_away_from_sigma_tau_one(sigma_tau):
    f, known = _small_problem(1)
    _, e_ref = _cvxpy_tv_inpaint(f, known)
    e = tv_energy(pdr_inpaint(f, known, iters=3000, sigma=14, tau=sigma_tau / 14).u)
    assert (e - e_ref) / e_ref < 1e-5


def test_historical_legacy_solver_also_reaches_the_optimum_on_a_small_problem():
    """Empirical only: the forward sweep is outside the theorem, but here it still converges."""
    f, known = _small_problem(2)
    _, e_ref = _cvxpy_tv_inpaint(f, known)
    e = tv_energy(pdr_inpaint(f, known, iters=2000, legacy=True).u)
    assert (e - e_ref) / e_ref < 1e-5


# --------------------------------------------------------------------------------------------
# 5. Metrics and like-for-like baselines
# --------------------------------------------------------------------------------------------
def test_psnr_matches_scikit_image_reference():
    from skimage.metrics import peak_signal_noise_ratio

    from tvinpaint import data, metrics
    rng = np.random.default_rng(6)
    t = data.evaluation_images()["camera"][:96, :96]
    r = np.clip(t + rng.normal(0, 9, t.shape), 0, 255)
    assert metrics.psnr(r, t) == pytest.approx(peak_signal_noise_ratio(t, r, data_range=255), rel=1e-12)
    hole = data.block_mask(t.shape, 16, 0.15, 0)
    assert metrics.psnr(r, t, hole) == pytest.approx(
        peak_signal_noise_ratio(t[hole], r[hole], data_range=255), rel=1e-12)


def test_baselines_ignore_the_hole_fill_value():
    """Harmonic and biharmonic see only the known pixels, so the comparison with TV gives every
    method the same information. (The *unconverged* TV iterate does depend on the fill, through
    its warm start; the TV minimum does not.)"""
    from tvinpaint import baselines, data
    t = data.evaluation_images()["camera"][:80, :80]
    hole = data.block_mask(t.shape, 16, 0.15, 0)
    for fn in (baselines.harmonic_inpaint, baselines.biharmonic_inpaint):
        a = fn(data.damage(t, hole, 255.0), ~hole)
        b = fn(data.damage(t, hole, 0.0), ~hole)
        assert np.abs(a - b).max() < 1e-9, fn.__name__


def test_harmonic_baseline_matches_cvxpy_quadratic_counterpart():
    """harmonic_inpaint = argmin ||K u||^2 s.t. u = f on known, with the solver's own K."""
    from tvinpaint import baselines
    f, known = _small_problem(3)
    M, N = f.shape
    K = K_matrix(M, N)
    u = cp.Variable(M * N)
    kn = np.flatnonzero(known.ravel())
    cp.Problem(cp.Minimize(cp.sum_squares(K @ u)), [u[kn] == f.ravel()[kn]]).solve(solver="CLARABEL")
    assert np.abs(baselines.harmonic_inpaint(f, known).ravel() - u.value).max() < 1e-5
