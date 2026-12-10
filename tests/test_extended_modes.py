"""Numerical checks for optional solvers and mask-only diagnostics."""
import numpy as np
from PIL import Image
import pytest

from tvinpaint import pdr_inpaint
from tvinpaint.__main__ import main
from tvinpaint.metrics import masked_ssim, spatial_diagnostics
from tvinpaint.multigrid import Multigrid
from tvinpaint.operators import tv_energy


def test_noise_aware_two_pixel_analytic_solution():
    # For |v-u| + ((u-0)**2 + (v-10)**2)/2, the optimum is (1, 9).
    f = np.array([[0., 10.]])
    known = np.ones(f.shape, dtype=bool)
    result = pdr_inpaint(f, known, sigma=1, tau=1, noise_weight=1, iters=100)
    np.testing.assert_allclose(result.u, [[1., 9.]], atol=1e-8)


def test_colour_tv_matches_independent_convex_reference():
    cp = pytest.importorskip("cvxpy")
    f = np.array([[[0., 50., 20.], [120., 0., 30.]],
                  [[20., 80., 5.], [240., 240., 240.]]])
    known = np.array([[True, True], [True, False]])
    x = cp.Variable((4, 3))
    energy = cp.norm(cp.hstack([x[2] - x[0], x[1] - x[0]])) + cp.norm(x[3] - x[1]) + cp.norm(x[3] - x[2])
    problem = cp.Problem(cp.Minimize(energy), [x[:3] == f[known]])
    problem.solve(solver="CLARABEL")
    result = pdr_inpaint(f, known, iters=1000)
    np.testing.assert_array_equal(result.u[known], f[known])
    np.testing.assert_allclose(tv_energy(result.u), problem.value, atol=1e-6)


@pytest.mark.parametrize("shape", [(5, 7), (1, 19)])
def test_multigrid_has_feasible_inverse_and_reduces_residual(shape):
    grid = Multigrid(shape, mu=1.7)
    a = grid.level.matrix.toarray()
    eyes = np.eye(a.shape[0])
    inverse = np.column_stack([grid.solve(np.zeros(shape), e.reshape(shape), 1).ravel() for e in eyes])
    np.testing.assert_allclose(inverse, inverse.T, atol=1e-13)
    assert np.linalg.eigvalsh(inverse).min() > 0
    assert np.linalg.eigvalsh(np.linalg.inv(a) - inverse).min() > -1e-12
    b = np.arange(a.shape[0], dtype=float).reshape(shape)
    result = grid.solve(np.zeros_like(b), b, 5)
    assert np.linalg.norm(a @ result.ravel() - b.ravel()) < np.linalg.norm(b) / 100


def test_adaptive_multigrid_preserves_constraints_on_rgb():
    f = np.broadcast_to(np.array([20., 80., 150.]), (7, 9, 3)).copy()
    known = np.ones(f.shape[:2], dtype=bool)
    known[2:5, 3:6] = False
    f[~known] = 255
    result = pdr_inpaint(f, known, iters=450, multigrid=True, adaptive=True)
    steps = result.history["coupling_steps"]
    assert len(steps) == 6 and len(set(steps)) > 1
    assert all(0.25 <= step <= 4 for step in steps)
    np.testing.assert_array_equal(result.u[known], f[known])
    np.testing.assert_allclose(result.u[~known], np.broadcast_to([20, 80, 150], (9, 3)), atol=1e-4)


def test_colour_cli_writes_rgb_and_preserves_known_pixels(tmp_path):
    pixels = np.full((5, 7, 3), [20, 80, 150], dtype=np.uint8)
    mask = np.zeros(pixels.shape[:2], dtype=np.uint8)
    mask[2, 2:5] = 255
    pixels[mask == 255] = 255
    image_path, mask_path, out = (tmp_path / name for name in ("in.png", "mask.png", "out.png"))
    Image.fromarray(pixels).save(image_path)
    Image.fromarray(mask).save(mask_path)
    main(["--image", str(image_path), "--mask", str(mask_path), "--out", str(out), "--colour", "--iters", "5"])
    with Image.open(out) as image:
        assert image.mode == "RGB"
        np.testing.assert_array_equal(np.asarray(image)[mask == 0], pixels[mask == 0])


def test_masked_ssim_ignores_outside_and_spatial_metrics_detect_shift():
    truth = np.zeros((17, 17))
    truth[:, 7:] = 100
    hole = np.zeros(truth.shape, dtype=bool)
    hole[2:-2, 2:-2] = True
    outside = truth.copy()
    outside[~hole] = 255
    assert masked_ssim(outside, truth, hole) == pytest.approx(1)
    assert spatial_diagnostics(outside, truth, hole)["laplacian_rmse"] == 0
    assert spatial_diagnostics(truth, truth, hole)["edge_f1"] == 1
    shifted = np.roll(truth, 3, axis=1)
    assert spatial_diagnostics(shifted, truth, hole)["edge_f1"] == 0
    assert masked_ssim(shifted, truth, hole) < 1
