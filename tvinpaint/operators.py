"""Discrete operators on an M x N grid, ported unchanged from the notebooks.

`gradient` is the forward-difference operator K (zero in the last row/column),
`divergence` is -K^T (backward differences), so <grad u, p> = -<u, div p>.
"""
import numpy as np


def gradient(img):
    """Forward finite differences along each axis; zero outside domain boundary."""
    gy = np.zeros_like(img)
    gx = np.zeros_like(img)
    gy[:-1, :] = np.diff(img, axis=0)
    gx[:, :-1] = np.diff(img, axis=1)
    return np.stack([gy, gx])


def divergence(grad):
    """Backward finite differences, the negative adjoint of `gradient`.

    Written with accumulations so that 1-pixel-wide grids work; for >= 2 rows/columns the result
    is bit-identical to the notebook expression (dy[0] = gy[0], dy[i] = gy[i] - gy[i-1],
    dy[-1] = -gy[-2]). The last row of gy and last column of gx are ignored, as K^T requires.
    """
    gy, gx = grad[0], grad[1]
    dy = np.zeros_like(gy)
    dx = np.zeros_like(gx)
    dy[:-1, :] += gy[:-1, :]
    dy[1:, :] -= gy[:-1, :]
    dx[:, :-1] += gx[:, :-1]
    dx[:, 1:] -= gx[:, :-1]
    return dy + dx


def neighbor_sum(u):
    """Sum of 4-connected neighbours; zero contribution outside the domain."""
    ns = np.zeros_like(u)
    ns[:-1, :] += u[1:, :]
    ns[1:, :] += u[:-1, :]
    ns[:, :-1] += u[:, 1:]
    ns[:, 1:] += u[:, :-1]
    return ns


def neighbour_counts(shape):
    """Number of 4-connected neighbours per pixel (4 interior, 3 edge, 2 corner)."""
    n_nbr = np.full(shape, 4.0)
    n_nbr[0, :] -= 1
    n_nbr[-1, :] -= 1
    n_nbr[:, 0] -= 1
    n_nbr[:, -1] -= 1
    return n_nbr


def neumann_laplacian(shape):
    """Sparse L = -div(grad) = k_ij u_ij - sum of 4-neighbours, the same operator as in the solver."""
    from scipy import sparse

    M, N = shape
    idx = np.arange(M * N).reshape(shape)
    rows, cols = [], []
    for a, b in ((idx[:-1, :], idx[1:, :]), (idx[:, :-1], idx[:, 1:])):
        rows += [a.ravel(), b.ravel()]
        cols += [b.ravel(), a.ravel()]
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    A = sparse.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(M * N, M * N))
    D = sparse.diags(neighbour_counts(shape).ravel())
    return (D - A).tocsr()


def red_black_masks(shape):
    """Checkerboard masks: red is (i+j) even, black is (i+j) odd."""
    mask_red = np.zeros(shape, dtype=bool)
    mask_red[0::2, 0::2] = True
    mask_red[1::2, 1::2] = True
    return mask_red, ~mask_red


def tv_energy(u):
    """Sum the spatial gradient norm at each pixel, jointly over RGB if present."""
    g = gradient(u)
    axes = (0, 3) if u.ndim == 3 else 0
    return float(np.sqrt(np.sum(g ** 2, axis=axes)).sum())
