"""Symmetric Galerkin V-cycles for the PDR primal linear system."""
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

from .operators import neumann_laplacian


class _Level:
    def __init__(self, matrix, shape):
        self.matrix = matrix
        self.inverse_diagonal = (0.5 / matrix.diagonal())[:, None]
        if matrix.shape[0] <= 16:
            self.factor = cho_factor(matrix.toarray())
            self.coarse = None
            return

        rows, cols = np.indices(shape)
        coarse_shape = ((shape[0] + 1) // 2, (shape[1] + 1) // 2)
        groups = ((rows // 2) * coarse_shape[1] + cols // 2).ravel()
        self.prolong = sparse.csr_matrix(
            (np.ones(groups.size), (np.arange(groups.size), groups)),
            shape=(groups.size, np.prod(coarse_shape)),
        )
        self.restrict = self.prolong.T.tocsr()
        self.coarse = _Level((self.restrict @ matrix @ self.prolong).tocsr(), coarse_shape)

    def cycle(self, u, b):
        if self.coarse is None:
            return cho_solve(self.factor, b)
        u = u + self.inverse_diagonal * (b - self.matrix @ u)
        coarse_rhs = self.restrict @ (b - self.matrix @ u)
        u = u + self.prolong @ self.coarse.cycle(np.zeros_like(coarse_rhs), coarse_rhs)
        return u + self.inverse_diagonal * (b - self.matrix @ u)


class Multigrid:
    """Apply V-cycles with matched Jacobi smoothing and an exact coarsest solve."""

    def __init__(self, shape, mu):
        laplacian = neumann_laplacian(shape)
        matrix = sparse.eye(laplacian.shape[0], format="csr") + mu * laplacian
        self.level = _Level(matrix, shape)

    def solve(self, u, b, cycles):
        rhs = b.reshape(self.level.matrix.shape[0], -1)
        v = u.reshape(rhs.shape)
        for _ in range(cycles):
            v = self.level.cycle(v, rhs)
        return v.reshape(u.shape)
