"""Baselines that use exactly the same corrupted input f and known-pixel set as the TV solver."""
import numpy as np
import scipy.sparse.linalg as spla

from .operators import neumann_laplacian


def damaged(f, known):
    """No restoration: the observation as given (hole left at its fill value)."""
    return f.copy()


def mean_fill(f, known):
    """Trivial constant fill with the mean of the known pixels."""
    out = f.copy()
    out[~known] = f[known].mean()
    return out


def harmonic_inpaint(f, known):
    """min sum |grad u|^2  s.t.  u = f on known, i.e. the quadratic (H1/Tikhonov-type) counterpart
    of the TV problem with the identical discrete gradient. Solved exactly: L_hh u_h = -L_hk f_k."""
    shape = f.shape
    L = neumann_laplacian(shape)
    h = np.flatnonzero(~known.ravel())
    k = np.flatnonzero(known.ravel())
    rhs = -(L[h][:, k] @ f.ravel()[k])
    uh = spla.spsolve(L[h][:, h].tocsc(), rhs)
    out = f.copy().ravel()
    out[h] = uh
    return out.reshape(shape)


def biharmonic_inpaint(f, known):
    """External reference implementation (scikit-image, Damelin & Hoang 2018). Different
    discretisation from the solver, so it is a reference baseline, not an exact counterpart."""
    from skimage.restoration import inpaint_biharmonic
    return inpaint_biharmonic(f, ~known)
