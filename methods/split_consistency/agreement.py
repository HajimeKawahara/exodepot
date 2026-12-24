"""Check a common Gaussian coefficient vector across disjoint observations."""
from typing import NamedTuple

import numpy as np
from scipy.linalg import eigh


class Disagreement(NamedTuple):
    chi2: float
    dof: int
    pulls: np.ndarray
    fractions: np.ndarray
    directions: np.ndarray


def disagreement(normal_a, score_a, normal_b, score_b, *, rank_tol=1e-12, overlap=1e-6):
    """Return the extra chi-squared of a shared fit in mutually resolved modes.

    Each real score equals X.T @ y and its normal matrix equals X.T @ X
    after whitening and removing nuisance terms local to that sample.
    The two samples must be independent. No shared prior belongs here.
    """
    if not (0 <= rank_tol < 1 and 0 < overlap < .5):
        raise ValueError("Use relative cutoffs in [0, 1) and (0, .5).")
    data = [normal_a, score_a, normal_b, score_b]
    if any(np.iscomplexobj(x) for x in data):
        raise ValueError("Use real inputs.")
    a, x, b, y = [np.asarray(v, float) for v in data]
    if (x.ndim != 1 or not x.size or y.shape != x.shape
            or a.shape != (x.size, x.size) or b.shape != a.shape):
        raise ValueError("Check dimensions of the two normals and scores.")
    if not all(np.isfinite(v).all() for v in (a, x, b, y)):
        raise ValueError("Use finite inputs.")
    for m in (a, b):
        if np.max(abs(m - m.T)) > 1e-10 * np.max(abs(m)):
            raise ValueError("Normals must be symmetric.")
    a = (a + a.T) / 2
    b = (b + b.T) / 2
    for m in (a, b):
        if np.linalg.eigvalsh(m)[0] < -1e-10 * np.max(abs(m)):
            raise ValueError('Normals must be positive semidefinite.')
    w, v = eigh(a + b)
    active = w > rank_tol * w[-1]
    q = v[:, active] / np.sqrt(w[active])
    gram = q.T @ a @ q
    h, u = eigh((gram + gram.T) / 2)
    if np.any((h < -1e-7) | (h > 1 + 1e-7)):
        raise ValueError("Check positive semidefiniteness or increase rank_tol.")
    use = (h > overlap) & (h < 1 - overlap)
    p = h[use]
    basis = q @ u[:, use]
    z = ((1 - p) * (x @ basis) - p * (y @ basis)) / np.sqrt(p * (1 - p))
    return Disagreement(float(z @ z), len(z), z, p, basis)
