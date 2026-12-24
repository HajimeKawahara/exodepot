"""Linear Gaussian conditioning on exact compressions of the same spectrum."""

import numpy as np
from scipy.linalg import solve_triangular


class Conditional:
    """Condition selected native rows on all bin means, including across gaps."""

    def __init__(self, covariance, bins, mask=None, *, rtol=1e-12):
        c = np.asarray(covariance, float)
        b = np.array(bins, dtype=float, copy=True)
        if c.ndim != 2 or not c.size or c.shape[0] != c.shape[1]:
            raise ValueError("expected a square native covariance")
        if not np.isfinite(c).all() or not np.allclose(c, c.T, rtol=1e-12, atol=0):
            raise ValueError("expected a finite symmetric covariance")
        if b.ndim != 2 or b.shape[1] != len(c) or not np.isfinite(b).all():
            raise ValueError("expected finite bins of shape (means, pixels)")
        if not 0 < rtol < 1:
            raise ValueError("rtol must lie between zero and one")
        if mask is None:
            mask = np.ones(len(c), dtype=bool)
        mask = np.asarray(mask)
        if mask.shape != (len(c),) or mask.dtype != bool:
            raise ValueError("mask must be one boolean per native pixel")

        # In white coordinates the bin row space and its complement are
        # orthogonal. Work on covariance roots to avoid Schur cancellation.
        root = np.linalg.cholesky(c)
        u, s, vt = np.linalg.svd(b @ root, full_matrices=True)
        k = np.count_nonzero(s > rtol * s.max(initial=0))
        self.bins = b
        self.rows = np.flatnonzero(mask)
        self._left = u[:, :k]
        self._rtol = rtol
        self._gain = (root @ vt[:k].T / s[:k]) @ self._left.T
        self.gain = self._gain[mask]
        self.bin_rank = k

        free = vt[k:]
        selected = root[mask]
        residual = selected @ free.T
        self.cov = residual @ residual.T
        _, d, v = np.linalg.svd(residual, full_matrices=False)
        scale = np.linalg.svd(selected, compute_uv=False).max(initial=0)
        self.rank = np.count_nonzero(d > rtol * scale)
        basis = np.vstack((vt[:k], v[: self.rank] @ free))
        operators = solve_triangular(root.T, basis.T, lower=False).T
        self.bin_operator = operators[:k]
        self.T = operators[k:]  # Independent conditional contrasts on native inputs.

    def mean(self, model, observed_bins):
        """Return conditional native predictions in selected row order."""
        m, y = np.asarray(model, float), np.asarray(observed_bins, float)
        if m.shape != (self.bins.shape[1],) or y.shape != (len(self.bins),):
            raise ValueError("expected one native model and one vector of means")
        if not np.isfinite(m).all() or not np.isfinite(y).all():
            raise ValueError("model and observed means must be finite")
        error = y - self._left @ (self._left.T @ y)
        if np.linalg.norm(error) > self._rtol * np.linalg.norm(y):
            raise ValueError("inconsistent redundant bin measurements")
        return m[self.rows] + self.gain @ (y - self.bins @ m)

    def control(self, original, smooth):
        """Restore the original means to a smoothed native spectrum."""
        return np.asarray(smooth) + self._gain @ (self.bins @ np.subtract(original, smooth))

    def log_ratio(self, data, model, reference):
        """Return the bin and additional log likelihood ratios at fixed models."""
        y, m, ref = (np.asarray(a, float) for a in (data, model, reference))
        if any(
            a.shape != (self.bins.shape[1],) or not np.isfinite(a).all() for a in (y, m, ref)
        ):
            raise ValueError("expected three finite native spectra")
        r, r0 = y - m, y - ref
        return tuple(
            0.5 * (np.sum((op @ r0) ** 2) - np.sum((op @ r) ** 2))
            for op in (self.bin_operator, self.T)
        )
