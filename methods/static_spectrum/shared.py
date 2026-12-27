"""Gaussian errors from a spectrum shared by several exposures."""

import numpy as np
from scipy.linalg import cholesky, solve_triangular


class SharedSpectrum:
    """Covariance I (x) E + w w.T (x) H in exposure-major order.

    E is the per-exposure noise covariance (identity if omitted). H is
    the covariance of one latent spectrum. Both use wavelength axes.
    """

    def __init__(self, weights, shared, noise=None):
        w = np.asarray(weights, float)
        h = np.asarray(shared, float)
        if w.ndim != 1 or not np.isfinite(w).all() or not (w @ w > 0):
            raise ValueError("Need a finite nonzero exposure vector")
        if h.ndim != 2 or h.shape[0] != h.shape[1] or not h.size:
            raise ValueError("Expected a square shared covariance")
        if not np.allclose(h, h.T) or not np.isfinite(h).all():
            raise ValueError("Expected a finite symmetric shared covariance")
        self.u = w / np.linalg.norm(w)
        self.n = len(h)
        e = np.eye(self.n) if noise is None else np.asarray(noise, float)
        if e.shape != h.shape or not np.allclose(e, e.T):
            raise ValueError("Incompatible noise covariance")
        self.logdet = 0.

        def root(cov, count):
            lower = cholesky(cov, lower=True)
            self.logdet += 2 * count * np.log(lower.diagonal()).sum()
            return solve_triangular(lower, np.eye(len(lower)), lower=True)

        self.shared_root = root(e + (w @ w) * h, 1)
        self.noise_root = None if noise is None else root(e, len(w) - 1)
        self.shared_precision = self.shared_root.T @ self.shared_root
        self.noise_precision = None if noise is None else self.noise_root.T @ self.noise_root

    def apply(self, x, *, whiten=False):
        """Apply precision or a whitening factor to (exposure, wavelength, ...)."""
        x = np.asarray(x, float)
        if x.shape[:2] != (len(self.u), self.n):
            raise ValueError("Expected exposure and wavelength first")
        cols = x.reshape(len(self.u), self.n, -1)
        common = (self.u @ cols.reshape(len(self.u), -1)).reshape(self.n, -1)
        a, b = ((self.shared_root, self.noise_root) if whiten else
                (self.shared_precision, self.noise_precision))
        u = self.u[:, None, None]
        if b is None:
            return (cols + u * (a @ common - common)).reshape(x.shape)
        return (b @ (cols - u * common) + u * (a @ common)).reshape(x.shape)
