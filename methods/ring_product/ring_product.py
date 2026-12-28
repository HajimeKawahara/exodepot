"""A common longitude curve with a separate signed amplitude on each ring."""

import numpy as np


class RingProduct:
    """Zero-mean field on equal-area pixels with known latitude ring labels."""

    def __init__(self, labels, basis):
        labels, basis = np.asarray(labels), np.asarray(basis, dtype=float)
        if (labels.ndim != 1 or basis.ndim != 2 or len(labels) != len(basis)
                or not labels.size or not basis.shape[1] or not np.isfinite(basis).all()):
            raise ValueError("Expected one label and a nonempty finite basis row per pixel")
        _, index = np.unique(labels, return_inverse=True)
        self.ring = r = np.eye(index.max()+1)[index]
        self.offset = r[:, 1:] - r[:, 1:].mean(0)
        self.basis = basis - r @ ((r.T @ basis) / r.sum(0)[:, None])

    def start(self, field, curve):
        """Project a field onto the family with a specified initial curve."""
        curve = np.asarray(curve, dtype=float)
        if curve.shape != (self.basis.shape[1],) or not curve[0]:
            raise ValueError("Use a nonzero first coefficient to fix the scale")
        beta = curve/curve[0]
        design = np.c_[self.offset, self.ring * (self.basis @ beta)[:, None]]
        linear, _, rank, _ = np.linalg.lstsq(design, field, rcond=None)
        if rank < design.shape[1]:
            raise ValueError("Initial curve is constant on a sampled ring")
        return np.r_[linear, beta[1:]]

    def evaluate(self, x):
        """Return the field and Jacobian in offset, amplitude, curve order."""
        n = self.ring.shape[1]
        h, g, b = np.split(x, [n-1, 2*n-1])
        curve = self.basis @ np.r_[1., b]
        amp = self.ring @ g
        field = self.offset @ h + amp*curve
        jac = np.c_[self.offset, self.ring*curve[:, None], self.basis[:, 1:]*amp[:, None]]
        return field, jac
