"""Predict new Gaussian contrasts with a linear nuisance learned elsewhere."""
from typing import NamedTuple

import numpy as np


class Prediction(NamedTuple):
    gram: np.ndarray
    logdet: float
    mean: np.ndarray
    plugin: np.ndarray


def _check(x):
    x = np.asarray(x, float)
    if x.ndim != 2 or not len(x) or x.shape[0] != x.shape[1] or not np.isfinite(x).all():
        raise ValueError("A finite square Gram matrix is required.")
    tol = 128 * len(x) * np.finfo(float).eps * np.max(abs(x))
    if np.max(abs(x - x.T)) > tol:
        raise ValueError("Asymmetric Gram matrix.")
    g = (x + x.T) * 0.5
    if np.linalg.eigvalsh(g)[0] < -tol:
        raise ValueError("Indefinite Gram matrix.")
    return g


def predict(train, test, keep, scale=1.0):
    """Return predictive and plug-in quadratics for the test set.

    Each Gram is [A B].T @ [A B] after whitening. The first keep columns
    form A. The other columns B have independent N(0, scale**2) coefficients.
    The rows in train and test must be independent given the coefficients.
    """
    g, t = _check(train), _check(test)
    if g.shape != t.shape or not isinstance(keep, (int, np.integer)) or not 0 < keep < len(g):
        raise ValueError("Use the same columns and include at least one nuisance mode.")
    if np.ndim(scale) or not np.isfinite(scale) or scale < 0:
        raise ValueError("Use a finite nonnegative prior standard deviation.")
    k = keep
    # Parameterize the nuisance by its standard normal prior coordinate.
    pre = np.eye(len(g) - k) + scale**2 * g[k:, k:]
    mean = scale**2 * np.linalg.solve(pre, g[k:, :k])
    residual = np.vstack((np.eye(k), -mean))
    plugin = residual.T @ t @ residual
    cross = scale * (t[k:] @ residual)
    full = pre + scale**2 * t[k:, k:]
    gram = plugin - cross.T @ np.linalg.solve(full, cross)
    ld = np.linalg.slogdet(full)[1] - np.linalg.slogdet(pre)[1]
    return Prediction((gram + gram.T) / 2, float(ld), mean, (plugin + plugin.T) / 2)
