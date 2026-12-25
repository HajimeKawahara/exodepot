"""Kriging maps for multiple output columns with separate unknown constants."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_solve
from orthramp import factorize


class Kriging(NamedTuple):
    offset: jax.Array
    precision: jax.Array

    def weights(self, cross):
        """Return weights at prediction points, with training rows on the last axis."""
        return self.offset + jnp.asarray(cross) @ self.precision

    def leave_one_out(self):
        """Row i predicts training output i from the other training outputs."""
        p = self.precision
        return jnp.eye(len(p)) - p / jnp.diag(p)[:, None]


def ordinary(cholesky):
    """Prepare affine prediction weights for one fixed positive definite covariance.

    Input is its lower Cholesky factor in training order, including any
    independent training noise. Construct outside JIT and reuse the maps.
    """
    if not jax.config.x64_enabled:
        raise ValueError("Enable JAX x64 before building kriging maps")
    lower = jnp.asarray(cholesky)
    if jnp.iscomplexobj(lower):
        raise ValueError("Expected a real Cholesky factor")
    lower = lower.astype(jnp.float64)
    if lower.ndim != 2 or lower.shape[0] != lower.shape[1] or len(lower) < 2:
        raise ValueError("Expected a square factor with at least two observations")
    one = jnp.ones(len(lower))
    projector = factorize(one[:, None], cholesky=lower)
    a = projector.apply(jnp.eye(len(lower)))
    c = cho_solve((lower, True), one)
    return Kriging(c / c.sum(), a.T @ a)
