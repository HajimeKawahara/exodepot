"""Stationary hydrogen fractions with prescribed transport between cells."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from methods.ionization_equilibrium.ionization import (
    RateCoefficients,
    _bound_system,
    solve_statistical_equilibrium,
)


class Balance(NamedTuple):
    bound: np.ndarray
    local: np.ndarray
    residual: float
    correction: float
    iterations: int


def _cell(x, density, rates):
    proton = 1.0 - jnp.sum(x)
    matrix, source, transition, loss = _bound_system(density * proton, rates)
    rhs = proton * source - matrix @ x
    scale = proton * source + transition.T @ x + x * loss
    return rhs, scale


_local = jax.jit(jax.vmap(solve_statistical_equilibrium))
_values = jax.jit(jax.vmap(_cell))
_jacobian = jax.jit(jax.vmap(jax.jacfwd(lambda x, n, r: _cell(x, n, r)[0])))


def balance(n_h_cm3, rates: RateCoefficients, exchange_s, *, tol=1e-9, maxiter=12):
    """Couple pure H cells at fixed rates and density. All returned populations are fractions.

    Put receiving cells on rows. The off-diagonal entry (i,j) is the
    incoming rate of nuclei from j divided by nuclei in i, in s^-1.
    The diagonal makes each row sum to zero. Every rate array has
    a leading cell axis. Use JAX x64 and strictly positive local solutions.
    """
    if not jax.config.x64_enabled:
        raise ValueError("Enable JAX x64.")
    if not 0 < tol < 1 or not isinstance(maxiter, int) or maxiter < 0:
        raise ValueError("Check tolerance and iteration count.")
    if any(np.iscomplexobj(a) for a in (n_h_cm3, exchange_s, *rates)):
        raise ValueError("Use real inputs.")
    n, q = (np.asarray(v, float) for v in (n_h_cm3, exchange_s))
    c = n.size
    if n.shape != (c,) or not c or not np.isfinite(n).all() or np.any(n <= 0):
        raise ValueError("Expected a positive vector of nuclear densities.")
    if (q.shape != (c, c) or not np.isfinite(q).all()
            or np.any(q[~np.eye(c, dtype=bool)] < 0)
            or np.any(abs(q.sum(1)) > 1e-11 * np.max(abs(q), axis=1))):
        raise ValueError("Expected a transport generator with zero row sums.")
    rates = RateCoefficients(*(np.asarray(r, float) for r in rates))
    if any(r.ndim < 1 or len(r) != c for r in rates):
        raise ValueError("Each rate array needs a leading cell axis.")
    ref = _local(n, rates)
    local = np.asarray(ref.bound_cm3) / n[:, None]
    if not (np.all(ref.valid & ref.converged) and np.all(local > 0) and np.all(local.sum(1) < 1)):
        raise ArithmeticError("Require positive local equilibria including protons.")
    levels = local.shape[1]
    transport = np.kron(q, np.eye(levels))
    x = local.copy()
    for it in range(maxiter + 1):
        net, scale = _values(x, n, rates)
        rhs = np.asarray(net) + q @ x
        gross = np.asarray(scale) + abs(q) @ x
        if not np.all(gross > 0):
            raise ArithmeticError("Undefined relative rate residual.")
        err = float(np.max(abs(rhs) / gross))
        jac = transport.copy()
        view = jac.reshape(c, levels, c, levels)
        idx = np.arange(c)
        view[idx, :, idx, :] += np.asarray(_jacobian(x, n, rates))
        dx = np.linalg.solve(jac, -rhs.ravel()).reshape(x.shape)
        size = max(np.max(abs(dx) / x), np.max(abs(dx.sum(1)) / (1.0 - x.sum(1))))
        if np.isfinite(size) and max(size, err) <= tol:
            return Balance(x, local, err, float(size), it)
        if not np.isfinite(size + err):
            raise ArithmeticError("Nonfinite step.")
        if size == 0:
            raise ArithmeticError("Residual stalled above tolerance.")
        x += min(1.0, 0.8 / size) * dx
        if np.any(x <= 0) or np.any(x.sum(1) >= 1):
            raise ArithmeticError("Population left the positive domain.")
    raise ArithmeticError("Stationary transport did not converge.")
