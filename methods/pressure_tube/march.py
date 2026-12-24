"""March a smooth steady flow along a tube with a prescribed pressure law."""

import jax
import jax.numpy as jnp


def march(log_area, potential, log_density, speed, pressure_ratio, *,
          accelerating, max_jump=1.):
    """Return log density, speed and a validity flag. Use JAX float64.

    pressure_ratio(i, q) gives P/rho at node i and log density q.
    Start at a given state, optionally sonic. Each step needs a unique
    simple root in the specified log speed direction and bracket.
    """
    a, phi = jnp.asarray(log_area, float), jnp.asarray(potential, float)
    if a.ndim != 1 or phi.shape != a.shape or a.size < 2:
        raise ValueError("Expected two node vectors of the same length >= 2.")
    q, v = jnp.asarray(log_density, a.dtype), jnp.asarray(speed, a.dtype)
    sign = jnp.where(accelerating, 1., -1.)
    g = jnp.asarray(pressure_ratio(0, q), a.dtype)

    def step(state, data):
        q, v, g, ok = state
        i, da, dp = data

        def residual(h):
            jump = sign * h
            dq = -da - jump
            nxt = pressure_ratio(i, q + dq)
            return (.5 * v**2 * jnp.expm1(2 * jump) + dp
                    + (nxt - g) + .5 * (nxt + g) * dq)

        def solve(f, zero):
            def bisect(_, bounds):
                lo, hi = bounds
                mid = (lo + hi) * .5
                positive = f(mid) > 0.
                return jnp.where(positive, lo, mid), jnp.where(positive, mid, hi)

            lo, hi = jax.lax.fori_loop(0, 46, bisect, (zero, zero + max_jump))
            return (lo + hi) * .5

        h = jax.lax.custom_root(residual, jnp.zeros_like(q), solve,
                                lambda linear, b: b / linear(jnp.ones_like(q)))
        ok &= (residual(0.) <= 0.) & (residual(max_jump) >= 0.)
        ok &= abs(residual(h)) <= 1e-10 * (g + v**2 + abs(dp))
        q = q - da - sign * h
        v = v * jnp.exp(sign * h)
        g = jnp.asarray(pressure_ratio(i, q), a.dtype)
        ok &= (g > 0) & (v > 0) & jnp.isfinite(q + g + v)
        return (q, v, g, ok), (q, v)

    start = (v > 0) & (g > 0) & (max_jump > 0) & jnp.isfinite(a[0] + phi[0] + q + v + g)
    inputs = jnp.arange(1, a.size), jnp.diff(a), jnp.diff(phi)
    final, (qs, vs) = jax.lax.scan(step, (q, v, g, start), inputs)
    return jnp.append(q, qs), jnp.append(v, vs), final[-1]
