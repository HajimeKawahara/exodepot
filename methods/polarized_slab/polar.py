"""Stokes I loss through a homogeneous polarizing medium."""

import jax.numpy as jnp


def slab_loss(tau, eta, rho):
    """Fraction removed from an unpolarized incident beam.

    tau is the intensity depth. The last axes of eta and rho contain
    the integrated dichroism and anomalous dispersion in Q, U, V order.
    Use finite real inputs with tau >= norm(eta). Leading axes broadcast.
    """
    tau, eta, rho = [jnp.asarray(x) * 1.0 for x in (tau, eta, rho)]
    if eta.shape[-1:] != (3,) or rho.shape[-1:] != (3,):
        raise ValueError("eta and rho need final Q, U, V axes")
    a = jnp.sum(eta * eta, axis=-1)
    b = jnp.sum(rho * rho, axis=-1)
    c2 = jnp.sum(eta * rho, axis=-1) ** 2
    delta = a - b
    disc = delta**2 + 4 * c2
    small = disc < 0.01
    atten = jnp.exp(-tau)

    # Repeated eigenvalues need no division or square root in this series.
    d0 = jnp.where(small, delta, 0)
    c0 = jnp.where(small, c2, 0)
    prev, term = 1, jnp.where(small, a, 0)
    series = term / 2
    divisor = 2.0
    for n in range(2, 8):
        prev, term = term, d0 * term + c0 * prev
        divisor *= (2 * n - 1) * (2 * n)
        series = series + term / divisor

    # Use bounded exponentials and remove singular derivatives at zero.
    d = jnp.sqrt(jnp.where(small, 1, disc))
    u, v = (d + delta) / 2, (d - delta) / 2
    x = jnp.sqrt(jnp.where(u < 0.001, 0.001, u))
    y = jnp.sqrt(jnp.where(v < 0.001, 0.001, v))
    plus = jnp.where(
        u < 0.001, atten * u * (0.5 + u * (1 / 24 + u * (1 / 720 + u / 40320))),
        0.5 * jnp.exp(x - tau) * jnp.expm1(-x) ** 2,
    )
    minus = jnp.where(
        v < 0.001, atten * v * (0.5 - v * (1 / 24 - v * (1 / 720 - v / 40320))),
        2 * atten * jnp.sin(y / 2) ** 2,
    )
    correction = plus + 0.5 * ((a + b) / d - 1) * (plus + minus)
    return -jnp.expm1(-tau) - jnp.where(small, atten * series, correction)


def triplet_loss(pi, blue, red, mu):
    """Stokes I loss for a normal Zeeman triplet and viewing cosine mu.

    Each component depth is complex, with real absorption and imaginary
    dispersion in the same normalization. Each uses the unsplit strength.
    """
    pi, blue, red, mu = map(jnp.asarray, (pi, blue, red, mu))
    center = 0.5 * (1 - mu**2)
    pair = (blue + red) / 2
    tau = jnp.real(center * pi + (1 - center) * pair)
    q, v = jnp.broadcast_arrays(center * (pi - pair), mu * (red - blue) / 2)
    h = jnp.stack([q, jnp.zeros_like(q), v], axis=-1)
    return slab_loss(tau, h.real, h.imag)
