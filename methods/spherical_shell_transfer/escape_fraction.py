"""Reuse the shell sweep for a uniform unit sphere radiating into vacuum."""

import jax
import jax.numpy as jnp
import numpy as np

from spherical import spherical_shell_paths, spherical_shell_transfer


def escape_fraction(depths, order):
    """Evaluate the escaped fraction two ways for unit radius and emissivity."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    mu = (nodes + 1) / 2
    area = 2 * np.pi * mu * weights / 2
    paths = spherical_shell_paths(jnp.array([1.0, 0.0]), jnp.sqrt(1 - mu**2))
    dark = jnp.zeros((order, len(depths)))
    field = spherical_shell_transfer(
        paths,
        jnp.array([depths]),
        jnp.ones((1, len(depths))),
        dark,
        dark,
        jnp.asarray(area),
    )
    # Spherical symmetry cancels the same 4 pi in emission and escape.
    surface = area @ field.outgoing_right / (4 * np.pi / 3)
    balance = 1 - depths * field.mean_intensity[0]
    return np.asarray(surface), np.asarray(balance)


def check():
    """Compare projected luminosity and volume absorption to the analytic integral."""
    depths = np.array([0.0, 0.1, 1.0, 10.0, 100.0])
    t = depths[1:]
    exact = np.r_[1.0, 3 * (2 * t**2 - 1 + (1 + 2 * t) * np.exp(-2 * t)) / (8 * t**3)]
    with jax.enable_x64():
        for order in (4, 64):
            surface, balance = escape_fraction(depths, order)
            error = np.abs(surface - exact)
            print(f"{order} nodes, maximum absolute errors")
            print("surface", error.max(), "at depth", depths[error.argmax()])
            print("balance", np.max(np.abs(balance - exact)))
            print("surface vs balance", np.max(np.abs(surface - balance)))
    print("radial depth, escaped fraction, reference")
    print(np.column_stack((depths, surface, exact)))
    np.testing.assert_allclose(surface, exact, rtol=0, atol=1e-11)
    np.testing.assert_allclose(balance, exact, rtol=0, atol=1e-11)


if __name__ == "__main__":
    check()
