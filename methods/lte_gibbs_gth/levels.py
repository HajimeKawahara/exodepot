"""Resolve one ideal-gas species into levels at fixed thermochemistry."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np


def split_levels(setup, species, energy_k, weights):
    """Replace one named ExoGibbs gas species by its internal levels.

    Supply static vectors of E/k_B in K and positive statistical weights.
    The new columns occupy the original species position in input order.
    Build the setup once, then differentiate the gas solve in temperature.
    """
    energy = np.asarray(energy_k, dtype=float)
    g = np.asarray(weights, dtype=float)
    if energy.ndim != 1 or not energy.size or g.shape != energy.shape:
        raise ValueError("Level energies and weights must be matching nonempty vectors")
    if not np.isfinite(energy).all() or not np.isfinite(g).all() or np.any(g <= 0):
        raise ValueError("Supply finite level energies and matching positive weights")
    names = tuple(setup.species or ())
    if names.count(species) != 1:
        raise ValueError("Select one uniquely named gas species")
    k = names.index(species)
    labels = tuple(f"{species}[{i}]" for i in range(energy.size))
    if set(labels).intersection(names):
        raise ValueError("Level names collide with existing species")

    # Repeat the entire column, including any charge constraint.
    columns = np.insert(np.arange(len(names)), k, [k] * (energy.size - 1))
    excitation = energy - energy.min()
    log_g = np.log(g)

    def hvector(temperature):
        t = jnp.asarray(temperature)
        t = jnp.where(jnp.isfinite(t) & (t > 0), t, jnp.nan)
        h = setup.hvector_func(t)
        log_pi = jax.nn.log_softmax(log_g - excitation / t[..., None], axis=-1)
        levels = h[..., k : k + 1] - log_pi
        return jnp.concatenate((h[..., :k], levels, h[..., k + 1 :]), axis=-1)

    # Species-indexed provenance belongs to the original setup.
    charge = (setup.metadata or {}).get("relative_charge_convergence", False)
    resolved = replace(
        setup,
        formula_matrix=setup.formula_matrix[:, columns],
        hvector_func=hvector,
        species=names[:k] + labels + names[k + 1 :],
        metadata={"relative_charge_convergence": charge},
    )
    upper = getattr(setup, "temperature_validity_upper", None)
    if upper is not None:
        resolved = replace(
            resolved, temperature_validity_upper=tuple(upper[i] for i in columns)
        )
    return resolved
