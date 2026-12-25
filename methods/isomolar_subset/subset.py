"""Select an ideal gas subsystem that conserves the number of molecules."""
from exogibbs.api.chemistry import ChemicalSetup
import jax.numpy as jnp
import numpy as np


def isomolar_subset(gas, species):
    """Build a gas setup for equilibrium with a fixed spectator population."""
    names = tuple(species)
    if not gas.species or not gas.elements or len(set(gas.species)) != len(gas.species):
        raise ValueError("expected a labeled gas setup with unique species")
    if not names or len(set(names)) != len(names):
        raise ValueError("select distinct species")
    idx = [gas.species.index(k) for k in names]
    matrix = np.asarray(gas.formula_matrix, dtype=float)
    if matrix.shape != (len(gas.elements), len(gas.species)):
        raise ValueError("formula matrix must be element by species")
    a = matrix[:, idx]
    rows = np.flatnonzero(np.any(a != 0., axis=1))
    if any(gas.elements[i] == "e-" for i in rows):
        raise ValueError("expected neutral gas species")
    a = a[rows]
    if not np.isfinite(a).all() or np.any(a < 0.) or np.max(abs(a), initial=0.) > 100:
        raise ValueError("use small neutral molecular formulas")
    if not np.array_equal(a, np.rint(a)) or not len(rows):
        raise ValueError("expected nonzero integer atom counts")
    if len(rows) >= len(names) or np.linalg.matrix_rank(a) != len(rows):
        raise ValueError("need independent elemental constraints and a free reaction")
    # Every reaction must annihilate the all-ones row as well as each element.
    if np.linalg.matrix_rank(np.vstack((a, np.ones(len(names))))) != len(rows):
        raise ValueError("a reaction changes the total number of molecules")
    pick = jnp.asarray(idx)

    def potentials(temperature):
        return jnp.take(gas.hvector_func(temperature), pick, axis=-1)

    return ChemicalSetup(formula_matrix=jnp.asarray(a), hvector_func=potentials,
                         species=names, elements=tuple(gas.elements[i] for i in rows))
