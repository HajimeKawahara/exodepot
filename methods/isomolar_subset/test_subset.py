import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exogibbs.api.chemistry import ChemicalSetup
from exogibbs.api.equilibrium import equilibrium
from subset import isomolar_subset

jax.config.update("jax_enable_x64", True)


def gas():
    def h(t):
        return jnp.array([2., 0., -jnp.log(t / 500.), 0., 0.])

    return ChemicalSetup(jnp.array([[0., 2., 1., 0., 1.],
                                    [1., 0., 0., 0., 0.],
                                    [0., 0., 1., 2., 0.]]),
                         h, elements=("A", "X", "B"),
                         species=("X", "A2", "AB", "B2", "A"))


def test_equal_atoms():
    # X and A are frozen. Among active species, A2 + B2 <-> 2 AB.
    sub = isomolar_subset(gas(), ("B2", "A2", "AB"))
    assert sub.elements == ("A", "B")
    assert sub.species == ("B2", "A2", "AB")
    solve = jax.jit(lambda t, p, b: equilibrium(
        sub, t, p, b, return_diagnostics=True))
    for total in (.4, .9):
        x = jnp.array([.15, .15, .70]) * total
        b = sub.formula_matrix @ x
        for t in (500., 1200., 2000.):
            expected = np.array([1., 1., t / 500.]) * total / (2. + t / 500.)
            for pressure in (.01, 1., 10.):
                solution, info = solve(t, pressure, b)
                assert info["converged"]
                np.testing.assert_allclose(solution.n, expected, atol=2.e-10, rtol=0.)
                np.testing.assert_allclose(sub.formula_matrix @ solution.n, b, atol=2.e-10, rtol=0.)


def test_variable_molecule_count():
    with pytest.raises(ValueError, match="molecules"):
        isomolar_subset(gas(), ("A", "A2"))


@pytest.mark.parametrize("species", [(), ("A2", "A2"), ("A2", "unknown"), ("A2", "B2")])
def test_invalid_subset(species):
    with pytest.raises(ValueError):
        isomolar_subset(gas(), species)


def test_charged():
    from dataclasses import replace

    source = replace(gas(), elements=("A", "X", "e-"))
    with pytest.raises(ValueError, match="neutral"):
        isomolar_subset(source, ("A2", "AB", "B2"))
