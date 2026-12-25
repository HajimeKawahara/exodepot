"""Independent Gibbs, rate balance and analytic checks of the LTE limit."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from exogibbs.api import ChemicalSetup
from exogibbs.api.equilibrium import EquilibriumOptions, equilibrium

from methods.differentiable_gth.gth import populations
from methods.lte_gibbs_gth.levels import split_levels


@pytest.fixture(autouse=True)
def double_precision():
    with jax.enable_x64():
        yield


def fractions(setup, t):
    result, diagnostics = equilibrium(
        setup,
        T=t,
        P=1.0,
        b=setup.element_vector_reference,
        options=EquilibriumOptions(epsilon_crit=1e-13),
        return_diagnostics=True,
    )
    return jnp.where(diagnostics["converged"], result.x, jnp.nan)


def test_three_levels_compete_with_a_dimer():
    # At standard pressure x_A2 = exp(6000/T) x_A**2 and x_A + x_A2 = 1.
    gas = ChemicalSetup(
        formula_matrix=jnp.array([[2.0, 1.0]]),
        hvector_func=lambda t: jnp.array([0.0, 3000.0 / t]),
        species=("A2", "A"),
        element_vector_reference=jnp.ones(1),
    )
    levels = split_levels(gas, "A", [0.0, 1000.0, 3000.0], [1.0, 2.0, 3.0])

    def compare(t):
        x = fractions(gas, t)
        y = fractions(levels, t)
        # Downward rates 1 and 4 per second. Only adjacent levels communicate.
        rates = jnp.array(
            [
                [0.0, 2 * jnp.exp(-1000 / t), 0.0],
                [1.0, 0.0, 6 * jnp.exp(-2000 / t)],
                [0.0, 4.0, 0.0],
            ]
        )
        return x, y, populations(rates, x[1])

    t = 2000.0
    (x, y, kinetic), (dx, dy, dkinetic) = jax.jvp(compare, (t,), (1.0,))
    atom = 2 / (1 + np.sqrt(1 + 4 * np.exp(6000 / t)))
    datom = 6000 / t**2 * atom * (1 - atom) / (2 - atom)
    e = np.array([0.0, 1000.0, 3000.0])
    weights = [1.0, 2.0, 3.0] * np.exp(-e / t)
    z = weights.sum()
    p = weights / z
    expected = atom * p
    derivative = p * (datom + atom * (e - p @ e) / t**2)
    np.testing.assert_allclose(x, [1 - atom, atom], rtol=1e-12)
    np.testing.assert_allclose([y[0], y[1:].sum()], x, rtol=1e-12)
    np.testing.assert_allclose([dx[1], dy[1:].sum()], datom, rtol=1e-11)
    for value, slope in ((y[1:], dy[1:]), (kinetic, dkinetic)):
        np.testing.assert_allclose(value, expected, rtol=1e-12)
        np.testing.assert_allclose(slope, derivative, rtol=1e-11)

    # Omitting log Z from all levels preserves their ratios but counts
    # the internal partition function twice in the chemical equilibrium.
    def unnormalized(t):
        return jnp.array([0.0, 3000 / t, 4000 / t - np.log(2), 6000 / t - np.log(3)])

    wrong = fractions(replace(levels, hvector_func=unnormalized), t)[1:]
    np.testing.assert_allclose(wrong / wrong.sum(), p, rtol=1e-12)
    biased = 2 / (1 + np.sqrt(1 + 4 * np.exp(6000 / t) / z**2))
    np.testing.assert_allclose(wrong.sum(), biased, rtol=1e-12)


def test_curated_sodium_with_synthetic_excitation():
    curated = pytest.importorskip("exogibbs.presets.curated")
    gas = curated.chemsetup()
    k = gas.species.index("Na1")
    levels = split_levels(gas, "Na1", [0.0, 5000.0], [1.0, 2.0])

    def compare(t):
        original = fractions(gas, t)
        resolved = fractions(levels, t)
        x = original[k]
        y = resolved[k : k + 2]
        q = jnp.exp(-5000 / t)

        def kinetic(photons):
            # Unit downward collision rate and spontaneous decay rate.
            up = 2 * (q + photons)
            down = 2 + photons
            return populations(jnp.array([[0.0, up], [down, 0.0]]), x)

        reference = x * jnp.array([1.0, 2 * q]) / (1 + 2 * q)
        thermal = kinetic(1 / jnp.expm1(5000 / t))
        return (y, thermal, reference, kinetic(0.0)), (original, resolved)

    for t in (1800.0, 2500.0, 3500.0):
        value, slope, (original, resolved) = jax.jvp(
            compare, (t,), (1.0,), has_aux=True
        )
        merged = np.r_[resolved[:k], value[0].sum(), resolved[k + 2 :]]
        # A small absolute error can still matter for a trace species.
        np.testing.assert_allclose(
            merged, original, atol=1e-13, rtol=0, equal_nan=False
        )
        change = np.abs(merged - np.asarray(original))
        relative = change / np.where(original > 0, original, np.nan)
        worst = np.nanargmax(relative)
        print(
            f"{t:g} K after merging, max absolute change {change.max():.3g}, "
            f"max relative change {relative[worst]:.3g} for {gas.species[worst]}"
        )
        for gibbs, gth, reference, dark in (value, slope):
            assert np.isfinite(reference).all()
            np.testing.assert_allclose(gibbs, gth, rtol=1e-11)
            np.testing.assert_allclose(gibbs, reference, rtol=1e-11)
            np.testing.assert_allclose(gth, reference, rtol=1e-11)
            np.testing.assert_allclose(dark.sum(), reference.sum(), rtol=1e-11)
        # Spontaneous decay persists without incident radiation.
        dark = value[3]
        np.testing.assert_allclose(dark[1] / dark[0], np.exp(-5000 / t), rtol=1e-13)
        assert dark[1] < value[0][1]


def test_charge_order_and_large_energy_gap():
    gas = ChemicalSetup(
        formula_matrix=jnp.array([[1.0, 0.0], [1.0, -1.0]]),
        hvector_func=lambda t: jnp.stack([0.0 * t, 2.0 * t], axis=-1),
        species=("A+", "e-"),
        metadata={"relative_charge_convergence": True},
    )
    levels = split_levels(gas, "A+", [50.0, 1050.0], [1.0, 2.0])
    assert levels.species == ("A+[0]", "A+[1]", "e-")
    assert levels.metadata["relative_charge_convergence"]
    np.testing.assert_array_equal(levels.formula_matrix, [[1, 1, 0], [1, 1, -1]])
    # exp(-1000) underflows, but the chemical potential is finite.
    h = levels.hvector_func(jnp.array([1.0, 2.0]))
    np.testing.assert_allclose(h[:, 1], [1000.0, 500.0] - np.log(2.0))
    np.testing.assert_array_equal(h[:, 2], [2.0, 4.0])
    assert np.isnan(levels.hvector_func(-1.0)).all()
    for energy, weight in [
        ([], []),
        ([0.0], [0.0]),
        ([0.0, 1.0], [1.0]),
        ([np.inf], [2.0]),
    ]:
        with pytest.raises(ValueError):
            split_levels(gas, "A+", energy, weight)
