import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ionization import (
    RateCoefficients,
    solve_statistical_equilibrium,
    relaxation_time_s,
)


@pytest.fixture(autouse=True)
def double_precision():
    with jax.enable_x64():
        yield


def one_level(gamma=0.2, alpha=1e-12, ionization=0.0, three_body=0.0):
    return RateCoefficients(
        jnp.zeros((1, 1)),
        jnp.zeros((1, 1)),
        jnp.asarray([gamma]),
        jnp.asarray([alpha]),
        jnp.asarray([ionization]),
        jnp.asarray([three_body]),
    )


def thermal_rates(temperature=10000.0):
    """Synthetic rates with exact Saha/Boltzmann balance, not an atomic dataset."""
    electron_mass, planck, boltzmann, electron_volt = (
        9.1093837139e-28,
        6.62607015e-27,
        1.380649e-16,
        1.602176634e-12,
    )
    weights = np.array([2.0, 8.0, 18.0])
    binding = np.array([13.6, 3.4, 13.6 / 9]) * electron_volt
    saha = (
        weights
        / 2
        * (planck**2 / (2 * np.pi * electron_mass * boltzmann * temperature)) ** 1.5
    )
    saha *= np.exp(binding / (boltzmann * temperature))
    collisions = np.zeros((3, 3))
    for upper in range(1, 3):
        for lower in range(upper):
            collisions[upper, lower] = (1 + upper + lower) * 1e-8
            collisions[lower, upper] = (
                collisions[upper, lower] * saha[upper] / saha[lower]
            )
    gamma = np.array([0.2, 1.5, 4.0])
    ionization = np.array([1e-11, 2e-9, 3e-8])
    return RateCoefficients(
        jnp.zeros((3, 3)),
        jnp.asarray(collisions),
        jnp.asarray(gamma),
        jnp.asarray(saha * gamma),
        jnp.asarray(ionization),
        jnp.asarray(saha * ionization),
    ), saha


@pytest.mark.parametrize("density", [1e2, 1e8, 1e12, 1e18])
def test_one_level_photoionization_matches_analytic_quadratic(density):
    gamma, alpha = 0.2, 1e-12
    result = solve_statistical_equilibrium(density, one_level(gamma, alpha))
    x = 2 / (1 + np.sqrt(1 + 4 * alpha * density / gamma))
    assert result.converged and result.valid
    np.testing.assert_allclose(result.ionized_fraction, x, rtol=2e-14)
    np.testing.assert_allclose(
        result.bound_cm3[0], density * x**2 * density * alpha / gamma, rtol=4e-14
    )
    np.testing.assert_allclose(result.proton_cm3, result.electron_cm3, rtol=0, atol=0)
    assert result.conservation_error < 2e-14
    assert result.rate_residual_norm < 2e-14


def test_ionization_and_three_body_terms_match_independent_cubic_root():
    density, gamma, alpha, ionization, three_body = 4e11, 0.2, 1e-12, 3e-13, 1e-25
    result = solve_statistical_equilibrium(
        density, one_level(gamma, alpha, ionization, three_body)
    )
    roots = np.roots(
        [
            density**2 * three_body,
            density * (alpha + ionization),
            gamma - density * ionization,
            -gamma,
        ]
    )
    expected = [r.real for r in roots if abs(r.imag) < 1e-14 and 0 < r.real < 1]
    assert len(expected) == 1 and result.converged
    np.testing.assert_allclose(result.ionized_fraction, expected[0], rtol=2e-14)


@pytest.mark.parametrize("temperature", [6000.0, 10000.0, 14000.0])
@pytest.mark.parametrize("density", [1e8, 1e12, 1e16])
def test_multilevel_detailed_balance_recovers_saha_boltzmann(temperature, density):
    rates, saha = thermal_rates(temperature)
    result = solve_statistical_equilibrium(density, rates)
    x = 2 / (1 + np.sqrt(1 + 4 * density * saha.sum()))
    expected = density**2 * x**2 * saha
    assert result.converged
    assert np.all(np.asarray(result.bound_cm3) > 0)
    np.testing.assert_allclose(result.ionized_fraction, x, rtol=2e-10)
    np.testing.assert_allclose(result.bound_cm3, expected, rtol=2e-10)
    assert result.residual_norm < 1e-10
    assert result.rate_residual_norm < 1e-10


def test_implicit_jvp_vjp_match_independent_finite_differences():
    parameters = jnp.log(jnp.asarray([4e11, 0.2, 1e-12, 3e-13, 1e-25]))

    def outputs(values):
        density, gamma, alpha, ionization, three_body = jnp.exp(values)
        result = solve_statistical_equilibrium(
            density, one_level(gamma, alpha, ionization, three_body)
        )
        return jnp.log(jnp.concatenate((result.bound_cm3, result.proton_cm3[None])))

    jacobian = np.asarray(jax.jacfwd(outputs)(parameters))
    step = 1e-4
    finite_difference = np.column_stack(
        [
            (
                np.asarray(outputs(parameters.at[i].add(step)))
                - np.asarray(outputs(parameters.at[i].add(-step)))
            )
            / (2 * step)
            for i in range(len(parameters))
        ]
    )
    np.testing.assert_allclose(jacobian, finite_difference, rtol=2e-6, atol=2e-9)
    direction = jnp.asarray([0.3, -0.2, 0.1, -0.4, 0.25])
    _, tangent = jax.jvp(outputs, (parameters,), (direction,))
    np.testing.assert_allclose(tangent, jacobian @ direction, rtol=1e-12)
    weights = jnp.asarray([0.2, 0.8])
    gradient = jax.grad(lambda values: jnp.dot(weights, outputs(values)))(parameters)
    np.testing.assert_allclose(
        gradient, weights @ finite_difference, rtol=2e-6, atol=2e-9
    )


@pytest.mark.parametrize(
    "density,rates",
    [
        (0.0, one_level()),
        (-1.0, one_level()),
        (np.inf, one_level()),
        (1e12, one_level(gamma=-1.0)),
        (1e12, one_level(alpha=-1.0)),
        (1e12, one_level(gamma=np.nan)),
        (1e12, one_level(gamma=0.0, ionization=1e-12)),
        (1e12, one_level(gamma=0.0)),
        (1.0, one_level(gamma=1e-100, alpha=1.0)),
    ],
)
def test_invalid_or_unbracketed_models_are_explicitly_unsolved(density, rates):
    result = solve_statistical_equilibrium(density, rates)
    assert not result.valid and not result.converged
    assert np.isnan(result.bound_cm3).all()
    assert np.isnan(result.electron_cm3)


def test_finite_iteration_failure_is_not_returned_as_a_population():
    result = solve_statistical_equilibrium(1e12, one_level(), iterations=1)
    assert result.valid and not result.converged
    assert result.residual_norm > 1e-10
    assert np.isnan(result.bound_cm3).all()


@pytest.mark.parametrize("ionization,three_body", [(0.0, 0.0), (3e-13, 1e-25)])
def test_relaxation_time_includes_charge_feedback_in_every_kinetic_term(
    ionization, three_body
):
    density, gamma, alpha = 4e11, 0.2, 1e-12
    rates = one_level(gamma, alpha, ionization, three_body)
    result = solve_statistical_equilibrium(density, rates)
    electron, bound = float(result.electron_cm3), float(result.bound_cm3[0])
    decay_rate = gamma + 2 * alpha * electron + 3 * three_body * electron**2
    decay_rate += ionization * (electron - bound)
    assert decay_rate > 0
    timescale = relaxation_time_s(density, result.bound_cm3, rates)
    np.testing.assert_allclose(timescale, 1 / decay_rate, rtol=3e-14)


def test_relaxation_time_flags_unstable_and_nondecaying_modes():
    density = 1e12
    # With no photons or seed electrons this is an absorbing neutral state,
    # but collisional ionization makes its linearized electron perturbation grow.
    unstable = one_level(gamma=0.0, ionization=1e-12)
    assert np.isinf(relaxation_time_s(density, jnp.asarray([density]), unstable))
    no_reactions = one_level(gamma=0.0, alpha=0.0)
    assert np.isinf(relaxation_time_s(density, jnp.asarray([density]), no_reactions))
    assert np.isnan(relaxation_time_s(density, jnp.asarray([2 * density]), one_level()))
