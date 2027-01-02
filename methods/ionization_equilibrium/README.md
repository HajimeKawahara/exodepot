# Hydrogen ionization equilibrium

For local statistical equilibrium in pure hydrogen, impose charge
neutrality by setting the electron density equal to the proton density.
At fixed $n_e$, the bound-to-proton ratios $b_i=n_i/n_p$ follow from
a linear system. Find $z=\log(n_e/n_H)$ by bisecting
$z+\log(1+\sum_i b_i)=0$ on $[-80,0]$. JAX differentiates the implicit
equilibrium including the density dependence of collisions.

Enable JAX x64. Call `solve_statistical_equilibrium(n_h_cm3, rates)`
with `RateCoefficients` containing two matrices indexed by source and
destination and four vectors indexed by level. Field names give cgs units.
Check `converged` before reading densities. Use `relaxation_time_s` for
the slowest local kinetic mode including charge feedback.

Radiative rates are prescribed. Supply at least one photoionization
channel and a nonsingular bound system throughout the bracket. Additional
electron donors, advection and self-consistent radiation require new
equations. The tests include synthetic Saha–Boltzmann balance.

Adapted with its tests from the MIT-licensed exojax-escape
[hydrogen NLTE solver](https://github.com/HajimeKawahara/exojax-escape/blob/dee807a78d22eb4cf6b4f583747ae4adb3c4a717/src/escape/hydrogen_nlte.py).

Run the [example tests](test_ionization.py) from the repository root with JAX, NumPy and pytest.

```sh
JAX_PLATFORMS=cpu python -m pytest -q methods/ionization_equilibrium/test_ionization.py
```

[Scoped MCEG record](../../mceg/contracts/ionization_equilibrium.yaml)
