# Interpolate tabulated electron excitation rates

How can an upward rate coefficient vary by orders of magnitude across
a coarse temperature grid even for constant effective collision strength?
At fixed statistical weights, Maxwellian electron excitation obeys
$q(T) \propto \Upsilon(T) \exp(-\theta/T)/\sqrt T$, with
$\theta=(E_u-E_l)/k_B$ in K. Interpolate the natural log of the
reduced coefficient $q\sqrt T\exp(\theta/T)$ against log temperature.
This assumes a local power law for the effective collision strength.
Writing L for linear interpolation in log T, the implementation uses
$\log q(T)=L(\log q)+\theta[L(1/T)-1/T]$. The log square root terms
cancel. Subtracting the reciprocal temperatures first avoids losing
the original rate at large-gap knots.

```python
from methods.reduced_excitation.rates import excitation

q = excitation([1500, 3300], [1000, 5000], [2e-12, 3e-9], 9000)
```

Pass a single positive vector of **upward coefficients** in consistent
units, for example cm³/s, with an increasing grid in K. Keep the collider
density separate. For effective strengths supplied directly use the source
convention. Check [coverage](../collision_coverage) first. Unknown entries,
zeros, and extrapolation require a separate decision. Large gaps can cause
cancellation, underflow or overflow. No temperature grid refinement, atomic
data or uncertainty estimates are supplied.

This choice for tabulations such as [Barklem (2007), Table 4](https://arxiv.org/pdf/astro-ph/0609684#page=7)
precedes any [term splitting](../term_collision_rates). It is exact in
real arithmetic for power-law strengths. It cannot recover unresolved
resonances. Compare against a finer table or [Maxwellian
integration](../maxwellian_collision_rates) where available.

Developed for exojax-escape under the MIT license. The tests use synthetic
data with NumPy and pytest. Run from the repository root.

```sh
python -m pytest -q methods/reduced_excitation
```

[Scoped MCEG record](../../mceg/contracts/reduced_excitation.yaml)
