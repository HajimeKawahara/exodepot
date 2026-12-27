# Hydrogen level populations with material exchange

Does transport between cells change the ionization or excitation implied
by local statistical equilibrium? Solve the steady pure hydrogen rate
equations for a small grid with prescribed flow and radiation. Compare
the bound fractions with and without exchange at identical densities.

Use `balance(n_h_cm3, rates, exchange_s)` in [advection.py](advection.py).
Enable JAX x64. Each array in the sibling
[RateCoefficients](../ionization_equilibrium/) has a leading cell axis.
Off-diagonal entry Q[i,j] is nuclei arriving per second from j divided by
the number of nuclei in receiving cell i. Set Q[i,i] to the negative sum
of those entries. Thus a spatially uniform fraction has zero transport.
This row check alone does not enforce a closed mass budget. For a closed
system also verify that the vector of nuclear inventories times Q vanishes.

For each bound fraction x add Qx to the local rate per nucleus. Eliminate
the proton and electron fractions by charge neutrality and particle
conservation. Starting from local equilibrium, solve the dense coupled
Newton system with analytic transport blocks and JAX derivatives of
the local rates. Limit steps to retain positive fractions. Check the
largest relative step including protons and the balance residual relative
to the sum of unsigned rates. `bound` and `local` have shape (cell, level).

Assume positive local equilibria, no other electron donors, and identical
transport for each state. The code does not advance gas dynamics or update
radiation, temperatures or rate coefficients. Strong mixing can require
continuation. No global convergence or uniqueness claim is made. The
solver uses NumPy on the host. Dense storage scales quadratically with
the total number of bound populations.

The examples in [test_advection.py](test_advection.py) cover a quadratic
limit, a directed cycle with prescribed populations, cell order and
invalid input. Run from the repository root with NumPy, JAX and pytest.

```sh
JAX_PLATFORMS=cpu python -m pytest -q methods/advected_hydrogen
```

This extension uses the local equations of the sibling ionization solver.
If its internal API changes, check the bound matrix orientation and
the electron factor in the recombination term before adapting the call.
See the [scoped record](../../mceg/contracts/advected_hydrogen.yaml).
