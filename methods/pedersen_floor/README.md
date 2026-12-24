# Minimum heating for steady cross-field drift

Can ionized and neutral gas avoid frictional heating by moving together?
Use `floor.py` with NumPy to bound the required dissipation locally in a
partially ionized gas. Examples include Pedersen drag in a rotating atmosphere.

Choose the field along the normal. Use an axisymmetric stationary frame,
no azimuthal electric field, negligible charged inertia and no other
azimuthal force on either charged species. Allow arbitrary meridional
forces. Take a single ion and electrons at charge neutrality. For linear
pair friction the three positive or zero rate coefficients are force
density divided by slip speed. Both neutral couplings must be positive.

Let `a,d,c` be the ion-neutral, electron-neutral and ion-electron rates,
`b` the magnetic argument and `A = [[a+c,-c],[-c,d+c]]`. Write `z` for
the two meridional charged speeds, `U` for the neutral speed and `y` for
azimuthal slips from the neutral flow. With `D = diag(1,-1)`, the two
azimuthal balances impose `A y = -b D z`. The dissipated power density is

    (z - U)^T A (z - U) + y^T A y.

Eliminate y, then minimize this quadratic at fixed U or fixed ion speed.
The two outputs multiply the corresponding squared speeds. Use the larger
applicable bound when both speeds are known. Adding the bounds would double
count the same dissipation. Global current closure and boundary conditions
can increase the required power. A transverse potential gradient, tilt,
external torque or inertia can invalidate the bounds. Supply rates valid
for the expected drift range. Extreme ratios may exceed floating precision.

Original algebra and implementation under the repository license.
Run `python -m pytest -q methods/pedersen_floor/test_floor.py` for synthetic
checks including a constrained linear solve in all five velocities.
