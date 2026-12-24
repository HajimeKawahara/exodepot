# Joule heating under current and force limits

Can stationary electric currents supply a given heating rate without
exceeding the available magnetic curl or accelerating the gas too much?
This local limit allows arbitrary orientation and electric field.

Use a quasi-neutral gas of one ion and electrons in the neutral rest
frame. Assume steady charge balance with linear pair friction, electric
and magnetic forces only. Ignore inertia and pressure forces on the
charges. For ion and electron velocities u and w, let a and d be their
respective drag coefficients against neutrals and p their mutual one.
The heating rate per unit volume is

    a |u|² + d |w|² + p |u − w|²
    = |a u + d w|² / (a + d) + (p + ad / (a + d)) |u − w|².

The first numerator is the squared total force density on neutrals.
Summing the charge equations equates this force to the Lorentz force
on the current. Thus the force magnitude is |b| times the component of
the relative speed perpendicular to the field. Here b is the signed
field times the positive charge density, divided by c in Gaussian units.
Saturate the current limit and use the largest allowed transverse slip.
The two velocities then follow from the total drag vector and their
difference. One electric field satisfies both equations.

```python
from ceiling import ceiling

power, transverse = ceiling(2., 2., 3., -2., 2., 3.)
# 18.25, 1.5
```

The inputs broadcast in NumPy. Supply a speed bound from the magnitude
of the current divided by the positive charge density. Supply a force
bound per volume. Use consistent units with representable intermediate
products. Spatial closure and induction can reduce the feasible work.
For minimum heating at fixed flow see `pedersen_floor`.

Original calculation under the repository license. Run
`python -m pytest -q test_ceiling.py` to compare with a nine-variable
linear solve for both charged velocities and the electric field.
