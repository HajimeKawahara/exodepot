# A weak line against a bright background

A small optical depth change can disappear when added to a large depth,
or when subtracting two emergent intensities. Carry the difference
through a uniform segment at finite contrast. Return the reference
outgoing intensity and path mean, followed by their two increments.
Use the outgoing terms as the incoming values of the next segment.

Pass reference intensity, change, optical depth, change, integrated
emissivity and change. Both emissivities include path length. Both
depths must be finite and nonnegative. Use binary64, the same depth
convention and consistent intensity units for both states.

For depth t use E = exp(-t), B = (1-E)/t and G = (1-B)/t. Incident
intensity I and integrated emissivity j give exit EI + Bj and mean
BI + Gj. Evaluate changes with expm1 and divided differences using the
larger depth in the denominator. Near zero use series recurrences for
the changes. No small-signal linearization is required.

The result can still lose relative precision for cancellations within
the physical change itself. Keep depth increments as separate inputs.
The method does not resolve negative opacities, angular integration,
line profiles or the material response. `line_exchange` separates the
two signs of a line in a single solution. This method compares two
solutions with different total opacities.

Derived from tests of overlapping lines in optically thick gas. MIT license.
Run `python -m pytest -q methods/differential_transfer` from the depot
root with NumPy, Numba and pytest to check decimal references and splitting.
