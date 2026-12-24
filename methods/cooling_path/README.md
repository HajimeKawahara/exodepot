# Cooling time and distance along a steady flow

How far does a radiating flow travel while losing a given amount
of energy? For example, a short postshock thermal layer can be
tested against an available flow length.

Supply `cooling_steps(energy, loss, speed)` with decreasing specific
energy (erg/g), positive net cooling (erg/g/s) and speed (cm/s).
Include enthalpy and any changing kinetic, potential and internal
energy terms in a consistent total energy convention. The function
returns the time in s and distance in cm per interval. Sum along
the last axis to get totals. Leading axes can index trajectories.
Repeated energies contribute zero. Nonpositive loss at an endpoint
gives infinite time and length for that interval.

The integrals are exact for linear loss and speed as functions of
specific energy within each interval. The time uses the reciprocal
logarithmic mean of the losses. The distance uses the first moment
of that reciprocal. Refine across steep variation and test for
unresolved changes of sign. These are prescribed paths. Determine
the flow states and whether local equilibrium applies separately.

This original NumPy calculation uses the repository license.
Run `python -m pytest methods/cooling_path` for synthetic limits,
independent Gauss quadrature, a wide dynamic range and stalled paths.
