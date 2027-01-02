# Maxwellian rates for ExoGibbs statistical equilibrium

Start with [`rate_coefficient`](maxwell.py) as a NumPy preprocessing
example. Supply incident kinetic energy, cross section and reduced mass.
Keep data parsing, energy origins and threshold choices with the caller.
Multiply by collider density to obtain rates per particle.

The [finite-band tests](test_maxwell.py) and [O I quadrature](uses/oxygen.md)
check the integration of linear Eσ. Published coefficients can differ
appreciably at low temperature. Use the source rates where available.

For a differentiable version, first compare both values and temperature
derivatives to the analytic constant cross section on a finite interval.
Include narrow bins and resolve thresholds before testing an atom.
