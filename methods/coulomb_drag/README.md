# Coulomb drag and loss of a steady drift solution

Can Coulomb friction transfer a prescribed force between two Maxwellian
ion populations at one temperature? The dimensionless Chandrasekhar
function increases up to `MAX_DRAG`, then decreases. The inverse here
returns the smaller speed. Its positive slope supplies a restoring force
for a fixed load away from the turning point. A load above the maximum
returns NaN. A missing solution can signal other forces or ion decoupling.

```python
from coulomb import drag, drift, MAX_DRAG

x = drift(0.02)
assert abs(drag(x) - 0.02) < 1e-14
```

See [Votruba et al. (2007), equations 8–12](https://arxiv.org/pdf/0709.4562#page=3).
Divide the relative speed by √(2 k T / μ), with reduced mass μ. In Gaussian
cgs divide the magnitude of force per volume by
4π n₁ n₂ (Z₁ Z₂ e²)² ln Λ / (k T). Choose the densities, charges and
Coulomb logarithm for the application. The inversion assumes positive
normalization and a load independent of speed. It does not include neutral
drag, magnetization, feedback on line forces or time evolution.

The implementation uses G(x) = P(3/2, x²)/(2x²) with a series at the origin.
The integral of u² exp(−x²u²) over [0,1] is proportional to G(x)/x and
decreases with x. This gives a narrow bisection bracket even at tiny loads.
The inverse is ill-conditioned close to the peak. Use NumPy and SciPy
with float64. Run `python -m pytest -q test_coulomb.py` to check quadrature,
inversion and the turnover.
