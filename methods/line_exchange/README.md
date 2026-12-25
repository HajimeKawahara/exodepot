# Line gain and loss inside a ray segment

How can a bright line hide substantial absorption? Compare the intensity
along each ray with the line source function. This diagnostic resolves
both signs of the line term in the transfer equation, even when the
difference changes sign inside one grid cell.

```python
from methods.line_exchange.exchange import line_changes

gain, loss = line_changes(4., 1., 3., 2., 0.5)
assert gain > 0 and loss > 0
```

The inputs are the incoming intensity, the total source function, the
line source function, total optical depth and line optical depth. Use
consistent intensity units and constant coefficients along the segment.
Require finite intensities and 0 ≤ line depth ≤ total depth. Use floating
point inputs and enable JAX double precision for small differences.

At optical depth t from the entrance the intensity is
I(t) = S + (I₀ − S) exp(−t). The gain is the integral of the positive
part of S_line − I(t) against line optical depth. Loss uses its negative
part. Split at the unique crossing if present, then use the path averages
in [spherical shell transfer](../spherical_shell_transfer). Each result
has intensity units. For multiple layers, add the local contributions
using the actual entrance intensity of each layer. Include the other
opacity terms to close the total intensity balance.

This original JAX diagnostic measures local exchange. The same photon can
contribute repeatedly. Neither term alone gives an escape probability or
identifies the microscopic cause of a spectral feature. Derivatives at
sign boundaries need separate treatment.

Run the quadrature, subdivision and limiting tests from the repository root
in the [shell transfer environment](../spherical_shell_transfer/README.md#reproduce-the-blue-ray).

```sh
python -m pytest -q methods/line_exchange/test_exchange.py
```

[Scoped MCEG record](../../mceg/contracts/line_exchange.yaml)
