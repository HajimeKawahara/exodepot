# Thermal emission through many gray clouds

For columns sharing temperature and gas opacity, factor the formal solution
into a matrix product. Supply **increments** of vertical optical depth ordered
from top down. Gas and source have shape (layer, frequency), gray extinction
has shape (column, layer). Use nonnegative depths, an isothermal source per
layer and pure absorption, with zero incident intensity at the bottom.
Use the same source for gas and cloud. No scattering or column-dependent
source functions are included.

```python
basis = gas_basis(pi_B, gas_dtau, mu, quadrature_weight)
flux = gray_weights(cloud_dtau, mu) @ basis
```

Use positive ray cosines and weights for integration over [0,1]. The source
is pi times the Planck intensity. Output is flux per column and frequency.
At each ray the layer sum of source times the decrease in transmission
telescopes into source jumps times boundary transmission. Include a zero
source outside each end of the stack. Total transmission factors into gas
and cloud transmissions. A common linear instrument response can therefore
be applied to the rows of the gas basis once, before multiplying.

This original JAX implementation uses the repository MIT license. Use float64.
Cancellation can spoil relative accuracy for optically thin columns or large
opposing source jumps. Compare to a layer recurrence using expm1 in that
regime. Run `JAX_PLATFORMS=cpu python -m pytest -q methods/gray_emission`
from the repository root for a direct bottom-up reference.
