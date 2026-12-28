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

## Optically thin columns

For thin layers or large opposing source jumps, set `cloud_top=True` in
**both** calls. The two factorizations have the same shapes but their
rows and weights cannot be mixed. Keep the flag static under `jax.jit`.

Apply the [mixture of initial intervals](../source_rise/) to the decreasing
cloud transmission along each ray. If $C_i$ is the transmission above
layer $i$ and $c_i$ its vertical gray depth, give that layer weight
$C_i[-\mathrm{expm1}(-c_i/\mu)]$. The last weight is the transmission
through all clouds. The weights from $i$ onward sum to $C_i$, so the
whole set sums to one. Each layer row gives the gas
emission above the layer plus its source attenuated by the gas above it,
as if the layer were opaque. The final row gives the clear column.
All rows include $2\mu w$. This takes an extra cumulative sum but avoids
subtraction for nonnegative sources.

With unit source, $\mu=0.5$, $w=1$ and gas depth `1e-20` in one clear
layer, the default difference rounds to zero. The cloud top form gives
`2e-20`. Very large depths can still underflow the transmission.

Original JAX implementation under the repository MIT license. Use float64.
Run `JAX_PLATFORMS=cpu python -m pytest -q methods/gray_emission` from
the repository root for the slab and a direct bottom-up reference.
