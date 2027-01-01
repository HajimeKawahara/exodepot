# One-way currents across a ring

Averaging a signed flow before choosing the donor cell can erase counterflow.
For a uniformly sampled ring with flux per unit measure m + a cos(φ), use
`forward, reverse = currents(m, a)`. Both values are nonnegative and have
the input units. Multiply by the ring measure and integrate over any other
directions before assembling transfers. A shifted periodic origin has no effect.
For a sine and cosine at the same frequency use their combined amplitude.
No higher harmonics or correlations with the transported state are included.

At a reversal the smaller current is |a|(sin t − t cos t)/π with
t = arccos(|m/a|). The other current exceeds it by |m|. A short series
avoids cancellation for a grazing reversal. With zero amplitude or no
reversal only the downstream current remains.

For well mixed cells, set incoming[i,j] to the rate of transfer of carrier
from j to i, with a zero diagonal. Use `Q = generator(inventory, incoming)`
for passive fractions or the exchange term in
[advected hydrogen](../advected_hydrogen). Inventories must be positive.
The generator checks local inflow against outflow to relative tolerance
before dividing by the receiving inventory. Q has zero row sums and
inventory @ Q vanishes to the flux accuracy. An open system needs separate
source and sink terms. Use consistent units and rescale extreme magnitudes
to avoid floating-point overflow or underflow.

Original analytical integration and closed-volume assembly under the
repository license. Run `python -m pytest -q methods/azimuthal_exchange`
with NumPy, SciPy and pytest. Tests include quadrature, tangency,
a directed cycle and invalid inputs.
