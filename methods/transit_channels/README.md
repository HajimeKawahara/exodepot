# Separate stellar attenuation and planetary emission in transit spectra

Which contribution changes a projected log spectrum? A sum check alone
will pass even if the split selected a velocity bin by mistake. Use a
coordinate-aware split and compare both channels with an explicit detector
calculation, including the sign of the planetary flux.

```python
from methods.transit_channels.channels import log_channels

total, star, source = log_channels(0.02, 0.004)
assert source < 0 < star and abs(star + source - total) < 1e-15
```

`split_sky(cube, strips, velocities)` takes a real array ordered by phase,
channel, velocity and model. The channels are the backlit stellar strips,
one unweighted attenuation diagnostic and the planetary source. Return
two copies with complementary support on the channel axis. Keep the
unused diagnostic with the stellar strips. Verify the axis order outside
this routine when their sizes coincide.

Apply the same linear integration and normalization to both parts. Given
blocked fraction A and returned fraction E, the detector records
`L(A,E) = -log(1-A+E)`. Use the mean of the two possible insertion orders
for each channel (the two-player Shapley value). For example, allocate
`[L(0,E) + L(A,E) - L(A,0)] / 2` to emission. Form each increment using
`log1p` at its own scale for weak signals. Project the two contributions
only after taking the log. All three fluxes must be positive. The fractions
can have either sign for continuum-subtracted lines. This accounting uses
a fixed atmospheric state. It does not describe a new equilibrium.

Original NumPy implementation under the repository license. Run
`python -m pytest -q methods/transit_channels`. The tests include a square
grid, independent strip integration, a weak secondary signal, cancellation
and invalid data. Check a single nonzero velocity and channel if the
detector layout changes.
