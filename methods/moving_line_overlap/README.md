# Moving and overlapping lines

A bin shared by several Doppler-shifted lines sees the sum of their
opacities plus the continuum **once**. `moving_transfer` adds emissivities
the same way and sweeps both directions on [shell paths](../spherical_shell_transfer).
A positive segment projection shifts a forward center up the velocity
grid and a reverse center down.

Use one velocity unit for the grid, quadrature weights `dv`, centers,
positive Gaussian standard deviations and projected speeds. Supply
velocity-integrated line strengths per shell and line, continuum
coefficients per shell and bin, and a projection per ray and segment.
The caller sets the velocity law and the signs along the path.

`line_mean` integrates local intensity against the shifted profiles.
`coverage` integrates the profiles alone. Values far from unity warn of
truncation or inadequate resolution. No automatic normalization repairs
lost wings. Check sampled volumes as well. This is a prescribed Gaussian
transfer model without frequency redistribution.

Inspired by `low_mobile.transport` and `meridian_overlap.moments` in
the exojax-escape Hα experiments. The small-depth kernel comes from
`spherical.py` and is pinned alongside this method.

Run the [example tests](test_overlap.py) from the repository root in the
[shell transfer environment](../spherical_shell_transfer/README.md#reproduce-the-blue-ray).

```sh
JAX_PLATFORMS=cpu python -m pytest -q methods/moving_line_overlap/test_overlap.py
```

[Scoped MCEG record](../../mceg/contracts/moving_line_overlap.yaml)
