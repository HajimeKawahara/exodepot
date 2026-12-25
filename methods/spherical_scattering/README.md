# Spherical scattering and heating

Scattering redirects light while true absorption transfers energy to
matter. For each frequency, [shell sweeps](../spherical_shell_transfer)
give the direct field and the response $K$ to a unit mean intensity in
each shell. `scatter` solves $(I-K)J=J_{\rm direct}$ and sweeps again.
The gas gains $4\pi\alpha_{\rm abs}(J-B)$ per volume and spectral unit.

Supply paths, nonnegative absorption and scattering per length, thermal
source intensity $B$ (all three spectra indexed by shell and frequency),
two boundary intensities indexed by ray and frequency, and projected
area weights. Check `residual` and the integrated heating against the
net inward boundary flux. Unsampled shells have NaN heating.

Use small static grids with isotropic coherent scattering. Check
conditioning in nearly trapped cases. There is no redistribution across
frequencies. This dense reference implements the idea behind
`low_kscat.scatter` and `low_kcarry.pair` in the exojax-escape Hα experiments.

Run the [example tests](test_scattering.py) from the repository root in the
[shell transfer environment](../spherical_shell_transfer/README.md#reproduce-the-blue-ray).

```sh
JAX_PLATFORMS=cpu python -m pytest -q methods/spherical_scattering/test_scattering.py
```

[Scoped MCEG record](../../mceg/contracts/spherical_scattering.yaml)
