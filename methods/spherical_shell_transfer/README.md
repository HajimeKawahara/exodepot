# Radiation inside spherical shells

How much light reaches the gas inside a shell? A transit calculation can
sum the optical depths along a chord. For radiative excitation we also
need the **mean intensity** inside each shell. A photon emitted on the
far side traverses more material than one emitted near the exit. Keep the
two crossings in travel order and sweep in both directions.

![An unobstructed chord, a ray from an opaque core and the intensity along the chord](spherical_shell_transfer.png)

## Reproduce the blue ray

From this directory, in a fresh Python environment, install
`python -m pip install "jax[cpu]" numpy pytest`. Only JAX is needed by
[spherical.py](spherical.py). The two public functions accept arrays.

```python
import jax.numpy as jnp
from spherical import spherical_shell_paths, spherical_shell_transfer

paths = spherical_shell_paths(jnp.array([5., 2.]), jnp.array([3.]))
field = spherical_shell_transfer(
    paths, extinction=jnp.array([[1/8]]), emissivity=jnp.zeros((1, 1)),
    incident_left=jnp.ones((1, 1)), incident_right=jnp.zeros((1, 1)),
    ray_weight=jnp.ones(1),
)
print(paths.length)           # [[4. 4.]]
print(field.outgoing_right)   # [[0.367879...]]
print(field.mean_intensity)   # [[0.316060...]]
```

The radius is 5, the core radius is 2 and the ray misses the center by 3.
Each half has length $\sqrt{5^2-3^2}=4$. With unit incident intensity,
no emission and total optical depth one, the exit intensity is $e^{-1}$.
The shaded area divided by 8 gives the forward mean $1-e^{-1}$. The
reverse ray is dark, so averaging both directions halves this value.
One chord samples only part of the shell.

## Using ExoJAX paths

[ExoJAX PR #862](https://github.com/HajimeKawahara/exojax/pull/862) added the
geometry to `develop`. With the [merged version](https://github.com/HajimeKawahara/exojax/tree/f034fc9024267261d75c6d11c503eafc3c9f0280),
replace the import from `spherical` above with

```python
from exojax.rt import spherical_shell_paths
from spherical import spherical_shell_transfer
```

The solver accepts these paths directly. For thin shells, the ExoJAX
formula avoids subtracting nearly equal lengths. See the
[Distillation record](uses/distillation.md) for the comparison.
ExoJAX v2.6.1 lacks this function. The original example runs on JAX alone.

## Geometry, coefficients and weights

- Supply descending outer-to-inner radii and nonnegative impact parameters
  in the same unit. A boundary contributes the coordinate
  $z=\sqrt{\max(R^2-b^2,0)}$. Successive differences give segment lengths.
  Missed segments have zero length. A tangent to the core keeps both halves.
- Shell spectra have shape `(shells, frequencies)`. Extinction $\alpha$ is
  inverse length and emissivity $j$ is specific intensity per length.
  The two boundary arrays have shape `(rays, frequencies)`. Left means
  the far exterior, or the near core surface for `paths.hits_core`.
  Right means the near exterior. Output names identify the exit end.
- For constant coefficients over length $\ell$, define $\tau=\alpha\ell$,
  $\beta=(1-e^{-\tau})/\tau$ and $\gamma=(1-\beta)/\tau$. Integrating
  $dI/ds=j-\alpha I$ gives

$$
I_{\rm out}=e^{-\tau}I_{\rm in}+\beta j\ell,\qquad
\overline I=\beta I_{\rm in}+\gamma j\ell .
$$

At zero extinction the limits are $\beta=1$ and $\gamma=1/2$.
`local_response` averages $\ell\gamma$ at fixed segment entrance intensity.
Differentiate the whole sweep to include changes on subsequent visits.

Assign one nonnegative projected area per ray. Under spherical symmetry
integrate in $b^2$ with area $\pi\,d(b^2)$. For the orange ray only the
near interval is stored. Its hidden partner has the same directional mean
under this symmetry, so use `area * jnp.where(paths.hits_core, 2, 1)`.
For each shell sum area times length to obtain `volume` and use these
products to weight the two-direction mean. Zero sampled volume returns a
zero placeholder for the mean and local response. Check coverage explicitly.

## Checks and limits

Run `JAX_PLATFORMS=cpu python -m pytest -q test_spherical.py`. Seven cases
cover geometry, autodiff, transparent emission, an optically thick channel,
boundary energy balance and the solid angle of an illuminated core.
Two additional checks run with ExoJAX installed. They compare both chord
matrices and radial intensities in both directions. The tests set precision
locally. For thin shells consider enabling JAX x64 in the calling program.

The [method MCEG record](../../mceg/contracts/spherical_shell_transfer.yaml)
checks the two-way energy budget. The [uniform sphere](#reuse-in-a-uniform-sphere)
has a separate record for the accuracy of its angular quadrature.
The [Maxwellian collision rate check](../maxwellian_collision_rates/uses/shell_averages.md)
uses the mean and local response as exponential quadrature weights.

This is a straight-ray, static formal solution with prescribed coefficients.
It supplies no scattering closure, velocity field or level populations.
Small signed depths are possible. Large gain can overflow. Derivatives at
changes in ray topology have no general physical interpretation. Under
asymmetric illumination the reported average describes the supplied sample.

## Origin and repair

The method grew out of Hα radiative transfer work in
[exojax-escape](https://github.com/HajimeKawahara/exojax-escape).
Code, tests and figure were adapted from the MIT-licensed
[ExoJAX proposal](https://github.com/HajimeKawahara/exojax/commit/c28adf26b423ebe2e0e629bfd8b9c50c29ea1d9f)
([closed PR #861](https://github.com/HajimeKawahara/exojax/pull/861)).
The original import of the private `exojax.rt.direct_sfm` helper fails
on ExoJAX 2.6.0. This version evaluates both averages from one small-depth
series and guards the square-root argument at tangency. It requires no
patch to ExoJAX. Synthetic numerical checks establish no atmospheric fit.

## Reuse in a uniform sphere

What fraction of the light emitted **throughout** a sphere escapes into
vacuum? The [example](escape_fraction.py) reuses the original solver with
unit radius, unit emissivity, no opaque core and two dark boundaries.
Write $t$ for radial optical depth and $\mu$ for the cosine at the surface.
A ray travels $2\mu$ and covers projected area $2\pi\mu\,d\mu$. Integrating
the emergent intensity over this area and dividing by the volume gives

$$
f(t)=\frac{3}{2t}\int_0^1 \mu (1-e^{-2t\mu})\,d\mu
=\frac{3[2t^2-1+(1+2t)e^{-2t}]}{8t^3}.
$$

Use $f(0)=1$. The closed form loses precision for very small positive $t$.
A second estimate subtracts the volume-averaged absorbed fraction
$t\langle J\rangle$ from one. Both estimates share the same quadrature.

Run `JAX_PLATFORMS=cpu python escape_fraction.py` here. At $t=1$,
about 52.73% escapes. At $t=10$, four quadrature points give nearly
identical estimates that miss the analytic answer by $9.88\times10^{-5}$.
With 64 points both errors stay below $10^{-11}$ across the five tested
depths. This check motivates testing quadrature accuracy independently of
energy conservation.

The [reuse record](uses/uniform_sphere.yaml) is optional for execution.
To inspect both outcomes from the **repository root** using
[MCEG](https://github.com/HajimeKawahara/mceg/tree/b511d0026f75b4ae94b29b83b36a82f34e9a6ba2),
run

```sh
record=methods/spherical_shell_transfer/uses/uniform_sphere.yaml
mceg explain "$record" --claim accuracy --investigation
mceg check "$record" --assessment sixty_four_nodes --root .
mceg check "$record" --assessment four_nodes --root .
```

The last command exits 1 because the stored four-point result contradicts
the accuracy claim. Inspect `selected_files` and `artifact_hashes` separately.
These checks compare saved identities. Rerun the example to test a new
environment.
