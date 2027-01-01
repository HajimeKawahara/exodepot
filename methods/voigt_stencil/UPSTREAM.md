# Evaluate selected Voigt pixels in ExoJAX

An opt-in example could compare [add_lines](stencil.py) with dense
[`xsmatrix`](https://github.com/HajimeKawahara/exojax/blob/a285542ec89aeccf37e393c2f62b35262500869c/src/exojax/opacity/lpf/lpf.py).
Keep the integer assignments and cutoff explicit. The [five tests](test_stencil.py)
passed at [d223d65](https://github.com/HajimeKawahara/exodepot/tree/d223d65045dfaa3f39aa5f35bd44ab045ba8e1d2)
with the linked ExoJAX revision, JAX 0.10.0 and SciPy 1.17.1 on CPU
in float64. A full-width stencil recovers dense opacity. Fixed membership
is required for the derivative check.

## Does the cutoff preserve equivalent width?

Take 4097 wavenumbers centered on 4000 cm⁻¹, spaced by 0.01 cm⁻¹.
Place one line at the center, with Gaussian σ = 0.05 cm⁻¹ and integrated
optical depth 1 cm⁻¹. Sum `-expm1(-tau)` times the spacing on this grid.
Dense ExoJAX and SciPy Voigt sums agreed within 5e−9 relative.

| Lorentz half width (cm⁻¹) | Dense sum (cm⁻¹) | Loss at radius 40 | Loss at radius 160 |
| --- | ---: | ---: | ---: |
| 0.0005 | 0.22747 | 0.344% | 0.080% |
| 0.05 | 0.46059 | 16.62% | 3.97% |

With 128 lines at zero-based indices `16 + 32*j` for j from 0 to 127
and one layer per width above, JAX estimated 8.02 MiB of temporary
storage for the dense forward call and 0.30 MiB at radius 40. These
are compiler estimates on one CPU. Before adding a public helper, measure
device memory and gradient errors on blended lines as centers cross
pixel boundaries. A fixed number of pixels cannot guarantee accuracy.
