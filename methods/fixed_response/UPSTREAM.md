# Repeated Gaussian convolution and sampling in ExoJAX

A candidate for `exojax.postproc.response` is a fixed linear operator
with the same Gaussian kernel, RV convention and edge behavior as
`ipgauss_sampling`. The [tests](test_fixed_response.py) compare sampled
spectra and derivatives through a gray atmosphere on synthetic inputs.

A larger float64 check on an A100 with JAX 0.10.0 and
[ExoJAX](https://github.com/HajimeKawahara/exojax/tree/f034fc9024267261d75c6d11c503eafc3c9f0280)
used 160 normal spectra from NumPy `default_rng(16)`. Take
`nu = 2240 * exp((arange(4500) - 2250) * 0.5 / c)` and
`geomspace(nu[-201], nu[200], 1024)`. Use `arange(-32, 33) * 0.5`
for the kernel, width 1.6 and RV 7.1 in km/s. Against a vectorized
direct call the maximum flux difference was below 1.2e-15. The input
gradient of summed squared flux agreed within 8e-16. The matrix alone
occupied 36,864,000 bytes.

Before proposing an API, compare setup cost, peak memory and time per
batch with the direct FFT and a local stencil on CPU and GPU. Determine
how many calls recover the setup cost. Keep changing RVs and instrument
parameters in the direct path.
