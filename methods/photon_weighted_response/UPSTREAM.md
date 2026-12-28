# A possible ExoJAX response helper

A reusable contribution to `exojax.postproc.response` could expose a
linear operator for fixed finite pixels, including its adjoint. The
[synthetic comparison](test_photon_response.py) uses direct full-grid
ExoJAX integrations at two velocities and a stellar absorption line.
It checks normalization, the RV sign and a derivative with respect to depth.

A [second detector grid](uses/gaussian_pixel.md) tests a masked pixel
and asymmetric throughput against continuous Gaussian convolutions.
Coarse sampling still biases the result even with adequate tail coverage.
Before proposing an interface, measure peak memory and how many spectra
recover the setup cost on CPU and GPU. Keep stellar templates, orbital
motion and calibration in the caller. The cached operator assumes fixed
illumination and Gaussian widths.
