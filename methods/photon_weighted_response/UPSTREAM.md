# A possible ExoJAX response helper

A reusable contribution to `exojax.postproc.response` could expose a
linear operator for fixed finite pixels, including its adjoint. The
[synthetic comparison](test_photon_response.py) uses direct full-grid
ExoJAX integrations at two velocities and a stellar absorption line.
It checks normalization, the RV sign and a derivative with respect to depth.

The local implementation assumes a Gaussian profile, static illumination
per exposure and resolved incident flux. Before proposing an interface,
try a second detector grid with masked pixels and asymmetric quadrature.
Measure tail and sampling errors, gradients, peak memory and the number
of spectra needed to recover setup cost on CPU and GPU. Keep stellar
templates, orbital motion and calibration in the caller.
