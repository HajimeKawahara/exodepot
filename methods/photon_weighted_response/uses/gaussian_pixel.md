# Finite pixels with asymmetric throughput

At [9c68896](https://github.com/HajimeKawahara/exodepot/tree/9c688960f6b3c6147cecdfca2aa171ff7eec0321) with [ExoJAX](https://github.com/HajimeKawahara/exojax/blob/f034fc9024267261d75c6d11c503eafc3c9f0280/src/exojax/postproc/response.py),
JAX 0.10.0, NumPy 2.1.0 and SciPy 1.17.1 on CPU in float64, use the
[test](../test_photon_response.py) star, depth and two exposures on
`x = np.arange(-80, 81, step)`. Use nine pixel centers from −16 to 16
and Gaussian widths from 1 to 3, both evenly spaced in km/s. Drop the
central pixel. For center b, sample b + 2z with Gauss–Legendre weights
multiplied by 1 + 0.6z on [−1, 1].

For an independent reference, expand the incident and blocked counts
into sums of Gaussians. Complete the square for the product of the
stellar and transit lines. Convolution with a normalized Gaussian of
width σ replaces each width s by h = hypot(s, σ) and multiplies its
amplitude by s/h. Evaluate at b + 2z + RV. Integrate with throughput
using SciPy quad, sum counts over time and divide.

At step 0.25 km/s and eight widths of support the maximum absolute
depth error fell from 4.93e−7 with three nodes to below 4e−15 with nine.
With nine nodes, shortening support to four widths gave 1.26e−9.
Keeping eight widths and increasing the step to 2 km/s gave 5.65e−7.
The cached transpose matched the depth gradient for weights −4 through
3 in all cases. This checks fixed synthetic inputs only.
