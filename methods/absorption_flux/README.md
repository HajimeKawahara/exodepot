# Absorption with a linear displacement budget

How much can Doppler shifts change a signed measurement of a saturated
absorption line if the budget is proportional to absolute speed?
For a mass flux application, divide the coefficient of each layer by
its column mass. The largest ratio bounds the gain per unit of summed
absolute momentum per area. Include ray areas consistently.

On each ray use nonnegative layer optical depths sampled at a common
spacing. Zero-pad outside the grid and linearly interpolate the **square
root** of each depth before squaring again. Given signed weights w, the
measurement is the sum of w times the absorbed fraction 1 − exp(−t),
where t sums the translated depths. For arbitrary initial shifts the
increase is bounded above by

    sensitivity(w, t) * (variation(layers, spacing) @ abs(shift_change))

Here layers is a matrix with samples along the last axis. Pass the
initial *total* depth t on the measurement grid or omit it for a more
conservative bound. Weights include any quadrature factors. The result
allows different shifts for different layers and rays. It assumes no
changes in line strength, illumination or source terms.

On an interval with end values a and b of the square root, the derivative
of the interpolated depth per sample step ranges between 2a(b−a) and
2b(b−a). Sum the positive and negative envelopes separately, then take
the larger to allow either shift sign. Integrating over the displacement
bounds the total increase and decrease separately. Positive weights use
the tangent slope of the absorption function at t for an increase.
Negative weights use the chord slope to zero for a decrease. The largest
coefficient of each sign suffices, even if the two act in different bins.

Original derivation and NumPy code under the repository license. Check
`python -m pytest -q methods/absorption_flux/test_flux.py`. Test the
single-sample limit again if changing interpolation or boundary conventions.
