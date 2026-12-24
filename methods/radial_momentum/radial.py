"""Project two opposed intensity changes onto a spherical radial direction."""

from math import hypot, isfinite, tanh


def chord(impact, left, right, *, column=False):
    """Prepare a projected segment, with an optional inverse square of radius."""
    if not all(map(isfinite, (impact, left, right))) or impact < 0 or right <= left:
        raise ValueError("expected nonnegative impact and increasing finite coordinates")
    r0 = hypot(impact, left)
    r1 = hypot(impact, right)
    rmin = impact if left <= 0 <= right else min(r0, r1)
    if rmin == 0:
        raise ValueError("radial direction is undefined at the origin")
    a, b = left / r0, right / r1
    mean = (left + right) / (r0 + r1)
    factor = ((right - left) / rmin) ** 3 / 4
    if column:
        a, b = a / r0**2, b / r1**2
        mean = mean / (r0 * r1)
        factor *= 8 / rmin**2
    return (a + b) / 2, b - a, mean, factor


def radial_loss(geometry, tau, forward, backward):
    """Return radial loss of light and an absolute geometric error bound.

    For each direction pass the signed incoming minus outgoing intensity.
    Coefficients are constant along the segment with a common finite optical
    depth. Divide by the speed of light and apply ray and frequency weights.
    """
    mid, span, mean, error = geometry
    if not isfinite(tau) or not isfinite(forward) or not isfinite(backward):
        raise ValueError("optical depth and both signed losses must be finite")
    # w = 1/2 - E[u] and v = E[u(1-u)] with density proportional to exp(-tau u).
    if abs(tau) < 0.25:
        x = tau * tau
        p = 1 / 30240 + x * (-1 / 1209600 + x / 47900160)
        q = 1 / 12 + x * (-1 / 720 + x * p)
        w, v = tau * q, 2 * q
    else:
        w = 0.5 / tanh(tau / 2) - 1 / tau
        v = 2 * w / tau
    symmetric = mid + 6 * (mean - mid) * v
    result = symmetric * (forward - backward) - span * w * (forward + backward)
    bound = error * v * (abs(forward) + abs(backward))
    return result, bound
