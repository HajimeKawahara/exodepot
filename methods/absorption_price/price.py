"""Per-sample bound for absorption changes with unequal layer costs."""
from math import exp, expm1, log1p, isfinite, e


def gain(depth, mean, peak, weight, price):
    """Upper bound the signed change in absorption minus price times local cost.

    Supply the total initial depth, its depth-weighted mean shift efficiency
    and the maximum layer efficiency on this ray. Include even layers with
    zero initial opacity here in the maximum. Sum over samples and rays,
    then add price times the total available budget. Use one positive price
    throughout that sum.
    """
    if not (0 <= depth < float("inf") and 0 <= mean <= peak < float("inf")
            and 0 < price < float("inf") and isfinite(weight)):
        raise ValueError("Invalid depth, efficiencies, weight or price")
    if peak == 0 or weight == 0:
        return 0.
    t = exp(-depth)
    a = -expm1(-depth)
    w = abs(weight)
    cap = t if weight > 0 else a
    if cap == 0:
        return 0.

    # Independent limit from the slope in the direction of improvement.
    slope2 = 4 * depth * t * t if (weight > 0) == (depth >= .5) else 2 / e
    v = w * peak / price
    h = slope2 * v
    if not isfinite(v) or h == 0:
        return w * cap
    limit = h / 4 if h <= 2 * cap else cap * (1 - cap / h)

    # Retain the efficiency of the layers which provide the opacity.
    r = mean / peak
    if weight < 0:
        b = (a / depth) * v * r
        return w * min(limit, a * (b / (1 + b)))
    z = v * t
    y = depth * r
    # Use tangents at depth and at depth + log(1 + z).
    if z < 1:
        limit = min(limit, t * y * z / (1 - z))
    loss = z - log1p(z) if z > 1.e-4 else z * z / 2
    other = t * (loss / (1 + z) + (z / (1 + z)) * y)
    return w * min(limit, other)
