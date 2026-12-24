# Signed absorption with unequal costs for shifting layers

Which layers can change a line at a given velocity? The maximum efficiency
along a ray can occur where there is very little opacity. This scalar
Python bound also uses the mean efficiency weighted by the **initial**
opacity at that sample. It supports both signs of the measurement and
arbitrary saturation. The only runtime dependency is the standard library.

For initial layer depths sⱼ² and perturbed depths (sⱼ + dⱼ)² at each bin,
take nonnegative square roots. Suppose the sum of dⱼ² / ηⱼ over bins, rays
and layers is at most E. A layer with zero efficiency cannot change. For
Doppler shifts see [absorption_shift](../absorption_shift) for a construction
from first differences of square roots on a uniform velocity grid. Include
the ray area in both the physical cost and the signed measurement weights.

At each bin use t = Σsⱼ², M = max ηⱼ and m = Σηⱼ sⱼ² / t (zero for t = 0).
Use every layer on the ray for M, including those with no initial opacity
at the current velocity. For any common λ > 0, the change in the weighted
sum of 1 − exp(−t) is bounded above by

    λ E + Σ gain(t, m, M, weight, λ).

Try multiple λ and keep the minimum. Prices can differ between groups
that each have their own budget. No velocity or density is inferred.

```python
from price import gain

data = [(1., .1, 1., 1.), (.1, .4, 1., -1.)]
E = .04
bound = min(p * E + sum(gain(*row, p) for row in data) for p in [.1, 1., 10.])
```

## Derivation

The change in the norm of the square roots cannot exceed the norm of d.
Bounding the slope on the improving side and clipping by the remaining
range gives the first limit, after paying λΣdⱼ²/ηⱼ at this bin.

For positive weight w, apply a tangent to 1 − exp(−t) at t + log(1 + b).
Its weighted slope is c = w exp(−t)/(1 + b). Maximizing the quadratic
tangent over d and subtracting the payment gives at most

    c [b − log(1 + b)] + c² t m / (λ − c M)

when λ > c M. Use b = w exp(−t) M/λ and, when valid, b = 0.
At small b the term b − log(1 + b) is at most b²/2.

For negative weight use the chord between zero and t. Only decreases
improve the measurement. With c = |w| [1 − exp(−t)] / t the quadratic
maximum is Σ c sⱼ² (c ηⱼ)/(λ + c ηⱼ). Concavity in ηⱼ allows the
replacement of each ηⱼ by m. The signs of the detector weights are fixed.
The result does not cover changes in emissivity or the source function.

Original derivation for this entry. Use finite, well-scaled inputs.
The tests use synthetic spectra and direct translations. Run
`python -m pytest -q methods/absorption_price/test_price.py` from the repository root.
