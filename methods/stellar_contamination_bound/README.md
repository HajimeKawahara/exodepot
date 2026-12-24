# Bounds on stellar contamination of signed transit statistics

Can spots or faculae reverse a weighted band comparison? For a fixed
signed statistic, bracket its maximum over disk and transit chord
covering fractions. The inputs can include multiple **alternative**
stellar intensity ratios, each with its own ranges of fractions.

```python
from contamination import envelope

h = [1., -1.]
depths = [[900., 980.], [870., 990.]]  # ppm, one model per column
ratios = [[0.4, 1.5], [0.6, 1.2]]
disk = [[0., 0.15], [0.02, 0.2]]
chord = [[0., 0.05], [0., 0.1]]
result = envelope(h, depths, ratios, disk, chord)
print(result.sampled, result.upper)  # lower and upper bounds on each maximum
```

Use NumPy. Channels run down the rows of the depth and ratio matrices.
Supply nonnegative depths, nonnegative intensity ratios to a quiet
photosphere, and one closed interval in [0, 1] per ratio for each
covering fraction. The statistic has units of depth times weight.
At a given channel let `x = ratio − 1`. Multiply its depth by
`(1 + g x) / (1 + f x)` with chord fraction `g` and disk fraction `f`.
The denominator must stay positive. The quiet case is included only
when allowed by the inputs. Each ratio is used alone. Simultaneous
components need a different bound.

For fixed disk coverage the statistic is affine in chord coverage, so
check both chord endpoints. Sample the disk interval with `intervals`
equal steps of length `s`. The linear interpolation error is bounded by
`s²/8` times a bound on the absolute second derivative. Sum the absolute
channel contributions using `2 |h| depth (1+g x) x²` divided by the
smallest allowed cubed denominator in each channel. This gives a bound
in real arithmetic. Floating-point cancellation and near-zero denominators
require care. Increase `intervals` until the bracket is useful.

For a lower bound on the minimum negate the weights, then negate the
returned upper bound. This lets a [separation statistic](../spectral_separation)
account for contamination on both sides of a comparison.

Adapted from transmission spectroscopy work in
[exojax-examples](https://github.com/HajimeKawahara/exojax-examples).
[MIT license](../../LICENSE). Run from the ExoDepot root.

```sh
python -m pytest -q methods/stellar_contamination_bound/test_contamination.py
```

[Scoped MCEG record](../../mceg/contracts/stellar_contamination_bound.yaml)
