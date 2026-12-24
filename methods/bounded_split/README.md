# Rank a split when component amplitudes can saturate

A linear model has columns A and finite box constraints. Each candidate
replaces column k with A[:, k] − b and b. Both children inherit the box.
This can locate a boundary between two zones or choose a subpopulation.
Supply whitened measurement and design arrays, subtracting fixed terms.

```python
import jax
import numpy as np
from methods.bounded_split.split_bound import best_split

with jax.enable_x64():
    parts = np.array([[1, 1, 0, 0], [1, 0, 1, 0]]).T
    j, x, gain, ceiling, raw = best_split(
        [0, 0, 1, 1], np.ones((4, 1)), parts, [0, 0], 0., 1.)
assert j == 0 and abs(gain[j]-1.) < 1.e-10
```

The last coefficient belongs to the fragment. Gains measure reductions
in squared residual. A NaN marks a pruned fit. Ties may return any winner.
OrthRAMP first profiles all baseline amplitudes freely and bounds the
difference between children. Its raw rank can fail when a parent hits
a bound. Even a tangent candidate may become useful under constraints.

For split design D and any probe w the minimum squared residual exceeds or
equals 2 wᵀy − wᵀw − 2 max xᵀDᵀw, maximizing over the inherited box.
Use the orthogonal residual after the proposed change as w. Visit splits
in descending order of gain ceiling until none can improve the best
bounded fit. Tighten visited ceilings with the actual residual. These
bounds are relative to the numerical baseline residual. All columns must
have moderate scales in float64. Rescale if the dual check fails.

This is a local choice among splits for a fixed linear design. A sequence
of greedy choices can miss a better joint partition. Statistical selection,
physical validity and the noise model need independent checks.

Install [OrthRAMP](https://github.com/HajimeKawahara/orthramp) with
`evaluate_amplitude`, JAX, SciPy and pytest. Run
`python -m pytest -q methods/bounded_split/test_split_bound.py`.
[Scoped MCEG record](../../mceg/contracts/bounded_split.yaml)
