# Choose among several families using pairwise Gaussian scores

A [linear contrast](../support_separation) can distinguish two
spectral families. With three or more competitors, choosing a
winner after several tests at the original size can raise the
overall false declaration rate. This rule requires a win against
every rival and permits an inconclusive observation.

For n classes order the scores as (0, 1), (0, 2), ..., (n−2, n−1).
Supply a lower bound on the mean score for the first class in each
pair, an upper bound for the second, and the marginal Gaussian
standard deviation of each score. Use one common unit per pair.
Only pairs involving the true class require valid bounds and
marginal noise models. Scores can be arbitrarily dependent.

```python
from methods.pairwise_decision.wins import calibrate

# Three pairwise differences with unit noise in each independent visit.
r = calibrate(3, [2., 4., 2.5], 0., 1./4**.5, size=.01)
assert r.power.min() > .91 and r.error.max() <= .0100001
assert r.decide([2.5, 3.5, 0.]) == 0
assert r.decide([3., -1., 3.]) == -1   # cycle
```

Use the standard deviation of the visit **mean**. With m repeats
and common pairwise noise correlation rho, multiply the single
visit noise by sqrt(rho + (1 − rho)/m). Compare the minimum power
bound over classes at different counts. A small lower bound leaves
the actual power open.

For a pair with bounds a > b, standard deviation s and normal
quantile z at upper tail size/(n−1), require the first class to
score above max((a+b)/2, b+zs). The second wins below
min((a+b)/2, a−zs). Clamping to the midpoint prevents overlapping
wins. Ties and incomplete wins never declare a winner.

For each true class, any wrong declaration requires losing at
least one comparison. Sum the corresponding Gaussian upper bounds
to obtain `error`. The probability of a correct declaration is
at least `power`, one minus the sum of probabilities of missing
a required win, clipped at zero. This Bonferroni calculation
does not need a covariance estimate between the scores.
Neither bound accounts for fitting the rules to the test data,
an unlisted class or an incorrect marginal standard deviation.
Center and rescale before use if small gaps sit on a large baseline.

Original NumPy and SciPy code under the [MIT license](../../LICENSE).
Run `python -m pytest -q methods/pairwise_decision` from the root.
The tests include exact integration for perfectly dependent scores.
[Scoped MCEG check](../../mceg/contracts/pairwise_decision.yaml)
