# Required precision for a paired symmetry test

If two observations should reverse sign, how small must independent
Gaussian errors be to detect a departure from that symmetry? Supply
equally weighted predictions for the **half-sum** of the two noiseless
measurements, keeping the pairing within each draw. A sign change of
the second input gives the analogous half-difference test.

```python
from methods.paired_precision.precision import noise_limit

sd = noise_limit([1, -1], (0.1, 1))
assert 0.36 < sd < 0.38
```

The returned standard deviation applies to each measurement separately.
Use the same units for signals and the positive search bracket. For a
half-sum a and noise s, the test statistic has mean √2 a / s and
unit variance. The code averages both normal tails outside the
threshold over the supplied signals, then inverts this monotone
probability with Brent's method. The default target is 80% mean
detection probability at a two-sided threshold of three.

A return value of `None` means the bracket does not contain a crossing.
Check both ends before extending it. Exact cancellation in some draws
can prevent the target even at arbitrarily small noise. The calculation
assumes equal known errors, independence between measurements, a fixed
test and a fixed predictive distribution. It does not guarantee power
for any particular draw or account for systematic uncertainty.

Run `python -m pytest -q methods/paired_precision` from the repository root.
