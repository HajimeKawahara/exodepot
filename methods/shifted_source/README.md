# Which discrete source profile maximizes a shifted spectral contrast?

Find a feasible emission and attenuation profile for each grid shift,
including the optimal terminal column depth. Useful for adding a column
to a mixture fit. This is the discrete counterpart of [source_rise](../source_rise/).
For continuous depth bounds use that entry.

`layers.shifted(w, f, t, M, d, B)` accepts n signed weights, n+2m opacity
ratios and an increasing optical depth mesh starting at zero. Both
spectral vectors have odd length. At integer shift k in [−m,m], the
sampled opacity is `f[m-k:m-k+n]`. The score is the weighted sum of
the line excess for a source constant between depth knots, bounded by
0 and M, rising by at most d between **any** pair of ordered cells.
The grey background lies in [0,B] and the terminal depth is a knot.
The optional argument `attenuation` replaces the coefficients −w of
the positive amount lost from this background.

    value, end, source, background = shifted(w, f, t, M, d, B)
    i = value.argmax()
    shift = i - m
    depth = t[end[i]]

Using the shifted opacity g, write P at depth x as 1−exp(−xg).
ExoJAX linear convolution computes the contrast of P for every shift
and depth. A source with bounded rise splits into a nonincreasing
part up to M−d and a free part up to d. For each terminal depth,
choose the highest scoring prefix for the first part, every positive
increment for the second, and the best endpoint for the background.
Maximize their sum over possible terminal depths. Ties can give different
optimizers in finite precision. The source beyond the terminal depth
is zero. Nonfinite or out-of-domain values return NaN scores and index −1.

Use JAX in float64 and [ExoJAX](https://github.com/HajimeKawahara/exojax/tree/ba07a0c0f1d2ec1ecbdb29c55272c085520af9c6)
with `signal.convolve.convolve_same`. Run `python -m pytest methods/shifted_source`
with NumPy and SciPy. Tests check signed nonsymmetric profiles by
linear programming and direct transfer. This assumes a common opacity
shape through the column and excludes interleaved continuum emission.
The repository license applies.
