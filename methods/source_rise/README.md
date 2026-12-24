# How much can a line brighten if the source rises only a little inward?

Given a signed spectral contrast, bound its largest possible value on
a ray with a depth independent opacity shape. This can test claims about
self reversal, source gradients or foreground layers before choosing a
temperature profile. The method also works on discrete opacity samples.

`rise.envelopes(w, f, t)` uses JAX and accepts weights of shape
`(..., n)`, dimensionless nonnegative opacity ratios of shape `(n,)`
and a strictly increasing optical depth mesh starting at zero. Depth
increases away from the observer. For any limit T in `t[1:]`, take

    I_i = integral from 0 to T of S(x) f_i exp(-x f_i) dx
    0 <= S <= M
    S(y) - S(x) <= d for all 0 <= x <= y <= T, with 0 <= d <= M.

The four results have shape `(..., len(t)-1)`. For example, with
`M = 1` and `d = 0.2`,

    a, b, c, e = envelopes(w, f, t)
    lower, upper = 0.8*a + 0.2*c, 0.8*b + 0.2*e

bracket the supremum of `w @ I` at each limit. A source can vanish
beyond a shorter column. For a backlit column use

    lower, upper = backlit(w, a, f, t, M, d, B)

This bounds the best joint score for a common terminal depth Z between
zero and T and a grey background b in [0,B]. The additional term is
`b * sum(a_i * (1-exp(-Z*f_i)))`. Choose `a = -w` for line excess above
the incident continuum. At a depth knot maximize both contributions at
that knot. Inside a cell bound the emission by its value optimized at the
right knot and bound the attenuation by both endpoints plus the curvature
allowance below. Take running maxima of the combined scores. The two
components use a common opacity scale. Interleaved continuum sources
require a different model.

## Why it works

Split S into its running minimum capped at M−d and a residual in [0,d].
Conversely any sum of a nonincreasing term in [0,M−d] and any term in
[0,d] is admissible. These terms can be optimized independently.

* A nonincreasing unit source is a mixture of initial intervals, possibly
  empty. Maximize P(x) = sum of w_i (1−exp(−x f_i)). The grid maximum
  gives a lower bound. For the upper bound use the linear interpolation
  error |P″| h²/8 on each interval of width h.
* For an unrestricted unit source, integrate the positive part of P′.
  Holding the source constant on each interval gives a lower bound.
  Convexity bounds the positive part of the interpolant by the interpolant
  of the positive parts. Add |P‴| h³/12 from the integrated linear
  interpolation error.

Absolute derivative bounds use absolute weights and the attenuation
at the left endpoint. Use FP64 and refine the mesh to check convergence.
The brackets cover depth discretization only. They exclude roundoff,
opacity errors, velocity gradients, separate redistribution kernels and
coupling to a physical source. Invalid values yield NaNs. Use real inputs
in a range where the intermediate products are representable.

Run `python -m pytest methods/source_rise` with NumPy,
SciPy and JAX. The tests use analytic extrema and synthetic linear
programs. This derivation and implementation use the repository license.
