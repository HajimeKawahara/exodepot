# Bounding a log spectrum fit by a linear support

Find an upper bound on the improvement in a weighted least squares fit
when log flux is a nonlinear function of a mixture. The curvature of
this score can be much smaller than the curvature penalty obtained by
bounding signed contributions from individual detector pixels.

Let the score at x be a constant minus the squared Q norm of
y−log(1+P x), with real data y and fixed linear response P. Projection
or marginalization of linear nuisance parameters can be included in Q.
Require 0 ≤ Q ≤ diag(p) in the semidefinite order. If the noise is
independent before orthogonal projection in whitened coordinates,
the original precisions may be used for p.

Given a feasible reference z, bounds l ≤ P x ≤ u with l > −1, and
displacement bounds a ≤ x−z ≤ b, use

    m = P @ z
    e = Q @ (y - np.log1p(m))
    g = P.T @ (e / (1 + m))
    w = coefficients(e, p, l, u, fraction=0.5)
    H = P.T @ (w[:, None] * P) - 0.5 * P.T @ Q @ P
    extra = box_upper(H, a, b)

Then the score is at most the reference score plus
`2 * g @ (x-z) + extra`. Vary the fraction consistently in both lines.
For several independent exposures with a common x, sum the matrices
before taking the box bound. The remaining linear optimization depends
on the application.

## Derivation

Set d = x−z and v = P d. Write the log change as v+r. Taylor expansion
of twice the inner product with e gives the linear term and the
per-channel quadratic upper coefficient max(−e/(1+h)²) for h in [l,u].
By the mean value theorem |r| ≤ k |v| with k the maximum of |h/(1+h)|.
For a fraction t in [0,1), completing the square gives

    −||v+r||²_Q ≤ −t ||v||²_Q + t/(1−t) ||r||²_Q.

The diagonal precision bound controls the last term. This leaves dᵀH d.
After diagonal scaling, drop the negative eigenvalues and bound each
remaining projection on the centered box. The implementation takes the
smaller result for two scalings. The bound can be conservative if many
modes cannot attain their extremes together.

Run `python -m pytest methods/log_score` with NumPy and SciPy. Synthetic
tests compare against direct evaluation, including projected data and
negative flux changes. Inputs must use a common fixed metric and the
same response in both normal matrices. Verify the precision ceiling
and interval containment upstream. Numerical roundoff is excluded.
This derivation and implementation use the repository license.
