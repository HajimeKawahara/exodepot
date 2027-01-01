# Can a common mixture improve the score and stay inside every error limit?

Use `ceiling.bound(g, h, residual, center, contrast, factor, scale)`.
The mixture x has nonnegative entries summing to one. Its score is
gᵀx − xᵀHx/2, its residuals Zᵀx. Rows of Z index models. The method
returns an upper bound `.at(t)` for the score when ||Zᵀx||∞ ≤ t.
See `test_ceiling.py` for a two-model example and exact comparisons.

Propose a tangent point w (any nonzero, nonnegative weights), a signed
price vector c (e.g. multipliers of upper minus lower limits) and integer
rows B with B/scale close to a Gram factor of symmetric H. An approximate
eigendecomposition with negative eigenvalues clipped is a useful proposal.
All checks use Python fractions. Float inputs mean their exact stored values.

After normalizing w, the tangent has offset wᵀHw/2 and slope g − Hw.
Let E be the largest absolute entry of H − BBᵀ/scale². The exact remainder
is −(x−w)ᵀH(x−w)/2 ≤ 2E since ||x−w||₁ ≤ 2. Add 2E to the offset,
add the largest component of g − Hw − Zc and then t ||c||₁. This works
even for a slightly indefinite H. A loose factor or poor prices can make
the bound uninformative. Feasibility and modelling errors are separate.

Original implementation under the repository license. This extends the
tangent argument in `worst_case_gain` to a simplex, exact arithmetic and
an explicit curvature error. Use `convex_residual` to study feasibility.
Run `python -m pytest -q methods/mixture_ceiling` from the root.
