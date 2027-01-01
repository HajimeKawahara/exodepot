# Shared bins for a multiplet in a rate calculation

Use one total optical depth and emissivity for overlapping lines. Recover
each line's radiative bracket and the change in background illumination.
Supply the same boundary conditions and fixed linear transfer map in both
sweeps. Include all other transitions once in the background. Unlike
`moving_line_overlap`, this routine accepts arbitrary normalized profiles
on a common quadrature and returns the local term for accelerated lambda
iteration. It does not assume Gaussian lines or a specific shell geometry.

Let intensity in a bin be the cell average, with local emissivity
derivative L at fixed opacity. For line i use normalized profile p,
integrated opacity t and integrated emissivity j. Then

```
J_i = sum w p_i I
D_i = sum w p_i^2 L
external_i = J_i - D_i j_i
loss_i = 1 - D_i t_i
t_i external_i - loss_i j_i = t_i J_i - j_i
```

Positive net radiative absorption heats the background or excites a
line. In a common energy unit, add the sum of the line brackets to the
quadrature of background opacity times the returned intensity change.
Use frequency factors separately if working in photon units. The local
term excludes cross derivatives. The caller must iterate populations and
check normalization, quadrature, stability and global conservation.
Do not infer frequency redistribution or an error bound from the diagonal.

Derived from a multilevel spherical transfer calculation. MIT license.
Run `python -m pytest -q methods/profile_exchange` from the depot root
for analytic, coincident, zero-line and invalid-input checks.
