# Symmetric periodic orbits in the Hill problem

For a cold circumplanetary ring, where can a parcel move on a
periodic trajectory in the rotating frame? See the [Hill equations
in Martin & Lubow](https://arxiv.org/pdf/1012.4102#page=5).
Use Hill radii and the inverse orbital angular frequency as units.
The positive x-axis points towards the star.

`f = orbit(0.4, retrograde=False)` specifies the y-axis crossing.
`r, u, w = f(theta)` returns radius, radial speed and rotating
angular speed at polar angle theta in radians. The inertial
tangential speed with sign is r(w + 1). `stability(f)` gives the
period and planar and vertical traces for the opposite pairs of
Floquet exponents. The pair of unit multipliers is excluded.
Classify marginal values near ±2 separately.

This original SciPy solver uses quarter-orbit symmetry, a circular
seed and polar angle as the independent variable. It seeks a single
branch with monotone angle. Check convergence, stability and orbit
crossing separately. Pressure, radiation forces, magnetic fields and
finite mass ratio corrections are absent. Linear stability of one
orbit leaves collective stability open.

Run `python -m pytest methods/periodic_hill` with NumPy and SciPy.
Tests compare with integration in Cartesian time and finite differences.
The repository license applies.
