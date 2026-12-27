# How much heat can steady mass flow carry?

Bound advective heat transport through a closed surface when the velocities
are unknown. On each face specify a cap on the sum of absolute mass fluxes
and an interval of specific energies. An example cap is density times a
speed limit times area. Energy can include enthalpy, gravitational potential
and kinetic energy. In cgs, g/s times erg/g gives erg/s.

```python
from methods.balanced_flux.bound import max_export

# Two faces with specific energies 7 and 2 can exchange at most 3 mass units.
assert max_export([3, 5], [7, 2], [7, 2]) == 15
```

For steady zero net mass, subtracting the same specific energy b everywhere
does not change the export. With capacity c and energy interval [l,u], a face
contributes at most c times max(u−b,b−l). This is its weighted half range
plus its weighted distance from b to the interval midpoint. Sum over faces
and minimize at a weighted median of the midpoints. Faces above the median
export at u and those below import at l. Split the flow on ties to balance
mass. The result is exact for this relaxation.

Inflow and outflow may coexist, choosing their specific energies
independently. This neglects dynamical constraints, layer connectivity
and any coupling between flow speed and specific energy. Outside this
relaxation the result is only a bound. For physical use the supplied
intervals and capacities must enclose the actual face properties.
Use consistent units and remove a large common energy offset before
rounding. The bound excludes other carriers such as radiation and stresses.

From the repository root run `python -m pytest -q methods/balanced_flux`.
The tests compare to linear programs with one inflow and one outflow
variable per face.
