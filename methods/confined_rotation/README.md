# Confine rotation to a spherical cap

A zonal velocity around one axis crosses a boundary defined by a different pole. Simply tapering the speed introduces divergence. For position x, cap pole p and spin axis a, take the curl of the vector potential g(m) (a · x) x where m = p · x / |x|. The angular velocity g and its derivative must both vanish at a closed cap edge. A constant g gives rigid rotation. The extra term g'(m) (a · x / |x|) p × x turns the flow along the edge. It can be large for narrow tapers.

Supply a function returning g, g' and g'' for a NumPy array of m. Pass velocity as the optional tangent to obtain the directional derivative as well. For a superposed flow, differentiate each field along the same full velocity. The field is tangent to spheres, so any radial density preserves zero mass divergence. Angular density changes require a different construction. No momentum balance or stability is implied.

Run `python -m pytest -q methods/confined_rotation` from the repository root. See `test_field.py` for a cubic taper, finite differences, and checks of the rigid and sealed limits. Requires NumPy and pytest. Developed for exojax-escape under the MIT license.
