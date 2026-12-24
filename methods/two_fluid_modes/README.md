# Spatial sidebands in a partially ionized fluid

Compute the local transverse linear generator for an imposed single
traveling shear in a guide field, including neutral viscosity, ion-neutral
friction and scalar magnetic diffusivity. Combine with layer propagation and
[outgoing mode matching](../outgoing_modes) to test open boundaries. The
[temporal generator](../alfven_sidebands) uses a different one-fluid closure.

Use a positive reference Alfvén speed a*, local speed a based on total mass
density, horizontal pump wavenumber k, guide direction z and time dependence
exp(−iωt). Ion velocity, neutral velocity and magnetic velocity of the pump
are along y. Multiply their **complex RMS** amplitudes by k. The magnetic
velocity uses total mass density. Supply a single angular frequency ω and
complex exponent s. The horizontal basis for sideband j is the unit vector
parallel to (−β, α+j). Use consistent units of length and time.

- `fraction` is the charged mass fraction in (0, 1].
- `drag` is the positive momentum relaxation rate of neutrals due to ions.
- `viscous` is the neutral damping rate at k.
- `resistive` is ηk² and `diffusion_time` is η/a² for magnetic diffusivity η.
- `ratio` is a/a*.

For a local flux tube of relative radius R with guide field B, the state
contains all V followed by all H in increasing j. Write I = −R δB for the
transverse magnetic perturbation, H = a* I and V = RB δuᵢ − η dI/dz.
The returned matrix times the state equals a times its spatial derivative.
Use identical reference speed and flux convention in adjacent layers.
Advance with the local travel time dz/a and resolve the phase of the pump.

The momentum equations eliminate neutral velocity algebraically at fixed s.
Singular elimination can mask neutral modes. The return value omits
compressive motion, Hall drift, variations of the mean state in response
to the perturbation and nonlinear saturation. Check Fourier truncation and
the reduced MHD ordering separately.

Original NumPy implementation under the repository license. Run
`python -m pytest -q test_spatial.py` here to compare with the primitive
momentum and induction equations on a periodic grid and a passive uniform
layer including very strong drag.
