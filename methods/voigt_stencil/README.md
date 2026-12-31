# Voigt opacity on a finite pixel stencil

An isolated line affects a small portion of a long spectrum. Use ExoJAX `vvoigt` on the supplied wavenumbers within a fixed pixel radius, then add the contributions to each layer with a JAX scatter. Work and intermediate storage scale with the number of layers, lines per call and stencil width. Process large catalogs in blocks by passing the previous result as `base`.

Assign the nearest integer pixel to each center, including centers just outside the interval. For a log grid starting at `nu0` use `np.rint(np.log(centers / nu0) / dlognu).astype(int)`, with signed grid spacing. Supply wavenumbers, positive Gaussian standard deviations and nonnegative Lorentz half widths in inverse cm. Strengths integrated over wavenumber give cross sections after summing. Include the absorber column for optical depth. Use x64 and pass the integer radius as a static argument. See `test_stencil.py` for edge, blending and derivative examples.

The approximation discards all wings outside the assigned stencil without renormalization. Increase its width and check the observable against dense transfer. Sharp grid changes, long damping wings and unresolved line cores require particular care. Gradients are conditional on fixed membership. Reassign pixels after large shifts. Floating-point summation order can vary across devices.

Run `python -m pytest -q methods/voigt_stencil` with JAX, ExoJAX, NumPy, SciPy and pytest. Adapted from exojax-escape under the MIT license.
