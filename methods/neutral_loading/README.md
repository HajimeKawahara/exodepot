# Holding the density profile fixed when adding a neutral gas

A mass loading test can conflate dilution with a changing hydrostatic
scale height. Compare atomic hydrogen plus electrons with the same gas
and a passive neutral constituent such as helium. At fixed temperature,
electron fraction per H nucleus and total pressure, how much extra
specific stress restores the original mass density?

```python
from methods.neutral_loading.loading import loading

a, ds = loading(6., 0., .25, 4.)
assert a == 2 and ds == 2.25
```

Let u be kT per hydrogen mass, x free electrons per nucleus of hydrogen,
y neutral particles per H and q their mass relative to H. The mass per H
is multiplied by a = 1 + qy. At unchanged density the thermal pressure
per mass falls from u(1+x) to u(1+x+y)/a. Add the signed difference ds
to the original nonthermal pressure per mass. Use any consistent squared
speed unit. Divide the old H density by a. Use the same gravity and
boundary radius when comparing hydrostatic thickness.

The inputs are broadcastable real arrays. Check the final support for
nonnegativity. A different ionization or temperature solution breaks
the density tie. The calculation supplies no stress source, opacity,
chemistry or energy balance. It neglects electron mass and molecules.
Original NumPy implementation under the repository license.

Run `python -m pytest -q methods/neutral_loading` from the repository root.
