# Read combined Lemke hydrogen Stark tables

Extract hydrogen VCS profiles and quality flags from the whitespace
layout of SYNspec's `lemke.dat`. See the [catalog](https://cdsarc.cds.unistra.fr/viz-bin/ReadMe/J/A%2BAS/122/285)
and [Lemke (1997)](https://aas.aanda.org/articles/aas/pdf/1997/05/ds1108.pdf)
for the physical profiles. Other editions can use different file formats.
The example uses invented numbers.

```python
from lemke import read_lemke

text = "1 1 2 3 -2 13 4 1 .5 .3 2 1 1 nl=02 nu=03 0 -1 -2"
line = read_lemke(text)[2, 3]
assert line.log_profile.shape == (1, 1, 2)
```

Supply the entire text of a trusted table. Each series has a count,
then all grid headers, then labeled lines in the same order. Each
header gives the lower and upper levels and three triples of origins,
steps and lengths. The grids are log10 reduced detuning, log10 electron
density in cm⁻³ and log10 temperature in kelvin. Profiles have the
detuning axis last. Preserve the quality flag for each density and
temperature and check it before using any interpolation corner.

The reader leaves the log10 profiles and grids in table units. Before
using [stark_profiles](../stark_profiles), convert the reduced detuning
and density per unit detuning to a common thermal coordinate at every
grid point and check normalization. The flag policy, line center, wing
extension and interpolation are separate physical choices.

Original NumPy reader under the repository license. No line tables are
included. Run `python -m pytest -q test_lemke.py` to check the synthetic
series, array order, malformed headers and truncation handling.
