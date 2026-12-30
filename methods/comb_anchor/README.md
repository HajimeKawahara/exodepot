# Anchoring a frequency comb with an arc lamp

Which integer offset sets the absolute wavelength scale of an extracted
order? Use a calibration lamp such as ThAr in the same instrument frame.
First fit relative comb tooth positions and evaluate that continuous
mode coordinate at the measured lamp peaks. Use the approximate absolute
order to keep the scan small. No stellar or planetary line is required.

```python
import numpy as np
from methods.comb_anchor.anchor import comb_scores

m = np.array([41502.5, 41584.74, 41620.1])
offsets = np.arange(-6, 7)
atlas = np.sort(2.99792458e17 / ((m + 3) * 1.6e10 + 5e9))
scores, v = comb_scores(m, offsets, atlas, spacing_hz=1.6e10,
                        origin_hz=5e9, sigma_kms=0.4)
assert offsets[scores.argmax()] == 3
```

Each candidate uses frequency `(mode + offset) * spacing_hz + origin_hz`.
Find the nearest vacuum atlas entry in log wavelength for each peak.
Sum Gaussian weights of the signed residuals `c log(predicted / atlas)`.
The two neighboring entries suffice, including at either edge.
Rows follow the input offset order. Compare the top two scores and check
the residual scatter, number of close coincidences and wavelength coverage.
Allow a tie or reject an ambiguous order.

The score is a coincidence count, with no posterior interpretation.
Multiple peaks can prefer one atlas entry. Dense or periodic atlases can
create aliases. A wrong spacing, missed tooth, air wavelengths, a lamp
drift or too narrow a search range can invalidate a common integer.
Check a separate order or lamp and keep the instrument calibration
uncertainty in any subsequent inference.

Adapted from an order calibration procedure. Python and NumPy under
the repository license. Run
`python -m pytest -q methods/comb_anchor/test_anchor.py` from the root.
The synthetic scan uses exhaustive all-pairs matching as a reference.
