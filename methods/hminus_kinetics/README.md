# H-minus kinetics

How does a prescribed radiation field change the steady H⁻ abundance?
Supply `hminus_balance` with frequency and quadrature weights in Hz, the
**bare** photodetachment cross section in cm², photon occupation $n$,
temperature in K and the LTE density in cm⁻³. A net LTE opacity would
count stimulated terms twice.

For $w=8\pi\nu^2\sigma\,\Delta\nu/c^2$, detachment is $R=\sum w n$ and
attachment per LTE ion is $A=\sum w e^{-h\nu/(kT)}(1+n)$. In a fixed
thermal bath with collisional loss $C$ in s⁻¹ the departure coefficient
is $(A+C)/(R+C)$. The inverse collisional term assumes thermal balance.

Outputs include signed extinction per cm, emissivity per Hz per steradian
in cgs and net energy absorbed from radiation in erg cm⁻³ s⁻¹. The
caller supplies the reservoir, cross sections and any collisional loss.
This one-cell model leaves the temperature and radiation field fixed.
It isolates the balance used in `low_negative.radiation` and
`low_minus.reactions` in the exojax-escape Hα experiments.

Run the [example tests](test_hminus.py) from the repository root with NumPy and pytest.

```sh
python -m pytest -q methods/hminus_kinetics/test_hminus.py
```

[Scoped MCEG record](../../mceg/contracts/hminus_kinetics.yaml)
