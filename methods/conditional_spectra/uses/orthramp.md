# Conditioning on measured bins with OrthRAMP

With all native pixels, [conditioning](../) and projecting out the
columns of C Bᵀ remove the same information. Compare precision matrices
because the two calculations can choose different bases. Both examples
leave a gap in the bin coverage and duplicate a bin.

If a pixel contributed to a measured bin before it was masked, the
conditional prediction for the remaining pixels still depends on it.
Write S for row selection and A = S(I − C Bᵀ(B C Bᵀ)⁺ B). The residual
covariance is A C Aᵀ. Its pseudoinverse handles exact redundancies.
A projection that first discards pixel 1 would give a zero column there.

Run at [52f3697](https://github.com/HajimeKawahara/exodepot/tree/52f3697e988563ad5d4b5ead8450f000a224b3a8)
with [OrthRAMP](https://github.com/HajimeKawahara/orthramp/tree/06f7e35a13b3f20ff9e7bfb72bbff5462ccb55d1)
on the Python path. The CPU check used Python 3.12.2, JAX 0.10.0,
NumPy 2.1.0 and SciPy 1.17.1.

```python
import jax
import numpy as np
from orthramp import factorize
from methods.conditional_spectra.conditional import Conditional

jax.config.update("jax_enable_x64", True)
for B in (np.array([[1, 1, 0, 0, 0], [0, 0, 0, 1, 1], [1, 1, 0, 0, 0]]) / 2,
          np.array([[1, 2, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1], [1, 2, 0, 0, 0, 0]]) / 3):
    n = B.shape[1]
    C = .4 ** abs(np.subtract.outer(np.arange(n), np.arange(n)))
    I = np.eye(n)
    J = C @ B.T
    op = factorize(J, cholesky=np.linalg.cholesky(C))
    T = Conditional(C, B).T
    np.testing.assert_allclose(op.adjoint(op.apply(I)), T.T @ T, atol=1e-12, rtol=0)

    keep = np.arange(n) != 1
    A = (I - J @ np.linalg.pinv(B @ J) @ B)[keep]
    P = A.T @ np.linalg.pinv(A @ C @ A.T, rcond=1e-12) @ A
    U = Conditional(C, B, mask=keep).T
    np.testing.assert_allclose(U.T @ U, P, atol=1e-12, rtol=0)
    assert np.linalg.norm(U[:, 1]) > .1
```

The largest absolute discrepancies were 1.34e-15 for the full operator
and 7.58e-15 for the masked covariance comparison, rounded up.
Both masked examples retain a column norm above 0.87 for pixel 1.
These synthetic checks assume exact bin measurements and a known,
well-conditioned native covariance.
