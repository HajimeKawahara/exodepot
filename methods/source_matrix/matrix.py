"""An affine emergent spectrum for source functions on an ordered ray."""

import jax
import jax.numpy as jnp
from exojax.rt.rtransfer import rtrun_emis_pureabs_ibased_intensity_surface as intensity


def source_matrix(dtau, offset, scale, surface, labels, groups, mu=1.):
    """Return the spectrum at zero coefficients and the grouped responses.

    Inputs with two axes are segments by frequencies, observer first.
    Each segment source is offset[i] + scale[i] * coefficient[labels[i]].
    Keep groups static for JIT. Use vmap for independent rays.
    """
    dt, b, a, s, m = (jnp.asarray(z, float) for z in (dtau, offset, scale, surface, mu))
    index = jnp.asarray(labels)
    if dt.ndim != 2 or min(dt.shape) < 1 or a.shape != dt.shape or b.shape != dt.shape:
        raise ValueError("Use matching segment by frequency arrays.")
    if s.shape != dt.shape[1:] or index.shape != dt.shape[:1] or m.ndim:
        raise ValueError("Expected a surface spectrum, segment labels and a scalar cosine.")
    if not jnp.issubdtype(index.dtype, jnp.integer) or not isinstance(groups, int) or groups < 1:
        raise ValueError("Supply integer labels and a positive number of groups.")

    # The transfer is diagonal in frequency. Each input frequency
    # contributes to exactly one term of the sum in reverse mode.
    def total(x):
        y = intensity(dt, b + a*x[index], s, m[None])[0]
        return jnp.sum(y), y

    matrix, base = jax.grad(total, has_aux=True)(jnp.zeros((groups, dt.shape[1]), dtype=dt.dtype))
    valid = (jnp.all(jnp.isfinite(dt) & (dt >= 0.) & jnp.isfinite(a) & jnp.isfinite(b))
             & jnp.all(jnp.isfinite(s)) & jnp.all((index >= 0) & (index < groups))
             & (m > 0.) & (m <= 1.))
    return jnp.where(valid, base, jnp.nan), jnp.where(valid, matrix, jnp.nan)
