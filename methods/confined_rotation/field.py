"""A divergence-free rotation field on a spherical cap."""

import numpy as np


def rotation(x, pole, axis, window, tangent=None):
    """Return velocity and optionally its directional derivative along tangent.

    Cartesian positions and tangents have a final axis of length three.
    The two axes are unit vectors. For m = dot(pole, x) / norm(x),
    window(m) returns angular frequency, first and second m derivatives.
    The window must depend only on m. Include other velocities in tangent
    to obtain this field's contribution to the full advective acceleration.
    """
    vectors = [x, pole, axis] + ([] if tangent is None else [tangent])
    if any(np.iscomplexobj(t) for t in vectors):
        raise ValueError("Use real vectors.")
    x, p, a, *directions = (np.asarray(t, float) for t in vectors)
    if (a.shape != (3,) or p.shape != (3,) or
            any(t.ndim == 0 or t.shape[-1] != 3 or not np.isfinite(t).all()
                for t in (x, p, a, *directions)) or
            not np.allclose([a @ a, p @ p], 1., atol=1.e-12, rtol=0.)):
        raise ValueError("Use finite three-vectors and unit axes.")

    def dot(u, v):
        return np.sum(u * v, axis=-1, keepdims=True)

    r = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.all((r > 0.) & np.isfinite(r)):
        raise ValueError("Require finite positive radii.")
    n = x / r
    m = np.clip(dot(p, n)[..., 0], -1., 1.)
    values = tuple(window(m))
    if len(values) != 3 or any(np.iscomplexobj(v) or not np.isfinite(v).all() for v in values):
        raise ValueError("Expected three finite real window values.")
    g, h, k = (np.broadcast_to(v, m.shape)[..., None] for v in values)
    z = dot(a, n)
    # Curl of g(m) * dot(axis, x) * x. The radial terms vanish.
    w = g * a + (h * z) * p
    v = np.cross(w, x)
    if tangent is None:
        return v
    dx = np.broadcast_to(directions[0], x.shape)
    dn = (dx - dot(n, dx) * n) / r
    dm = dot(p, dn)
    dw = (h * dm) * a + (k * dm * z + h * dot(a, dn)) * p
    return v, np.cross(dw, x) + np.cross(w, dx)
