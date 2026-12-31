"""Sum shifted local intensity times a foreground loss on each line of sight."""

import numpy as np
from numba import njit, prange


def _bracket(axis, x):
    a = np.asarray(axis, float)
    if (a.ndim != 1 or not a.size or not np.isfinite(a).all()
            or (np.diff(a) <= 0).any() or np.any((x < a[0]) | (x > a[-1]))):
        raise ValueError("Provide sorted grids enclosing the ray coordinates.")
    if a.size == 1:
        return np.zeros(x.shape, np.int64), np.zeros(x.shape)
    i = np.searchsorted(a, x).clip(1, a.size - 1) - 1
    return i, (x - a[i]) / (a[i + 1] - a[i])


@njit
def _light(f, p, a, t, j, h):
    c = f[t, j, p] * (1 - a) + f[t, j, p + 1] * a
    if h == 0:
        return c
    z = f[t, j + 1, p] * (1 - a) + f[t, j + 1, p + 1] * a
    return c + h * (z - c)


@njit(parallel=True)
def _sum(light, loss, w, it, ft, im, fm, shift, offset, n):
    out = np.zeros((light.shape[0], n))
    for b in prange(len(out)):
        for i in range(len(w)):
            if w[i] == 0:
                continue
            p0 = int(np.floor(shift[i]))
            a = shift[i] - p0
            j0 = int(np.floor(offset[i]))
            r = offset[i] - j0
            for u in range(max(0, -j0), min(n, loss.shape[2] - j0)):
                j = j0 + u
                if j == loss.shape[2] - 1:
                    if r > 0:
                        continue
                    g = loss[i, b, j]
                else:
                    g = loss[i, b, j] * (1 - r) + loss[i, b, j + 1] * r
                p, f = p0 + u, a
                if p == light.shape[-1] - 1:
                    p, f = p - 1, 1.
                y = _light(light[b], p, f, it[i], im[i], fm[i])
                if ft[i] > 0:
                    z = _light(light[b], p, f, it[i] + 1, im[i], fm[i])
                    y += ft[i] * (z - y)
                out[b, u] += w[i] * g * y
    return out


def backlit_sum(intensity, t_grid, mu_grid, loss, weights, t, mu, star, gas, *,
                start, size, step):
    """Integrate loss of light on a common redward log-wavelength grid.

    intensity[band, temperature, mu, pixel], loss[ray, band, pixel].
    weights, t, mu, star and gas have one entry per ray. star and gas
    are the **shifted** first sample coordinates for each input grid.
    Output starts at start, with size samples. All three grids have the
    same positive step in c delta log wavelength. No normalization.
    """
    src, g = (np.asarray(x, float) for x in (intensity, loss))
    w, t, mu, star, gas = (np.asarray(x, float) for x in (weights, t, mu, star, gas))
    if (w.ndim != 1 or not w.size or not all(x.shape == w.shape for x in (t, mu, star, gas))
            or src.ndim != 4 or g.ndim != 3 or not src.size
            or src.shape[-1] < 2 or g.shape[-1] < 2 or g.shape[:2] != (w.size, len(src))):
        raise ValueError("Check band, ray and pixel dimensions.")
    if (not isinstance(size, (int, np.integer)) or size < 1
            or np.ndim(start) or np.ndim(step) or step <= 0
            or not all(np.isfinite(x).all() for x in (w, t, mu, star, gas, src, g, start, step))):
        raise ValueError("Check the output grid and finite inputs.")
    it, ft = _bracket(t_grid, t)
    im, fm = _bracket(mu_grid, mu)
    if src.shape[1:3] != (len(t_grid), len(mu_grid)):
        raise ValueError("Check the two local intensity axes.")
    shift, offset = (start - star) / step, (start - gas) / step
    if shift.min() < 0 or shift.max() > src.shape[-1] - size:
        raise ValueError("Pad the local intensity before shifting.")
    # Cap disjoint windows to keep integer indices in range.
    return _sum(src, g, w, it, ft, im, fm, shift, offset.clip(-size, g.shape[-1]), size)
