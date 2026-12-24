"""Find outgoing solutions by matching orthonormal subspaces at an interior face."""
from typing import NamedTuple

import numpy as np


class Match(NamedTuple):
    phase: complex
    logabs: float
    mismatch: float
    left: np.ndarray
    right: np.ndarray


def _trace(basis, pivots, v):
    """Back substitute with a separate amplitude scale at each face."""
    fields, logs = [], []
    level = 0.
    for i in reversed(range(len(basis))):
        mag = np.linalg.norm(v)
        if not mag:
            return np.zeros((len(basis), len(basis[0])), complex), np.zeros(len(basis))
        v = v/mag
        level += np.log(mag)
        fields.append(basis[i]@v)
        logs.append(level)
        if i:
            v = np.linalg.solve(pivots[i-1], v)
    return np.asarray(fields[::-1]), np.asarray(logs[::-1])


def match(steps, cut=None):
    """Test a finite stack at one spectral parameter, with zero incoming waves.

    Each invertible step advances [forward, backward]. The cut is the
    number of steps on the left, defaulting to half the stack. Return
    the determinant of the full backward block as phase and log magnitude,
    smallest singular value of the joined bases and two candidate fields.
    The cut face occurs in both fields. Check their agreement before use.
    """
    a = np.asarray(steps, complex)
    if (a.ndim != 3 or not a.size or a.shape[-1] != a.shape[-2]
            or a.shape[-1] % 2 or not np.isfinite(a).all()):
        raise ValueError("Expected a nonempty stack of even square matrices")
    if cut is None:
        cut = len(a)//2
    if not isinstance(cut, (int, np.integer)) or not 0 <= cut <= len(a):
        raise ValueError("Invalid cut face")
    n = a.shape[-1]//2
    p, l = np.linalg.slogdet(a)
    if np.any(p == 0.):
        raise np.linalg.LinAlgError("Singular transfer step")
    phase, logabs = p[cut:].prod(), l[cut:].sum()
    # R starts at the right edge and travels backward. L starts at the left.
    right, left = np.split(np.eye(2*n, dtype=complex), 2, axis=1)
    tracks = []
    for q, part, reverse in ((right, a[cut:][::-1], True), (left, a[:cut], False)):
        bases, factors = [q], []
        for t in part:
            q, r = np.linalg.qr(np.linalg.solve(t, q) if reverse else t@q)
            sign, ln = np.linalg.slogdet(r)
            phase *= sign
            logabs += ln
            bases.append(q)
            factors.append(r)
        tracks.append((bases, factors))
    matrix = np.column_stack([b[-1] for b, _ in tracks])
    sign, ln = np.linalg.slogdet(matrix)
    _, s, vh = np.linalg.svd(matrix)
    u, v = np.split(vh[-1].conj(), 2)
    r, lr = _trace(*tracks[0], u)
    f, lf = _trace(*tracks[1], -v)
    scale = max(lr.max(), lf.max())
    return Match(phase*sign, logabs+ln, s[-1], f*np.exp(lf-scale)[:, None],
                 (r*np.exp(lr-scale)[:, None])[::-1])
