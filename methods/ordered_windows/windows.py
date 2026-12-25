"""Maximum sum of marginal squared distances over ordered disjoint intervals."""
import numpy as np


class Windows:
    def __init__(self, covariance, slots):
        c = np.asarray(covariance, float)
        if c.ndim != 2 or not len(c) or c.shape[0] != c.shape[1] or not np.isfinite(c).all():
            raise ValueError("expected a finite nonempty square covariance")
        if not np.allclose(c, c.T, rtol=1e-12, atol=0):
            raise ValueError("expected a symmetric covariance")
        eigen = np.linalg.eigvalsh(c)
        if eigen[0] < -1e-12 * eigen[-1]:
            raise ValueError("indefinite covariance")
        self.size = len(c)
        self.stages = []
        end = np.array([0])
        earliest = 0
        for slot in slots:
            v = np.asarray(slot)
            if v.shape != (3,) or v.dtype.kind not in "iu":
                raise ValueError("use integer (start, stop, width) slots")
            a, b, width = map(int, v)
            earliest = max(a, earliest) + width
            if not 0 <= a < b <= self.size or width <= 0 or earliest > b:
                raise ValueError("invalid or infeasible slots")
            starts = np.arange(a, b - width + 1)
            prior = np.searchsorted(end, starts, side="right")
            ix = starts[:, None] + np.arange(width)
            blocks = c[ix[:, :, None], ix[:, None, :]]
            white = np.linalg.inv(np.linalg.cholesky(blocks))
            self.stages.append((ix, white, prior))
            end = starts + width
        if not self.stages:
            raise ValueError("empty search")

    def __call__(self, scores):
        """One row per realization. Return best sums and zero-based starts."""
        x = np.asarray(scores, float)
        if x.ndim != 2 or x.shape[1] != self.size or not np.isfinite(x).all():
            raise ValueError("expected finite rows matching the covariance")
        table = []
        best = np.zeros((len(x), 1))
        for ix, white, prior in self.stages:
            z = np.einsum("kij,bkj->bki", white, x[:, ix])
            prefix = np.pad(np.maximum.accumulate(best, axis=1), ((0, 0), (1, 0)),
                            constant_values=-np.inf)
            best = np.einsum("bki,bki->bk", z, z) + prefix[:, prior]
            table.append(best)
        value = best.max(axis=1)
        indices = np.empty((len(x), len(table)), int)
        stop = self.size
        for j in reversed(range(len(table))):
            ix = self.stages[j][0]
            allowed = ix[:, -1] < stop
            k = np.where(allowed, table[j], -np.inf).argmax(axis=1)
            indices[:, j] = ix[k, 0]
            stop = indices[:, j:j+1]
        return value, indices
