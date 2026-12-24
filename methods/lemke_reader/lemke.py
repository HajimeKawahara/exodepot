"""Read the plain-text, combined SYNspec Lemke tables."""

from typing import NamedTuple

import numpy as np


class Profile(NamedTuple):
    log_alpha: np.ndarray
    log_ne: np.ndarray
    log_temperature: np.ndarray
    log_profile: np.ndarray
    quality: np.ndarray


def read_lemke(text):
    """Map (lower, upper) to each profile, with all log10 values as tabulated.

    The last three axes are electron density, temperature and detuning.
    The quality array has only the first two of these axes.
    """
    tokens = text.split()
    words = iter(tokens)
    result = {}

    def count():
        n = int(next(words))
        if n < 1 or n > len(tokens):
            raise ValueError("Invalid dimension.")
        return n

    try:
        for _ in range(count()):
            specs = []
            for _ in range(count()):
                key = (int(next(words)), int(next(words)))
                start = np.array([float(next(words)) for i in range(3)])
                step = np.array([float(next(words)) for i in range(3)])
                a, d, t = count(), count(), count()
                if not (0 < key[0] < key[1] and (1+a)*d*t <= len(tokens)
                        and np.all(step > 0) and np.isfinite(start + step*[a, d, t]).all()):
                    raise ValueError("Invalid transition or grid.")
                specs.append((key, start, step, a, d, t))
            for key, start, step, a, d, t in specs:
                if (key in result or next(words) != f"nl={key[0]:02d}"
                        or next(words) != f"nu={key[1]:02d}"):
                    raise ValueError("Repeated or mismatched line label.")
                values = np.fromiter(words, float, d*t*(1+a)).reshape(d, t, 1+a)
                if not np.isfinite(values).all():
                    raise ValueError("Expected finite log profiles and quality flags.")
                axes = [x + h*np.arange(n) for x, h, n in zip(start, step, (a, d, t))]
                result[key] = Profile(*axes, values[..., 1:], values[..., 0])
    except StopIteration as err:
        raise ValueError("Truncated header.") from err
    if next(words, None) is not None:
        raise ValueError("Unexpected data after the last line.")
    return result
