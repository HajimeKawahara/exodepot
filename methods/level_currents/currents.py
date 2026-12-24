"""Signed rate contributions to the net population of groups of levels."""

import numpy as np


def group_currents(transfers, inside):
    """Sum net influx for each level group and process.

    transfers[..., process, source, destination] contains directed event
    rates per volume, already multiplied by populations. Include a reservoir
    as a level for ionization or other open channels. inside[group, level]
    is boolean. Returns [..., group, process] in the units of transfers.
    """
    flow = np.asarray(transfers, dtype=float)
    mask = np.asarray(inside)
    if (
        flow.ndim < 3
        or flow.shape[-1] != flow.shape[-2]
        or mask.ndim != 2
        or mask.shape[1] != flow.shape[-1]
        or mask.dtype != bool
    ):
        raise ValueError("expected square transfers and matching boolean level groups")
    if not np.isfinite(flow).all() or np.any(flow < 0):
        raise ValueError("event rates must be finite and nonnegative")
    # Subtract reverse flows on each crossing edge before summing.
    i, j = np.triu_indices(flow.shape[-1], k=1)
    current = flow[..., i, j] - flow[..., j, i]
    crossing = mask[:, j].astype(int) - mask[:, i]
    return np.einsum("...pe,ge->...gp", current, crossing)
