"""Drag and lift from gridded fields (ground truth or predicted) by the control-volume method.

Thin batch wrapper around :mod:`opencfd.physics.forces`, with the primary control volume
of the dataset report: 1.5 D upstream, 3 D downstream, ±1.5 D, clipped to the channel.
Comparing predicted-field forces with the FEM reference gives the end-to-end force
error; comparing them with the ground-truth-field forces isolates the model's share.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from opencfd.geometry.grid import CartesianGrid
from opencfd.physics.forces import control_volume_around, control_volume_coefficients

PRIMARY_BOX = (1.5, 3.0, 1.5)
Array = np.ndarray[Any, Any]


def control_volume_forces(
    fields: Array,
    masks: Array,
    params: Array,
    grid: CartesianGrid,
    box: tuple[float, float, float] = PRIMARY_BOX,
) -> Array:
    """``(N, 2)`` array of ``(C_D, C_L)`` for fields ``(N, 3, ny, nx)`` and params ``(N, 4)``."""
    x, y = grid.x_centres(), grid.y_centres()
    out = np.empty((len(params), 2))
    for i, (re, d, cx, cy) in enumerate(np.asarray(params, dtype=np.float64)):
        cv = control_volume_around(
            x, y, (cx, cy), d, upstream=box[0], downstream=box[1], half_height=box[2], margin=2
        )
        u, v, p = (np.asarray(f, dtype=np.float64) for f in fields[i])
        out[i] = control_volume_coefficients(
            u, v, p, masks[i], x, y, cv, reynolds_number=re, diameter=d
        )
    return out
