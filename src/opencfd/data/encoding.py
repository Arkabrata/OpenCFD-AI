"""Model input and target encoding for the steady task (ADR-0015).

Inputs are five channels on the grid, ``(5, ny, nx)``:

=========  ==================================================================
``sdf``    signed distance to the cylinder, standardised with train statistics
``mask``   fluid mask (1 fluid, 0 solid), unscaled
``log_re`` ``log(Re)`` standardised, broadcast as a constant channel
``x``      x coordinate mapped to ``[-1, 1]`` over the channel
``y``      y coordinate mapped to ``[-1, 1]`` over the channel
=========  ==================================================================

Targets are ``u/Ū, v/Ū, p/(ρŪ²)`` standardised per channel with train statistics over
fluid cells. Solid cells of the *encoded* target are set to zero, so a model is never
asked to produce the arbitrary value ``(0 − mean)/std`` inside the body; all losses and
metrics are masked anyway.

Everything here is NumPy, so the same encoding serves the baselines, the PyTorch
dataset and inference.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from opencfd.data.normalise import ChannelNormaliser
from opencfd.geometry.grid import CartesianGrid

INPUT_CHANNELS: tuple[str, ...] = ("sdf", "mask", "log_re", "x", "y")
TARGET_CHANNELS: tuple[str, ...] = ("u", "v", "p")
Array = np.ndarray[Any, Any]


@dataclass(frozen=True, slots=True)
class Normalisation:
    """Train-split statistics for fields (u, v, p) and scalar inputs (log Re, SDF)."""

    fields: ChannelNormaliser
    inputs: ChannelNormaliser

    @classmethod
    def load(cls, path: str | Path) -> Normalisation:
        d = json.loads(Path(path).read_text())
        return cls(
            fields=ChannelNormaliser.from_dict(d["fields"]),
            inputs=ChannelNormaliser.from_dict(d["inputs"]),
        )

    def _input(self, name: str) -> tuple[float, float]:
        i = self.inputs.names.index(name)
        return self.inputs.mean[i], self.inputs.std[i]


def coordinate_channels(grid: CartesianGrid) -> tuple[Array, Array]:
    """x and y mapped to ``[-1, 1]`` over the channel (cell centres), shape ``(ny, nx)``."""
    xx, yy = grid.meshgrid()
    return 2.0 * xx / grid.channel.length - 1.0, 2.0 * yy / grid.channel.height - 1.0


def encode_inputs(
    sdf: Array,
    mask: Array,
    reynolds: float | Array,
    grid: CartesianGrid,
    norm: Normalisation,
) -> Array:
    """Input channels for one case ``(5, ny, nx)`` or a batch ``(N, 5, ny, nx)``.

    ``sdf`` and ``mask`` are ``(ny, nx)`` or ``(N, ny, nx)``; ``reynolds`` is a scalar or
    ``(N,)``.
    """
    batched = np.ndim(sdf) == 3
    sdf_b = np.asarray(sdf, dtype=np.float32).reshape(-1, *grid.shape)
    mask_b = np.asarray(mask, dtype=np.float32).reshape(-1, *grid.shape)
    re = np.asarray(reynolds, dtype=np.float64).reshape(-1)
    n = sdf_b.shape[0]
    if re.size != n:
        raise ValueError(f"got {re.size} Reynolds numbers for {n} cases")
    m_sdf, s_sdf = norm._input("sdf")
    m_re, s_re = norm._input("log_reynolds")
    x, y = coordinate_channels(grid)
    out = np.empty((n, len(INPUT_CHANNELS), *grid.shape), dtype=np.float32)
    out[:, 0] = (sdf_b - m_sdf) / s_sdf
    out[:, 1] = mask_b
    out[:, 2] = ((np.log(re) - m_re) / s_re)[:, None, None]
    out[:, 3] = x
    out[:, 4] = y
    return out if batched else out[0]


def encode_targets(fields: Array, mask: Array, norm: Normalisation) -> Array:
    """Standardise ``(…, 3, ny, nx)`` fields; solid cells become exactly zero."""
    f = np.asarray(fields, dtype=np.float32)
    encoded = norm.fields.encode(f if f.ndim == 4 else f[None])
    encoded = encoded * np.asarray(mask, dtype=np.float32).reshape(-1, 1, *f.shape[-2:])
    out: Array = encoded if f.ndim == 4 else encoded[0]
    return out


def decode_targets(encoded: Array, mask: Array, norm: Normalisation) -> Array:
    """Inverse of :func:`encode_targets`: physical non-dimensional fields, zero in the solid."""
    e = np.asarray(encoded, dtype=np.float32)
    decoded = norm.fields.decode(e if e.ndim == 4 else e[None])
    decoded = decoded * np.asarray(mask, dtype=np.float32).reshape(-1, 1, *e.shape[-2:])
    out: Array = decoded if e.ndim == 4 else decoded[0]
    return out
