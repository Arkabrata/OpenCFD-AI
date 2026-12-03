"""Field error metrics on masked grids (plan §7).

All metrics are per sample and per channel, computed over **fluid cells only**, on
physical non-dimensional fields (u/Ū, v/Ū, p/(ρŪ²)), never on standardised ones, so
numbers are comparable across normalisations and models. Aggregate with
:func:`summarise`; report median, p90 and worst case, not only the mean.
"""

from __future__ import annotations

from typing import Any

import numpy as np

Array = np.ndarray[Any, Any]


def _masked(pred: Array, true: Array, mask: Array) -> tuple[Array, Array, Array]:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(true, dtype=np.float64)
    if p.shape != t.shape or p.ndim != 4:
        raise ValueError(f"expected matching (N, C, H, W) arrays, got {p.shape} and {t.shape}")
    m = np.asarray(mask, dtype=np.float64).reshape(p.shape[0], 1, *p.shape[2:])
    return p, t, m


def relative_l2(pred: Array, true: Array, mask: Array) -> Array:
    """``‖pred − true‖₂ / ‖true‖₂`` over fluid cells, shape ``(N, C)``."""
    p, t, m = _masked(pred, true, mask)
    num = np.sqrt(np.sum(m * (p - t) ** 2, axis=(2, 3)))
    den = np.sqrt(np.sum(m * t**2, axis=(2, 3)))
    out: Array = num / np.maximum(den, 1e-30)
    return out


def rmse(pred: Array, true: Array, mask: Array) -> Array:
    """Root-mean-square error over fluid cells, shape ``(N, C)``."""
    p, t, m = _masked(pred, true, mask)
    count = np.sum(m, axis=(2, 3))
    out: Array = np.sqrt(np.sum(m * (p - t) ** 2, axis=(2, 3)) / count)
    return out


def mae(pred: Array, true: Array, mask: Array) -> Array:
    """Mean absolute error over fluid cells, shape ``(N, C)``."""
    p, t, m = _masked(pred, true, mask)
    out: Array = np.sum(m * np.abs(p - t), axis=(2, 3)) / np.sum(m, axis=(2, 3))
    return out


def summarise(values: Array) -> dict[str, float]:
    """Mean, median, 90th percentile and maximum of a 1-D array of per-sample values."""
    v = np.asarray(values, dtype=np.float64).ravel()
    return {
        "mean": float(np.mean(v)),
        "median": float(np.median(v)),
        "p90": float(np.percentile(v, 90)),
        "max": float(np.max(v)),
    }
