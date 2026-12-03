"""Per-channel standardisation fitted on the training split only.

Statistics are computed over **fluid** cells only: solid cells hold placeholder zeros
(pressure there is undefined), which would otherwise bias the mean and shrink the
standard deviation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

Array = np.ndarray[Any, Any]


@dataclass(frozen=True, slots=True)
class ChannelNormaliser:
    """``x̂ = (x − mean) / std`` per channel; channels are axis ``channel_axis``."""

    names: tuple[str, ...]
    mean: tuple[float, ...]
    std: tuple[float, ...]
    channel_axis: int = 1

    def __post_init__(self) -> None:
        if not (len(self.names) == len(self.mean) == len(self.std)):
            raise ValueError("names, mean and std must have the same length")
        if any(not np.isfinite(s) or s <= 0.0 for s in self.std):
            raise ValueError(f"std must be finite and positive, got {self.std}")

    @classmethod
    def fit(
        cls,
        data: Array,
        names: Sequence[str],
        *,
        mask: Array | None = None,
        channel_axis: int = 1,
    ) -> ChannelNormaliser:
        """Fit on ``data`` (e.g. ``(N, C, H, W)``); ``mask`` (``(N, H, W)``) selects fluid cells."""
        stats = RunningChannelStats(len(names), channel_axis=channel_axis)
        stats.update(data, mask)
        return stats.normaliser(names)

    def _shape(self, ndim: int) -> tuple[int, ...]:
        shape = [1] * ndim
        shape[self.channel_axis] = len(self.names)
        return tuple(shape)

    def encode(self, data: Array) -> Array:
        m = np.reshape(self.mean, self._shape(data.ndim))
        s = np.reshape(self.std, self._shape(data.ndim))
        out: Array = ((data - m) / s).astype(data.dtype, copy=False)
        return out

    def decode(self, data: Array) -> Array:
        m = np.reshape(self.mean, self._shape(data.ndim))
        s = np.reshape(self.std, self._shape(data.ndim))
        out: Array = (data * s + m).astype(data.dtype, copy=False)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "names": list(self.names),
            "mean": list(self.mean),
            "std": list(self.std),
            "channel_axis": self.channel_axis,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ChannelNormaliser:
        return cls(
            tuple(d["names"]),
            tuple(float(v) for v in d["mean"]),
            tuple(float(v) for v in d["std"]),
            int(d.get("channel_axis", 1)),
        )


class RunningChannelStats:
    """Streaming per-channel mean and variance (Chan et al. parallel update, float64).

    Lets a normaliser be fitted one batch at a time, so the training split never has to
    be loaded into memory at once.
    """

    def __init__(self, n_channels: int, *, channel_axis: int = 1) -> None:
        self.channel_axis = channel_axis
        self.count = np.zeros(n_channels)
        self.mean = np.zeros(n_channels)
        self.m2 = np.zeros(n_channels)

    def update(self, data: Array, mask: Array | None = None) -> None:
        x = np.moveaxis(np.asarray(data), self.channel_axis, 0).reshape(len(self.count), -1)
        keep = None if mask is None else np.asarray(mask, dtype=bool).reshape(-1)
        for c in range(len(self.count)):
            values = (x[c] if keep is None else x[c][keep]).astype(np.float64)
            n_b = values.size
            if n_b == 0:
                continue
            mean_b = float(values.mean())
            m2_b = float(np.sum((values - mean_b) ** 2))
            n_a = self.count[c]
            n = n_a + n_b
            delta = mean_b - self.mean[c]
            self.mean[c] += delta * n_b / n
            self.m2[c] += m2_b + delta**2 * n_a * n_b / n
            self.count[c] = n

    def normaliser(self, names: Sequence[str]) -> ChannelNormaliser:
        if np.any(self.count == 0):
            raise ValueError("no data seen for at least one channel")
        std = np.sqrt(self.m2 / self.count)
        return ChannelNormaliser(
            tuple(names),
            tuple(float(m) for m in self.mean),
            tuple(float(v) for v in std),
            self.channel_axis,
        )
