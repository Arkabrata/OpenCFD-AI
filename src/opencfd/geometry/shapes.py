"""Parametric geometry for confined bluff-body flow (pure NumPy; no meshing dependencies).

Coordinates are dimensional (metres) with the origin at the lower-left corner of the
channel inlet: ``0 <= x <= length``, ``0 <= y <= height``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from opencfd.physics.nondim import FloatArray


@dataclass(frozen=True, slots=True)
class Channel:
    """Rectangular channel ``[0, length] x [0, height]`` (m)."""

    length: float = 2.2
    height: float = 0.41

    def __post_init__(self) -> None:
        if not (self.length > 0.0 and self.height > 0.0):
            raise ValueError(f"channel dimensions must be positive, got {self}")


@dataclass(frozen=True, slots=True)
class Circle:
    """Circular obstacle with centre ``(cx, cy)`` and diameter ``diameter`` (m)."""

    cx: float
    cy: float
    diameter: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.diameter) and self.diameter > 0.0):
            raise ValueError(f"diameter must be positive, got {self.diameter!r}")
        if not (math.isfinite(self.cx) and math.isfinite(self.cy)):
            raise ValueError("centre coordinates must be finite")

    @property
    def radius(self) -> float:
        return 0.5 * self.diameter

    @property
    def reference_length(self) -> float:
        """Length scale used for Re and force coefficients: the diameter."""
        return self.diameter

    def signed_distance(self, x: FloatArray, y: FloatArray) -> FloatArray:
        """Exact signed distance to the circle boundary: negative inside, positive outside."""
        distance: FloatArray = np.hypot(x - self.cx, y - self.cy)
        return distance - self.radius


@dataclass(frozen=True, slots=True)
class CylinderInChannel:
    """A circular cylinder inside a channel, with a minimum wall clearance check.

    ``min_gap`` is the smallest allowed distance (m) between the cylinder and any channel
    boundary. It keeps meshes well-shaped and the inlet/outlet away from the body.
    """

    channel: Channel
    cylinder: Circle
    min_gap: float = 0.01

    def __post_init__(self) -> None:
        c, ch = self.cylinder, self.channel
        gaps = {
            "bottom wall": c.cy - c.radius,
            "top wall": ch.height - (c.cy + c.radius),
            "inlet": c.cx - c.radius,
            "outlet": ch.length - (c.cx + c.radius),
        }
        too_close = {k: v for k, v in gaps.items() if v < self.min_gap}
        if too_close:
            raise ValueError(
                f"cylinder too close to the channel boundary (min_gap={self.min_gap}): "
                + ", ".join(f"{k} gap={v:.4g} m" for k, v in too_close.items())
            )

    @property
    def blockage_ratio(self) -> float:
        """``D / H``: fraction of the channel height blocked by the cylinder."""
        return self.cylinder.diameter / self.channel.height

    def signed_distance(self, x: FloatArray, y: FloatArray) -> FloatArray:
        """Signed distance to the obstacle (channel walls are not included)."""
        return self.cylinder.signed_distance(x, y)

    def fluid_mask(self, x: FloatArray, y: FloatArray) -> FloatArray:
        """1.0 at points in the fluid (outside the obstacle), 0.0 inside or on it."""
        return (self.signed_distance(x, y) > 0.0).astype(np.float64)


#: Schäfer & Turek (1996) DFG benchmark geometry: D = 0.1 m centred at (0.2, 0.2).
DFG_CHANNEL = Channel(length=2.2, height=0.41)
DFG_CYLINDER = Circle(cx=0.2, cy=0.2, diameter=0.1)
DFG_GEOMETRY = CylinderInChannel(channel=DFG_CHANNEL, cylinder=DFG_CYLINDER)
