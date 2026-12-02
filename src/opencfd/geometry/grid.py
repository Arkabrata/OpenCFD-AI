"""Regular Cartesian grid over the channel (ADR-0003).

Conventions:
    * Cell-centred: point ``(i, j)`` sits at ``x = (i + 0.5) dx``, ``y = (j + 0.5) dy``.
      No grid point lies exactly on a channel wall.
    * Arrays are shaped ``(ny, nx)``: the first index is ``y`` (row), the second ``x``
      (column), matching image/tensor layout ``(H, W)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from opencfd.geometry.shapes import Channel
from opencfd.physics.nondim import FloatArray


@dataclass(frozen=True, slots=True)
class CartesianGrid:
    channel: Channel
    nx: int
    ny: int

    def __post_init__(self) -> None:
        if self.nx < 2 or self.ny < 2:
            raise ValueError(f"grid needs at least 2 points per direction, got {self.nx}x{self.ny}")

    @property
    def dx(self) -> float:
        return self.channel.length / self.nx

    @property
    def dy(self) -> float:
        return self.channel.height / self.ny

    @property
    def shape(self) -> tuple[int, int]:
        """Array shape ``(ny, nx)``."""
        return (self.ny, self.nx)

    def x_centres(self) -> FloatArray:
        return (np.arange(self.nx, dtype=np.float64) + 0.5) * self.dx

    def y_centres(self) -> FloatArray:
        return (np.arange(self.ny, dtype=np.float64) + 0.5) * self.dy

    def meshgrid(self) -> tuple[FloatArray, FloatArray]:
        """Return ``(X, Y)`` coordinate arrays, each shaped ``(ny, nx)``."""
        xx, yy = np.meshgrid(self.x_centres(), self.y_centres(), indexing="xy")
        return xx, yy

    def points(self) -> FloatArray:
        """All grid points as an ``(ny * nx, 2)`` array, row-major over ``(ny, nx)``."""
        xx, yy = self.meshgrid()
        return np.column_stack([xx.ravel(), yy.ravel()])
