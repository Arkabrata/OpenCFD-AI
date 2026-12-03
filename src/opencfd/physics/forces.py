"""Drag and lift from gridded fields by a control-volume momentum balance (docs/math/forces.md).

For steady flow, the force per unit span on a body enclosed by a rectangle Γ is

    F = ∮_Γ [ −p n + τ·n − ρ u (u·n) ] dS.

Fields here are **non-dimensional**: ``ũ = u/Ū``, ``p̃ = p/(ρŪ²)``. Coordinates stay in
metres. With ``τ̃ = (D/Re) (∇ũ + ∇ũᵀ)`` (gradients in 1/m),

    C = F / (½ ρ Ū² D) = (2/D) ∮_Γ [ −p̃ n + τ̃·n − ũ (ũ·n) ] ds.

Γ runs along rows and columns of grid points, and the edge integrals use the trapezoidal
rule. Gradients are second-order central differences, so every point on Γ *and its
neighbours* must be fluid. The body must lie strictly inside Γ; solid points inside the box
are irrelevant because only Γ enters the integral.

Transient flow needs the extra term −d/dt ∫_V ρ u dV, which is not implemented yet.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from opencfd.physics.derived import velocity_gradients
from opencfd.physics.nondim import FloatArray


@dataclass(frozen=True, slots=True)
class ControlVolume:
    """Rectangle Γ given by grid indices: columns ``i0..i1`` and rows ``j0..j1`` (inclusive)."""

    i0: int
    i1: int
    j0: int
    j1: int

    def __post_init__(self) -> None:
        if not (self.i0 < self.i1 and self.j0 < self.j1):
            raise ValueError(f"empty control volume {self}")


def control_volume_around(
    x: FloatArray,
    y: FloatArray,
    centre: tuple[float, float],
    diameter: float,
    *,
    upstream: float,
    downstream: float,
    half_height: float,
    margin: int = 1,
) -> ControlVolume:
    """Rectangle around a body, extents in diameters, snapped to grid lines and clipped.

    ``x`` and ``y`` are the 1-D grid coordinates. The rectangle is clipped to keep
    ``margin`` grid lines between Γ and the edge of the array, so central differences on Γ
    never need points outside the grid.
    """
    cx, cy = centre

    def index(coords: FloatArray, value: float) -> int:
        return int(np.argmin(np.abs(coords - value)))

    nx, ny = len(x), len(y)
    i0 = max(margin, index(x, cx - upstream * diameter))
    i1 = min(nx - 1 - margin, index(x, cx + downstream * diameter))
    j0 = max(margin, index(y, cy - half_height * diameter))
    j1 = min(ny - 1 - margin, index(y, cy + half_height * diameter))
    return ControlVolume(i0, i1, j0, j1)


def control_volume_coefficients(
    u: FloatArray,
    v: FloatArray,
    p: FloatArray,
    mask: FloatArray,
    x: FloatArray,
    y: FloatArray,
    cv: ControlVolume,
    *,
    reynolds_number: float,
    diameter: float,
) -> tuple[float, float]:
    """``(C_D, C_L)`` from non-dimensional ``u, v, p`` (shape ``(ny, nx)``) on a uniform grid.

    Raises ``ValueError`` if Γ or its neighbouring points touch the solid (``mask == 0``).
    """
    dx, dy = float(x[1] - x[0]), float(y[1] - y[0])
    i0, i1, j0, j1 = cv.i0, cv.i1, cv.j0, cv.j1
    ring = np.zeros_like(mask, dtype=bool)
    ring[j0 - 1 : j1 + 2, i0 - 1 : i1 + 2] = True
    ring[j0 + 2 : j1 - 1, i0 + 2 : i1 - 1] = False
    if np.any(mask[ring] == 0):
        raise ValueError(f"control volume {cv} is too close to the body")

    du_dx, du_dy, dv_dx, dv_dy = velocity_gradients(u, v, dx, dy)
    k = diameter / reynolds_number
    txx, txy, tyy = 2.0 * k * du_dx, k * (du_dy + dv_dx), 2.0 * k * dv_dy

    def edge(rows: slice | int, cols: slice | int, nx_: float, ny_: float, h: float) -> FloatArray:
        un = u[rows, cols] * nx_ + v[rows, cols] * ny_
        fx = (
            -p[rows, cols] * nx_
            + txx[rows, cols] * nx_
            + txy[rows, cols] * ny_
            - u[rows, cols] * un
        )
        fy = (
            -p[rows, cols] * ny_
            + txy[rows, cols] * nx_
            + tyy[rows, cols] * ny_
            - v[rows, cols] * un
        )
        return np.array([np.trapezoid(fx, dx=h), np.trapezoid(fy, dx=h)])

    cols, rows = slice(i0, i1 + 1), slice(j0, j1 + 1)
    force = (
        edge(rows, i0, -1.0, 0.0, dy)  # inlet side, n = −x̂
        + edge(rows, i1, 1.0, 0.0, dy)  # outlet side, n = +x̂
        + edge(j0, cols, 0.0, -1.0, dx)  # bottom, n = −ŷ
        + edge(j1, cols, 0.0, 1.0, dx)  # top, n = +ŷ
    )
    cd, cl = (2.0 / diameter) * force
    return float(cd), float(cl)
