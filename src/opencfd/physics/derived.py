"""Quantities derived from gridded velocity fields (ADR-0008).

Derived quantities are computed from ``u`` and ``v`` rather than predicted separately, so
they are always consistent with the velocity field. Derivatives are second-order central
differences in the interior and second-order one-sided differences at the array edges
(``numpy.gradient`` with ``edge_order=2``). Arrays are shaped ``(ny, nx)``.
"""

from __future__ import annotations

import numpy as np

from opencfd.physics.nondim import FloatArray


def velocity_gradients(
    u: FloatArray, v: FloatArray, dx: float, dy: float
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """``(∂u/∂x, ∂u/∂y, ∂v/∂x, ∂v/∂y)`` on a uniform grid with spacings ``dx`` and ``dy``."""
    du_dy, du_dx = (np.asarray(g) for g in np.gradient(u, dy, dx, edge_order=2))
    dv_dy, dv_dx = (np.asarray(g) for g in np.gradient(v, dy, dx, edge_order=2))
    return du_dx, du_dy, dv_dx, dv_dy


def vorticity(u: FloatArray, v: FloatArray, dx: float, dy: float) -> FloatArray:
    """Out-of-plane vorticity ``ω = ∂v/∂x − ∂u/∂y``."""
    _, du_dy, dv_dx, _ = velocity_gradients(u, v, dx, dy)
    omega: FloatArray = dv_dx - du_dy
    return omega


def divergence(u: FloatArray, v: FloatArray, dx: float, dy: float) -> FloatArray:
    """``∇·u = ∂u/∂x + ∂v/∂y`` (zero for an exactly incompressible field)."""
    du_dx, _, _, dv_dy = velocity_gradients(u, v, dx, dy)
    div: FloatArray = du_dx + dv_dy
    return div


def speed(u: FloatArray, v: FloatArray) -> FloatArray:
    """Velocity magnitude ``|u|``."""
    magnitude: FloatArray = np.hypot(u, v)
    return magnitude
