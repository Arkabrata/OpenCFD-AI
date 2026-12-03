from __future__ import annotations

import numpy as np
import pytest

from opencfd.geometry import DFG_CHANNEL, CartesianGrid
from opencfd.physics.derived import divergence, speed, vorticity

GRID = CartesianGrid(DFG_CHANNEL, 128, 32)
XX, YY = GRID.meshgrid()


def test_solid_body_rotation_has_vorticity_twice_the_rate() -> None:
    omega = 1.7
    u, v = -omega * YY, omega * XX
    np.testing.assert_allclose(vorticity(u, v, GRID.dx, GRID.dy), 2.0 * omega, atol=1e-12)
    np.testing.assert_allclose(divergence(u, v, GRID.dx, GRID.dy), 0.0, atol=1e-12)


def test_derivatives_are_exact_for_quadratics_including_edges() -> None:
    # Second-order differences (one-sided at the edges) are exact for quadratic fields.
    u, v = XX**2 + YY**2, XX * YY
    np.testing.assert_allclose(vorticity(u, v, GRID.dx, GRID.dy), YY - 2.0 * YY, atol=1e-11)
    np.testing.assert_allclose(divergence(u, v, GRID.dx, GRID.dy), 2.0 * XX + XX, atol=1e-11)


def test_vorticity_converges_at_second_order() -> None:
    errors = []
    for n in (64, 128, 256):
        g = CartesianGrid(DFG_CHANNEL, n, n // 4)
        x, y = g.meshgrid()
        u, v = np.sin(3 * y) * np.cos(x), np.cos(3 * y) * np.sin(2 * x)
        exact = 2 * np.cos(3 * y) * np.cos(2 * x) - 3 * np.cos(3 * y) * np.cos(x)
        errors.append(np.max(np.abs(vorticity(u, v, g.dx, g.dy) - exact)))
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert np.all(orders > 1.8)


def test_speed() -> None:
    assert speed(np.array([3.0]), np.array([4.0]))[0] == pytest.approx(5.0)
