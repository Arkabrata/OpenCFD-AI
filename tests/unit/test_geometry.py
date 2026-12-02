"""Tests for opencfd.geometry (shapes, signed distance, grid)."""

from __future__ import annotations

import numpy as np
import pytest

from opencfd.geometry import (
    DFG_CHANNEL,
    DFG_CYLINDER,
    DFG_GEOMETRY,
    CartesianGrid,
    Channel,
    Circle,
    CylinderInChannel,
)


def test_dfg_geometry() -> None:
    assert DFG_CYLINDER.radius == pytest.approx(0.05)
    assert DFG_GEOMETRY.blockage_ratio == pytest.approx(0.1 / 0.41)
    # The DFG cylinder sits 5 mm below the channel centreline (source of steady lift).
    assert DFG_CHANNEL.height / 2 - DFG_CYLINDER.cy == pytest.approx(0.005)


def test_circle_sdf_exact_values() -> None:
    c = Circle(0.2, 0.2, 0.1)
    x = np.array([0.2, 0.25, 0.2, 0.5])
    y = np.array([0.2, 0.2, 0.15, 0.2])
    np.testing.assert_allclose(c.signed_distance(x, y), [-0.05, 0.0, 0.0, 0.25], atol=1e-15)


def test_sdf_satisfies_eikonal_equation() -> None:
    """|∇φ| = 1 in the fluid, checked with central differences.

    The FD truncation error grows like (h/r)² near the centre, where the level sets are
    highly curved, so the check is restricted to the fluid (r > D/2).
    """
    grid = CartesianGrid(DFG_CHANNEL, nx=440, ny=82)
    xx, yy = grid.meshgrid()
    phi = DFG_GEOMETRY.signed_distance(xx, yy)
    gy, gx = np.gradient(phi, grid.dy, grid.dx)
    away_from_centre = phi > 0.0
    interior = np.zeros_like(phi, dtype=bool)
    interior[1:-1, 1:-1] = True
    # Expected FD error just outside the wall: ~(h / r)² / 4 ≈ (0.005 / 0.053)² / 4 ≈ 2.2e-3.
    np.testing.assert_allclose(np.hypot(gx, gy)[away_from_centre & interior], 1.0, atol=3e-3)


def test_fluid_mask_area_matches_circle() -> None:
    grid = CartesianGrid(DFG_CHANNEL, nx=2200, ny=410)
    xx, yy = grid.meshgrid()
    solid_area = (1.0 - DFG_GEOMETRY.fluid_mask(xx, yy)).sum() * grid.dx * grid.dy
    assert solid_area == pytest.approx(np.pi * 0.05**2, rel=2e-3)


@pytest.mark.parametrize(
    "cylinder",
    [
        Circle(0.2, 0.05, 0.1),  # touches the bottom wall
        Circle(0.2, 0.40, 0.1),  # crosses the top wall
        Circle(0.03, 0.2, 0.1),  # crosses the inlet
        Circle(2.18, 0.2, 0.1),  # crosses the outlet
    ],
)
def test_cylinder_too_close_to_boundary_rejected(cylinder: Circle) -> None:
    with pytest.raises(ValueError, match="too close"):
        CylinderInChannel(DFG_CHANNEL, cylinder)


@pytest.mark.parametrize("bad", [0.0, -0.1, float("nan")])
def test_invalid_diameter_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="diameter"):
        Circle(0.2, 0.2, bad)


def test_grid_is_cell_centred_with_yx_layout() -> None:
    grid = CartesianGrid(Channel(2.0, 1.0), nx=4, ny=2)
    assert grid.shape == (2, 4)
    np.testing.assert_allclose(grid.x_centres(), [0.25, 0.75, 1.25, 1.75])
    np.testing.assert_allclose(grid.y_centres(), [0.25, 0.75])
    xx, yy = grid.meshgrid()
    assert xx.shape == yy.shape == (2, 4)
    assert xx[0, 3] == pytest.approx(1.75)
    assert yy[1, 0] == pytest.approx(0.75)
    pts = grid.points()
    assert pts.shape == (8, 2)
    np.testing.assert_allclose(pts[5], [0.75, 0.75])  # row 1, column 1


def test_base_grid_spacing_matches_adr_0003() -> None:
    grid = CartesianGrid(DFG_CHANNEL, nx=512, ny=96)
    assert grid.dx == pytest.approx(0.0043, abs=1e-4)
    assert grid.dy == pytest.approx(0.0043, abs=1e-4)
    assert DFG_CYLINDER.diameter / grid.dx == pytest.approx(23.3, abs=0.1)
