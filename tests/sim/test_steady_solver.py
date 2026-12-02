"""Numerical tests for the steady FEniCSx solver. Require the simulation environment.

Run with:  conda run -n opencfd-sim pytest -m sim
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pytest

if os.environ.get("OPENCFD_REQUIRE_SIM") == "1":
    # In the CI solver job a missing simulation stack must fail loudly, not skip silently.
    import dolfinx  # noqa: F401
    import gmsh  # noqa: F401
else:
    pytest.importorskip("dolfinx")
    pytest.importorskip("gmsh")

from opencfd.geometry import DFG_CHANNEL, DFG_GEOMETRY, Circle, CylinderInChannel
from opencfd.physics.nondim import mean_velocity_of_parabolic_profile
from opencfd.simulation.mesh import Marker, MeshSizes
from opencfd.simulation.steady import SteadySolution, mesh_cylinder_channel, solve_steady

pytestmark = pytest.mark.sim

U_MEAN_2D1 = mean_velocity_of_parabolic_profile(0.3)  # Re = 20


@pytest.fixture(scope="module")
def dfg_2d1_level1() -> SteadySolution:
    mesh_data = mesh_cylinder_channel(DFG_GEOMETRY, MeshSizes.for_level(DFG_GEOMETRY, 1))
    return solve_steady(mesh_data, DFG_GEOMETRY, U_MEAN_2D1)


def test_mesh_has_all_boundary_markers(dfg_2d1_level1: SteadySolution) -> None:
    tags: Any = dfg_2d1_level1.mesh_data.facet_tags
    for marker in (Marker.INLET, Marker.OUTLET, Marker.WALLS, Marker.OBSTACLE):
        assert len(tags.find(marker)) > 0, marker.name


def test_newton_converges_quadratically_fast(dfg_2d1_level1: SteadySolution) -> None:
    diag = dfg_2d1_level1.diagnostics
    assert diag.converged
    assert diag.newton_iterations <= 8
    assert diag.reynolds_number == pytest.approx(20.0)


def test_dfg_2d1_within_published_bands(dfg_2d1_level1: SteadySolution) -> None:
    forces = dfg_2d1_level1.forces_volume()
    p_front, p_back = dfg_2d1_level1.pressure_at(np.array([[0.15, 0.2], [0.25, 0.2]]))
    assert 5.57 <= forces.drag <= 5.59
    assert 0.0104 <= forces.lift <= 0.0110
    assert 0.1172 <= p_front - p_back <= 0.1176


def test_surface_and_volume_drag_agree(dfg_2d1_level1: SteadySolution) -> None:
    """Two independent force evaluations must agree once the mesh resolves the flow."""
    assert dfg_2d1_level1.forces_surface().drag == pytest.approx(
        dfg_2d1_level1.forces_volume().drag, rel=5e-3
    )


def test_centred_cylinder_has_no_lift() -> None:
    """Symmetry check: a cylinder on the channel centreline produces zero steady lift."""
    geom = CylinderInChannel(DFG_CHANNEL, Circle(0.2, DFG_CHANNEL.height / 2, 0.1))
    mesh_data = mesh_cylinder_channel(geom, MeshSizes.for_level(geom, 0))
    sol = solve_steady(mesh_data, geom, U_MEAN_2D1)
    assert sol.diagnostics.converged
    forces = sol.forces_volume()
    assert abs(forces.lift) < 1e-3 * forces.drag


def test_lift_sign_for_off_centre_cylinder(dfg_2d1_level1: SteadySolution) -> None:
    """DFG cylinder sits below the centreline; the reference lift is positive."""
    assert dfg_2d1_level1.forces_volume().lift > 0.0
