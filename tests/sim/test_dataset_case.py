"""End-to-end test of one dataset case: solve, grid, and recover the forces from the grid.

Run with:  conda run -n opencfd-sim pytest -m sim
"""

from __future__ import annotations

import os

import numpy as np
import pytest

if os.environ.get("OPENCFD_REQUIRE_SIM") == "1":
    import dolfinx  # noqa: F401
    import gmsh  # noqa: F401
else:
    pytest.importorskip("dolfinx")
    pytest.importorskip("gmsh")

from opencfd.geometry import DFG_CHANNEL, DFG_GEOMETRY, CartesianGrid
from opencfd.physics.forces import control_volume_around, control_volume_coefficients
from opencfd.simulation.dataset import SteadyCase, generate_steady_case

pytestmark = pytest.mark.sim

# DFG 2D-1 as a dataset case: Re = 20, D = 0.1, centre (0.2, 0.2).
DFG_PARAMS = np.array([20.0, 0.1, 0.2, 0.2])
GRID = CartesianGrid(DFG_CHANNEL, 512, 96)


@pytest.fixture(scope="module")
def dfg_case() -> SteadyCase:
    return generate_steady_case(DFG_PARAMS, [GRID], mesh_level=1)


def test_case_converges_to_the_benchmark(dfg_case: SteadyCase) -> None:
    assert dfg_case.converged
    assert not dfg_case.meta["continuation_used"]
    assert dfg_case.meta["drag"] == pytest.approx(5.5795, rel=1e-3)
    assert dfg_case.meta["drag_surface"] == pytest.approx(dfg_case.meta["drag"], rel=2e-3)


def test_gridded_fields_are_non_dimensional_and_masked(dfg_case: SteadyCase) -> None:
    g = dfg_case.grids["512x96"]
    assert g.fields.shape == (3, 96, 512)
    assert g.fields.dtype == np.float32
    assert g.n_filled == 0
    xx, yy = GRID.meshgrid()
    np.testing.assert_array_equal(g.mask, DFG_GEOMETRY.fluid_mask(xx, yy))
    solid = g.mask == 0
    assert np.all(g.fields[:, solid] == 0.0)
    # Mean inlet velocity is Ū, so the first column of u/Ū averages to ~1.
    assert np.mean(g.fields[0, :, 0]) == pytest.approx(1.0, rel=2e-2)
    # Stagnation pressure ahead of the body: p/(ρŪ²) of order one.
    assert 0.5 < float(np.max(g.fields[2])) < 5.0


def test_control_volume_forces_match_fem(dfg_case: SteadyCase) -> None:
    g = dfg_case.grids["512x96"]
    x, y = GRID.x_centres(), GRID.y_centres()
    cv = control_volume_around(x, y, (0.2, 0.2), 0.1, upstream=1.5, downstream=3.0, half_height=1.5)
    u, v, p = (f.astype(np.float64) for f in g.fields)
    cd, cl = control_volume_coefficients(
        u, v, p, g.mask, x, y, cv, reynolds_number=20.0, diameter=0.1
    )
    assert cd == pytest.approx(dfg_case.meta["drag"], rel=2e-3)
    assert cl == pytest.approx(dfg_case.meta["lift"], abs=2e-3)
