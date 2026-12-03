"""Numerical tests for the transient (BDF2/EXT2) solver. Require the simulation environment."""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

if os.environ.get("OPENCFD_REQUIRE_SIM") == "1":
    import dolfinx  # noqa: F401
    import gmsh  # noqa: F401
else:
    pytest.importorskip("dolfinx")
    pytest.importorskip("gmsh")

from opencfd.geometry import DFG_GEOMETRY
from opencfd.simulation.common import mesh_cylinder_channel
from opencfd.simulation.mesh import MeshSizes
from opencfd.simulation.steady import solve_steady
from opencfd.simulation.transient import (
    TransientOptions,
    TransientResult,
    inlet_ramp,
    solve_transient,
)

pytestmark = pytest.mark.sim

U_MEAN_RE20 = 0.2


@pytest.fixture(scope="module")
def mesh_level0() -> object:
    return mesh_cylinder_channel(DFG_GEOMETRY, MeshSizes.for_level(DFG_GEOMETRY, 0))


@pytest.fixture(scope="module")
def re20_from_rest(mesh_level0: object) -> TransientResult:
    options = TransientOptions(dt=0.05, t_end=10.0, ramp_time=1.0)
    return solve_transient(mesh_level0, DFG_GEOMETRY, U_MEAN_RE20, options)


def test_inlet_ramp() -> None:
    assert inlet_ramp(0.0, 1.0) == 0.0
    assert inlet_ramp(0.5, 1.0) == pytest.approx(0.5)
    assert inlet_ramp(1.0, 1.0) == 1.0
    assert inlet_ramp(3.0, 1.0) == 1.0
    assert inlet_ramp(0.0, 0.0) == 1.0  # no ramp


def test_options_validation() -> None:
    assert TransientOptions(dt=0.1, t_end=1.0).num_steps == 10
    with pytest.raises(ValueError, match="invalid"):
        TransientOptions(dt=0.0, t_end=1.0)


def test_history_has_one_entry_per_step(re20_from_rest: TransientResult) -> None:
    t, drag, lift = re20_from_rest.history.arrays()
    assert len(t) == len(drag) == len(lift) == re20_from_rest.diagnostics.num_steps == 200
    assert t[-1] == pytest.approx(10.0)
    assert np.all(np.isfinite(drag))
    assert np.all(np.isfinite(lift))


def test_steady_regime_converges_to_newton_solution(
    mesh_level0: object, re20_from_rest: TransientResult
) -> None:
    """Below the shedding onset the transient solution must settle on the steady one.

    At a fixed point the BDF2/EXT2 scheme reduces exactly to the steady equations, so the
    agreement is limited only by how far the transient has decayed, not by Δt.
    """
    steady = solve_steady(mesh_level0, DFG_GEOMETRY, U_MEAN_RE20).forces_volume()
    _, drag, lift = re20_from_rest.history.arrays()
    assert drag[-1] == pytest.approx(steady.drag, rel=1e-4)
    assert lift[-1] == pytest.approx(steady.lift, rel=1e-2)
    assert math.isclose(re20_from_rest.diagnostics.reynolds_number, 20.0)
