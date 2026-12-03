"""Generate one steady dataset case: mesh, solve, check, sample on grids (docs/adr/0013).

Fields are returned **non-dimensional** (ADR-0004): ``u/Ū``, ``v/Ū`` and ``p/(ρŪ²)``.
Forces are FEM reference values from the volume (residual) method, with the surface
integral kept as a cross-check.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from opencfd.data.sampling import geometry_for
from opencfd.geometry.grid import CartesianGrid
from opencfd.simulation.common import Fluid, mesh_cylinder_channel
from opencfd.simulation.gridding import sample_on_grid
from opencfd.simulation.mesh import MeshSizes
from opencfd.simulation.stability import solve_steady_with_continuation


@dataclass(frozen=True, slots=True)
class GriddedCase:
    fields: np.ndarray[Any, Any]
    """``(3, ny, nx)`` float32: u/Ū, v/Ū, p/(ρŪ²); zero in the solid."""
    sdf: np.ndarray[Any, Any]
    """``(ny, nx)`` float32 signed distance (m), negative inside the cylinder."""
    mask: np.ndarray[Any, Any]
    """``(ny, nx)`` uint8, 1 in the fluid."""
    n_filled: int


@dataclass
class SteadyCase:
    params: np.ndarray[Any, Any]
    converged: bool
    meta: dict[str, Any]
    grids: dict[str, GriddedCase] = field(default_factory=dict)


def grid_key(grid: CartesianGrid) -> str:
    return f"{grid.nx}x{grid.ny}"


def generate_steady_case(
    params: np.ndarray[Any, Any],
    grids: list[CartesianGrid],
    *,
    mesh_level: int = 1,
    fluid: Fluid | None = None,
) -> SteadyCase:
    """Solve the case ``(Re, D, cx, cy)`` and sample it on each grid.

    A case whose Newton solve does not converge (even with continuation) is returned with
    ``converged=False`` and no grids; the caller logs it and keeps it out of the dataset.
    """
    fluid = fluid or Fluid()
    geometry = geometry_for(params)
    re, d = float(params[0]), float(params[1])
    u_mean = re * fluid.kinematic_viscosity / d

    t0 = time.perf_counter()
    mesh_data = mesh_cylinder_channel(geometry, MeshSizes.for_level(geometry, mesh_level))
    t_mesh = time.perf_counter() - t0
    solution, continued = solve_steady_with_continuation(mesh_data, geometry, re, fluid=fluid)
    diag = solution.diagnostics
    meta: dict[str, Any] = {
        "reynolds_number": re,
        "mean_velocity": u_mean,
        "mesh_level": mesh_level,
        "num_cells": diag.num_cells,
        "num_dofs": diag.num_dofs,
        "newton_iterations": diag.newton_iterations,
        "converged_reason": diag.converged_reason,
        "continuation_used": continued,
        "mesh_time_s": t_mesh,
    }
    if not diag.converged:
        meta["solve_time_s"] = time.perf_counter() - t0 - t_mesh
        return SteadyCase(params=params, converged=False, meta=meta)

    volume, surface = solution.forces_volume(), solution.forces_surface()
    meta.update(
        drag=volume.drag,
        lift=volume.lift,
        drag_surface=surface.drag,
        lift_surface=surface.lift,
        solve_time_s=time.perf_counter() - t0 - t_mesh,
    )

    t1 = time.perf_counter()
    velocity, pressure = solution.velocity, solution.kinematic_pressure
    out: dict[str, GriddedCase] = {}
    for grid in grids:
        s = sample_on_grid(velocity, pressure, geometry, grid)
        fields = np.concatenate([s.velocity / u_mean, (s.pressure / u_mean**2)[None]], axis=0)
        out[grid_key(grid)] = GriddedCase(
            fields=fields.astype(np.float32),
            sdf=s.sdf.astype(np.float32),
            mask=s.mask,
            n_filled=s.n_filled,
        )
    meta["sample_time_s"] = time.perf_counter() - t1
    meta["n_filled"] = {k: g.n_filled for k, g in out.items()}
    return SteadyCase(params=params, converged=True, meta=meta, grids=out)
