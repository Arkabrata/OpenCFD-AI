"""Sample FEM solutions on a regular Cartesian grid (ADR-0003).

Every grid point is located in the (curved, quadratic) mesh and the FEM functions are
evaluated there, so the P2 velocity and P1 pressure are interpolated exactly within each
element. The fluid/solid split comes from the *analytic* signed distance, not from the
mesh, so the mask is identical for ground truth and for any model input:

* solid points (inside the cylinder): ``u = v = p = 0``; pressure there is meaningless
  and every loss and metric must use the mask;
* fluid points: FEM values. A fluid point that the mesh does not cover (possible only
  within the tiny gap between the true circle and its quadratic approximation) takes the
  value of the nearest located fluid point; the count is reported so it can be checked.

Point location is serial only, like ``common.evaluate_at``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from dolfinx import geometry
from scipy.spatial import cKDTree

from opencfd.geometry.grid import CartesianGrid
from opencfd.geometry.shapes import CylinderInChannel


@dataclass(frozen=True, slots=True)
class GridSample:
    velocity: np.ndarray[Any, Any]
    """Shape ``(2, ny, nx)``: u, v in the units of the FEM solution."""
    pressure: np.ndarray[Any, Any]
    """Shape ``(ny, nx)``: kinematic pressure p / ρ in the units of the FEM solution."""
    sdf: np.ndarray[Any, Any]
    """Analytic signed distance to the cylinder (m), shape ``(ny, nx)``."""
    mask: np.ndarray[Any, Any]
    """1 in the fluid, 0 in the solid, shape ``(ny, nx)``."""
    n_filled: int
    """Fluid points not covered by the mesh and filled from their nearest neighbour."""


def locate(
    mesh: Any, points: np.ndarray[Any, Any]
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Cell index of each point (first colliding cell) and a found flag."""
    if mesh.comm.size != 1:
        raise NotImplementedError("grid sampling is implemented for serial runs only")
    pts = np.zeros((len(points), 3))
    pts[:, :2] = points
    tree = geometry.bb_tree(mesh, mesh.topology.dim)
    candidates = geometry.compute_collisions_points(tree, pts)
    colliding = geometry.compute_colliding_cells(mesh, candidates, pts)
    offsets = np.asarray(colliding.offsets)
    found = np.diff(offsets) > 0
    cells = np.full(len(points), -1, dtype=np.int32)
    cells[found] = np.asarray(colliding.array)[offsets[:-1][found]]
    return cells, found


def sample_on_grid(
    velocity: Any, pressure: Any, geometry_: CylinderInChannel, grid: CartesianGrid
) -> GridSample:
    """Evaluate a collapsed P2 velocity and P1 pressure on ``grid``."""
    xx, yy = grid.meshgrid()
    sdf = geometry_.signed_distance(xx, yy)
    fluid = (sdf > 0.0).ravel()
    points = grid.points()

    mesh = velocity.function_space.mesh
    cells, found = locate(mesh, points)
    use = fluid & found
    pts3 = np.zeros((int(use.sum()), 3))
    pts3[:, :2] = points[use]
    uv = np.zeros((len(points), 2))
    p = np.zeros(len(points))
    uv[use] = np.asarray(velocity.eval(pts3, cells[use])).reshape(-1, 2)
    p[use] = np.asarray(pressure.eval(pts3, cells[use])).ravel()

    missing = fluid & ~found
    if missing.any():
        tree = cKDTree(points[use])
        _, nearest = tree.query(points[missing])
        located = np.flatnonzero(use)[nearest]
        uv[missing] = uv[located]
        p[missing] = p[located]

    shape = grid.shape
    return GridSample(
        velocity=uv.T.reshape(2, *shape),
        pressure=p.reshape(shape),
        sdf=sdf,
        mask=fluid.reshape(shape).astype(np.uint8),
        n_filled=int(missing.sum()),
    )
