"""Building blocks shared by the steady and transient FEniCSx solvers.

Keeping these in one place guarantees that both solvers use the same function space,
boundary conditions, residual form and force evaluation (ADR-0002, ADR-0010).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import basix.ufl
import gmsh
import numpy as np
import ufl
from dolfinx import fem, geometry
from dolfinx.io import gmsh as gmshio
from mpi4py import MPI

from opencfd.geometry.shapes import CylinderInChannel
from opencfd.physics.nondim import parabolic_inlet_profile
from opencfd.simulation.mesh import Marker, MeshSizes, build_gmsh_model


@dataclass(frozen=True, slots=True)
class Fluid:
    density: float = 1.0
    """ρ in kg/m³."""
    kinematic_viscosity: float = 1.0e-3
    """ν in m²/s."""


def mesh_cylinder_channel(
    geometry_: CylinderInChannel,
    sizes: MeshSizes,
    *,
    geometric_order: int = 2,
    comm: MPI.Comm = MPI.COMM_WORLD,
) -> Any:
    """Mesh the domain with gmsh on rank 0 and distribute it; returns dolfinx MeshData."""
    gmsh.initialize()
    try:
        if comm.rank == 0:
            build_gmsh_model(geometry_, sizes, geometric_order=geometric_order)
        return gmshio.model_to_mesh(gmsh.model, comm, 0, gdim=2)
    finally:
        gmsh.finalize()


def taylor_hood_space(mesh: Any) -> tuple[Any, Any]:
    """Mixed P2-P1 space ``W`` and the collapsed velocity space ``V``."""
    cell = mesh.basix_cell()
    p2 = basix.ufl.element("Lagrange", cell, 2, shape=(2,))
    p1 = basix.ufl.element("Lagrange", cell, 1)
    W = fem.functionspace(mesh, basix.ufl.mixed_element([p2, p1]))
    V, _ = W.sub(0).collapse()
    return W, V


def parabolic_inlet(V: Any, channel_height: float, mean_velocity: float) -> Any:
    """Velocity function on ``V`` holding the parabolic inlet profile with mean Ū."""
    u_inlet = fem.Function(V)
    u_inlet.interpolate(
        lambda x: np.vstack(
            [parabolic_inlet_profile(x[1], channel_height, mean_velocity), np.zeros(x.shape[1])]
        )
    )
    return u_inlet


def velocity_bcs(W: Any, V: Any, facet_tags: Any, u_inlet: Any) -> list[Any]:
    """Inlet profile ``u_inlet`` plus no-slip on channel walls and obstacle."""
    u_zero = fem.Function(V)
    u_zero.x.array[:] = 0.0

    def bc(value: Any, marker: Marker) -> Any:
        dofs = fem.locate_dofs_topological((W.sub(0), V), 1, facet_tags.find(marker))
        return fem.dirichletbc(value, dofs, W.sub(0))

    return [bc(u_inlet, Marker.INLET), bc(u_zero, Marker.WALLS), bc(u_zero, Marker.OBSTACLE)]


def momentum_residual(u: Any, p: Any, v: Any, nu: float, advecting: Any | None = None) -> Any:
    """Momentum residual integrand in gradient form (kinematic pressure).

    ``advecting`` is the advecting velocity in the convective term ``(a·∇)u``; it defaults
    to ``u`` (fully nonlinear). Time-stepping schemes pass an extrapolated velocity.
    """
    a = u if advecting is None else advecting
    return nu * ufl.inner(ufl.grad(u), ufl.grad(v)) + ufl.inner(ufl.grad(u) * a, v) - p * ufl.div(v)


def obstacle_unit_fields(V: Any, facet_tags: Any) -> tuple[Any, Any]:
    """P2 fields equal to ê_x (resp. ê_y) on obstacle nodes and zero elsewhere.

    Used as test functions in the volume (residual) force method, docs/math/forces.md.
    """
    dofs = fem.locate_dofs_topological(V, 1, facet_tags.find(Marker.OBSTACLE))
    bs = V.dofmap.index_map_bs
    fields = []
    for i in range(2):
        f = fem.Function(V)
        f.x.array[:] = 0.0
        f.x.array[dofs * bs + i] = 1.0
        fields.append(f)
    return fields[0], fields[1]


def assemble_scalar(integrand_or_form: Any) -> float:
    """Assemble a scalar form (or integrand already multiplied by a measure) over all ranks."""
    form = (
        integrand_or_form
        if isinstance(integrand_or_form, fem.Form)
        else fem.form(integrand_or_form)
    )
    local = fem.assemble_scalar(form)
    return float(form.mesh.comm.allreduce(local, op=MPI.SUM))


def global_size(W: Any) -> tuple[int, int]:
    """(number of cells, number of degrees of freedom) over all ranks."""
    mesh = W.mesh
    cells = mesh.topology.index_map(mesh.topology.dim).size_global
    dofs = W.dofmap.index_map.size_global * W.dofmap.index_map_bs
    return int(cells), int(dofs)


def evaluate_at(function: Any, points: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Evaluate a scalar ``function`` at ``points`` (shape ``(n, 2)``); serial runs only."""
    mesh = function.function_space.mesh
    if mesh.comm.size != 1:
        raise NotImplementedError("point evaluation is implemented for serial runs only")
    pts = np.zeros((len(points), 3))
    pts[:, :2] = points
    tree = geometry.bb_tree(mesh, mesh.topology.dim)
    candidates = geometry.compute_collisions_points(tree, pts)
    colliding = geometry.compute_colliding_cells(mesh, candidates, pts)
    cells = []
    for i in range(len(pts)):
        links = colliding.links(i)
        if len(links) == 0:
            raise ValueError(f"point {points[i]} is not inside the fluid mesh")
        cells.append(links[0])
    return np.asarray(function.eval(pts, np.asarray(cells, dtype=np.int32))).ravel()
