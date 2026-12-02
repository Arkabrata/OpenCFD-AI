"""Steady incompressible Navier–Stokes around a cylinder in a channel (FEniCSx 0.11).

Discretisation (ADR-0002):
    * Taylor–Hood P2–P1 mixed elements (inf-sup stable).
    * Viscous term in gradient form, ν ∇u : ∇v, so the natural outflow condition is the
      DFG "do-nothing" condition ν ∂u/∂n − p n = 0 (docs/math/boundary-conditions.md).
    * Full Newton (PETSc SNES) with a direct LU solve (MUMPS). The first Newton step from
      a zero initial guess is exactly a Stokes solve.

Pressure inside the solver is *kinematic* (p / ρ); results are reported in Pa.

Forces on the body are computed two ways (docs/math/forces.md):
    * ``surface``: ∮ σ·n_b dS over the cylinder boundary.
    * ``volume``: −ρ R(u, p; v_e), where R is the discrete residual and v_e is a P2 field
      equal to a unit vector on the cylinder and zero on every other boundary node. By
      Galerkin orthogonality this converges faster than the surface integral.

Point evaluation (``pressure_at``) currently assumes a serial run.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import basix.ufl
import gmsh
import numpy as np
import ufl
from dolfinx import fem, geometry
from dolfinx.fem.petsc import NonlinearProblem
from dolfinx.io import gmsh as gmshio
from mpi4py import MPI

from opencfd.geometry.shapes import CylinderInChannel
from opencfd.physics.nondim import FlowScales, parabolic_inlet_profile
from opencfd.simulation.mesh import Marker, MeshSizes, build_gmsh_model


@dataclass(frozen=True, slots=True)
class Fluid:
    density: float = 1.0
    """ρ in kg/m³."""
    kinematic_viscosity: float = 1.0e-3
    """ν in m²/s."""


@dataclass(frozen=True, slots=True)
class SolverOptions:
    snes_rtol: float = 1e-10
    snes_atol: float = 1e-10
    max_iterations: int = 30
    linear_solver: str = "mumps"


@dataclass(frozen=True, slots=True)
class SteadyDiagnostics:
    reynolds_number: float
    mean_velocity: float
    num_cells: int
    num_dofs: int
    newton_iterations: int
    converged: bool
    converged_reason: int
    wall_time_s: float


@dataclass(frozen=True, slots=True)
class ForceCoefficients:
    drag: float
    lift: float


@dataclass
class SteadySolution:
    """Converged (or not; check ``diagnostics.converged``) steady flow field."""

    mesh_data: Any
    geometry: CylinderInChannel
    fluid: Fluid
    scales: FlowScales
    w: fem.Function
    diagnostics: SteadyDiagnostics

    @property
    def velocity(self) -> fem.Function:
        return self.w.sub(0).collapse()

    @property
    def kinematic_pressure(self) -> fem.Function:
        return self.w.sub(1).collapse()

    # ------------------------------------------------------------------ forces
    def forces_surface(self) -> ForceCoefficients:
        """Drag and lift from the surface integral of the stress on the cylinder."""
        mesh = self.mesh_data.mesh
        u, p = ufl.split(self.w)
        nu = self.fluid.kinematic_viscosity
        sigma = -p * ufl.Identity(2) + nu * (ufl.grad(u) + ufl.grad(u).T)
        n = ufl.FacetNormal(mesh)  # points out of the fluid, i.e. into the body
        ds = ufl.Measure("ds", domain=mesh, subdomain_data=self.mesh_data.facet_tags)
        rho = self.fluid.density
        # Force on the body: ∮ σ·n_b with n_b = −n.
        fx = -rho * _assemble(ufl.dot(sigma, n)[0] * ds(Marker.OBSTACLE))
        fy = -rho * _assemble(ufl.dot(sigma, n)[1] * ds(Marker.OBSTACLE))
        return self._coefficients(fx, fy)

    def forces_volume(self) -> ForceCoefficients:
        """Drag and lift from the residual tested with a unit field on the cylinder."""
        mesh = self.mesh_data.mesh
        V, _ = self.w.function_space.sub(0).collapse()
        obstacle_facets = self.mesh_data.facet_tags.find(Marker.OBSTACLE)
        obstacle_dofs = fem.locate_dofs_topological(V, 1, obstacle_facets)
        u, p = ufl.split(self.w)
        rho = self.fluid.density
        components = []
        for i in range(2):
            v_e = fem.Function(V)
            v_e.x.array[:] = 0.0
            v_e.x.array[obstacle_dofs * V.dofmap.index_map_bs + i] = 1.0
            residual = _momentum_residual(u, p, v_e, self.fluid.kinematic_viscosity)
            components.append(-rho * _assemble(residual * ufl.dx(domain=mesh)))
        return self._coefficients(components[0], components[1])

    def _coefficients(self, fx: float, fy: float) -> ForceCoefficients:
        return ForceCoefficients(
            drag=self.scales.force_coefficient(fx), lift=self.scales.force_coefficient(fy)
        )

    # ------------------------------------------------------------------ point values
    def pressure_at(self, points: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Static gauge pressure (Pa) at ``points`` (shape ``(n, 2)``); serial only."""
        mesh = self.mesh_data.mesh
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
        p = self.kinematic_pressure.eval(pts, np.asarray(cells, dtype=np.int32))
        return self.fluid.density * np.asarray(p).ravel()


def _momentum_residual(u: Any, p: Any, v: Any, nu: float) -> Any:
    """Integrand of the momentum residual in gradient form (kinematic pressure)."""
    return nu * ufl.inner(ufl.grad(u), ufl.grad(v)) + ufl.inner(ufl.grad(u) * u, v) - p * ufl.div(v)


def _assemble(integrand: Any) -> float:
    form = fem.form(integrand)
    local = fem.assemble_scalar(form)
    mesh = form.mesh
    return float(mesh.comm.allreduce(local, op=MPI.SUM))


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


def solve_steady(
    mesh_data: Any,
    geometry_: CylinderInChannel,
    mean_velocity: float,
    *,
    fluid: Fluid | None = None,
    options: SolverOptions | None = None,
    initial_guess: SteadySolution | None = None,
) -> SteadySolution:
    """Solve steady Navier–Stokes for a parabolic inlet with mean velocity ``mean_velocity``.

    ``initial_guess`` (a solution on the same mesh, e.g. at a nearby Re) enables
    continuation in Re for cases where Newton from rest would not converge.
    """
    fluid = fluid or Fluid()
    options = options or SolverOptions()
    t0 = time.perf_counter()

    mesh = mesh_data.mesh
    facet_tags = mesh_data.facet_tags
    cell = mesh.basix_cell()
    p2 = basix.ufl.element("Lagrange", cell, 2, shape=(2,))
    p1 = basix.ufl.element("Lagrange", cell, 1)
    W = fem.functionspace(mesh, basix.ufl.mixed_element([p2, p1]))
    V, _ = W.sub(0).collapse()

    # --- Dirichlet conditions on velocity: parabolic inlet, no-slip on walls and cylinder.
    H = geometry_.channel.height
    u_inlet = fem.Function(V)
    u_inlet.interpolate(
        lambda x: np.vstack([parabolic_inlet_profile(x[1], H, mean_velocity), np.zeros(x.shape[1])])
    )
    u_zero = fem.Function(V)
    u_zero.x.array[:] = 0.0

    def velocity_bc(value: fem.Function, marker: Marker) -> fem.DirichletBC:
        dofs = fem.locate_dofs_topological((W.sub(0), V), 1, facet_tags.find(marker))
        return fem.dirichletbc(value, dofs, W.sub(0))

    bcs = [
        velocity_bc(u_inlet, Marker.INLET),
        velocity_bc(u_zero, Marker.WALLS),
        velocity_bc(u_zero, Marker.OBSTACLE),
    ]

    # --- Nonlinear residual. Do-nothing outflow is the natural condition of this form.
    w = fem.Function(W)
    if initial_guess is not None:
        w.x.array[:] = initial_guess.w.x.array
    u, p = ufl.split(w)
    v, q = ufl.TestFunctions(W)
    F = (_momentum_residual(u, p, v, fluid.kinematic_viscosity) - q * ufl.div(u)) * ufl.dx

    problem = NonlinearProblem(
        F,
        w,
        bcs=bcs,
        petsc_options_prefix="opencfd_steady_",
        petsc_options={
            "snes_type": "newtonls",
            "snes_linesearch_type": "none",
            "snes_rtol": options.snes_rtol,
            "snes_atol": options.snes_atol,
            "snes_max_it": options.max_iterations,
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": options.linear_solver,
        },
    )
    problem.solve()
    snes = problem.solver
    reason = int(snes.getConvergedReason())
    iterations = int(snes.getIterationNumber())
    w.x.scatter_forward()

    scales = FlowScales(
        length=geometry_.cylinder.diameter,
        velocity=mean_velocity,
        density=fluid.density,
        kinematic_viscosity=fluid.kinematic_viscosity,
    )
    imap = W.dofmap.index_map
    diagnostics = SteadyDiagnostics(
        reynolds_number=scales.reynolds_number,
        mean_velocity=mean_velocity,
        num_cells=mesh.topology.index_map(mesh.topology.dim).size_global,
        num_dofs=imap.size_global * W.dofmap.index_map_bs,
        newton_iterations=iterations,
        converged=reason > 0,
        converged_reason=reason,
        wall_time_s=time.perf_counter() - t0,
    )
    return SteadySolution(mesh_data, geometry_, fluid, scales, w, diagnostics)
