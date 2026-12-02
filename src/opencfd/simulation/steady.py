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

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem.petsc import NonlinearProblem

from opencfd.geometry.shapes import CylinderInChannel
from opencfd.physics.nondim import FlowScales
from opencfd.simulation.common import (
    Fluid,
    assemble_scalar,
    evaluate_at,
    global_size,
    mesh_cylinder_channel,
    momentum_residual,
    obstacle_unit_fields,
    parabolic_inlet,
    taylor_hood_space,
    velocity_bcs,
)
from opencfd.simulation.mesh import Marker

__all__ = [
    "Fluid",
    "ForceCoefficients",
    "SolverOptions",
    "SteadyDiagnostics",
    "SteadySolution",
    "mesh_cylinder_channel",
    "solve_steady",
]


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
        fx = -rho * assemble_scalar(ufl.dot(sigma, n)[0] * ds(Marker.OBSTACLE))
        fy = -rho * assemble_scalar(ufl.dot(sigma, n)[1] * ds(Marker.OBSTACLE))
        return self._coefficients(fx, fy)

    def forces_volume(self) -> ForceCoefficients:
        """Drag and lift from the residual tested with a unit field on the cylinder."""
        mesh = self.mesh_data.mesh
        V, _ = self.w.function_space.sub(0).collapse()
        u, p = ufl.split(self.w)
        rho = self.fluid.density
        components = [
            -rho
            * assemble_scalar(
                momentum_residual(u, p, v_e, self.fluid.kinematic_viscosity) * ufl.dx(domain=mesh)
            )
            for v_e in obstacle_unit_fields(V, self.mesh_data.facet_tags)
        ]
        return self._coefficients(components[0], components[1])

    def _coefficients(self, fx: float, fy: float) -> ForceCoefficients:
        return ForceCoefficients(
            drag=self.scales.force_coefficient(fx), lift=self.scales.force_coefficient(fy)
        )

    # ------------------------------------------------------------------ point values
    def pressure_at(self, points: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Static gauge pressure (Pa) at ``points`` (shape ``(n, 2)``); serial only."""
        return self.fluid.density * evaluate_at(self.kinematic_pressure, points)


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

    W, V = taylor_hood_space(mesh_data.mesh)

    # --- Dirichlet conditions on velocity: parabolic inlet, no-slip on walls and cylinder.
    u_inlet = parabolic_inlet(V, geometry_.channel.height, mean_velocity)
    bcs = velocity_bcs(W, V, mesh_data.facet_tags, u_inlet)

    # --- Nonlinear residual. Do-nothing outflow is the natural condition of this form.
    w = fem.Function(W)
    if initial_guess is not None:
        w.x.array[:] = initial_guess.w.x.array
    u, p = ufl.split(w)
    v, q = ufl.TestFunctions(W)
    F = (momentum_residual(u, p, v, fluid.kinematic_viscosity) - q * ufl.div(u)) * ufl.dx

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
    num_cells, num_dofs = global_size(W)
    diagnostics = SteadyDiagnostics(
        reynolds_number=scales.reynolds_number,
        mean_velocity=mean_velocity,
        num_cells=num_cells,
        num_dofs=num_dofs,
        newton_iterations=iterations,
        converged=reason > 0,
        converged_reason=reason,
        wall_time_s=time.perf_counter() - t0,
    )
    return SteadySolution(mesh_data, geometry_, fluid, scales, w, diagnostics)
