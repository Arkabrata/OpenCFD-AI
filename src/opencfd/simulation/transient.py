"""Transient incompressible Navier–Stokes around a cylinder in a channel (FEniCSx 0.11).

Time discretisation: semi-implicit BDF2 with linear extrapolation of the advecting
velocity (a.k.a. BDF2/EXT2), monolithic Taylor–Hood P2–P1 (ADR-0011):

    (a0 uⁿ⁺¹ + a1 uⁿ + a2 uⁿ⁻¹)/Δt + (u*·∇)uⁿ⁺¹ − ν∇²uⁿ⁺¹ + ∇pⁿ⁺¹ = 0,   ∇·uⁿ⁺¹ = 0
    BDF2: (a0, a1, a2) = (3/2, −2, 1/2),  u* = 2uⁿ − uⁿ⁻¹
    BDF1 (first step only): (1, −1, 0),   u* = uⁿ

Each step is one *linear* saddle-point solve (MUMPS LU); there is no splitting error and
the outflow keeps the same natural do-nothing condition as the steady solver. The scheme
is second order in time.

Forces use the volume (residual) method with the *discrete* time derivative and the same
advecting velocity as the scheme, so they are consistent with the discrete solution
(docs/math/forces.md). Pressure inside the solver is kinematic; forces are reported in
coefficient form.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem.petsc import LinearProblem

from opencfd.geometry.shapes import CylinderInChannel
from opencfd.physics.nondim import FlowScales
from opencfd.simulation.common import (
    Fluid,
    assemble_scalar,
    global_size,
    momentum_residual,
    obstacle_unit_fields,
    parabolic_inlet,
    taylor_hood_space,
    velocity_bcs,
)


@dataclass(frozen=True, slots=True)
class TransientOptions:
    dt: float
    """Time step Δt (s)."""
    t_end: float
    """Final time (s)."""
    ramp_time: float = 0.0
    """Inlet amplitude ramps as ½(1 − cos(π t / ramp_time)) for t < ramp_time (s)."""
    linear_solver: str = "mumps"

    def __post_init__(self) -> None:
        if not (self.dt > 0.0 and self.t_end > 0.0 and self.ramp_time >= 0.0):
            raise ValueError(f"invalid time-stepping options: {self}")

    @property
    def num_steps(self) -> int:
        return math.ceil(self.t_end / self.dt - 1e-9)


@dataclass
class ForceHistory:
    time: list[float] = field(default_factory=list)
    drag: list[float] = field(default_factory=list)
    lift: list[float] = field(default_factory=list)

    def arrays(self) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        return np.asarray(self.time), np.asarray(self.drag), np.asarray(self.lift)


@dataclass(frozen=True, slots=True)
class TransientDiagnostics:
    reynolds_number: float
    mean_velocity: float
    dt: float
    num_steps: int
    num_cells: int
    num_dofs: int
    wall_time_s: float
    max_cfl: float
    """Largest convective CFL number u_max Δt / h_min seen during the run (diagnostic)."""


@dataclass
class TransientResult:
    history: ForceHistory
    w: Any
    """Final state (mixed velocity-pressure function)."""
    scales: FlowScales
    diagnostics: TransientDiagnostics


def inlet_ramp(t: float, ramp_time: float) -> float:
    """Smooth start-up factor in [0, 1]: ½(1 − cos(π t / T_r)) for t < T_r, else 1."""
    if ramp_time <= 0.0 or t >= ramp_time:
        return 1.0
    return 0.5 * (1.0 - math.cos(math.pi * t / ramp_time))


def solve_transient(
    mesh_data: Any,
    geometry_: CylinderInChannel,
    mean_velocity: float,
    options: TransientOptions,
    *,
    fluid: Fluid | None = None,
    initial_state: Any | None = None,
    perturbation: Callable[[np.ndarray[Any, Any]], np.ndarray[Any, Any]] | None = None,
    progress: Callable[[int, float, float, float], None] | None = None,
    progress_every: int = 200,
) -> TransientResult:
    """Integrate from ``initial_state`` (default: rest) to ``options.t_end``.

    Args:
        initial_state: mixed function on the same mesh/space (e.g. a steady solution's
            ``w``) to start from.
        perturbation: callable ``x -> (2, n)`` velocity added to the initial state, used to
            seed instabilities in onset studies.
        progress: called as ``progress(step, t, drag, lift)`` every ``progress_every`` steps.
    """
    fluid = fluid or Fluid()
    t_wall = time.perf_counter()
    mesh = mesh_data.mesh
    facet_tags = mesh_data.facet_tags
    W, V = taylor_hood_space(mesh)

    # Inlet profile at full amplitude, scaled in time by the ramp factor.
    u_inlet_full = parabolic_inlet(V, geometry_.channel.height, mean_velocity)
    u_inlet = fem.Function(V)
    bcs = velocity_bcs(W, V, facet_tags, u_inlet)

    w = fem.Function(W)  # unknown at tⁿ⁺¹
    w_n = fem.Function(W)  # tⁿ
    w_nm1 = fem.Function(W)  # tⁿ⁻¹
    if initial_state is not None:
        w_n.x.array[:] = initial_state.x.array
    if perturbation is not None:
        du = fem.Function(V)
        du.interpolate(perturbation)
        u_n_view = fem.Function(V)
        u_n_view.interpolate(w_n.sub(0))
        u_n_view.x.array[:] += du.x.array
        w_n.sub(0).interpolate(u_n_view)
    w_n.x.scatter_forward()
    w_nm1.x.array[:] = w_n.x.array
    w.x.array[:] = w_n.x.array

    dt = fem.Constant(mesh, options.dt)
    a0, a1, a2 = (fem.Constant(mesh, c) for c in (1.0, -1.0, 0.0))  # BDF1 for step 1
    e1, e2 = (fem.Constant(mesh, c) for c in (1.0, 0.0))
    nu = fluid.kinematic_viscosity

    u, p = ufl.TrialFunctions(W)
    v, q = ufl.TestFunctions(W)
    u_n, _ = ufl.split(w_n)
    u_nm1, _ = ufl.split(w_nm1)
    u_star = e1 * u_n + e2 * u_nm1

    a_form = (
        (a0 / dt) * ufl.inner(u, v) + momentum_residual(u, p, v, nu, advecting=u_star)
    ) * ufl.dx - q * ufl.div(u) * ufl.dx
    l_form = -ufl.inner((a1 * u_n + a2 * u_nm1) / dt, v) * ufl.dx

    problem = LinearProblem(
        a_form,
        l_form,
        bcs=bcs,
        u=w,
        petsc_options_prefix="opencfd_transient_",
        petsc_options={
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": options.linear_solver,
            "ksp_error_if_not_converged": True,
        },
    )

    # Volume-method force forms, consistent with the discrete equations.
    u_new, p_new = ufl.split(w)
    dudt = (a0 * u_new + a1 * u_n + a2 * u_nm1) / dt
    force_forms = [
        fem.form(
            (ufl.inner(dudt, v_e) + momentum_residual(u_new, p_new, v_e, nu, advecting=u_star))
            * ufl.dx
        )
        for v_e in obstacle_unit_fields(V, facet_tags)
    ]
    scales = FlowScales(
        length=geometry_.cylinder.diameter,
        velocity=mean_velocity,
        density=fluid.density,
        kinematic_viscosity=nu,
    )

    # CFL diagnostic: max |u| over velocity dofs times Δt over the smallest cell size.
    tdim = mesh.topology.dim
    num_local_cells = mesh.topology.index_map(tdim).size_local
    h_min = float(
        mesh.comm.allreduce(
            np.min(mesh.h(tdim, np.arange(num_local_cells, dtype=np.int32))), op=_mpi_min()
        )
    )
    bs = 2
    vel_dofs = np.asarray(W.sub(0).collapse()[1])
    max_cfl = 0.0

    history = ForceHistory()
    n_steps = options.num_steps
    t = 0.0
    for step in range(1, n_steps + 1):
        t = step * options.dt
        u_inlet.x.array[:] = inlet_ramp(t, options.ramp_time) * u_inlet_full.x.array
        if step == 2:  # switch to BDF2/EXT2 once two history levels exist
            a0.value, a1.value, a2.value = 1.5, -2.0, 0.5
            e1.value, e2.value = 2.0, -1.0
        problem.solve()
        w.x.scatter_forward()

        fx = -fluid.density * assemble_scalar(force_forms[0])
        fy = -fluid.density * assemble_scalar(force_forms[1])
        history.time.append(t)
        history.drag.append(scales.force_coefficient(fx))
        history.lift.append(scales.force_coefficient(fy))

        if step % 20 == 0 or step == n_steps:
            vel = w.x.array[vel_dofs].reshape(-1, bs)
            umax = float(np.max(np.linalg.norm(vel, axis=1))) if vel.size else 0.0
            max_cfl = max(max_cfl, umax * options.dt / h_min)
        if not np.isfinite(history.drag[-1]):
            raise FloatingPointError(f"solution blew up at t = {t:.4f} s (step {step})")
        if progress is not None and (step % progress_every == 0 or step == n_steps):
            progress(step, t, history.drag[-1], history.lift[-1])

        w_nm1.x.array[:] = w_n.x.array
        w_n.x.array[:] = w.x.array

    num_cells, num_dofs = global_size(W)
    diagnostics = TransientDiagnostics(
        reynolds_number=scales.reynolds_number,
        mean_velocity=mean_velocity,
        dt=options.dt,
        num_steps=n_steps,
        num_cells=num_cells,
        num_dofs=num_dofs,
        wall_time_s=time.perf_counter() - t_wall,
        max_cfl=max_cfl,
    )
    return TransientResult(history=history, w=w, scales=scales, diagnostics=diagnostics)


def _mpi_min() -> Any:
    from mpi4py import MPI

    return MPI.MIN
