"""Linear stability of a steady state by perturbed time integration (docs/adr/0012).

Solve the steady problem, add a small antisymmetric wake perturbation, integrate in time
and record the lift. The growth rate σ of the lift-oscillation envelope during its linear
phase (``opencfd.evaluation.oscillation_growth_rate``) tells whether the steady state is
stable (σ < 0) or sheds vortices (σ > 0).

Shared by ``scripts/find_shedding_onset.py`` (Re sweep, DFG geometry) and
``scripts/check_steady_stability.py`` (fixed Re, extreme dataset geometries) so both use
exactly the same method.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from opencfd.geometry.shapes import CylinderInChannel
from opencfd.simulation.common import Fluid, mesh_cylinder_channel
from opencfd.simulation.mesh import MeshSizes
from opencfd.simulation.steady import ForceCoefficients, SteadySolution, solve_steady
from opencfd.simulation.transient import TransientDiagnostics, TransientOptions, solve_transient


@dataclass(frozen=True, slots=True)
class PerturbationSettings:
    mesh_level: int = 1
    dt_convective: float = 0.02
    """Time step in units of D/Ū."""
    t_end_convective: float = 60.0
    """Run length in units of D/Ū."""
    amplitude: float = 1e-2
    """Peak cross-stream perturbation velocity, relative to Ū."""


@dataclass(frozen=True, slots=True)
class PerturbedRun:
    reynolds_number: float
    mean_velocity: float
    time_scale: float
    """D/Ū in seconds."""
    steady_forces: ForceCoefficients
    steady_newton_iterations: int
    continuation_used: bool
    time: np.ndarray[Any, Any]
    lift: np.ndarray[Any, Any]
    diagnostics: TransientDiagnostics


def solve_steady_with_continuation(
    mesh_data: Any,
    geometry_: CylinderInChannel,
    reynolds_number: float,
    *,
    fluid: Fluid,
    start_reynolds: float = 10.0,
    steps: int = 4,
) -> tuple[SteadySolution, bool]:
    """Newton from rest; if that fails, continuation in Re from ``start_reynolds``.

    Returns the solution and whether continuation was needed. The caller must still check
    ``solution.diagnostics.converged``.
    """
    d = geometry_.cylinder.diameter
    nu = fluid.kinematic_viscosity
    solution = solve_steady(mesh_data, geometry_, reynolds_number * nu / d, fluid=fluid)
    if solution.diagnostics.converged:
        return solution, False
    guess: SteadySolution | None = None
    for re in np.linspace(min(start_reynolds, reynolds_number), reynolds_number, steps + 1):
        guess = solve_steady(
            mesh_data, geometry_, float(re) * nu / d, fluid=fluid, initial_guess=guess
        )
        if not guess.diagnostics.converged:
            break
    assert guess is not None
    return guess, True


def perturbed_lift_history(
    geometry_: CylinderInChannel,
    reynolds_number: float,
    settings: PerturbationSettings | None = None,
    *,
    fluid: Fluid | None = None,
    progress: Callable[[float, float], None] | None = None,
) -> PerturbedRun:
    """Steady base state at ``reynolds_number`` plus a wake perturbation, integrated in time.

    ``progress(t_convective, lift)`` is called periodically.
    """
    settings = settings or PerturbationSettings()
    fluid = fluid or Fluid()
    cyl = geometry_.cylinder
    u_mean = reynolds_number * fluid.kinematic_viscosity / cyl.diameter
    t_ref = cyl.diameter / u_mean
    mesh_data = mesh_cylinder_channel(
        geometry_, MeshSizes.for_level(geometry_, settings.mesh_level)
    )

    steady, continued = solve_steady_with_continuation(
        mesh_data, geometry_, reynolds_number, fluid=fluid, start_reynolds=20.0
    )
    if not steady.diagnostics.converged:
        raise RuntimeError(f"steady solve failed at Re={reynolds_number}")

    # Antisymmetric wake perturbation: a Gaussian blob of cross-stream velocity behind the body.
    x0, y0, width = cyl.cx + 1.5 * cyl.diameter, cyl.cy, 0.5 * cyl.diameter
    amplitude = settings.amplitude * u_mean

    def perturbation(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        blob = np.exp(-((x[0] - x0) ** 2 + (x[1] - y0) ** 2) / width**2)
        return np.vstack([np.zeros(x.shape[1]), amplitude * blob])

    report = None
    if progress is not None:
        callback = progress

        def report(step: int, t: float, drag: float, lift: float) -> None:
            callback(t / t_ref, lift)

    options = TransientOptions(
        dt=settings.dt_convective * t_ref, t_end=settings.t_end_convective * t_ref
    )
    result = solve_transient(
        mesh_data,
        geometry_,
        u_mean,
        options,
        fluid=fluid,
        initial_state=steady.w,
        perturbation=perturbation,
        progress=report,
        progress_every=500,
    )
    t, _, cl = result.history.arrays()
    return PerturbedRun(
        reynolds_number=reynolds_number,
        mean_velocity=u_mean,
        time_scale=t_ref,
        steady_forces=steady.forces_volume(),
        steady_newton_iterations=steady.diagnostics.newton_iterations,
        continuation_used=continued,
        time=np.asarray(t),
        lift=np.asarray(cl),
        diagnostics=result.diagnostics,
    )
