"""Validate the steady solver against DFG 2D-1 (Re = 20) with a mesh-convergence study.

Run inside the simulation environment:

    conda run -n opencfd-sim python scripts/validate_dfg_2d1.py --levels 0 1 2 3

Writes ``benchmarks/dfg-2d1/results.json`` and ``benchmarks/dfg-2d1/README.md``. Every
number in those files comes from this script; do not edit them by hand. Exits with
status 1 if the finest mesh is outside any published acceptance band.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import dolfinx
import numpy as np

from opencfd.geometry import DFG_GEOMETRY
from opencfd.physics.nondim import mean_velocity_of_parabolic_profile
from opencfd.simulation.mesh import MeshSizes
from opencfd.simulation.steady import SolverOptions, mesh_cylinder_channel, solve_steady

# Schäfer & Turek (1996), test case 2D-1: published lower/upper bounds.
BANDS: dict[str, tuple[float, float]] = {
    "drag": (5.57, 5.59),
    "lift": (0.0104, 0.0110),
    "delta_p": (0.1172, 0.1176),
}
U_MAX = 0.3  # m/s, peak inlet velocity for 2D-1
REFINEMENT_RATIO = 2.0
# Richardson extrapolation is only trusted when the observed order is plausible for P2-P1
# (the formal order of the forces is ~3-4); below this the data are not asymptotic.
MIN_TRUSTED_ORDER = 1.0


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def observed_order(f1: float, f2: float, f3: float, r: float) -> float | None:
    """Observed convergence order from three meshes (coarse→fine) with ratio r."""
    d12, d23 = f1 - f2, f2 - f3
    if d23 == 0.0 or d12 / d23 <= 0.0:
        return None  # non-monotone: not in the asymptotic range
    return math.log(d12 / d23) / math.log(r)


def richardson(f2: float, f3: float, order: float, r: float) -> float:
    return f3 + (f3 - f2) / (r**order - 1.0)


def run(levels: list[int]) -> dict[str, Any]:
    u_mean = mean_velocity_of_parabolic_profile(U_MAX)
    rows: list[dict[str, Any]] = []
    previous = None
    for level in levels:
        sizes = MeshSizes.for_level(DFG_GEOMETRY, level)
        mesh_data = mesh_cylinder_channel(DFG_GEOMETRY, sizes)
        sol = solve_steady(mesh_data, DFG_GEOMETRY, u_mean, options=SolverOptions())
        if not sol.diagnostics.converged:
            raise RuntimeError(f"Newton did not converge on level {level}: {sol.diagnostics}")
        surf, vol = sol.forces_surface(), sol.forces_volume()
        p_front, p_back = sol.pressure_at(np.array([[0.15, 0.2], [0.25, 0.2]]))
        row = {
            "level": level,
            "h_obstacle": sizes.h_obstacle,
            **asdict(sol.diagnostics),
            "drag_volume": vol.drag,
            "lift_volume": vol.lift,
            "drag_surface": surf.drag,
            "lift_surface": surf.lift,
            "delta_p": float(p_front - p_back),
        }
        rows.append(row)
        print(
            f"level {level}: cells={row['num_cells']:>7} dofs={row['num_dofs']:>8} "
            f"Cd={vol.drag:.6f} Cl={vol.lift:.7f} dp={row['delta_p']:.6f} "
            f"(surface Cd={surf.drag:.5f} Cl={surf.lift:.6f}) "
            f"newton={row['newton_iterations']} t={row['wall_time_s']:.1f}s",
            flush=True,
        )
        previous = row
    assert previous is not None

    convergence: dict[str, Any] = {}
    if len(rows) >= 3:
        for key in ("drag_volume", "lift_volume", "delta_p", "drag_surface", "lift_surface"):
            f1, f2, f3 = (rows[-3][key], rows[-2][key], rows[-1][key])
            order = observed_order(f1, f2, f3, REFINEMENT_RATIO)
            convergence[key] = {
                "observed_order": order,
                "richardson_estimate": (
                    richardson(f2, f3, order, REFINEMENT_RATIO)
                    if order is not None and order >= MIN_TRUSTED_ORDER
                    else None
                ),
                "relative_change_finest_pair": abs(f3 - f2) / abs(f3),
            }

    finest = rows[-1]
    finest_values = {
        "drag": finest["drag_volume"],
        "lift": finest["lift_volume"],
        "delta_p": finest["delta_p"],
    }
    checks = {
        key: {"value": val, "band": BANDS[key], "pass": BANDS[key][0] <= val <= BANDS[key][1]}
        for key, val in finest_values.items()
    }
    return {
        "case": "DFG 2D-1 (Schäfer & Turek 1996), steady, Re = 20",
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "environment": {
            "dolfinx": dolfinx.__version__,
            "python": platform.python_version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "system": f"{platform.system()} {platform.release()}",
            "mpi_ranks": 1,
        },
        "discretisation": "Taylor-Hood P2-P1, quadratic geometry, Newton + MUMPS LU",
        "solver_options": asdict(SolverOptions()),
        "refinement_ratio": REFINEMENT_RATIO,
        "levels": rows,
        "convergence": convergence,
        "acceptance": checks,
        "all_pass": all(c["pass"] for c in checks.values()),
    }


def write_markdown(result: dict[str, Any], path: Path) -> None:
    rows = result["levels"]
    lines = [
        "# DFG 2D-1 validation (steady, Re = 20)",
        "",
        "Generated by `scripts/validate_dfg_2d1.py`; do not edit by hand.",
        "",
        f"- Generated: {result['generated_utc']} (git `{result['git_sha']}`)",
        f"- dolfinx {result['environment']['dolfinx']}, Python "
        f"{result['environment']['python']}, {result['environment']['system']} "
        f"({result['environment']['machine']}), serial",
        f"- {result['discretisation']}; SNES rtol/atol "
        f"{result['solver_options']['snes_rtol']:g}/{result['solver_options']['snes_atol']:g}",
        "",
        "Drag and lift below use the volume (residual) method; surface-integral values are",
        "shown for comparison.",
        "",
        "| Level | Cells | DoFs | C_D | C_L | Δp (Pa) | C_D surface | C_L surface "
        "| Newton its | Time (s) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['level']} | {r['num_cells']} | {r['num_dofs']} | {r['drag_volume']:.6f} "
            f"| {r['lift_volume']:.7f} | {r['delta_p']:.6f} | {r['drag_surface']:.6f} "
            f"| {r['lift_surface']:.7f} | {r['newton_iterations']} | {r['wall_time_s']:.1f} |"
        )
    lines += ["", "## Acceptance (finest mesh vs published bands)", ""]
    lines += ["| Quantity | Value | Band | Pass |", "|---|---|---|---|"]
    for key, c in result["acceptance"].items():
        lo, hi = c["band"]
        lines.append(
            f"| {key} | {c['value']:.6g} | [{lo}, {hi}] | {'yes' if c['pass'] else 'NO'} |"
        )
    if result["convergence"]:
        lines += ["", "## Convergence (three finest meshes, ratio 2)", ""]
        lines += [
            "| Quantity | Observed order | Richardson estimate | Rel. change, finest pair |",
            "|---|---|---|---|",
        ]
        for key, c in result["convergence"].items():
            order = (
                "n/a (non-monotone)"
                if c["observed_order"] is None
                else f"{c['observed_order']:.2f}"
            )
            rich = (
                "n/a (not asymptotic)"
                if c["richardson_estimate"] is None
                else f"{c['richardson_estimate']:.7g}"
            )
            lines.append(f"| {key} | {order} | {rich} | {c['relative_change_finest_pair']:.2e} |")
        lines += [
            "",
            "Notes: the meshes are unstructured and not nested, so once a quantity has converged",
            "to roughly 1e-5 relative, level-to-level changes stop being monotone and no order can",
            "be inferred. Richardson estimates are shown only when the observed order is at least",
            f"{MIN_TRUSTED_ORDER:g}; otherwise the data are not in the asymptotic range.",
        ]
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--out", type=Path, default=Path("benchmarks/dfg-2d1"))
    args = parser.parse_args()

    result = run(sorted(args.levels))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    write_markdown(result, args.out / "README.md")
    print(f"wrote {args.out}/results.json and README.md; all_pass={result['all_pass']}")
    return 0 if result["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
