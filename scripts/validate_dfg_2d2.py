"""Validate the transient solver against DFG 2D-2 (Re = 100, periodic vortex shedding).

Runs a time-step study and a mesh study, each case in its own process, then writes
``benchmarks/dfg-2d2/`` (results.json, README.md, force histories and a plot). Every
number there comes from this script; do not edit those files by hand.

    conda run -n opencfd-sim python scripts/validate_dfg_2d2.py all --jobs 5
    conda run -n opencfd-sim python scripts/validate_dfg_2d2.py report   # re-aggregate

Exit status 1 if the reference case (finest mesh and time step) is outside any band.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

OUT = Path("benchmarks/dfg-2d2")
U_MAX = 1.5  # m/s, peak inlet velocity for 2D-2 → Ū = 1, Re = 100
T_END = 10.0  # s; shedding is fully developed well before this
RAMP = 1.0  # s; smooth inlet start-up
N_PERIODS = 5  # periods used for statistics at the end of the run

BANDS: dict[str, tuple[float, float]] = {
    "drag_max": (3.22, 3.24),
    "lift_max": (0.99, 1.01),
    "strouhal": (0.295, 0.305),
}

# (mesh level, dt). The reference case is the finest of both studies.
TIME_STEP_STUDY = [(1, 0.01), (1, 0.005), (1, 0.0025)]
MESH_STUDY = [(0, 0.0025), (1, 0.0025), (2, 0.0025)]
REFERENCE = (2, 0.0025)


def case_name(level: int, dt: float) -> str:
    return f"L{level}_dt{dt:g}"


def analyse(t: Any, cd: Any, cl: Any, diameter: float, mean_velocity: float) -> dict[str, Any]:
    """Periodic statistics over the last N_PERIODS lift periods.

    Drag oscillates at twice the lift frequency. Its statistics use every full drag period
    inside the same window; how many fit (9 or 10) depends on the shedding phase, so the
    count is taken from the data rather than assumed.
    """
    from opencfd.evaluation import find_peaks, periodic_statistics

    lift = periodic_statistics(t, cl, n_periods=N_PERIODS)
    t0 = find_peaks(t, cl).times[-(N_PERIODS + 1)]
    window = t >= t0
    n_drag_max = find_peaks(t[window], cd[window]).times.size
    drag = periodic_statistics(t[window], cd[window], n_periods=min(2 * N_PERIODS, n_drag_max - 1))
    return {
        "drag_max": drag.maximum,
        "drag_mean": drag.mean,
        "drag_periods_used": drag.n_periods,
        "lift_max": lift.maximum,
        "lift_min": lift.minimum,
        "lift_amplitude": lift.amplitude,
        "strouhal": lift.frequency * diameter / mean_velocity,
        "lift_period": lift.period,
        "lift_peak_spread": lift.peak_spread,
    }


def run_case(level: int, dt: float) -> dict[str, Any]:
    import dolfinx

    from opencfd.geometry import DFG_GEOMETRY
    from opencfd.physics.nondim import mean_velocity_of_parabolic_profile
    from opencfd.simulation.common import mesh_cylinder_channel
    from opencfd.simulation.mesh import MeshSizes
    from opencfd.simulation.transient import TransientOptions, solve_transient

    name = case_name(level, dt)
    u_mean = mean_velocity_of_parabolic_profile(U_MAX)
    mesh_data = mesh_cylinder_channel(DFG_GEOMETRY, MeshSizes.for_level(DFG_GEOMETRY, level))
    options = TransientOptions(dt=dt, t_end=T_END, ramp_time=RAMP)
    result = solve_transient(
        mesh_data,
        DFG_GEOMETRY,
        u_mean,
        options,
        progress=lambda s, t, d, lft: print(f"[{name}] t={t:6.3f} Cd={d:.4f} Cl={lft:+.4f}"),
        progress_every=max(1, int(0.5 / dt)),
    )
    t, cd, cl = result.history.arrays()
    # Save the raw history before any analysis: statistics are computed in report(), so
    # an analysis problem never costs a re-run.
    series_dir = OUT / "series"
    series_dir.mkdir(parents=True, exist_ok=True)
    with (series_dir / f"{name}.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["t", "drag", "lift"])
        writer.writerows(
            (f"{a:.6f}", f"{b:.8f}", f"{c:.8f}") for a, b, c in zip(t, cd, cl, strict=True)
        )

    row = {
        "case": name,
        "level": level,
        "dt": dt,
        "diagnostics": asdict(result.diagnostics),
        "dolfinx": dolfinx.__version__,
        "diameter": DFG_GEOMETRY.cylinder.diameter,
        "mean_velocity": u_mean,
    }
    (OUT / "cases").mkdir(parents=True, exist_ok=True)
    (OUT / "cases" / f"{name}.json").write_text(json.dumps(row, indent=2) + "\n")
    return row


def git_sha() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
        return sha + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_all(jobs: int) -> None:
    cases = sorted(set(TIME_STEP_STUDY + MESH_STUDY), key=lambda c: (-c[0], -1 / c[1]))
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}

    def launch(case: tuple[int, float]) -> int:
        level, dt = case
        log = OUT / "logs" / f"{case_name(level, dt)}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as fh:
            cmd = [sys.executable, __file__, "case", "--level", str(level), "--dt", str(dt)]
            return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env).returncode

    todo = [c for c in cases if not (OUT / "series" / f"{case_name(*c)}.csv").exists()]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        codes = list(pool.map(launch, todo))
    failed = [case_name(*c) for c, code in zip(todo, codes, strict=True) if code != 0]
    if failed:
        raise SystemExit(f"cases failed: {failed} (see {OUT}/logs)")


def plot(rows: dict[str, dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref = rows[case_name(*REFERENCE)]
    data = np.genfromtxt(OUT / "series" / f"{ref['case']}.csv", delimiter=",", names=True)
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True, constrained_layout=True)
    axes[0].plot(data["t"], data["drag"], lw=1)
    axes[0].set_ylabel("$C_D$")
    axes[1].plot(data["t"], data["lift"], lw=1)
    axes[1].set_ylabel("$C_L$")
    axes[1].set_xlabel("t (s)")
    for ax, key in zip(axes, ("drag_max", "lift_max"), strict=True):
        lo, hi = BANDS[key]
        ax.axhspan(lo, hi, color="tab:green", alpha=0.15, label="DFG band (max)")
        ax.legend(loc="lower right", fontsize=8)
    axes[0].set_ylim(3.0, 3.3)
    fig.suptitle(f"DFG 2D-2, Re = 100: force history ({ref['case']})")
    fig.savefig(OUT / "force_history.png", dpi=110)


def convergence(cases: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    """Observed order and Richardson extrapolation from three cases (coarse → fine, ratio 2).

    The extrapolation is reported only when the order is at least 1; below that the data
    are not in the asymptotic range.
    """
    out: dict[str, dict[str, float | None]] = {}
    for key in ("drag_max", "lift_max", "strouhal"):
        f1, f2, f3 = (c[key] for c in cases)
        d12, d23 = f1 - f2, f2 - f3
        order = float(np.log(d12 / d23) / np.log(2.0)) if d23 != 0 and d12 / d23 > 0 else None
        extrapolated = (
            float(f3 + (f3 - f2) / (2.0**order - 1.0))
            if order is not None and order >= 1.0
            else None
        )
        out[key] = {"order": order, "extrapolated": extrapolated, "finest_change": f3 - f2}
    return out


def report() -> bool:
    rows = {
        json.loads(p.read_text())["case"]: json.loads(p.read_text())
        for p in sorted((OUT / "cases").glob("*.json"))
    }
    for name, r in rows.items():
        data = np.genfromtxt(OUT / "series" / f"{name}.csv", delimiter=",", names=True)
        r.update(
            analyse(
                data["t"],
                data["drag"],
                data["lift"],
                r.get("diameter", 0.1),
                r.get("mean_velocity", 1.0),
            )
        )
    ref = rows[case_name(*REFERENCE)]
    checks = {
        k: {"value": ref[k], "band": BANDS[k], "pass": BANDS[k][0] <= ref[k] <= BANDS[k][1]}
        for k in BANDS
    }
    result = {
        "case": "DFG 2D-2 (Schäfer & Turek 1996), periodic, Re = 100",
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "environment": {
            "dolfinx": ref["dolfinx"],
            "python": platform.python_version(),
            "machine": platform.machine(),
            "system": f"{platform.system()} {platform.release()}",
            "mpi_ranks": 1,
        },
        "scheme": "BDF2/EXT2 semi-implicit, Taylor-Hood P2-P1, quadratic geometry, MUMPS LU",
        "t_end": T_END,
        "ramp_time": RAMP,
        "statistics_periods": N_PERIODS,
        "reference_case": ref["case"],
        "time_step_study": [rows[case_name(*c)] for c in TIME_STEP_STUDY],
        "mesh_study": [rows[case_name(*c)] for c in MESH_STUDY],
        "time_step_convergence": convergence([rows[case_name(*c)] for c in TIME_STEP_STUDY]),
        "mesh_convergence": convergence([rows[case_name(*c)] for c in MESH_STUDY]),
        "acceptance": checks,
        "all_pass": all(c["pass"] for c in checks.values()),
    }
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(rows)

    def table(title: str, cases: list[dict[str, Any]]) -> list[str]:
        out = [
            f"## {title}",
            "",
            "| Case | Level | Δt (s) | DoFs | C_D,max | C_D,mean | C_L,max | St "
            "| Peak spread | Max CFL | Wall time (min) |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in cases:
            d = r["diagnostics"]
            out.append(
                f"| {r['case']} | {r['level']} | {r['dt']:g} | {d['num_dofs']} "
                f"| {r['drag_max']:.5f} | {r['drag_mean']:.5f} | {r['lift_max']:.5f} "
                f"| {r['strouhal']:.5f} | {r['lift_peak_spread']:.1e} | {d['max_cfl']:.2f} "
                f"| {d['wall_time_s'] / 60:.1f} |"
            )
        return [*out, ""]

    def convergence_table(conv: dict[str, dict[str, float | None]], label: str) -> list[str]:
        out = [
            f"Convergence over the three {label} (refinement ratio 2):",
            "",
            "| Quantity | Observed order | Extrapolated (Richardson) | Change, finest pair |",
            "|---|---|---|---|",
        ]
        for key, c in conv.items():
            order = "n/a (non-monotone)" if c["order"] is None else f"{c['order']:.2f}"
            extrap = "n/a" if c["extrapolated"] is None else f"{c['extrapolated']:.5f}"
            out.append(f"| {key} | {order} | {extrap} | {c['finest_change']:+.5f} |")
        return [*out, ""]

    env = result["environment"]
    lines = [
        "# DFG 2D-2 validation (periodic, Re = 100)",
        "",
        "Generated by `scripts/validate_dfg_2d2.py`; do not edit by hand.",
        "",
        f"- Generated: {result['generated_utc']} (git `{result['git_sha']}`)",
        f"- dolfinx {env['dolfinx']}, Python {env['python']}, {env['system']} "
        f"({env['machine']}), serial, one case per process",
        f"- {result['scheme']}",
        f"- Start from rest, inlet ramp {RAMP:g} s, run to t = {T_END:g} s; statistics over "
        f"the last {N_PERIODS} lift periods. St = f D / Ū from the lift frequency.",
        "",
        *table("Time-step study (mesh level 1)", result["time_step_study"]),
        *convergence_table(result["time_step_convergence"], "time steps"),
        "BDF2 is second order in time, so an observed order near 2 confirms the time",
        "discretisation. Richardson values estimate the Δt → 0 limit on this mesh.",
        "",
        *table("Mesh study (Δt = 0.0025 s)", result["mesh_study"]),
        *convergence_table(result["mesh_convergence"], "meshes"),
        "Mesh-study values include the temporal error of Δt = 0.0025 s, so the mesh",
        "extrapolation is not a fully converged reference.",
        "",
        f"## Acceptance (reference case {ref['case']} vs published bands)",
        "",
        "| Quantity | Value | Band | Pass |",
        "|---|---|---|---|",
    ]
    for k, c in checks.items():
        lo, hi = c["band"]
        lines.append(f"| {k} | {c['value']:.5f} | [{lo}, {hi}] | {'yes' if c['pass'] else 'NO'} |")
    lines += [
        "",
        "Peak spread is the relative variation of the lift maxima over the statistics window;",
        "a small value confirms the flow has reached its periodic limit cycle.",
        "",
        "![Force history](force_history.png)",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT}/results.json and README.md; all_pass={result['all_pass']}")
    return bool(result["all_pass"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("case", help="run a single (level, dt) case")
    one.add_argument("--level", type=int, required=True)
    one.add_argument("--dt", type=float, required=True)
    every = sub.add_parser("all", help="run every case in parallel, then report")
    every.add_argument("--jobs", type=int, default=5)
    sub.add_parser("report", help="aggregate existing case results")
    args = parser.parse_args()

    if args.command == "case":
        run_case(args.level, args.dt)
        return 0
    if args.command == "all":
        run_all(args.jobs)
    return 0 if report() else 1


if __name__ == "__main__":
    sys.exit(main())
