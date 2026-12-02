"""Locate the onset of vortex shedding (Hopf bifurcation) for the DFG channel geometry.

For each Re: solve the steady problem (Newton), add a small antisymmetric wake
perturbation, integrate in time and fit the exponential growth rate σ of the lift
oscillation envelope during its linear phase. σ < 0: the steady state is stable;
σ > 0: it is unstable and the flow sheds vortices. Re_c is the zero of σ(Re): a
quadratic fit through the four points nearest the sign change, cross-checked against
linear interpolation between the two bracketing points.

    conda run -n opencfd-sim python scripts/find_shedding_onset.py all --jobs 6
    conda run -n opencfd-sim python scripts/find_shedding_onset.py report

Writes ``benchmarks/shedding-onset/`` (results.json, README.md, growth-rate plot).
"""

from __future__ import annotations

import argparse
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

OUT = Path("benchmarks/shedding-onset")
# Five points bracket the zero crossing of σ(Re); higher Re adds nothing to Re_c.
REYNOLDS = [40.0, 45.0, 50.0, 55.0, 60.0]
MESH_LEVEL = 1
DT_CONVECTIVE = 0.02  # Δt in units of D/Ū
T_CONVECTIVE = 60.0  # run length in units of D/Ū (~15 shedding periods)
# Fit windows tried in order: discard the first `skip` D/Ū (initial response to the
# perturbation). Fast-growing cases saturate early, so shorter skips are tried when the
# default leaves fewer than three linear-phase cycles.
SKIP_CONVECTIVE = (8.0, 4.0, 2.0)
PERTURBATION = 1e-2  # perturbation amplitude relative to Ū
LINEAR_AMPLITUDE = 2e-2  # lift-envelope cap for the linear-growth fit


def fit_growth(t: Any, cl: Any, steady_lift: float, t_ref: float) -> dict[str, Any]:
    """Linear-phase growth rate of the lift oscillation, trying shorter skips if needed."""
    from opencfd.evaluation import oscillation_growth_rate

    last_error: Exception | None = None
    for skip in SKIP_CONVECTIVE:
        try:
            g = oscillation_growth_rate(
                t, cl - steady_lift, t_start=skip * t_ref, max_amplitude=LINEAR_AMPLITUDE
            )
        except ValueError as exc:
            last_error = exc
            continue
        return {
            "growth_rate_per_s": g.rate,
            "growth_rate_convective": g.rate * t_ref,
            "fit_r_squared": g.r_squared,
            "fit_cycles": g.n_peaks,
            "fit_skip_convective": skip,
        }
    raise ValueError(f"no usable fit window: {last_error}")


def run_case(re: float) -> dict[str, Any]:
    import dolfinx

    from opencfd.geometry import DFG_GEOMETRY
    from opencfd.simulation.common import Fluid, mesh_cylinder_channel
    from opencfd.simulation.mesh import MeshSizes
    from opencfd.simulation.steady import solve_steady
    from opencfd.simulation.transient import TransientOptions, solve_transient

    fluid = Fluid()
    cyl = DFG_GEOMETRY.cylinder
    u_mean = re * fluid.kinematic_viscosity / cyl.diameter
    t_ref = cyl.diameter / u_mean
    mesh_data = mesh_cylinder_channel(DFG_GEOMETRY, MeshSizes.for_level(DFG_GEOMETRY, MESH_LEVEL))

    # Steady base state, with continuation from Re = 20 if Newton from rest fails.
    steady = solve_steady(mesh_data, DFG_GEOMETRY, u_mean, fluid=fluid)
    if not steady.diagnostics.converged:
        guess = None
        for r in np.linspace(20.0, re, 5):
            guess = solve_steady(
                mesh_data,
                DFG_GEOMETRY,
                r * fluid.kinematic_viscosity / cyl.diameter,
                fluid=fluid,
                initial_guess=guess,
            )
        steady = guess
    if steady is None or not steady.diagnostics.converged:
        raise RuntimeError(f"steady solve failed at Re={re}")
    base = steady.forces_volume()

    # Antisymmetric wake perturbation: a Gaussian blob of cross-stream velocity.
    x0, y0, width = cyl.cx + 1.5 * cyl.diameter, cyl.cy, 0.5 * cyl.diameter

    def perturbation(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        blob = np.exp(-((x[0] - x0) ** 2 + (x[1] - y0) ** 2) / width**2)
        return np.vstack([np.zeros(x.shape[1]), PERTURBATION * u_mean * blob])

    options = TransientOptions(dt=DT_CONVECTIVE * t_ref, t_end=T_CONVECTIVE * t_ref)
    result = solve_transient(
        mesh_data,
        DFG_GEOMETRY,
        u_mean,
        options,
        fluid=fluid,
        initial_state=steady.w,
        perturbation=perturbation,
        progress=lambda s, t, d, lft: print(f"[Re={re:g}] t*={t / t_ref:5.1f} Cl={lft:+.3e}"),
        progress_every=500,
    )
    t, _, cl = result.history.arrays()
    # Save the raw history first: the fit is redone from it in report(), so a fitting
    # problem never costs a re-run.
    (OUT / "cases").mkdir(parents=True, exist_ok=True)
    np.savetxt(
        OUT / "cases" / f"Re{re:g}_lift.csv",
        np.column_stack([t, cl]),
        delimiter=",",
        header="t,lift",
        comments="",
        fmt="%.8g",
    )
    row = {
        "reynolds": re,
        "mesh_level": MESH_LEVEL,
        "mean_velocity": u_mean,
        "time_scale": t_ref,
        "steady_drag": base.drag,
        "steady_lift": base.lift,
        "final_lift_amplitude": float(0.5 * np.ptp(cl[t > t[-1] - 5 * t_ref])),
        "diagnostics": asdict(result.diagnostics),
        "dolfinx": dolfinx.__version__,
    }
    (OUT / "cases" / f"Re{re:g}.json").write_text(json.dumps(row, indent=2) + "\n")
    return row


def critical_reynolds(
    re: np.ndarray[Any, Any], sigma: np.ndarray[Any, Any]
) -> dict[str, float] | None:
    """Zero crossing of σ(Re), estimated two ways.

    * ``quadratic``: root of a quadratic fit through the four points nearest the sign
      change (σ(Re) is slightly curved over the sampled range).
    * ``bracket``: linear interpolation between the two points bracketing the change.

    Their difference (``spread``) is a rough uncertainty of the estimate, on top of mesh
    error.
    """
    order = np.argsort(re)
    re, sigma = re[order], sigma[order]
    change = np.flatnonzero(np.diff(np.sign(sigma)) > 0)
    if change.size == 0:
        return None
    k = int(change[0])
    bracket = float(re[k] - sigma[k] * (re[k + 1] - re[k]) / (sigma[k + 1] - sigma[k]))
    lo = max(0, min(k - 1, len(re) - 4))
    coeffs = np.polyfit(re[lo : lo + 4], sigma[lo : lo + 4], 2)
    roots = [float(r.real) for r in np.roots(coeffs) if abs(r.imag) < 1e-12]
    in_bracket = [r for r in roots if re[k] <= r <= re[k + 1]]
    quadratic = in_bracket[0] if in_bracket else bracket
    return {"quadratic": quadratic, "bracket": bracket, "spread": abs(quadratic - bracket)}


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
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}

    def launch(re: float) -> int:
        log = OUT / "logs" / f"Re{re:g}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as fh:
            cmd = [sys.executable, __file__, "case", "--re", str(re)]
            return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env).returncode

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        todo = [re for re in REYNOLDS if not (OUT / "cases" / f"Re{re:g}_lift.csv").exists()]
        codes = list(pool.map(launch, todo))
    failed = [re for re, code in zip(todo, codes, strict=True) if code != 0]
    if failed:
        raise SystemExit(f"cases failed: {failed} (see {OUT}/logs)")


def report() -> None:
    rows = sorted(
        (json.loads(p.read_text()) for p in (OUT / "cases").glob("Re*.json")),
        key=lambda r: r["reynolds"],
    )
    for r in rows:
        data = np.genfromtxt(
            OUT / "cases" / f"Re{r['reynolds']:g}_lift.csv", delimiter=",", names=True
        )
        t_ref = r.get("time_scale", 0.1 / r["mean_velocity"])
        r.update(fit_growth(data["t"], data["lift"], r["steady_lift"], t_ref))
    re = np.array([r["reynolds"] for r in rows])
    sigma = np.array([r["growth_rate_convective"] for r in rows])
    re_c = critical_reynolds(re, sigma)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.6), constrained_layout=True)
    ax.axhline(0.0, color="0.5", lw=0.8)
    ax.plot(re, sigma, "o-")
    if re_c is not None:
        ax.axvline(
            re_c["quadratic"], color="tab:red", ls="--", label=f"Re_c ≈ {re_c['quadratic']:.1f}"
        )
        ax.legend()
    ax.set_xlabel("Re = Ū D / ν")
    ax.set_ylabel("growth rate σ D / Ū")
    ax.set_title("Lift-oscillation growth rate (DFG channel)")
    fig.savefig(OUT / "growth_rate.png", dpi=110)

    result = {
        "study": "Onset of vortex shedding, DFG confined cylinder (D/H = 0.244, offset 0.005 m)",
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "environment": {
            "dolfinx": rows[0]["dolfinx"],
            "python": platform.python_version(),
            "machine": platform.machine(),
            "system": f"{platform.system()} {platform.release()}",
        },
        "method": {
            "mesh_level": MESH_LEVEL,
            "dt_convective": DT_CONVECTIVE,
            "t_end_convective": T_CONVECTIVE,
            "skip_convective_tried": list(SKIP_CONVECTIVE),
            "perturbation_relative": PERTURBATION,
            "linear_amplitude_cap": LINEAR_AMPLITUDE,
        },
        "critical_reynolds": re_c,
        "cases": rows,
    }
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")

    lines = [
        "# Onset of vortex shedding (DFG channel geometry)",
        "",
        "Generated by `scripts/find_shedding_onset.py`; do not edit by hand.",
        "",
        f"- Generated: {result['generated_utc']} (git `{result['git_sha']}`)",
        f"- Mesh level {MESH_LEVEL}; Δt = {DT_CONVECTIVE:g} D/Ū; run length "
        f"{T_CONVECTIVE:g} D/Ū; growth fitted while the lift envelope is below "
        f"{LINEAR_AMPLITUDE:g}, after skipping the first {SKIP_CONVECTIVE[0]:g} D/Ū "
        f"(shorter skips, {', '.join(f'{x:g}' for x in SKIP_CONVECTIVE[1:])} D/Ū, only "
        "when a fast-growing case leaves fewer than three linear-phase cycles).",
        f"- Steady base state + antisymmetric wake perturbation of {PERTURBATION:g} Ū.",
        "",
        "| Re | σ D/Ū | Fit r² | Cycles fitted | Skip (D/Ū) | Final C_L amplitude | Steady C_D |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['reynolds']:g} | {r['growth_rate_convective']:+.4f} | {r['fit_r_squared']:.4f} "
            f"| {r['fit_cycles']} | {r['fit_skip_convective']:g} "
            f"| {r['final_lift_amplitude']:.3e} | {r['steady_drag']:.4f} |"
        )
    lines += [
        "",
        (
            f"**Critical Reynolds number: Re_c ≈ {re_c['quadratic']:.1f}** (quadratic fit "
            "through the four points nearest the sign change). Linear interpolation between "
            f"the bracketing points gives {re_c['bracket']:.1f}; the spread of "
            f"{re_c['spread']:.1f} is a rough uncertainty of the estimate."
        )
        if re_c is not None
        else "**No sign change in σ over the sampled range.**",
        "",
        f"Limitations: one mesh (level {MESH_LEVEL}), so the mesh dependence of Re_c is not",
        "quantified; five Re values (40–60). The value applies to this confined geometry only",
        "(blockage 0.24, cylinder 5 mm below the centreline); the unconfined-cylinder value",
        "(Re_c ≈ 47) does not transfer, and other diameters or positions will shift it.",
        "",
        "![Growth rate](growth_rate.png)",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT}; Re_c = {re_c}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("case")
    one.add_argument("--re", type=float, required=True)
    every = sub.add_parser("all")
    every.add_argument("--jobs", type=int, default=6)
    sub.add_parser("report")
    args = parser.parse_args()
    if args.command == "case":
        run_case(args.re)
        return 0
    if args.command == "all":
        run_all(args.jobs)
    report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
