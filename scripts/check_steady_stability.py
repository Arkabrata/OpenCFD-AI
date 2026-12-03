"""Check that the steady dataset's top Reynolds number is stable for the extreme geometries.

ADR-0012 requires this before generating the steady dataset: ``Re_c ≈ 48.8`` was measured
for the DFG geometry only, and blockage and off-centre position shift it. Each run uses the
same perturbed-steady-state test as the onset study (same mesh level, time step, run
length and fit) on a corner of the geometry family:

* smallest and largest diameter (least and most confined), centred and maximally offset;
* smallest diameter furthest downstream.

The family is symmetric about the channel centreline, so one offset direction suffices.

Runs:

* every corner at ``CHECK_REYNOLDS`` (the original bound of ADR-0012, Re = 40, and the
  revised bound of ADR-0014);
* the least stable corner at ``SWEEP_REYNOLDS`` as well, to locate its onset Re_c.

The verdict is for the top Re of the current dataset spec (``STEADY_V1``): every corner
must have a negative growth rate σ there.

    conda run -n opencfd-sim python scripts/check_steady_stability.py all --jobs 7
    conda run -n opencfd-sim python scripts/check_steady_stability.py report

Writes ``benchmarks/steady-stability/`` (results.json, README.md, plots).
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

OUT = Path("benchmarks/steady-stability")
# Same settings as scripts/find_shedding_onset.py, so σ is directly comparable.
MESH_LEVEL = 1
DT_CONVECTIVE = 0.02
T_CONVECTIVE = 60.0
SKIP_CONVECTIVE = (8.0, 4.0, 2.0)
PERTURBATION = 1e-2
LINEAR_AMPLITUDE = 2e-2
# Strongly damped cases decay into round-off (C_L envelope 1e-9 to 3e-7); fit only above this.
NOISE_AMPLITUDE = 1e-6


# Re = 40: the original ADR-0012 bound (found unstable for the smallest centred cylinder);
# Re = 30: the revised bound (ADR-0014).
CHECK_REYNOLDS = (40.0, 30.0)
LEAST_STABLE = "D-min_centred"
SWEEP_REYNOLDS = (33.0, 36.0)


def corners() -> dict[str, tuple[float, float, float]]:
    """geometry name -> (D, cx, cy) at the corners of the dataset family."""
    from opencfd.data.sampling import STEADY_V1

    fam = STEADY_V1.family
    d_lo, d_hi = fam.diameter
    cy_mid, cy_lo = 0.5 * (fam.cy[0] + fam.cy[1]), fam.cy[0]
    cx_mid, cx_hi = 0.2, fam.cx[1]
    return {
        "D-min_centred": (d_lo, cx_mid, cy_mid),
        "D-min_offset": (d_lo, cx_mid, cy_lo),
        "D-max_centred": (d_hi, cx_mid, cy_mid),
        "D-max_offset": (d_hi, cx_mid, cy_lo),
        "D-min_downstream": (d_lo, cx_hi, cy_mid),
    }


def case_name(geometry: str, re: float) -> str:
    return f"{geometry}_Re{re:g}"


def cases() -> dict[str, tuple[float, float, float, float]]:
    """case name -> (Re, D, cx, cy)."""
    out = {}
    for re in CHECK_REYNOLDS:
        for geom, (d, cx, cy) in corners().items():
            out[case_name(geom, re)] = (re, d, cx, cy)
    d, cx, cy = corners()[LEAST_STABLE]
    for re in SWEEP_REYNOLDS:
        out[case_name(LEAST_STABLE, re)] = (re, d, cx, cy)
    return out


def run_case(name: str) -> None:
    import dolfinx

    from opencfd.data.sampling import geometry_for
    from opencfd.simulation.stability import PerturbationSettings, perturbed_lift_history

    params = np.array(cases()[name])
    geometry = geometry_for(params)
    settings = PerturbationSettings(
        mesh_level=MESH_LEVEL,
        dt_convective=DT_CONVECTIVE,
        t_end_convective=T_CONVECTIVE,
        amplitude=PERTURBATION,
    )
    run = perturbed_lift_history(
        geometry,
        float(params[0]),
        settings,
        progress=lambda t, lift: print(f"[{name}] t*={t:5.1f} Cl={lift:+.3e}"),
    )
    (OUT / "cases").mkdir(parents=True, exist_ok=True)
    np.savetxt(
        OUT / "cases" / f"{name}_lift.csv",
        np.column_stack([run.time, run.lift]),
        delimiter=",",
        header="t,lift",
        comments="",
        fmt="%.8g",
    )
    row = {
        "case": name,
        "geometry": name.rsplit("_Re", 1)[0],
        "reynolds": float(params[0]),
        "diameter": float(params[1]),
        "cx": float(params[2]),
        "cy": float(params[3]),
        "blockage": geometry.blockage_ratio,
        "offset_from_centreline": float(params[3]) - 0.5 * geometry.channel.height,
        "mean_velocity": run.mean_velocity,
        "time_scale": run.time_scale,
        "steady_drag": run.steady_forces.drag,
        "steady_lift": run.steady_forces.lift,
        "continuation_used": run.continuation_used,
        "diagnostics": asdict(run.diagnostics),
        "dolfinx": dolfinx.__version__,
    }
    (OUT / "cases" / f"{name}.json").write_text(json.dumps(row, indent=2) + "\n")


def fit(row: dict[str, Any]) -> dict[str, Any]:
    from opencfd.evaluation import oscillation_growth_rate

    data = np.genfromtxt(OUT / "cases" / f"{row['case']}_lift.csv", delimiter=",", names=True)
    t, cl, t_ref = data["t"], data["lift"] - row["steady_lift"], row["time_scale"]
    last: Exception | None = None
    for skip in SKIP_CONVECTIVE:
        try:
            g = oscillation_growth_rate(
                t,
                cl,
                t_start=skip * t_ref,
                max_amplitude=LINEAR_AMPLITUDE,
                min_amplitude=NOISE_AMPLITUDE,
            )
        except ValueError as exc:
            last = exc
            continue
        return {
            "growth_rate_convective": g.rate * t_ref,
            "fit_r_squared": g.r_squared,
            "fit_cycles": g.n_peaks,
            "fit_skip_convective": skip,
            "final_lift_amplitude": float(0.5 * np.ptp(cl[t > t[-1] - 5 * t_ref])),
        }
    raise ValueError(f"{row['case']}: no usable fit window: {last}")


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

    def launch(name: str) -> int:
        log = OUT / "logs" / f"{name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as fh:
            cmd = [sys.executable, __file__, "case", "--name", name]
            return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env).returncode

    todo = [n for n in cases() if not (OUT / "cases" / f"{n}_lift.csv").exists()]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        codes = list(pool.map(launch, todo))
    # Judge by the saved results, not the exit code: MPI_Finalize can fail after a
    # complete run when the network interface changes (e.g. Wi-Fi switches).
    failed = [
        n
        for n, code in zip(todo, codes, strict=True)
        if code != 0 and not (OUT / "cases" / f"{n}.json").exists()
    ]
    if failed:
        raise SystemExit(f"cases failed: {failed} (see {OUT}/logs)")


def report() -> None:
    from opencfd.data.sampling import STEADY_V1
    from opencfd.evaluation import critical_reynolds

    rows = [json.loads((OUT / "cases" / f"{n}.json").read_text()) for n in cases()]
    for r in rows:
        r.setdefault("geometry", r["case"].rsplit("_Re", 1)[0])
        r.update(fit(r))
    rows.sort(key=lambda r: (list(corners()).index(r["geometry"]), r["reynolds"]))

    top = STEADY_V1.family.reynolds[1]
    if top not in CHECK_REYNOLDS:
        raise SystemExit(f"spec top Re {top} is not among the checked values {CHECK_REYNOLDS}")
    at_top = [r for r in rows if r["reynolds"] == top]
    stable = all(r["growth_rate_convective"] < 0.0 for r in at_top)

    onsets: dict[str, Any] = {}
    for geom in corners():
        sub = [r for r in rows if r["geometry"] == geom]
        est = critical_reynolds(
            np.array([r["reynolds"] for r in sub]),
            np.array([r["growth_rate_convective"] for r in sub]),
        )
        if est is not None:
            onsets[geom] = {
                "quadratic": est.quadratic,
                "bracket": est.bracket,
                "spread": est.spread,
                "points": len(sub),
            }

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    ax = axes[0]
    ax.axhline(0.0, color="0.5", lw=0.8)
    for geom in corners():
        sub = [r for r in rows if r["geometry"] == geom]
        ax.plot(
            [r["reynolds"] for r in sub], [r["growth_rate_convective"] for r in sub], "o-",
            label=geom,
        )  # fmt: skip
    ax.axvline(top, color="tab:red", ls="--", lw=0.8, label=f"dataset top Re = {top:g}")
    ax.set(xlabel="Re = Ū D / ν", ylabel="growth rate σ D / Ū", title="Growth rate by geometry")
    ax.legend(fontsize=7)
    ax = axes[1]
    for r in at_top:
        data = np.genfromtxt(OUT / "cases" / f"{r['case']}_lift.csv", delimiter=",", names=True)
        ax.semilogy(
            data["t"] / r["time_scale"],
            np.abs(data["lift"] - r["steady_lift"]) + 1e-12,
            lw=0.8,
            label=f"{r['geometry']} (σ={r['growth_rate_convective']:+.3f})",
        )
    ax.set(
        xlabel="t Ū / D",
        ylabel="|C_L − C_L,steady|",
        title=f"Perturbation response at Re = {top:g}",
    )
    ax.legend(fontsize=7)
    fig.savefig(OUT / "stability.png", dpi=110)
    (OUT / "lift_response.png").unlink(missing_ok=True)

    result = {
        "study": "Stability of the steady state over the steady dataset's geometry family",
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
            "noise_amplitude_floor": NOISE_AMPLITUDE,
        },
        "dataset_top_reynolds": top,
        "all_stable_at_top": stable,
        "critical_reynolds": onsets,
        "cases": rows,
    }
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")

    lines = [
        "# Steady-state stability over the steady dataset's geometry family",
        "",
        "Generated by `scripts/check_steady_stability.py`; do not edit by hand.",
        "",
        f"- Generated: {result['generated_utc']} (git `{result['git_sha']}`)",
        f"- Method as in the onset study: mesh level {MESH_LEVEL}, Δt = {DT_CONVECTIVE:g} D/Ū, "
        f"run length {T_CONVECTIVE:g} D/Ū, wake perturbation {PERTURBATION:g} Ū, growth "
        f"fitted while the lift envelope is between {NOISE_AMPLITUDE:g} (round-off) and "
        f"{LINEAR_AMPLITUDE:g} (linear phase).",
        "",
        "| Geometry | Re | D (m) | Blockage D/H | cx (m) | cy offset (m) | σ D/Ū | Fit r² "
        "| Cycles | Steady C_D |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['geometry']} | {r['reynolds']:g} | {r['diameter']:.3f} | {r['blockage']:.3f} "
            f"| {r['cx']:.3f} | {r['offset_from_centreline']:+.4f} "
            f"| {r['growth_rate_convective']:+.4f} | {r['fit_r_squared']:.4f} "
            f"| {r['fit_cycles']} | {r['steady_drag']:.4f} |"
        )
    lines += ["", "## Onset of shedding by geometry", ""]
    if onsets:
        for geom, o in onsets.items():
            lines.append(
                f"- **{geom}: Re_c ≈ {o['quadratic']:.1f}** (bracket interpolation "
                f"{o['bracket']:.1f}, from {o['points']} Re values)."
            )
    else:
        lines.append("- No sign change of σ for any geometry over the sampled Re.")
    lines += [
        "",
        "For comparison, the DFG geometry (blockage 0.244, offset −0.005 m) has "
        "Re_c ≈ 48.8 (`benchmarks/shedding-onset/`).",
        "",
        f"## Verdict at the dataset's top Re = {top:g}",
        "",
        (
            f"**All corners of the geometry family are stable (σ < 0) at Re = {top:g}.**"
            if stable
            else f"**At least one corner is unstable (σ ≥ 0) at Re = {top:g}: lower the steady "
            "upper bound before generating the dataset.**"
        ),
        "",
        "![Stability](stability.png)",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT}; top Re {top:g}; all_stable={stable}; onsets={onsets}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("case")
    one.add_argument("--name", required=True, choices=sorted(cases()))
    every = sub.add_parser("all")
    every.add_argument("--jobs", type=int, default=7)
    sub.add_parser("report")
    args = parser.parse_args()
    if args.command == "case":
        run_case(args.name)
        return 0
    if args.command == "all":
        run_all(args.jobs)
    report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
