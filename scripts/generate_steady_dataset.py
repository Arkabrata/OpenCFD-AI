"""Generate, merge and report the steady cylinder dataset (docs/adr/0013, ADR-0006).

Stages (each is resumable):

    conda run -n opencfd-sim python scripts/generate_steady_dataset.py all --jobs 6
    conda run -n opencfd-sim python scripts/generate_steady_dataset.py merge
    conda run -n opencfd-sim python scripts/generate_steady_dataset.py report

* ``all`` runs worker processes. Each worker solves its share of the cases and writes one
  ``.npz`` + ``.json`` per case (or ``<id>.failed.json``) under ``data/<name>/cases/``.
  Cases already on disk are skipped, so an interrupted run resumes where it stopped.
  Workers exit after ``--max-cases`` cases and are restarted, which bounds any memory growth.
* ``merge`` writes one HDF5 file per split, the training-split normalisation and a
  manifest with SHA-256 hashes, under ``data/<name>/``.
* ``report`` checks the result (convergence rate, leakage, control-volume force floor)
  and writes ``benchmarks/steady-dataset-v1/`` (README.md, results.json, figures).

``data/`` is git-ignored; the dataset is regenerated from this script and the spec in
``opencfd.data.sampling``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from opencfd.data.sampling import STEADY_V1, case_ids, check_no_leakage

SPEC = STEADY_V1
DATA = Path("data") / SPEC.name
CASES = DATA / "cases"
REPORT = Path("benchmarks") / "steady-dataset-v1"
MESH_LEVEL = 1
BASE_GRID = (512, 96)
STUDY_GRIDS = [(256, 48), (1024, 192)]
# Control volumes for the force floor, in diameters: (upstream, downstream, half-height).
# The first is the primary one; the others measure sensitivity to the placement of Γ.
CONTROL_VOLUMES = [(1.5, 3.0, 1.5), (1.0, 2.0, 1.0), (2.0, 4.0, 2.0)]
CONVERGENCE_TARGET = 0.95


def all_cases() -> list[tuple[str, str, np.ndarray[Any, Any]]]:
    """``(split, case_id, params)`` for every case, splits interleaved."""
    per_split = SPEC.cases()
    rows = [
        (split, cid, params[i])
        for split, params in per_split.items()
        for i, cid in enumerate(case_ids(split, len(params)))
    ]
    # Interleave so a partial run covers every split.
    rows.sort(key=lambda r: (int(r[1].rsplit("-", 1)[1]), SPEC.split_names.index(r[0])))
    return rows


def case_done(cid: str) -> bool:
    return (CASES / f"{cid}.json").exists() or (CASES / f"{cid}.failed.json").exists()


def grids_for(split: str) -> list[Any]:
    from opencfd.geometry import DFG_CHANNEL, CartesianGrid

    sizes = [BASE_GRID, *(STUDY_GRIDS if split in SPEC.resolution_splits else [])]
    return [CartesianGrid(DFG_CHANNEL, nx, ny) for nx, ny in sizes]


# ---------------------------------------------------------------- generation
def worker(shard: int, shards: int, max_cases: int) -> None:
    from opencfd.simulation.dataset import generate_steady_case

    CASES.mkdir(parents=True, exist_ok=True)
    todo = [r for k, r in enumerate(all_cases()) if k % shards == shard and not case_done(r[1])]
    for split, cid, params in todo[:max_cases]:
        t0 = time.perf_counter()
        base = {"case_id": cid, "split": split, "params": [float(v) for v in params]}
        try:
            case = generate_steady_case(params, grids_for(split), mesh_level=MESH_LEVEL)
        except Exception as exc:  # logged and kept out of the dataset, never silently dropped
            record = {**base, "error": repr(exc), "traceback": traceback.format_exc()}
            (CASES / f"{cid}.failed.json").write_text(json.dumps(record, indent=2) + "\n")
            print(f"[{cid}] FAILED: {exc!r}", flush=True)
            continue
        record = {**base, **case.meta, "wall_time_s": time.perf_counter() - t0}
        if not case.converged:
            record["error"] = "Newton did not converge (with continuation)"
            (CASES / f"{cid}.failed.json").write_text(json.dumps(record, indent=2) + "\n")
            print(f"[{cid}] NOT CONVERGED Re={params[0]:.2f}", flush=True)
            continue
        arrays = {
            f"{key}/{name}": getattr(g, name)
            for key, g in case.grids.items()
            for name in ("fields", "sdf", "mask")
        }
        np.savez(CASES / f"{cid}.npz", **arrays)  # type: ignore[arg-type]
        # The JSON is written last: its presence marks the case as complete.
        (CASES / f"{cid}.json").write_text(json.dumps(record, indent=2) + "\n")
        print(
            f"[{cid}] Re={params[0]:6.2f} D={params[1]:.4f} Cd={case.meta['drag']:.4f} "
            f"newton={case.meta['newton_iterations']} {record['wall_time_s']:.1f}s",
            flush=True,
        )


def run_all(jobs: int, max_cases: int) -> None:
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
    logs = DATA / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    def launch(shard: int) -> int:
        # Restart the worker until its shard is finished; stop if a run makes no progress.
        while True:
            remaining = sum(
                1 for k, r in enumerate(all_cases()) if k % jobs == shard and not case_done(r[1])
            )
            if remaining == 0:
                return 0
            with (logs / f"worker{shard}.log").open("a") as fh:
                cmd = [
                    sys.executable, __file__, "worker",
                    "--shard", str(shard), "--shards", str(jobs), "--max-cases", str(max_cases),
                ]  # fmt: skip
                code = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
            after = sum(
                1 for k, r in enumerate(all_cases()) if k % jobs == shard and not case_done(r[1])
            )
            if after == remaining:
                print(f"worker {shard}: no progress (exit code {code}); giving up", flush=True)
                return code or 1

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        codes = list(pool.map(launch, range(jobs)))
    if any(codes):
        raise SystemExit(f"workers failed: {codes} (see {logs})")


# ---------------------------------------------------------------- merge
def git_sha() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
        return sha + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def spec_dict() -> dict[str, Any]:
    def box(b: Any) -> dict[str, list[float]]:
        return {
            "reynolds": list(b.reynolds),
            "diameter": list(b.diameter),
            "cx": list(b.cx),
            "cy": list(b.cy),
        }

    return {
        "name": SPEC.name,
        "seed": SPEC.seed,
        "family": box(SPEC.family),
        "in_distribution": box(SPEC.in_distribution),
        "id_counts": SPEC.id_counts,
        "ood": [{"name": s.name, "box": box(s.box), "count": s.count} for s in SPEC.ood],
        "resolution_splits": list(SPEC.resolution_splits),
        "mesh_level": MESH_LEVEL,
        "base_grid": list(BASE_GRID),
        "study_grids": [list(g) for g in STUDY_GRIDS],
    }


TARGETS = ("drag", "lift", "drag_surface", "lift_surface")
META = (
    "mean_velocity", "num_cells", "num_dofs", "newton_iterations", "continuation_used",
    "wall_time_s", "solve_time_s", "sample_time_s",
)  # fmt: skip


def merge() -> None:
    import dolfinx

    from opencfd.data.io import SplitWriter, file_sha256
    from opencfd.data.normalise import RunningChannelStats

    rows = all_cases()
    missing = [cid for _, cid, _ in rows if not case_done(cid)]
    if missing:
        raise SystemExit(f"{len(missing)} cases not generated yet, e.g. {missing[:3]}")
    failures = [
        json.loads((CASES / f"{cid}.failed.json").read_text())
        for _, cid, _ in rows
        if (CASES / f"{cid}.failed.json").exists()
    ]
    failed_ids = {f["case_id"] for f in failures}

    attrs = {
        "dataset": SPEC.name,
        "spec": spec_dict(),
        "channel": [2.2, 0.41],
        "fields": "u/U_mean, v/U_mean, p/(rho U_mean^2); zero inside the cylinder",
        "params": "Re = U_mean D / nu, D (m), cx (m), cy (m)",
        "generator_git_sha": git_sha(),
        "dolfinx": dolfinx.__version__,
    }
    base_key = f"{BASE_GRID[0]}x{BASE_GRID[1]}"
    field_stats = RunningChannelStats(3)
    input_stats = RunningChannelStats(2)  # log Re, SDF
    files = {}
    for split in SPEC.split_names:
        ok = [(cid, p) for s, cid, p in rows if s == split and cid not in failed_ids]
        ok.sort(key=lambda r: r[0])
        shapes = {
            f"{nx}x{ny}": (ny, nx)
            for nx, ny in [BASE_GRID, *(STUDY_GRIDS if split in SPEC.resolution_splits else [])]
        }
        path = DATA / f"{SPEC.name}_{split}.h5"
        with SplitWriter(path, len(ok), shapes, {**attrs, "split": split}) as writer:
            for i, (cid, params) in enumerate(ok):
                record = json.loads((CASES / f"{cid}.json").read_text())
                with np.load(CASES / f"{cid}.npz") as npz:
                    grids = {
                        k: {n: npz[f"{k}/{n}"] for n in ("fields", "sdf", "mask")} for k in shapes
                    }
                writer.write(
                    i,
                    cid,
                    params,
                    grids,
                    {t: record[t] for t in TARGETS},
                    {m: record[m] for m in META},
                )
                if split == "train":
                    g = grids[base_key]
                    field_stats.update(g["fields"][None], g["mask"][None])
                    log_re = np.full_like(g["sdf"], np.log(params[0]))
                    input_stats.update(np.stack([log_re, g["sdf"]])[None])
        files[path.name] = {"split": split, "cases": len(ok), "sha256": file_sha256(path)}
        print(f"wrote {path} ({len(ok)} cases)")

    normalisation = {
        "fitted_on": "train",
        "grid": base_key,
        "fields": field_stats.normaliser(("u", "v", "p")).to_dict(),
        "inputs": input_stats.normaliser(("log_reynolds", "sdf")).to_dict(),
        "note": "field statistics over fluid cells only; inputs over all cells",
    }
    (DATA / "normalisation.json").write_text(json.dumps(normalisation, indent=2) + "\n")
    manifest = {
        "dataset": SPEC.name,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "generator_git_sha": attrs["generator_git_sha"],
        "spec": spec_dict(),
        "files": files,
        "normalisation_sha256": file_sha256(DATA / "normalisation.json"),
        "failures": [
            {k: f.get(k) for k in ("case_id", "split", "params", "error")} for f in failures
        ],
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {DATA}/manifest.json; {len(failures)} failed cases excluded")


# ---------------------------------------------------------------- report
def force_floor(reader: Any, grid_key: str) -> dict[str, np.ndarray[Any, Any]]:
    """Control-volume C_D, C_L from the gridded ground truth for every case and box."""
    from opencfd.geometry import DFG_CHANNEL, CartesianGrid
    from opencfd.physics.forces import control_volume_around, control_volume_coefficients

    nx, ny = (int(v) for v in grid_key.split("x"))
    grid = CartesianGrid(DFG_CHANNEL, nx, ny)
    x, y = grid.x_centres(), grid.y_centres()
    n = len(reader)
    cd = np.full((n, len(CONTROL_VOLUMES)), np.nan)
    cl = np.full_like(cd, np.nan)
    for i in range(n):
        re, d, cx, cy = reader.params[i]
        f, mask = reader.fields(grid_key, i), reader.mask(grid_key, i)
        for b, (up, down, half) in enumerate(CONTROL_VOLUMES):
            cv = control_volume_around(
                x, y, (cx, cy), d, upstream=up, downstream=down, half_height=half, margin=2
            )
            cd[i, b], cl[i, b] = control_volume_coefficients(
                f[0].astype(np.float64), f[1].astype(np.float64), f[2].astype(np.float64),
                mask, x, y, cv, reynolds_number=re, diameter=d,
            )  # fmt: skip
    return {"drag": cd, "lift": cl}


def summary(values: np.ndarray[Any, Any]) -> dict[str, float]:
    v = np.asarray(values, dtype=np.float64)
    return {
        "median": float(np.median(v)),
        "p90": float(np.percentile(v, 90)),
        "max": float(np.max(v)),
    }


def report() -> None:
    from opencfd.data.io import SplitReader

    manifest = json.loads((DATA / "manifest.json").read_text())
    REPORT.mkdir(parents=True, exist_ok=True)
    readers = {s: SplitReader(DATA / f"{SPEC.name}_{s}.h5") for s in SPEC.split_names}
    try:
        _report(manifest, readers)
    finally:
        for r in readers.values():
            r.close()


def _report(manifest: dict[str, Any], readers: dict[str, Any]) -> None:
    base_key = f"{BASE_GRID[0]}x{BASE_GRID[1]}"
    n_planned = sum(SPEC.id_counts.values()) + sum(s.count for s in SPEC.ood)
    n_ok = sum(len(r) for r in readers.values())
    failures = manifest["failures"]
    rate = n_ok / n_planned

    # Leakage: re-check the stored parameters and ids, not just the spec.
    stored = {s: r.params for s, r in readers.items()}
    check_no_leakage(SPEC, stored)
    all_ids = [cid for r in readers.values() for cid in r.case_ids]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("duplicate case ids across splits")

    splits: dict[str, Any] = {}
    floors: dict[str, Any] = {}
    for s, r in readers.items():
        meta, targets = r.meta, r.targets
        floor = force_floor(r, base_key)
        rel = np.abs(floor["drag"] / targets["drag"][:, None] - 1.0)
        dlift = np.abs(floor["lift"] - targets["lift"][:, None])
        floors[s] = {"rel_drag": rel, "abs_lift": dlift}
        splits[s] = {
            "cases": len(r),
            "reynolds_range": [float(r.params[:, 0].min()), float(r.params[:, 0].max())],
            "diameter_range": [float(r.params[:, 1].min()), float(r.params[:, 1].max())],
            "drag_range": [float(targets["drag"].min()), float(targets["drag"].max())],
            "lift_range": [float(targets["lift"].min()), float(targets["lift"].max())],
            "newton_iterations": summary(meta["newton_iterations"]),
            "continuation_used": int(np.sum(meta["continuation_used"])),
            "wall_time_s": {
                **summary(meta["wall_time_s"]),
                "total": float(np.sum(meta["wall_time_s"])),
            },
            "num_dofs": summary(meta["num_dofs"]),
            "volume_vs_surface_drag": summary(
                np.abs(targets["drag_surface"] / targets["drag"] - 1.0)
            ),
            "floor_rel_drag": [summary(rel[:, b]) for b in range(len(CONTROL_VOLUMES))],
            "floor_abs_lift": [summary(dlift[:, b]) for b in range(len(CONTROL_VOLUMES))],
        }

    resolution: dict[str, Any] = {}
    for s in SPEC.resolution_splits:
        r = readers[s]
        for key in r.grid_keys:
            floor = force_floor(r, key)
            rel = np.abs(floor["drag"][:, 0] / r.targets["drag"] - 1.0)
            resolution[f"{s}/{key}"] = {
                "floor_rel_drag": summary(rel),
                "floor_abs_lift": summary(np.abs(floor["lift"][:, 0] - r.targets["lift"])),
            }

    all_rel = np.concatenate([f["rel_drag"][:, 0] for f in floors.values()])
    floor_ok = float(np.percentile(all_rel, 90)) < 0.01
    result = {
        "dataset": SPEC.name,
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "generator_git_sha": manifest["generator_git_sha"],
        "environment": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "system": f"{platform.system()} {platform.release()}",
        },
        "spec": manifest["spec"],
        "files": manifest["files"],
        "control_volumes_diameters": CONTROL_VOLUMES,
        "planned_cases": n_planned,
        "converged_cases": n_ok,
        "convergence_rate": rate,
        "convergence_target": CONVERGENCE_TARGET,
        "failures": failures,
        "leakage_check": "passed",
        "splits": splits,
        "resolution_floor": resolution,
        "floor_p90_rel_drag_all": float(np.percentile(all_rel, 90)),
        "acceptance": {
            "convergence": rate >= CONVERGENCE_TARGET,
            "leakage": True,
            "floor_drag_p90_below_1pct": floor_ok,
        },
    }
    (REPORT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    normalisation = (DATA / "normalisation.json").read_text()
    (REPORT / "normalisation.json").write_text(normalisation)
    figures(readers, floors)
    write_readme(result, json.loads(normalisation))
    print(f"wrote {REPORT}; acceptance={result['acceptance']}")


def figures(readers: dict[str, Any], floors: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from opencfd.geometry import DFG_CHANNEL, CartesianGrid
    from opencfd.viz import plot_case

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    for s, r in readers.items():
        axes[0].scatter(r.params[:, 0], r.params[:, 1], s=4, label=s)
        axes[1].scatter(r.params[:, 2], r.params[:, 3], s=4, label=s)
        axes[2].scatter(r.params[:, 0], r.targets["drag"], s=4, label=s)
    axes[0].set(xlabel="Re", ylabel="D (m)", title="Reynolds number and diameter")
    axes[1].set(xlabel="cx (m)", ylabel="cy (m)", title="Cylinder centre")
    axes[2].set(xlabel="Re", ylabel="C_D (FEM)", title="Drag coefficient", yscale="log")
    axes[0].legend(fontsize=7, markerscale=3)
    fig.savefig(REPORT / "parameters.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.6), constrained_layout=True)
    for s, f in floors.items():
        ax.hist(np.log10(f["rel_drag"][:, 0] + 1e-12), bins=40, histtype="step", label=s)
    ax.set(
        xlabel="log10 |C_D,CV / C_D,FEM − 1|",
        ylabel="cases",
        title="Control-volume drag floor (512x96)",
    )
    ax.legend(fontsize=7)
    fig.savefig(REPORT / "force_floor.png", dpi=110)
    plt.close(fig)

    grid = CartesianGrid(DFG_CHANNEL, *BASE_GRID)
    key = f"{BASE_GRID[0]}x{BASE_GRID[1]}"
    for s in ("train", "ood_geometry"):
        r = readers[s]
        i = int(np.argmax(r.params[:, 0]))
        re, d, cx, cy = r.params[i]
        fig = plot_case(
            r.fields(key, i), r.mask(key, i), grid,
            title=f"{r.case_ids[i]}: Re = {re:.1f}, D = {d:.3f} m, centre ({cx:.3f}, {cy:.3f}) m",
        )  # fmt: skip
        fig.savefig(REPORT / f"example_{s}.png", dpi=110)
        plt.close(fig)


def write_readme(res: dict[str, Any], norm: dict[str, Any]) -> None:
    acc = res["acceptance"]
    lines = [
        f"# Steady dataset v1 ({res['dataset']})",
        "",
        "Generated by `scripts/generate_steady_dataset.py report`; do not edit by hand.",
        "The dataset card is [docs/datasets/steady-v1.md](../../docs/datasets/steady-v1.md).",
        "",
        f"- Generated: {res['generated_utc']} (report git `{res['git_sha']}`; "
        f"data generated at `{res['generator_git_sha']}`)",
        f"- Mesh level {res['spec']['mesh_level']}, Taylor–Hood P2–P1, Newton + MUMPS; fields on "
        f"a {BASE_GRID[0]}×{BASE_GRID[1]} grid (and "
        f"{', '.join(f'{a}×{b}' for a, b in STUDY_GRIDS)} "
        f"for {', '.join(res['spec']['resolution_splits'])}).",
        "",
        "## Acceptance",
        "",
        "| Check | Result | Pass |",
        "|---|---|---|",
        f"| Converged cases ≥ {CONVERGENCE_TARGET:.0%} | {res['converged_cases']} / "
        f"{res['planned_cases']} ({res['convergence_rate']:.2%}) "
        f"| {'yes' if acc['convergence'] else 'no'} |",
        "| No case shared between splits; OOD cases outside the ID box | checked on the stored "
        "parameters | yes |",
        f"| Control-volume drag floor, 90th percentile < 1 % | {res['floor_p90_rel_drag_all']:.2e} "
        f"| {'yes' if acc['floor_drag_p90_below_1pct'] else 'no'} |",
        "",
        "## Splits",
        "",
        "| Split | Cases | Re | D (m) | C_D (FEM) | Newton its (median / max) | Continuation "
        "| Wall time per case (median, s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s, v in res["splits"].items():
        lines.append(
            f"| {s} | {v['cases']} | {v['reynolds_range'][0]:.2f}–{v['reynolds_range'][1]:.2f} "
            f"| {v['diameter_range'][0]:.4f}–{v['diameter_range'][1]:.4f} "
            f"| {v['drag_range'][0]:.3f}–{v['drag_range'][1]:.3f} "
            f"| {v['newton_iterations']['median']:.0f} / {v['newton_iterations']['max']:.0f} "
            f"| {v['continuation_used']} | {v['wall_time_s']['median']:.1f} |"
        )
    total_h = sum(v["wall_time_s"]["total"] for v in res["splits"].values()) / 3600
    lines += [
        "",
        f"Total solver wall time {total_h:.2f} core-hours (serial cases, run in parallel).",
        "",
        "Failed cases (kept out of the dataset):" + (" none." if not res["failures"] else ""),
    ]
    for f in res["failures"]:
        lines.append(f"- `{f['case_id']}` ({f['split']}), params {f['params']}: {f['error']}")
    lines += [
        "",
        "## Force post-processing floor",
        "",
        "Drag and lift recomputed from the *gridded ground truth* with the control-volume "
        "momentum balance (`opencfd.physics.forces`), compared with the FEM reference "
        "(volume method). This is the best any model can do with this post-processing; "
        "model force errors are reported against it.",
        "",
        "| Split | Box (up, down, half-height in D) | Rel. C_D error median / p90 / max "
        "| Abs. C_L error median / max |",
        "|---|---|---|---|",
    ]
    for s, v in res["splits"].items():
        for b, box in enumerate(CONTROL_VOLUMES):
            d, lft = v["floor_rel_drag"][b], v["floor_abs_lift"][b]
            lines.append(
                f"| {s} | {box} | {d['median']:.1e} / {d['p90']:.1e} / {d['max']:.1e} "
                f"| {lft['median']:.1e} / {lft['max']:.1e} |"
            )
    lines += [
        "",
        "Resolution dependence (primary box):",
        "",
        "| Split / grid | Rel. C_D error median / p90 / max | Abs. C_L error median / max |",
        "|---|---|---|",
    ]
    for k, v in res["resolution_floor"].items():
        d, lft = v["floor_rel_drag"], v["floor_abs_lift"]
        lines.append(
            f"| {k} | {d['median']:.1e} / {d['p90']:.1e} / {d['max']:.1e} "
            f"| {lft['median']:.1e} / {lft['max']:.1e} |"
        )
    f_n, i_n = norm["fields"], norm["inputs"]
    lines += [
        "",
        "FEM cross-check: the surface-integral drag differs from the volume-method drag by a "
        "median of " + f"{res['splits']['train']['volume_vs_surface_drag']['median']:.1e} (train).",
        "",
        "## Normalisation (fitted on train only)",
        "",
        "| Channel | Mean | Std |",
        "|---|---|---|",
        *(
            f"| {n} | {m:.5g} | {s:.5g} |"
            for n, m, s in zip(
                [*f_n["names"], *i_n["names"]],
                [*f_n["mean"], *i_n["mean"]],
                [*f_n["std"], *i_n["std"]],
                strict=True,
            )
        ),
        "",
        "Field statistics use fluid cells only. Stored in `normalisation.json`.",
        "",
        "## Files",
        "",
        "| File | Split | Cases | SHA-256 |",
        "|---|---|---|---|",
        *(
            f"| `{name}` | {f['split']} | {f['cases']} | `{f['sha256'][:16]}…` |"
            for name, f in res["files"].items()
        ),
        "",
        "![Parameters](parameters.png)",
        "",
        "![Force floor](force_floor.png)",
        "",
        "![Example training case](example_train.png)",
        "",
        "![Example OOD-geometry case](example_ood_geometry.png)",
    ]
    (REPORT / "README.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--shard", type=int, required=True)
    w.add_argument("--shards", type=int, required=True)
    w.add_argument("--max-cases", type=int, default=100)
    a = sub.add_parser("all")
    a.add_argument("--jobs", type=int, default=6)
    a.add_argument("--max-cases", type=int, default=100)
    sub.add_parser("merge")
    sub.add_parser("report")
    sub.add_parser("plan")
    args = parser.parse_args()
    if args.command == "plan":
        cases = SPEC.cases()
        check_no_leakage(SPEC, cases)
        done = sum(case_done(cid) for _, cid, _ in all_cases())
        print({k: len(v) for k, v in cases.items()}, f"done={done}")
    elif args.command == "worker":
        worker(args.shard, args.shards, args.max_cases)
    elif args.command == "all":
        run_all(args.jobs, args.max_cases)
    elif args.command == "merge":
        merge()
    else:
        report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
