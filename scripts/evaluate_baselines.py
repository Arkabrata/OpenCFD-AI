"""Fit the non-neural baselines on steady-v1 train and evaluate them on every other split.

    python scripts/evaluate_baselines.py            # core environment, no PyTorch needed

Reads ``data/steady-v1/`` and writes ``benchmarks/baselines-steady-v1/`` (README.md,
results.json, error-map figure). These numbers are the bar every neural model must clear.

Metrics (fluid cells only, physical non-dimensional fields):

* relative L2 error per field, per case: mean, median, p90, max over the split;
* drag and lift from the *predicted* fields by the control-volume method, compared with
  the FEM reference, and with the same method on the ground-truth fields (the floor).
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from opencfd.data.io import SplitReader
from opencfd.evaluation.forces import PRIMARY_BOX, control_volume_forces
from opencfd.evaluation.metrics import relative_l2, summarise
from opencfd.geometry import DFG_CHANNEL, CartesianGrid
from opencfd.models.baselines import MeanFieldBaseline, NearestNeighbourBaseline, PODRBFBaseline

DATA = Path("data/steady-v1")
OUT = Path("benchmarks/baselines-steady-v1")
GRID_KEY = "512x96"
GRID = CartesianGrid(DFG_CHANNEL, 512, 96)
EVAL_SPLITS = ("val", "test", "ood_re", "ood_geometry")
FIELDS = ("u", "v", "p")
POD_MODES = (32, 64, 128, 256, 512)


def git_sha() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
        return sha + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def load(split: str) -> dict[str, Any]:
    with SplitReader(DATA / f"steady-v1_{split}.h5") as r:
        return {
            "params": r.params,
            "fields": r.fields(GRID_KEY),
            "mask": r.mask(GRID_KEY).astype(np.float32),
            "drag": r.targets["drag"],
            "lift": r.targets["lift"],
            "ids": r.case_ids,
        }


def evaluate(
    pred: np.ndarray[Any, Any], data: dict[str, Any], floor: np.ndarray[Any, Any]
) -> dict[str, Any]:
    rel = relative_l2(pred, data["fields"], data["mask"])
    forces = control_volume_forces(pred, data["mask"], data["params"], GRID)
    drag_err = np.abs(forces[:, 0] / data["drag"] - 1.0)
    lift_err = np.abs(forces[:, 1] - data["lift"])
    return {
        "rel_l2": {f: summarise(rel[:, i]) for i, f in enumerate(FIELDS)},
        "rel_l2_mean_over_fields": summarise(rel.mean(axis=1)),
        "drag_rel_error_vs_fem": summarise(drag_err),
        "drag_rel_error_vs_gt_cv": summarise(np.abs(forces[:, 0] / floor[:, 0] - 1.0)),
        "lift_abs_error_vs_fem": summarise(lift_err),
        "worst_case": data["ids"][int(np.argmax(rel.mean(axis=1)))],
    }


def main() -> int:
    t0 = time.perf_counter()
    train = load("train")
    val = load("val")
    # POD-RBF model selection on the validation split only (the test split is never used
    # for choices): number of modes, by mean relative L2.
    sweep = []
    for k in POD_MODES:
        m = PODRBFBaseline(energy=1.0, max_modes=k).fit(
            train["params"], train["fields"], train["mask"]
        )
        rel = relative_l2(m.predict(val["params"], val["mask"]), val["fields"], val["mask"])
        sweep.append(
            {"modes": k, "captured_energy": m.captured_energy, "val_rel_l2_mean": float(rel.mean())}
        )
        print(
            f"POD-RBF {k:4d} modes: val mean rel L2 {sweep[-1]['val_rel_l2_mean']:.4e}", flush=True
        )
    best_modes = min(sweep, key=lambda r: r["val_rel_l2_mean"])["modes"]
    del val
    models = [
        MeanFieldBaseline(),
        NearestNeighbourBaseline(),
        PODRBFBaseline(energy=1.0, max_modes=best_modes),
    ]
    fit_times = {}
    for m in models:
        t = time.perf_counter()
        m.fit(train["params"], train["fields"], train["mask"])
        fit_times[m.name] = time.perf_counter() - t
        print(f"fitted {m.name} in {fit_times[m.name]:.1f}s", flush=True)
    pod = models[2]
    assert isinstance(pod, PODRBFBaseline)
    del train

    results: dict[str, Any] = {}
    floors: dict[str, Any] = {}
    examples: dict[str, Any] = {}
    for split in EVAL_SPLITS:
        data = load(split)
        floor = control_volume_forces(data["fields"], data["mask"], data["params"], GRID)
        floors[split] = summarise(np.abs(floor[:, 0] / data["drag"] - 1.0))
        results[split] = {}
        for m in models:
            t = time.perf_counter()
            pred = m.predict(data["params"], data["mask"])
            predict_ms = 1000 * (time.perf_counter() - t) / len(pred)
            results[split][m.name] = {
                **evaluate(pred, data, floor),
                "predict_ms_per_case": predict_ms,
            }
            print(
                f"{split:13s} {m.name:18s} rel_l2 median "
                f"{results[split][m.name]['rel_l2_mean_over_fields']['median']:.3e}",
                flush=True,
            )
            if split == "test":
                examples[m.name] = pred[0]
        if split == "test":
            examples["truth"], examples["mask"] = data["fields"][0], data["mask"][0]
            examples["id"], examples["params"] = data["ids"][0], data["params"][0]

    OUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset": "steady-v1",
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "environment": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "system": f"{platform.system()} {platform.release()}",
        },
        "grid": GRID_KEY,
        "control_volume_box": PRIMARY_BOX,
        "fit_time_s": fit_times,
        "pod": {
            "modes": pod.n_modes,
            "captured_energy": pod.captured_energy,
            "kernel": pod.kernel,
            "selection_on_val": sweep,
        },
        "ground_truth_cv_drag_floor": floors,
        "results": results,
        "wall_time_s": time.perf_counter() - t0,
    }
    (OUT / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    figure(examples, [m.name for m in models])
    readme(summary, [m.name for m in models])
    print(f"wrote {OUT}")
    return 0


def figure(ex: dict[str, Any], names: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    extent = (0.0, 2.2, 0.0, 0.41)
    solid = ex["mask"] == 0
    rows = ["truth", *names]
    fig, axes = plt.subplots(len(rows), 2, figsize=(13, 1.9 * len(rows)), constrained_layout=True)
    u_true = ex["truth"][0]
    lim_u = float(np.max(np.abs(u_true)))
    for r, name in enumerate(rows):
        u = ex[name][0]
        im = axes[r, 0].imshow(np.ma.masked_where(solid, u), origin="lower", extent=extent,
                               cmap="RdBu_r", vmin=-lim_u, vmax=lim_u)  # fmt: skip
        axes[r, 0].set_title(f"{name}: u / Ū", fontsize=9)
        fig.colorbar(im, ax=axes[r, 0], shrink=0.8)
        if name == "truth":
            axes[r, 1].axis("off")
            continue
        err = np.ma.masked_where(solid, np.abs(u - u_true))
        im = axes[r, 1].imshow(err, origin="lower", extent=extent, cmap="magma", vmin=0, vmax=0.5)
        axes[r, 1].set_title(f"{name}: |error| in u / Ū", fontsize=9)
        fig.colorbar(im, ax=axes[r, 1], shrink=0.8)
    re, d, cx, cy = ex["params"]
    fig.suptitle(f"{ex['id']}: Re = {re:.1f}, D = {d:.3f} m, centre ({cx:.3f}, {cy:.3f}) m")
    fig.savefig(OUT / "error_maps.png", dpi=100)
    plt.close(fig)


def readme(s: dict[str, Any], names: list[str]) -> None:
    lines = [
        "# Non-neural baselines on steady-v1",
        "",
        "Generated by `scripts/evaluate_baselines.py`; do not edit by hand.",
        "",
        f"- Generated: {s['generated_utc']} (git `{s['git_sha']}`)",
        f"- Fitted on the 1000 training cases; fields on the {s['grid']} grid; errors over "
        "fluid cells of the physical non-dimensional fields (u/Ū, v/Ū, p/ρŪ²).",
        f"- POD-RBF: {s['pod']['modes']} modes ({s['pod']['captured_energy']:.5f} of the "
        f"training variance), {s['pod']['kernel']} RBF in (log Re, D, cx, cy) scaled to [0, 1]. "
        "The mode count was chosen on the validation split (mean relative L2): "
        + ", ".join(
            f"{r['modes']} → {r['val_rel_l2_mean']:.4f}" for r in s["pod"]["selection_on_val"]
        )
        + ". Accuracy plateaus beyond ~64 modes: the RBF interpolation of the coefficients, "
        "not the basis, limits it.",
        "- Forces: control-volume method on the predicted fields, box (up, down, half-height) "
        f"= {tuple(s['control_volume_box'])} D, compared with the FEM reference.",
        "",
        "## Relative L2 error (median over cases; mean of u, v, p in brackets)",
        "",
        "| Split | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for split, res in s["results"].items():
        cells = []
        for n in names:
            r = res[n]
            cells.append(
                f"{r['rel_l2_mean_over_fields']['median']:.2e} "
                f"(u {r['rel_l2']['u']['median']:.1e}, v {r['rel_l2']['v']['median']:.1e}, "
                f"p {r['rel_l2']['p']['median']:.1e})"
            )
        lines.append(f"| {split} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Tail of the distribution (mean over fields): p90 / max",
        "",
        "| Split | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for split, res in s["results"].items():
        tails = [res[n]["rel_l2_mean_over_fields"] for n in names]
        cells = [f"{t['p90']:.2e} / {t['max']:.2e}" for t in tails]
        lines.append(f"| {split} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Drag from predicted fields",
        "",
        "Relative C_D error against the FEM reference: median / p90 / max. The last column is "
        "the floor: the same control-volume method on the ground-truth fields.",
        "",
        "| Split | " + " | ".join(names) + " | Ground-truth floor |",
        "|---|" + "---|" * (len(names) + 1),
    ]
    for split, res in s["results"].items():
        cells = []
        for n in names:
            d = res[n]["drag_rel_error_vs_fem"]
            cells.append(f"{d['median']:.1e} / {d['p90']:.1e} / {d['max']:.1e}")
        f = s["ground_truth_cv_drag_floor"][split]
        lines.append(
            f"| {split} | "
            + " | ".join(cells)
            + f" | {f['median']:.1e} / {f['p90']:.1e} / {f['max']:.1e} |"
        )
    lines += [
        "",
        "Absolute C_L error against FEM (median / max):",
        "",
        "| Split | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for split, res in s["results"].items():
        lifts = [res[n]["lift_abs_error_vs_fem"] for n in names]
        cells = [f"{t['median']:.1e} / {t['max']:.1e}" for t in lifts]
        lines.append(f"| {split} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Cost: fit "
        + ", ".join(f"{n} {s['fit_time_s'][n]:.1f} s" for n in names)
        + "; prediction "
        + ", ".join(f"{n} {s['results']['test'][n]['predict_ms_per_case']:.1f} ms" for n in names)
        + " per case (CPU).",
        "",
        "![Error maps](error_maps.png)",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
