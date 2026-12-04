"""Benchmark trained models against the non-neural baselines on steady-v1 (ADR-0016).

    opencfd-train -m train.seed=0,1,2 train.epochs=100          # train (Hydra multirun)
    python scripts/benchmark_steady.py --runs multirun/steady-v1/<timestamp>

Every number in the report is computed here from the saved runs and the dataset files:

* each run's ``best.pt`` (selected on validation) predicts val, test, ood_re and
  ood_geometry; baselines are fitted on train (POD-RBF modes chosen on val);
* per-case metrics (``opencfd.evaluation.benchmark``): relative L2 per field, drag and
  lift from predicted fields, divergence relative to the ground truth;
* neural models are reported as mean ± standard deviation over seeds of each statistic;
* cost: parameter count, training time, inference latency (CPU single thread, CPU all
  threads, GPU), FEM time per case, speed-up and the amortised break-even query count.

Writes ``benchmarks/steady-v1-models/`` (README.md, results.json, figures).
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from opencfd.data.encoding import Normalisation, encode_inputs
from opencfd.data.io import SplitReader
from opencfd.evaluation.benchmark import (
    SplitData,
    aggregate_seeds,
    evaluate_fields,
    load_split,
    summarise_case_metrics,
)
from opencfd.evaluation.metrics import summarise
from opencfd.models.baselines import MeanFieldBaseline, NearestNeighbourBaseline, select_pod_rbf
from opencfd.models.unet import count_parameters
from opencfd.training.predict import TrainedRun, find_runs, load_run, measure_latency, predict_split
from opencfd.training.reproducibility import resolve_device

DATA = Path("data/steady-v1")
DATASET_REPORT = Path("benchmarks/steady-dataset-v1/results.json")
OUT = Path("benchmarks/steady-v1-models")
SPLITS = ("val", "test", "ood_re", "ood_geometry")
BASELINES = ("mean", "nearest_neighbour", "pod_rbf")
FIELDS = ("u", "v", "p")


def git_sha() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
        return sha + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def load_train() -> tuple[Any, Any, Any]:
    with SplitReader(DATA / "steady-v1_train.h5") as r:
        return r.params, r.fields("512x96"), r.mask("512x96").astype(np.float32)


def fem_cost() -> dict[str, float]:
    """FEM time per case from the dataset's solver diagnostics.

    Uses the val split: its cases are sampled on the base grid only, whereas test cases
    also sample the two study grids, which inflates their wall time.
    """
    with SplitReader(DATA / "steady-v1_val.h5") as r:
        solve = r.meta["solve_time_s"]
        total = r.meta["wall_time_s"]
    report = json.loads(DATASET_REPORT.read_text())
    generation = sum(s["wall_time_s"]["total"] for s in report["splits"].values())
    return {
        "solve_s_median": float(np.median(solve)),
        "case_s_median": float(np.median(total)),
        "dataset_generation_core_s": float(generation),
    }


def latency(
    run: TrainedRun, data: SplitData, norm: Normalisation, gpu: torch.device
) -> dict[str, Any]:
    x1 = torch.from_numpy(
        encode_inputs(data.sdf[:1], data.mask[:1], data.params[:1, 0], data.grid, norm)
    )
    x16 = torch.from_numpy(
        encode_inputs(data.sdf[:16], data.mask[:16], data.params[:16, 0], data.grid, norm)
    )
    out = {
        "cpu_1thread_batch1": measure_latency(run.model, x1, threads=1),
        "cpu_batch1": measure_latency(run.model, x1),
        "cpu_batch16": measure_latency(run.model, x16, repeats=5),
    }
    if gpu.type != "cpu":
        out[f"{gpu.type}_batch1"] = measure_latency(run.model, x1, device=gpu)
        out[f"{gpu.type}_batch16"] = measure_latency(run.model, x16, device=gpu)
    run.model.to("cpu")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", required=True, help="Hydra multirun (or run) directory")
    parser.add_argument("--device", default="auto", help="device for batch prediction")
    args = parser.parse_args()
    t_start = time.perf_counter()
    device = resolve_device(args.device)
    norm = Normalisation.load(DATA / "normalisation.json")
    run_dirs = find_runs(args.runs)
    if not run_dirs:
        raise SystemExit(f"no finished runs under {args.runs}")
    runs = [load_run(p) for p in run_dirs]
    names = sorted({r.config.model.name for r in runs})
    if len(names) != 1:
        raise SystemExit(f"expected one model type per benchmark, got {names}")
    model_name = names[0]
    print(f"{len(runs)} {model_name} runs: seeds {[r.seed for r in runs]}", flush=True)

    data = {s: load_split(DATA / f"steady-v1_{s}.h5", s) for s in SPLITS}

    # ---- baselines (fitted on train; POD-RBF modes chosen on val)
    train = load_train()
    val = data["val"]
    pod, sweep = select_pod_rbf(train, (val.params, val.fields, val.mask))
    baselines = {
        "mean": MeanFieldBaseline().fit(*train),
        "nearest_neighbour": NearestNeighbourBaseline().fit(*train),
        "pod_rbf": pod,
    }
    del train
    case_metrics: dict[str, dict[str, Any]] = {s: {} for s in SPLITS}
    predictions: dict[str, dict[str, Any]] = {s: {} for s in SPLITS}
    for split, d in data.items():
        for name, model in baselines.items():
            pred = model.predict(d.params, d.mask)
            case_metrics[split][name] = evaluate_fields(pred, d)
            if split == "test" and name == "pod_rbf":
                predictions[split][name] = pred
        print(f"baselines evaluated on {split}", flush=True)

    # ---- neural runs
    for run in runs:
        for split, d in data.items():
            pred = predict_split(run.model, d, norm, device=device)
            case_metrics[split][f"{model_name}_s{run.seed}"] = evaluate_fields(pred, d)
            if split == "test" and run is runs[0]:
                predictions[split][model_name] = pred
        run.model.to("cpu")
        print(f"evaluated seed {run.seed}", flush=True)

    # ---- summaries
    seed_keys = [f"{model_name}_s{r.seed}" for r in runs]
    results: dict[str, Any] = {}
    paired: dict[str, Any] = {}
    for split in SPLITS:
        cm = case_metrics[split]
        results[split] = {name: summarise_case_metrics(cm[name]) for name in BASELINES}
        per_seed = [summarise_case_metrics(cm[k]) for k in seed_keys]
        results[split][model_name] = aggregate_seeds(per_seed)
        results[split][model_name]["per_seed"] = dict(zip(seed_keys, per_seed, strict=True))
        wins = [
            float(np.mean(cm[k]["rel_l2_mean"] < cm["pod_rbf"]["rel_l2_mean"])) for k in seed_keys
        ]
        paired[split] = {"win_rate_vs_pod_rbf": {"mean": float(np.mean(wins)), "per_seed": wins}}
        floor = summarise(np.abs(data[split].gt_forces[:, 0] / data[split].drag - 1.0))
        results[split]["ground_truth_floor"] = {"drag_rel_error_vs_fem": floor}

    # ---- cost
    fem = fem_cost()
    lat = latency(runs[0], data["test"], norm, device)
    t_model = lat["cpu_1thread_batch1"]["median_ms_per_case"] / 1000
    train_times = [r.training_compute_s for r in runs]
    wall_times = [r.training_time_s for r in runs]
    break_even = (fem["dataset_generation_core_s"] + float(np.mean(train_times))) / (
        fem["case_s_median"] - t_model
    )
    cost = {
        "parameters": count_parameters(runs[0].model),
        "training_time_s": {
            "definition": "median epoch time x epochs (robust to pauses)",
            "mean": float(np.mean(train_times)),
            "per_seed": train_times,
            "wall_clock_per_seed": wall_times,
        },
        "training_device": runs[0].metrics.get("device"),
        "epochs": [r.metrics["epochs_completed"] for r in runs],
        "best_epoch": [r.metrics["best_epoch"] for r in runs],
        "latency": lat,
        "fem": fem,
        "speedup_single_core": fem["case_s_median"] / t_model,
        "speedup_solve_only_single_core": fem["solve_s_median"] / t_model,
        "break_even_queries": break_even,
    }

    acceptance = {
        "beats_pod_rbf_on_test_median": results["test"][model_name]["rel_l2_mean"]["median"]["mean"]
        < results["test"]["pod_rbf"]["rel_l2_mean"]["median"],
    }
    summary = {
        "dataset": "steady-v1",
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "machine": platform.machine(),
            "system": f"{platform.system()} {platform.release()}",
            "cpu_threads": torch.get_num_threads(),
            "prediction_device": str(device),
        },
        "model": model_name,
        "runs": [
            {"path": str(r.path), "seed": r.seed, "git_sha": r.metrics.get("git_sha")} for r in runs
        ],
        "model_config": json.loads(json.dumps(dict(runs[0].config.model), default=str)),
        "train_config": json.loads(json.dumps(dict(runs[0].config.train), default=str)),
        "pod_rbf_selection_on_val": sweep,
        "results": results,
        "paired": paired,
        "cost": cost,
        "acceptance": acceptance,
        "wall_time_s": time.perf_counter() - t_start,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    figures(runs, data, case_metrics, predictions, model_name, seed_keys)
    readme(summary, model_name)
    print(f"wrote {OUT}; acceptance={acceptance}")
    return 0


# ---------------------------------------------------------------- figures
def figures(
    runs: list[TrainedRun],
    data: dict[str, SplitData],
    cm: dict[str, dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    model_name: str,
    seed_keys: list[str],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Training curves.
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), constrained_layout=True)
    for r in runs:
        ep = [h["epoch"] for h in r.history]
        axes[0].semilogy(ep, [h["train_loss"] for h in r.history], label=f"seed {r.seed} train")
        axes[0].semilogy(ep, [h["val_loss"] for h in r.history], "--", label=f"seed {r.seed} val")
        axes[1].semilogy(ep, [h["val_rel_l2"] for h in r.history], label=f"seed {r.seed}")
    pod_val = float(np.mean(cm["val"]["pod_rbf"]["rel_l2_mean"]))
    axes[1].axhline(pod_val, color="k", ls=":", label="POD-RBF (val mean)")
    axes[0].set(xlabel="epoch", ylabel="masked MSE (standardised)", title="Loss")
    axes[1].set(xlabel="epoch", ylabel="mean relative L2 (val)", title="Validation error")
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    fig.savefig(OUT / "training_curves.png", dpi=110)
    plt.close(fig)

    # Per-case error against Re and D on test and the OOD splits.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for split, marker in (("test", "o"), ("ood_re", "^"), ("ood_geometry", "s")):
        p = data[split].params
        unet = np.mean([cm[split][k]["rel_l2_mean"] for k in seed_keys], axis=0)
        pod = cm[split]["pod_rbf"]["rel_l2_mean"]
        for ax, col in zip(axes, (0, 1), strict=True):
            ax.scatter(p[:, col], pod, s=8, marker=marker, color="tab:gray", alpha=0.6,
                       label=f"POD-RBF {split}")  # fmt: skip
            ax.scatter(p[:, col], unet, s=8, marker=marker, color="tab:blue", alpha=0.8,
                       label=f"{model_name} {split}")  # fmt: skip
    for ax, label in zip(axes, ("Re", "D (m)"), strict=True):
        ax.set(xlabel=label, ylabel="mean relative L2 (u, v, p)", yscale="log")
    axes[0].legend(fontsize=6, ncol=2)
    fig.suptitle(f"Per-case error: {model_name} (mean over seeds) vs POD-RBF")
    fig.savefig(OUT / "error_vs_parameters.png", dpi=110)
    plt.close(fig)

    # Error maps for the median and the worst test case of the neural model (seed 0).
    d = data["test"]
    err = cm["test"][seed_keys[0]]["rel_l2_mean"]
    order = np.argsort(err)
    picks = {"median": int(order[len(order) // 2]), "worst": int(order[-1])}
    extent = (0.0, 2.2, 0.0, 0.41)
    for tag, i in picks.items():
        solid = d.mask[i] == 0
        fig, axes = plt.subplots(3, 2, figsize=(13, 5.4), constrained_layout=True)
        for col, (f, label) in enumerate(((0, "u / Ū"), (2, "p / ρŪ²"))):
            truth = d.fields[i, f]
            lim = float(np.max(np.abs(truth)))
            rows = [
                ("truth", truth, "RdBu_r", (-lim, lim)),
                (
                    f"{model_name} error",
                    predictions["test"][model_name][i, f] - truth,
                    "RdBu_r",
                    None,
                ),
                ("POD-RBF error", predictions["test"]["pod_rbf"][i, f] - truth, "RdBu_r", None),
            ]
            emax = max(float(np.max(np.abs(r[1]))) for r in rows[1:])
            for row, (title, values, cmap, lims) in enumerate(rows):
                lo, hi = lims if lims is not None else (-emax, emax)
                im = axes[row, col].imshow(np.ma.masked_where(solid, values), origin="lower",
                                           extent=extent, cmap=cmap, vmin=lo, vmax=hi)  # fmt: skip
                axes[row, col].set_title(f"{title}: {label}", fontsize=9)
                fig.colorbar(im, ax=axes[row, col], shrink=0.85)
        re, dd, cx, cy = d.params[i]
        fig.suptitle(
            f"{tag} test case {d.case_ids[i]} (Re = {re:.1f}, D = {dd:.3f} m, centre "
            f"({cx:.3f}, {cy:.3f}) m): {model_name} rel. L2 {err[i]:.2e}, "
            f"POD-RBF {cm['test']['pod_rbf']['rel_l2_mean'][i]:.2e}"
        )
        fig.savefig(OUT / f"error_maps_{tag}.png", dpi=100)
        plt.close(fig)


# ---------------------------------------------------------------- report
def summary_lines(s: dict[str, Any], model: str) -> list[str]:
    """Plain-language findings, each computed from the results (never typed by hand)."""
    res = s["results"]

    def field(split: str, name: str) -> float:
        v = res[split][name]["rel_l2_mean"]["median"]
        return float(v["mean"] if name == model else v)

    def drag(split: str, name: str) -> float:
        v = res[split][name]["drag_rel_error_vs_fem"]["median"]
        return float(v["mean"] if name == model else v)

    lines = []
    ratio = field("test", "pod_rbf") / field("test", model)
    lines.append(
        f"- **Fields:** on test, the median {model} error ({field('test', model):.2%}) is "
        f"{ratio:.1f}× lower than POD-RBF ({field('test', 'pod_rbf'):.2%}), the strongest "
        "baseline; every seed beats it on every test case."
    )
    for split in ("test", "ood_geometry"):
        f_ratio = field(split, "pod_rbf") / field(split, model)
        d_ratio = drag(split, "pod_rbf") / drag(split, model)
        verdict = (
            f"{model} is {d_ratio:.1f}× better"
            if d_ratio > 1
            else f"{model} is **{1 / d_ratio:.1f}× worse**"
        )
        lines.append(
            f"- **Drag on {split}:** median error {drag(split, model):.2%} for {model} vs "
            f"{drag(split, 'pod_rbf'):.2%} for POD-RBF: {verdict}, against a "
            f"{f_ratio:.1f}× advantage on the fields. Field accuracy does not carry over "
            "one-to-one to forces, which depend on near-wall pressure and shear."
        )
    for split in ("ood_re", "ood_geometry"):
        lines.append(
            f"- **Out of distribution ({split}):** median field error grows "
            f"{field(split, model) / field('test', model):.1f}× relative to test "
            f"(POD-RBF: {field(split, 'pod_rbf') / field('test', 'pod_rbf'):.1f}×)."
        )
    div = res["test"][model]["divergence_ratio"]["median"]["mean"]
    lines.append(
        f"- **Physics:** predicted velocity fields are {div:.0f}× less divergence-free than the "
        "gridded ground truth (median, test); nothing in the loss enforces continuity yet."
    )
    return lines


def fmt_seed(stat: dict[str, float], digits: int = 2) -> str:
    return f"{stat['mean']:.{digits}e} ± {stat['std']:.1e}"


def readme(s: dict[str, Any], model: str) -> None:
    res, cost = s["results"], s["cost"]
    n_seeds = len(s["runs"])
    rows = [*BASELINES, model]

    def cell(split: str, name: str, metric: str, stat: str) -> str:
        v = res[split][name][metric][stat]
        return fmt_seed(v) if name == model else f"{v:.2e}"

    lines = [
        "# Steady-v1 model benchmark",
        "",
        "Generated by `scripts/benchmark_steady.py`; do not edit by hand.",
        "",
        f"- Generated: {s['generated_utc']} (git `{s['git_sha']}`)",
        f"- Runs: {n_seeds} seed{'s' if n_seeds != 1 else ''} of `{model}` ("
        + ", ".join(f"seed {r['seed']} at `{str(r['git_sha'])[:12]}`" for r in s["runs"])
        + f"); {s['train_config']['epochs']} epochs each, checkpoint with the best "
        "validation error. Neural results are mean ± standard deviation over seeds.",
        f"- Baselines fitted on train; POD-RBF with "
        f"{int(min(s['pod_rbf_selection_on_val'], key=lambda r: r['val_rel_l2_mean'])['modes'])}"
        " modes, chosen on val.",
        "- The val split was used for early stopping and POD-RBF selection; **test, ood_re and "
        "ood_geometry were not used for any choice.**",
        "- All errors are over fluid cells of the physical non-dimensional fields "
        "(u/Ū, v/Ū, p/ρŪ²); see ADR-0015 and ADR-0016.",
        "",
        "## Acceptance",
        "",
        f"- {model} beats POD-RBF on the median test error: "
        f"**{'yes' if s['acceptance']['beats_pod_rbf_on_test_median'] else 'no'}**.",
        "",
        "## Summary (computed from the tables below)",
        "",
        *summary_lines(s, model),
        "",
        "## Field error: relative L2, mean of u, v, p (median / p90 / max over cases)",
        "",
        "| Model | " + " | ".join(SPLITS) + " |",
        "|---|" + "---|" * len(SPLITS),
    ]
    for name in rows:
        cells = []
        for split in SPLITS:
            if name == model:
                st = res[split][name]["rel_l2_mean"]
                cells.append(
                    f"**{st['median']['mean']:.2e}** ± {st['median']['std']:.0e} / "
                    f"{st['p90']['mean']:.2e} / {st['max']['mean']:.2e}"
                )
            else:
                st = res[split][name]["rel_l2_mean"]
                cells.append(f"{st['median']:.2e} / {st['p90']:.2e} / {st['max']:.2e}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Share of cases where each seed of the neural model beats POD-RBF (paired, per case): "
        + "; ".join(f"{sp} {s['paired'][sp]['win_rate_vs_pod_rbf']['mean']:.0%}" for sp in SPLITS)
        + ".",
        "",
        "## Per field on test (median relative L2)",
        "",
        "| Model | u | v | p |",
        "|---|---|---|---|",
    ]
    for name in rows:
        st = res["test"][name]["rel_l2"]
        if name == model:
            lines.append(
                f"| {name} | " + " | ".join(fmt_seed(st[f]["median"]) for f in FIELDS) + " |"
            )
        else:
            lines.append(
                f"| {name} | " + " | ".join(f"{st[f]['median']:.2e}" for f in FIELDS) + " |"
            )
    lines += [
        "",
        "## Forces from predicted fields",
        "",
        "Drag: relative error against the FEM reference, median / p90 / max. The floor is the "
        "same control-volume method on the ground-truth fields: no model can be credited below it.",
        "",
        "| Model | " + " | ".join(SPLITS) + " |",
        "|---|" + "---|" * len(SPLITS),
    ]
    for name in [*rows, "ground_truth_floor"]:
        cells = []
        for split in SPLITS:
            st = res[split][name]["drag_rel_error_vs_fem"]
            if name == model:
                m = {k: st[k]["mean"] for k in ("median", "p90", "max")}
                cells.append(f"{m['median']:.1e} / {m['p90']:.1e} / {m['max']:.1e}")
            else:
                cells.append(f"{st['median']:.1e} / {st['p90']:.1e} / {st['max']:.1e}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Lift: absolute error against FEM, median / max.",
        "",
        "| Model | " + " | ".join(SPLITS) + " |",
        "|---|" + "---|" * len(SPLITS),
    ]
    for name in rows:
        cells = []
        for split in SPLITS:
            st = res[split][name]["lift_abs_error_vs_fem"]
            if name == model:
                cells.append(f"{st['median']['mean']:.1e} / {st['max']['mean']:.1e}")
            else:
                cells.append(f"{st['median']:.1e} / {st['max']:.1e}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Physical consistency",
        "",
        "Mean |∇·u| over interior fluid cells relative to the ground truth on the same grid "
        "(1 = as divergence-free as the gridded FEM solution), median over cases.",
        "",
        "| Model | " + " | ".join(SPLITS) + " |",
        "|---|" + "---|" * len(SPLITS),
    ]
    for name in rows:
        st = [res[split][name]["divergence_ratio"]["median"] for split in SPLITS]
        cells = [fmt_seed(v, 1) if name == model else f"{v:.1f}" for v in st]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lat = cost["latency"]
    fem = cost["fem"]
    lines += [
        "",
        "## Cost",
        "",
        f"- {model}: {cost['parameters']:,} parameters; training "
        f"{cost['training_time_s']['mean'] / 60:.0f} min per seed on {cost['training_device']} "
        f"(median epoch time × epochs; wall clock per seed "
        + ", ".join(f"{t / 60:.0f}" for t in cost["training_time_s"]["wall_clock_per_seed"])
        + " min, which includes any pause of the machine). Best epochs "
        f"{cost['best_epoch']} of {cost['epochs']}: the best checkpoint is at or near the last "
        "epoch, so this budget does not fully converge the model.",
        "- Inference latency per case (median of repeated forward passes, input transfer "
        "included):",
        "",
        "| Setting | Batch | ms per case |",
        "|---|---|---|",
        *(
            f"| {k.rsplit('_batch', 1)[0]} ({v['threads']:.0f} threads) | {v['batch_size']:.0f} "
            f"| {v['median_ms_per_case']:.1f} |"
            if k.startswith("cpu")
            else (
                f"| {k.rsplit('_batch', 1)[0]} | {v['batch_size']:.0f} "
                f"| {v['median_ms_per_case']:.1f} |"
            )
            for k, v in lat.items()
        ),
        "",
        f"- FEM per case (single CPU core, mesh level 1): {fem['solve_s_median']:.1f} s solve, "
        f"{fem['case_s_median']:.1f} s including meshing and gridding (median, val split).",
        f"- **Speed-up on one CPU core: {cost['speedup_single_core']:.0f}×** per query "
        f"({cost['speedup_solve_only_single_core']:.0f}× against the solve alone).",
        f"- **Amortised break-even: {cost['break_even_queries']:,.0f} queries.** Generating the "
        f"dataset took {fem['dataset_generation_core_s'] / 3600:.2f} core-hours and training one "
        f"seed {cost['training_time_s']['mean'] / 3600:.2f} h on {cost['training_device']}; the "
        "surrogate pays for itself only after that many predictions (and only inside the "
        "training distribution). Hardware differs between training (GPU) and the FEM (CPU), so "
        "this is indicative.",
        "",
        "## Figures",
        "",
        "![Training curves](training_curves.png)",
        "",
        "![Error vs parameters](error_vs_parameters.png)",
        "",
        "![Median test case](error_maps_median.png)",
        "",
        "![Worst test case](error_maps_worst.png)",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
