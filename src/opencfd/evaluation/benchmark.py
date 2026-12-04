"""Per-case evaluation of predicted fields on a dataset split (plan §7, ADR-0016).

Every model, neural or not, is scored by :func:`evaluate_fields` on the same arrays with
the same definitions, so a benchmark table never compares different metrics:

* **field accuracy**: relative L2 error per field over fluid cells, on physical
  non-dimensional fields;
* **engineering quantities**: drag and lift from the predicted fields by the
  control-volume method, against the FEM reference and against the same method on the
  ground-truth fields (the post-processing floor);
* **physical consistency**: mean |∇·u| over interior fluid cells, relative to the same
  quantity for the gridded ground truth (which is not exactly zero on the grid, so the
  ratio, not the raw value, is meaningful; 1 = as divergence-free as the truth).

Per-case arrays are kept (not only summaries) so seeds can be aggregated and models
compared case by case.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from opencfd.data.io import SplitReader
from opencfd.evaluation.forces import control_volume_forces
from opencfd.evaluation.metrics import relative_l2, summarise
from opencfd.geometry import DFG_CHANNEL, CartesianGrid
from opencfd.physics.derived import divergence

Array = np.ndarray[Any, Any]
FIELDS = ("u", "v", "p")


@dataclass
class SplitData:
    """One split held in memory: parameters, ground truth and FEM reference forces."""

    name: str
    params: Array
    fields: Array
    mask: Array
    sdf: Array
    drag: Array
    lift: Array
    case_ids: list[str]
    grid: CartesianGrid
    gt_forces: Array = field(init=False)
    gt_divergence: Array = field(init=False)

    def __post_init__(self) -> None:
        self.gt_forces = control_volume_forces(self.fields, self.mask, self.params, self.grid)
        self.gt_divergence = mean_abs_divergence(self.fields, self.mask, self.grid)

    def __len__(self) -> int:
        return len(self.case_ids)


def load_split(path: str | Path, name: str, grid_key: str = "512x96") -> SplitData:
    nx, ny = (int(v) for v in grid_key.split("x"))
    with SplitReader(path) as r:
        return SplitData(
            name=name,
            params=r.params,
            fields=r.fields(grid_key),
            mask=r.mask(grid_key).astype(np.float32),
            sdf=r.sdf(grid_key),
            drag=r.targets["drag"],
            lift=r.targets["lift"],
            case_ids=r.case_ids,
            grid=CartesianGrid(DFG_CHANNEL, nx, ny),
        )


def interior_mask(mask: Array, margin: int = 2) -> Array:
    """Fluid cells at least ``margin`` cells from any solid cell and from the array edges.

    Finite differences across the staircase wall or the array boundary are not
    meaningful, so residual metrics use only these cells.
    """
    fluid = np.asarray(mask, dtype=bool)
    keep = fluid.copy()
    for shift in range(1, margin + 1):
        for axis in (-2, -1):
            keep &= np.roll(fluid, shift, axis=axis) & np.roll(fluid, -shift, axis=axis)
    keep[..., :margin, :] = False
    keep[..., -margin:, :] = False
    keep[..., :, :margin] = False
    keep[..., :, -margin:] = False
    return keep


def mean_abs_divergence(fields: Array, mask: Array, grid: CartesianGrid) -> Array:
    """Mean ``|∂u/∂x + ∂v/∂y|`` over interior fluid cells, per case: ``(N,)`` in Ū/m."""
    out = np.empty(len(fields))
    for i in range(len(fields)):
        div = divergence(
            fields[i, 0].astype(np.float64), fields[i, 1].astype(np.float64), grid.dx, grid.dy
        )
        out[i] = float(np.mean(np.abs(div[interior_mask(mask[i])])))
    return out


def evaluate_fields(pred: Array, data: SplitData) -> dict[str, Array]:
    """Per-case metrics of predicted physical fields ``(N, 3, ny, nx)`` on ``data``."""
    if pred.shape != data.fields.shape:
        raise ValueError(f"prediction shape {pred.shape} != ground truth {data.fields.shape}")
    rel = relative_l2(pred, data.fields, data.mask)
    forces = control_volume_forces(pred, data.mask, data.params, data.grid)
    return {
        "rel_l2": rel,
        "rel_l2_mean": rel.mean(axis=1),
        "drag_rel_error_vs_fem": np.abs(forces[:, 0] / data.drag - 1.0),
        "drag_rel_error_vs_gt_cv": np.abs(forces[:, 0] / data.gt_forces[:, 0] - 1.0),
        "lift_abs_error_vs_fem": np.abs(forces[:, 1] - data.lift),
        "divergence_ratio": mean_abs_divergence(pred, data.mask, data.grid) / data.gt_divergence,
    }


def summarise_case_metrics(metrics: dict[str, Array]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, values in metrics.items():
        if key == "rel_l2":
            out[key] = {f: summarise(values[:, i]) for i, f in enumerate(FIELDS)}
        else:
            out[key] = summarise(values)
    return out


def aggregate_seeds(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean and standard deviation over seeds of every summary statistic.

    ``per_seed`` holds :func:`summarise_case_metrics` outputs; the result has the same
    nesting with ``{"mean": ..., "std": ...}`` at the leaves.
    """
    first = per_seed[0]
    out: dict[str, Any] = {}
    for key, value in first.items():
        if isinstance(value, dict) and all(isinstance(v, dict) for v in value.values()):
            out[key] = aggregate_seeds([s[key] for s in per_seed])
        elif isinstance(value, dict):
            out[key] = {
                stat: {
                    "mean": float(np.mean([s[key][stat] for s in per_seed])),
                    "std": float(np.std([s[key][stat] for s in per_seed], ddof=1))
                    if len(per_seed) > 1
                    else 0.0,
                }
                for stat in value
            }
    return out
