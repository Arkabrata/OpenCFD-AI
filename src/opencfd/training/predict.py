"""Load trained runs and predict whole splits; measure inference latency.

A *run directory* is what ``opencfd-train`` writes: ``.hydra/config.yaml`` (the resolved
config, from which the model is rebuilt), ``checkpoints/{best,last}.pt`` and
``metrics.json``. Predictions are returned as physical non-dimensional fields, zero in
the solid, so they go straight into :func:`opencfd.evaluation.benchmark.evaluate_fields`.
"""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from opencfd.data.encoding import Normalisation, decode_targets, encode_inputs
from opencfd.evaluation.benchmark import SplitData
from opencfd.training.cli import build_model

Array = np.ndarray[Any, Any]


@dataclass
class TrainedRun:
    path: Path
    config: DictConfig
    model: torch.nn.Module
    metrics: dict[str, Any]
    history: list[dict[str, float]]

    @property
    def seed(self) -> int:
        return int(self.config.train.seed)

    @property
    def training_time_s(self) -> float:
        """Wall-clock training time: the sum of epoch times, including any pauses."""
        return float(sum(r["epoch_time_s"] for r in self.history))

    @property
    def training_compute_s(self) -> float:
        """Median epoch time x epochs: robust to machine sleep or throttling mid-run."""
        return float(np.median([r["epoch_time_s"] for r in self.history]) * len(self.history))


def load_run(path: str | Path, checkpoint: str = "best.pt") -> TrainedRun:
    """Rebuild the model from the run's resolved config and load a checkpoint (CPU)."""
    path = Path(path)
    cfg = OmegaConf.load(path / ".hydra" / "config.yaml")
    assert isinstance(cfg, DictConfig)
    model = build_model(cfg.model)
    ckpt = torch.load(path / "checkpoints" / checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"])
    model.eval()
    last = torch.load(path / "checkpoints" / "last.pt", map_location="cpu", weights_only=True)
    return TrainedRun(
        path=path,
        config=cfg,
        model=model,
        metrics=json.loads((path / "metrics.json").read_text()),
        history=last["state"]["history"],
    )


def find_runs(root: str | Path) -> list[Path]:
    """Run directories under ``root`` (a Hydra multirun directory or a run directory)."""
    root = Path(root)
    return sorted(
        p.parent
        for p in root.rglob("metrics.json")
        if (p.parent / "checkpoints" / "best.pt").exists()
    )


@torch.no_grad()
def predict_split(
    model: torch.nn.Module,
    data: SplitData,
    norm: Normalisation,
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 16,
) -> Array:
    """Physical non-dimensional fields ``(N, 3, ny, nx)`` for every case of ``data``."""
    device = torch.device(device)
    model = model.to(device).eval()
    out = np.empty(data.fields.shape, dtype=np.float32)
    for start in range(0, len(data), batch_size):
        sl = slice(start, start + batch_size)
        x = encode_inputs(data.sdf[sl], data.mask[sl], data.params[sl, 0], data.grid, norm)
        m = torch.from_numpy(data.mask[sl][:, None].astype(np.float32)).to(device)
        y = model(torch.from_numpy(x).to(device), m).float().cpu().numpy()
        out[sl] = decode_targets(y, data.mask[sl], norm)
    return out


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def measure_latency(
    model: torch.nn.Module,
    example: torch.Tensor,
    *,
    device: str | torch.device = "cpu",
    warmup: int = 3,
    repeats: int = 20,
    threads: int | None = None,
) -> dict[str, float]:
    """Median and spread of the wall time of one forward pass on ``example`` (a batch).

    Includes host-to-device transfer of the input and a device synchronisation, i.e. the
    time a caller waits. ``threads`` pins the CPU thread count for the measurement.
    """
    device = torch.device(device)
    model = model.to(device).eval()
    previous = torch.get_num_threads()
    if threads is not None:
        torch.set_num_threads(threads)
    try:
        run: Callable[[], Any] = lambda: model(example.to(device))  # noqa: E731
        for _ in range(warmup):
            run()
        _sync(device)
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            run()
            _sync(device)
            times.append(time.perf_counter() - t0)
    finally:
        torch.set_num_threads(previous)
    batch = example.shape[0]
    median = statistics.median(times)
    return {
        "batch_size": float(batch),
        "median_ms": 1000 * median,
        "median_ms_per_case": 1000 * median / batch,
        "min_ms": 1000 * min(times),
        "max_ms": 1000 * max(times),
        "threads": float(threads if threads is not None else previous),
    }
