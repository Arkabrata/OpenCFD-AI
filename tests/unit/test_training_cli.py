"""Dataset, Hydra config composition and the end-to-end training command on tiny data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

import torch

pytest.importorskip("hydra")

from hydra import compose, initialize_config_module

from opencfd.data.encoding import Normalisation
from opencfd.data.io import SplitWriter
from opencfd.data.normalise import ChannelNormaliser
from opencfd.data.torch_dataset import SteadyFieldDataset
from opencfd.geometry import DFG_GEOMETRY, CartesianGrid
from opencfd.training.cli import run

GRID = CartesianGrid(DFG_GEOMETRY.channel, 64, 16)


def write_tiny_dataset(root: Path, n_train: int = 6, n_val: int = 3) -> Normalisation:
    root.mkdir(parents=True)
    xx, yy = GRID.meshgrid()
    sdf = DFG_GEOMETRY.signed_distance(xx, yy).astype(np.float32)
    mask = DFG_GEOMETRY.fluid_mask(xx, yy).astype(np.uint8)
    rng = np.random.default_rng(0)
    for split, n in (("train", n_train), ("val", n_val)):
        with SplitWriter(
            root / f"tiny_{split}.h5", n, {"64x16": (16, 64)}, {"dataset": "tiny"}
        ) as w:
            for i in range(n):
                re = 10.0 + 2 * i
                fields = np.stack([np.full_like(sdf, re / 10), 0.1 * yy, -xx]).astype(np.float32)
                w.write(
                    i, f"{split}-{i:05d}", np.array([re, 0.1, 0.2, 0.2]),
                    {"64x16": {"fields": fields * mask, "sdf": sdf, "mask": mask}},
                    {"drag": 5.0 + rng.random(), "lift": 0.0}, {"newton_iterations": 5},
                )  # fmt: skip
    norm = {
        "fields": ChannelNormaliser(("u", "v", "p"), (1.5, 0.02, -1.0), (0.4, 0.01, 0.6)).to_dict(),
        "inputs": ChannelNormaliser(("log_reynolds", "sdf"), (2.6, 0.8), (0.2, 0.6)).to_dict(),
    }
    (root / "normalisation.json").write_text(json.dumps(norm))
    return Normalisation.load(root / "normalisation.json")


def test_dataset_items(tmp_path: Path) -> None:
    norm = write_tiny_dataset(tmp_path / "d")
    for preload in (False, True):
        ds = SteadyFieldDataset(
            tmp_path / "d" / "tiny_train.h5", norm, grid="64x16", preload=preload
        )
        item = ds[2]
        assert item["inputs"].shape == (5, 16, 64)
        assert item["target"].shape == (3, 16, 64)
        assert item["mask"].shape == (1, 16, 64)
        assert torch.all(item["target"][:, item["mask"][0] == 0] == 0)
        assert len(ds) == 6
        ds.close()
    with pytest.raises(ValueError, match="no grid"):
        SteadyFieldDataset(tmp_path / "d" / "tiny_train.h5", norm, grid="512x96")


def test_default_config_composes() -> None:
    with initialize_config_module("opencfd.conf", version_base="1.3"):
        cfg = compose("config")
    assert cfg.model.name == "unet"
    assert cfg.data.grid == "512x96"
    assert cfg.train.epochs > 0


def test_one_command_training_end_to_end(tmp_path: Path) -> None:
    write_tiny_dataset(tmp_path / "data")
    with initialize_config_module("opencfd.conf", version_base="1.3"):
        cfg = compose(
            "config",
            overrides=[
                "train=smoke",
                "train.device=cpu",
                "train.epochs=2",
                f"data.root={tmp_path / 'data'}",
                "data.name=tiny",
                "data.grid=64x16",
                "model.base_channels=8",
                "model.depth=2",
                "model.groups=4",
                f"tracking.uri=sqlite:///{tmp_path / 'mlruns' / 'mlflow.db'}",
                "run_name=test",
            ],
        )
    out = tmp_path / "run"
    (out / ".hydra").mkdir(parents=True)
    (out / ".hydra" / "config.yaml").write_text("placeholder: true\n")
    summary = run(cfg, out)
    assert summary["epochs_completed"] == 2
    assert np.isfinite(summary["best_val_rel_l2"])
    assert (out / "checkpoints" / "best.pt").exists()
    assert json.loads((out / "metrics.json").read_text())["run_name"] == "test"
    assert (tmp_path / "mlruns" / "mlflow.db").exists()
