"""``opencfd-train``: train a model on a dataset from one Hydra command.

    opencfd-train                                   # U-Net on steady-v1, default schedule
    opencfd-train model=fno                         # Fourier Neural Operator
    opencfd-train train.epochs=50 train.seed=1      # overrides
    opencfd-train train=smoke data.limit_train=64   # quick end-to-end check
    opencfd-train -m train.seed=0,1,2               # three seeds (multirun)
    opencfd-train +resume=outputs/.../checkpoints/last.pt

Each run writes its resolved config, checkpoints and a ``metrics.json`` summary to the
Hydra run directory, and logs parameters, per-epoch metrics and artefacts to MLflow.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from opencfd.data.encoding import Normalisation
from opencfd.data.torch_dataset import SteadyFieldDataset
from opencfd.models.fno import FNO, FNOConfig
from opencfd.models.unet import UNet, UNetConfig, count_parameters
from opencfd.training.tracking import MLflowTracker, NullTracker, Tracker, flatten
from opencfd.training.trainer import TrainConfig, Trainer


def build_model(cfg: DictConfig) -> torch.nn.Module:
    container = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(container, dict):
        raise TypeError("model config must be a mapping")
    params: dict[str, Any] = {str(k): v for k, v in container.items() if k != "name"}
    if cfg.name == "unet":
        return UNet(UNetConfig(**params))
    if cfg.name == "fno":
        return FNO(FNOConfig(**params))
    raise ValueError(f"unknown model {cfg.name!r}")


def git_sha() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
        return sha + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(cfg: DictConfig, out_dir: Path) -> dict[str, Any]:
    root = Path(cfg.data.root)
    norm = Normalisation.load(root / "normalisation.json")
    name = cfg.data.name

    def dataset(split: str, limit: int | None) -> SteadyFieldDataset:
        return SteadyFieldDataset(
            root / f"{name}_{split}.h5",
            norm,
            grid=cfg.data.grid,
            limit=limit,
            preload=cfg.data.preload,
        )

    train_ds = dataset(cfg.data.train_split, cfg.data.limit_train)
    val_ds = dataset(cfg.data.val_split, cfg.data.limit_val)
    model = build_model(cfg.model)
    train_cfg = TrainConfig(**OmegaConf.to_container(cfg.train))  # type: ignore[arg-type]

    tracker: Tracker = NullTracker()
    if cfg.tracking.enabled:
        tracker = MLflowTracker(
            cfg.tracking.experiment,
            tracking_uri=cfg.tracking.uri,
            run_name=cfg.run_name,
            tags={"git_sha": git_sha(), "model": cfg.model.name},
        )
    status = "FAILED"
    try:
        tracker.log_params(
            {
                **flatten(OmegaConf.to_container(cfg.data), "data."),  # type: ignore[arg-type]
                **flatten(OmegaConf.to_container(cfg.model), "model."),  # type: ignore[arg-type]
                "model.parameters": count_parameters(model),
                "git_sha": git_sha(),
            }
        )
        trainer = Trainer(
            model,
            train_ds,
            val_ds,
            train_cfg,
            field_mean=norm.fields.mean,
            field_std=norm.fields.std,
            out_dir=out_dir / "checkpoints",
            tracker=tracker,
        )
        print(
            f"{cfg.model.name}: {count_parameters(model):,} parameters on {trainer.device}; "
            f"{len(train_ds)} train / {len(val_ds)} val cases",
            flush=True,
        )
        state = trainer.fit(resume_from=cfg.get("resume"))
        summary = {
            "run_name": cfg.run_name,
            "git_sha": git_sha(),
            "parameters": count_parameters(model),
            "device": str(trainer.device),
            "epochs_completed": state.epoch,
            "best_epoch": state.best_epoch,
            "best_val_rel_l2": state.best_score,
            "final": state.history[-1] if state.history else None,
        }
        (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
        tracker.log_metrics({"best_val_rel_l2": state.best_score}, step=state.epoch)
        tracker.log_artifact(out_dir / "metrics.json")
        tracker.log_artifact(out_dir / ".hydra" / "config.yaml")
        status = "FINISHED"
        return summary
    finally:
        tracker.close(status)
        train_ds.close()
        val_ds.close()


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> float:
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    summary = run(cfg, out_dir)
    return float(summary["best_val_rel_l2"])


if __name__ == "__main__":
    main()
