"""Hand-written training loop (plan §7): transparent, resumable, reproducible.

Features:

* AdamW with linear warm-up and cosine decay, stepped per optimiser update;
* gradient clipping and gradient accumulation;
* mixed precision on CUDA (bf16 where supported, else fp16 with loss scaling);
  CPU and MPS train in float32;
* early stopping on the validation relative L2 error;
* checkpoints after every epoch (``last.pt``) and on improvement (``best.pt``) holding
  model, optimiser, scheduler, scaler, RNG states, epoch, step, best score, patience
  counter and the loss history.

**Resume determinism.** The sample order of each epoch is a pure function of
``(seed, epoch)`` (:func:`~opencfd.training.reproducibility.epoch_permutation`), and all
other state is in the checkpoint, so on CPU a run resumed from any epoch reproduces the
uninterrupted run bit for bit (tested in ``tests/unit/test_trainer.py``).

The batches are dicts with ``inputs``, ``target`` and ``mask`` tensors, as produced by
:class:`~opencfd.data.torch_dataset.SteadyFieldDataset`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

from opencfd.training.losses import decode, masked_mse, relative_l2
from opencfd.training.reproducibility import (
    epoch_permutation,
    resolve_device,
    rng_state,
    seed_everything,
    set_rng_state,
)
from opencfd.training.tracking import NullTracker, Tracker

Batch = dict[str, torch.Tensor]


@dataclass(frozen=True, slots=True)
class TrainConfig:
    epochs: int = 100
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_epochs: float = 2.0
    min_lr_ratio: float = 0.01
    """Final learning rate of the cosine schedule, relative to ``lr``."""
    grad_clip: float | None = 1.0
    accumulation_steps: int = 1
    amp: bool = True
    """Mixed precision; only takes effect on CUDA."""
    patience: int | None = 20
    """Epochs without validation improvement before stopping; ``None`` disables."""
    min_delta: float = 0.0
    seed: int = 0
    deterministic: bool = True
    device: str = "auto"
    num_workers: int = 0

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1 or self.accumulation_steps < 1:
            raise ValueError("epochs, batch_size and accumulation_steps must be positive")


@dataclass
class TrainState:
    epoch: int = 0
    """Number of completed epochs."""
    step: int = 0
    """Number of optimiser updates."""
    best_score: float = math.inf
    best_epoch: int = -1
    bad_epochs: int = 0
    history: list[dict[str, float]] = field(default_factory=list)


class OrderedSampler(Sampler[int]):
    def __init__(self, order: Sequence[int]) -> None:
        self.order = list(order)

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self.order)

    def __len__(self) -> int:
        return len(self.order)


def cosine_with_warmup(
    warmup_steps: int, total_steps: int, min_ratio: float
) -> Callable[[int], float]:
    def factor(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return factor


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_data: Dataset[Batch],
        val_data: Dataset[Batch],
        config: TrainConfig,
        *,
        field_mean: Sequence[float],
        field_std: Sequence[float],
        out_dir: str | Path,
        tracker: Tracker | None = None,
        channel_names: Sequence[str] = ("u", "v", "p"),
    ) -> None:
        self.config = config
        self.device = resolve_device(config.device)
        seed_everything(config.seed, deterministic=config.deterministic, device=self.device)
        self.model = model.to(self.device)
        self.train_data, self.val_data = train_data, val_data
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.tracker: Tracker = tracker or NullTracker()
        self.channels = tuple(channel_names)
        self.field_mean = torch.tensor(field_mean, dtype=torch.float32, device=self.device)
        self.field_std = torch.tensor(field_std, dtype=torch.float32, device=self.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
        n_batches = math.ceil(len(train_data) / config.batch_size)  # type: ignore[arg-type]
        self.updates_per_epoch = math.ceil(n_batches / config.accumulation_steps)
        total = self.updates_per_epoch * config.epochs
        warmup = round(config.warmup_epochs * self.updates_per_epoch)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, cosine_with_warmup(warmup, total, config.min_lr_ratio)
        )
        cuda = self.device.type == "cuda"
        self.amp_dtype = (
            (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
            if cuda and config.amp
            else None
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_dtype is torch.float16)
        self.state = TrainState()

    # ------------------------------------------------------------------ checkpoints
    def save_checkpoint(self, path: str | Path) -> None:
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "scaler": self.scaler.state_dict(),
                "state": asdict(self.state),
                "config": asdict(self.config),
                "rng": rng_state(),
            },
            path,
        )

    def load_checkpoint(self, path: str | Path) -> None:
        # Load to CPU: RNG states must stay there; model and optimiser copy to the device.
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt["config"] != asdict(self.config):
            raise ValueError("checkpoint was written with a different training config")
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.scaler.load_state_dict(ckpt["scaler"])
        self.state = TrainState(**ckpt["state"])
        set_rng_state(ckpt["rng"])

    # ------------------------------------------------------------------ loops
    def _loader(self, data: Dataset[Batch], order: Sequence[int] | None) -> DataLoader[Batch]:
        n = len(data)  # type: ignore[arg-type]
        return DataLoader(
            data,
            batch_size=self.config.batch_size,
            sampler=OrderedSampler(order if order is not None else range(n)),
            num_workers=self.config.num_workers,
            persistent_workers=False,
        )

    def _to_device(self, batch: Batch) -> Batch:
        return {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

    def train_epoch(self, epoch: int) -> float:
        cfg = self.config
        self.model.train()
        order = epoch_permutation(len(self.train_data), cfg.seed, epoch)  # type: ignore[arg-type]
        loader = self._loader(self.train_data, order)
        total, count = 0.0, 0
        self.optimizer.zero_grad(set_to_none=True)
        n_batches = len(loader)
        for i, batch in enumerate(loader):
            b = self._to_device(batch)
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype or torch.float32,
                enabled=self.amp_dtype is not None,
            ):
                pred = self.model(b["inputs"], b["mask"])
            loss = masked_mse(pred.float(), b["target"], b["mask"])
            self.scaler.scale(loss / cfg.accumulation_steps).backward()  # type: ignore[no-untyped-call]
            total += float(loss.detach()) * len(b["inputs"])
            count += len(b["inputs"])
            if (i + 1) % cfg.accumulation_steps == 0 or i + 1 == n_batches:
                if cfg.grad_clip is not None:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                self.state.step += 1
        return total / max(count, 1)

    @torch.no_grad()
    def evaluate(self, data: Dataset[Batch] | None = None) -> dict[str, float]:
        """Masked MSE (standardised) and relative L2 per field (physical) on ``data``."""
        data = data if data is not None else self.val_data
        self.model.eval()
        losses, errors, count = 0.0, [], 0
        for batch in self._loader(data, None):
            b = self._to_device(batch)
            pred = self.model(b["inputs"], b["mask"]).float()
            losses += float(masked_mse(pred, b["target"], b["mask"])) * len(pred)
            count += len(pred)
            p = decode(pred, self.field_mean, self.field_std, b["mask"])
            t = decode(b["target"], self.field_mean, self.field_std, b["mask"])
            errors.append(relative_l2(p, t, b["mask"]).cpu())
        rel = torch.cat(errors).double()
        out = {"loss": losses / max(count, 1), "rel_l2": float(rel.mean())}
        for c, name in enumerate(self.channels):
            out[f"rel_l2_{name}"] = float(rel[:, c].mean())
        return out

    def fit(
        self, resume_from: str | Path | None = None, *, stop_after: int | None = None
    ) -> TrainState:
        """Train until ``config.epochs`` (or early stopping).

        ``stop_after`` ends the call once that many epochs are complete, leaving a normal
        checkpoint behind, i.e. a clean interruption; the schedule is unaffected.
        """
        cfg = self.config
        if resume_from is not None:
            self.load_checkpoint(resume_from)
        elif self.state.epoch == 0:
            self.tracker.log_params({f"train.{k}": v for k, v in asdict(cfg).items()})
        last = cfg.epochs if stop_after is None else min(cfg.epochs, stop_after)
        while self.state.epoch < last:
            epoch = self.state.epoch
            t0 = time.perf_counter()
            train_loss = self.train_epoch(epoch)
            val = self.evaluate()
            record = {
                "epoch": float(epoch),
                "train_loss": train_loss,
                **{f"val_{k}": v for k, v in val.items()},
                "lr": float(self.scheduler.get_last_lr()[0]),
                "epoch_time_s": time.perf_counter() - t0,
            }
            self.state.history.append(record)
            self.state.epoch = epoch + 1
            improved = val["rel_l2"] < self.state.best_score - cfg.min_delta
            if improved:
                self.state.best_score, self.state.best_epoch = val["rel_l2"], epoch
                self.state.bad_epochs = 0
            else:
                self.state.bad_epochs += 1
            self.save_checkpoint(self.out_dir / "last.pt")
            if improved:
                self.save_checkpoint(self.out_dir / "best.pt")
            self.tracker.log_metrics({k: v for k, v in record.items() if k != "epoch"}, step=epoch)
            print(
                f"epoch {epoch:4d}  train {train_loss:.4e}  val {val['loss']:.4e}  "
                f"rel_l2 {val['rel_l2']:.4e}  lr {record['lr']:.2e}  "
                f"{record['epoch_time_s']:.1f}s" + ("  *" if improved else ""),
                flush=True,
            )
            if cfg.patience is not None and self.state.bad_epochs >= cfg.patience:
                print(f"early stop: no improvement for {cfg.patience} epochs", flush=True)
                break
        return self.state
