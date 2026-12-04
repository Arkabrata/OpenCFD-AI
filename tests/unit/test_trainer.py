"""Trainer behaviour, including bit-for-bit resume on CPU (roadmap acceptance, week 5)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("torch")

import torch
from torch.utils.data import Dataset

from opencfd.models.unet import UNet, UNetConfig
from opencfd.training.reproducibility import epoch_permutation
from opencfd.training.trainer import TrainConfig, Trainer, cosine_with_warmup


class ToyFields(Dataset):  # type: ignore[type-arg]
    """Learnable toy problem: targets are smooth functions of the input channels."""

    def __init__(self, n: int, seed: int) -> None:
        g = torch.Generator().manual_seed(seed)
        self.inputs = torch.randn(n, 5, 16, 32, generator=g)
        mask = torch.ones(n, 1, 16, 32)
        mask[:, :, 6:10, 8:12] = 0.0
        self.mask = mask
        x = self.inputs
        self.target = torch.stack([x[:, 0] + 0.5 * x[:, 2], x[:, 1] * x[:, 3], -x[:, 4]], 1) * mask

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {"inputs": self.inputs[i], "target": self.target[i], "mask": self.mask[i]}


CONFIG = TrainConfig(
    epochs=4, batch_size=4, lr=3e-3, warmup_epochs=1.0, patience=None, device="cpu", seed=7
)


def make_trainer(out: Path, config: TrainConfig = CONFIG) -> Trainer:
    torch.manual_seed(123)  # same initial weights for every trainer
    model = UNet(UNetConfig(base_channels=8, depth=2, groups=4))
    return Trainer(
        model,
        ToyFields(12, seed=1),
        ToyFields(4, seed=2),
        config,
        field_mean=[0.0, 0.0, 0.0],
        field_std=[1.0, 1.0, 1.0],
        out_dir=out,
    )


def test_resume_reproduces_uninterrupted_run_bit_for_bit(tmp_path: Path) -> None:
    straight = make_trainer(tmp_path / "a")
    straight.fit()

    # "Interrupted" run: stop after 2 epochs, then resume in a fresh trainer and model.
    make_trainer(tmp_path / "b").fit(stop_after=2)
    resumed = make_trainer(tmp_path / "c")
    resumed.fit(resume_from=tmp_path / "b" / "last.pt")

    a, b = straight.state.history, resumed.state.history
    assert [r["train_loss"] for r in a] == [r["train_loss"] for r in b]
    assert [r["val_loss"] for r in a] == [r["val_loss"] for r in b]
    for (name, p), q in zip(
        straight.model.state_dict().items(), resumed.model.state_dict().values(), strict=True
    ):
        assert torch.equal(p, q), name
    assert straight.state.step == resumed.state.step


def test_training_reduces_the_loss(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path, replace(CONFIG, epochs=15))
    state = trainer.fit()
    # 15 epochs of a tiny model on 12 samples: a clear, not dramatic, drop (1.21 -> 0.78).
    assert state.history[-1]["train_loss"] < 0.75 * state.history[0]["train_loss"]
    assert state.best_score < state.history[0]["val_rel_l2"]
    assert (tmp_path / "best.pt").exists()
    assert (tmp_path / "last.pt").exists()


def test_early_stopping(tmp_path: Path) -> None:
    # lr = 0: nothing improves after the first epoch, so patience 2 stops after epoch 3.
    trainer = make_trainer(tmp_path, replace(CONFIG, epochs=10, lr=0.0, patience=2))
    state = trainer.fit()
    assert state.epoch == 3
    assert state.best_epoch == 0


def test_resume_with_different_config_is_refused(tmp_path: Path) -> None:
    make_trainer(tmp_path / "a", replace(CONFIG, epochs=1)).fit()
    with pytest.raises(ValueError, match="different training config"):
        make_trainer(tmp_path / "b").fit(resume_from=tmp_path / "a" / "last.pt")


def test_checkpoint_loads_with_weights_only(tmp_path: Path) -> None:
    make_trainer(tmp_path, replace(CONFIG, epochs=1)).fit()
    ckpt = torch.load(tmp_path / "last.pt", weights_only=True)
    assert set(ckpt) >= {"model", "optimizer", "scheduler", "scaler", "state", "rng", "config"}


def test_gradient_accumulation_matches_large_batch_step_count(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path, replace(CONFIG, epochs=1, batch_size=2, accumulation_steps=3))
    trainer.fit()
    assert trainer.state.step == 2  # 12 samples / (2 x 3) per update


def test_epoch_permutation_is_a_function_of_seed_and_epoch() -> None:
    assert epoch_permutation(10, 3, 5) == epoch_permutation(10, 3, 5)
    assert epoch_permutation(10, 3, 5) != epoch_permutation(10, 3, 6)
    assert sorted(epoch_permutation(10, 3, 5)) == list(range(10))


def test_schedule_warmup_then_cosine() -> None:
    f = cosine_with_warmup(warmup_steps=4, total_steps=20, min_ratio=0.1)
    assert f(0) == pytest.approx(0.25)
    assert f(3) == pytest.approx(1.0)
    assert f(4) == pytest.approx(1.0)
    assert f(20) == pytest.approx(0.1)
    assert all(f(s) >= f(s + 1) for s in range(4, 20))
