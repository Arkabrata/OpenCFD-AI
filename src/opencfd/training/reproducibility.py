"""Seeding, determinism and RNG state capture for reproducible, resumable training."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch


def seed_everything(
    seed: int, *, deterministic: bool = True, device: torch.device | None = None
) -> None:
    """Seed Python, NumPy and PyTorch; optionally force deterministic kernels.

    With ``deterministic=True`` on CPU, a non-deterministic PyTorch operation raises
    instead of silently breaking reproducibility; CPU training is then bit-for-bit
    reproducible for a fixed thread count. GPU backends lack deterministic versions of
    some kernels (e.g. MPS ``index_put`` with accumulation in the max-pool backward), so
    there the deterministic variants are used where they exist and PyTorch warns about
    the rest: GPU runs are close, not bit-identical.
    """
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - seeds the legacy global state other libraries use
    torch.manual_seed(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        strict = device is None or device.type == "cpu"
        torch.use_deterministic_algorithms(True, warn_only=not strict)
        torch.backends.cudnn.benchmark = False


def epoch_permutation(n: int, seed: int, epoch: int) -> list[int]:
    """Shuffled sample order for one epoch, a pure function of ``(seed, epoch)``.

    Deriving the order from the epoch number (rather than from a generator that advances
    through training) means a resumed run sees exactly the batches it would have seen
    without the interruption.
    """
    rng = np.random.default_rng([seed, epoch])
    return [int(i) for i in rng.permutation(n)]


def rng_state() -> dict[str, Any]:
    """All global RNG states, in a form ``torch.load(weights_only=True)`` accepts."""
    np_state = np.random.get_state()  # noqa: NPY002
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": {
            "keys": torch.from_numpy(np.asarray(np_state[1], dtype=np.int64)),
            "pos": int(np_state[2]),
            "has_gauss": int(np_state[3]),
            "cached_gaussian": float(np_state[4]),
        },
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    py = state["python"]
    random.setstate((py[0], tuple(py[1]), py[2]))
    n = state["numpy"]
    np.random.set_state(  # noqa: NPY002
        (
            "MT19937",
            n["keys"].numpy().astype(np.uint32),
            n["pos"],
            n["has_gauss"],
            n["cached_gaussian"],
        )
    )
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def resolve_device(name: str = "auto") -> torch.device:
    """``auto`` picks CUDA, then Apple MPS, then CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
