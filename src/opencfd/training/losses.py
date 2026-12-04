"""Masked losses and validation metrics in PyTorch.

Losses are computed in standardised space (what the network outputs); validation
metrics are decoded to physical non-dimensional fields, matching
:mod:`opencfd.evaluation.metrics`, so training curves and benchmark tables use the same
definition of relative L2 error.
"""

from __future__ import annotations

import torch


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean squared error over fluid cells and channels; ``mask`` is ``(N, 1, H, W)``."""
    se = (pred - target) ** 2 * mask
    return se.sum() / (mask.sum() * pred.shape[1]).clamp_min(1.0)


def decode(
    encoded: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Standardised ``(N, C, H, W)`` → physical, zero in the solid; ``mean``, ``std``: ``(C,)``."""
    return (encoded * std.view(1, -1, 1, 1) + mean.view(1, -1, 1, 1)) * mask


def relative_l2(pred: torch.Tensor, true: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-sample, per-channel ``‖pred − true‖ / ‖true‖`` over fluid cells, ``(N, C)``."""
    num = (((pred - true) ** 2) * mask).sum(dim=(2, 3)).sqrt()
    den = ((true**2) * mask).sum(dim=(2, 3)).sqrt().clamp_min(1e-30)
    return num / den
