"""U-Net for gridded field regression (Model A, plan §6).

A standard encoder–decoder with skip connections:

* each level: two ``3x3 conv → GroupNorm → GELU`` blocks;
* down-sampling: ``2x2`` max-pooling; channels double per level;
* up-sampling: bilinear ×2 followed by a ``3x3`` conv (avoids the checkerboard
  artefacts of transposed convolutions), then concatenation with the skip;
* a final ``1x1`` conv to the output channels.

GroupNorm (not BatchNorm) keeps the model independent of batch composition, so training
with small batches and evaluating one case at a time behave the same.

The spatial size must be divisible by ``2**(depth - 1)``; the 512 x 96 grid supports
depth up to 6.

The network predicts standardised ``u, v, p`` everywhere; callers multiply by the fluid
mask (:meth:`UNet.forward` does it when a mask is given).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812


@dataclass(frozen=True, slots=True)
class UNetConfig:
    in_channels: int = 5
    out_channels: int = 3
    base_channels: int = 32
    depth: int = 4
    """Number of resolution levels (including the bottleneck)."""
    groups: int = 8
    """GroupNorm groups; must divide every level's channel count."""

    def __post_init__(self) -> None:
        if self.depth < 2:
            raise ValueError("depth must be at least 2")
        if self.base_channels % self.groups:
            raise ValueError("groups must divide base_channels")


class ConvBlock(nn.Sequential):
    def __init__(self, c_in: int, c_out: int, groups: int) -> None:
        super().__init__(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.GroupNorm(groups, c_out),
            nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.GroupNorm(groups, c_out),
            nn.GELU(),
        )


class Up(nn.Module):
    def __init__(self, c_in: int, c_out: int, groups: int) -> None:
        super().__init__()
        self.reduce = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.block = ConvBlock(2 * c_out, c_out, groups)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.reduce(x)
        out: torch.Tensor = self.block(torch.cat([skip, x], dim=1))
        return out


class UNet(nn.Module):
    def __init__(self, config: UNetConfig | None = None) -> None:
        super().__init__()
        self.config = cfg = config or UNetConfig()
        widths = [cfg.base_channels * 2**i for i in range(cfg.depth)]
        self.stem = ConvBlock(cfg.in_channels, widths[0], cfg.groups)
        self.down = nn.ModuleList(
            ConvBlock(widths[i], widths[i + 1], cfg.groups) for i in range(cfg.depth - 1)
        )
        self.up = nn.ModuleList(
            Up(widths[i + 1], widths[i], cfg.groups) for i in reversed(range(cfg.depth - 1))
        )
        self.head = nn.Conv2d(widths[0], cfg.out_channels, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        factor = 2 ** (self.config.depth - 1)
        if x.shape[-2] % factor or x.shape[-1] % factor:
            raise ValueError(f"spatial size {tuple(x.shape[-2:])} not divisible by {factor}")
        skips = [self.stem(x)]
        for block in self.down:
            skips.append(block(F.max_pool2d(skips[-1], 2)))
        h = skips.pop()
        for block in self.up:
            h = block(h, skips.pop())
        out: torch.Tensor = self.head(h)
        return out if mask is None else out * mask


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
