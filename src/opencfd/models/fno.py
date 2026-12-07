"""Fourier Neural Operator (Model B, plan §6; Li et al., ICLR 2021), written from scratch.

Architecture::

    x ─ lift (pointwise MLP) ─ pad ─ [Fourier layer] x L ─ unpad ─ project (pointwise MLP) ─ y

A Fourier layer acts on hidden features ``h`` with ``C`` channels::

    z = K(h) + W h                       K: spectral convolution, W: 1x1 linear skip
    z = σ(z)                             (not on the last layer)
    z = MLP(z) + g ⊙ h; z = σ(z)         only if ``channel_mlp`` (g: per-channel gate)

``channel_mlp=False`` is the layer of the original paper. ``channel_mlp=True`` adds the
per-layer channel MLP and soft-gated skip of the ``neuraloperator`` library's default
FNO; with matching settings this model reproduces that library's output from identical
weights (``tests/unit/test_fno.py``, ADR-0017).

**Spectral convolution.** ``K(h) = F⁻¹(R · F h)``: a real 2D FFT, a learned complex
``C_in x C_out`` matrix per retained Fourier mode, all other modes set to zero, and an
inverse FFT. With an ``ny x nx`` input and ``modes = (my, mx)``, the retained modes are

* along ``y`` (full FFT axis): frequencies ``-my … my-1`` (rows ``[0, my)`` and
  ``[ny-my, ny)`` of the unshifted spectrum);
* along ``x`` (half-spectrum ``rfft`` axis): frequencies ``0 … mx-1``.

The weights are indexed by *frequency*, not by grid index, so the same model runs on any
grid with ``ny >= 2 my`` and ``nx >= 2 (mx - 1)`` (discretisation invariance up to
aliasing, which is measured rather than assumed, plan §6). The FFT uses
``norm="forward"`` so a mode's coefficient is its amplitude, independent of grid size.

**Non-periodic domain.** The channel is not periodic, so hidden features are zero-padded
on all sides by a fraction of the grid size before the Fourier layers and cropped after
them. This gives the FFT room to wrap around without mixing the inlet with the outlet.
With ``fast_fft_size`` the far side gets a few extra cells so each padded axis is a
multiple of 16 with no prime factor above 5: on the 512 x 96 grid that is 128 x 640
instead of 116 x 614 (614 = 2 x 307), which makes the FFTs about 5x faster on the Apple
GPU and 3x faster on a CPU.

**Precision.** Spectral layers always run in float32, also under autocast: half-precision
FFTs are restricted to power-of-two sizes and lose accuracy in the mode products.
Pointwise layers follow autocast.

**Weights** are stored as real tensors (``[..., 2]`` = real, imaginary) and viewed as
complex in the forward pass. Optimisers, gradient clipping, checkpoints and the MPS
backend then only ever see real parameters.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812


@dataclass(frozen=True, slots=True)
class FNOConfig:
    in_channels: int = 5
    out_channels: int = 3
    width: int = 32
    """Hidden channels ``C`` of the Fourier layers."""
    modes_y: int = 12
    """Retained frequencies along y: ``-modes_y … modes_y-1``."""
    modes_x: int = 24
    """Retained frequencies along x: ``0 … modes_x-1``."""
    layers: int = 4
    lifting_ratio: float = 2.0
    """Hidden width of the lifting MLP, as a multiple of ``width``; 0 = a single linear map."""
    projection_ratio: float = 2.0
    """Hidden width of the projection MLP, as a multiple of ``width``."""
    channel_mlp: bool = True
    channel_mlp_expansion: float = 0.5
    padding: float = 0.1
    """Zero padding on each side of each axis, as a fraction of the grid size."""
    fast_fft_size: bool = True
    """Extend the padding so each padded axis has an FFT-friendly length."""

    def __post_init__(self) -> None:
        if min(self.width, self.modes_y, self.modes_x, self.layers) < 1:
            raise ValueError("width, modes and layers must be positive")
        if not 0.0 <= self.padding < 1.0:
            raise ValueError("padding must be in [0, 1)")


def fast_fft_size(n: int) -> int:
    """Smallest ``m >= n`` that is a multiple of 16 with no prime factor above 5."""
    m = -(-n // 16) * 16
    while True:
        r = m
        for p in (2, 3, 5):
            while r % p == 0:
                r //= p
        if r == 1:
            return m
        m += 16


class SpectralConv2d(nn.Module):
    """``F⁻¹(R · F x)`` on the lowest ``(modes_y, modes_x)`` frequencies, plus a bias."""

    def __init__(self, in_channels: int, out_channels: int, modes_y: int, modes_x: int) -> None:
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.modes_y, self.modes_x = modes_y, modes_x
        # A complex normal with variance 2 / (C_in + C_out) (Glorot-like), split evenly
        # between the real and imaginary parts.
        std = math.sqrt(2.0 / (in_channels + out_channels)) / math.sqrt(2.0)
        self.weight = nn.Parameter(
            std * torch.randn(in_channels, out_channels, 2 * modes_y, modes_x, 2)
        )
        self.bias = nn.Parameter(std * torch.randn(out_channels, 1, 1))

    def check_size(self, ny: int, nx: int) -> None:
        if ny < 2 * self.modes_y or nx // 2 + 1 < self.modes_x:
            raise ValueError(
                f"grid {ny}x{nx} too coarse for modes (y={self.modes_y}, x={self.modes_x}): "
                f"need ny >= {2 * self.modes_y} and nx >= {2 * (self.modes_x - 1)}"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ny, nx = x.shape[-2:]
        self.check_size(ny, nx)
        my, mx = self.modes_y, self.modes_x
        with torch.autocast(device_type=x.device.type, enabled=False):
            spec = torch.fft.rfft2(x.float(), norm="forward")
            w = torch.view_as_complex(self.weight.float())
            out = spec.new_zeros(x.shape[0], self.out_channels, ny, nx // 2 + 1)
            out[..., :my, :mx] = torch.einsum("bixy,ioxy->boxy", spec[..., :my, :mx], w[:, :, :my])
            out[..., ny - my :, :mx] = torch.einsum(
                "bixy,ioxy->boxy", spec[..., ny - my :, :mx], w[:, :, my:]
            )
            y: torch.Tensor = torch.fft.irfft2(out, s=(ny, nx), norm="forward")
            return y + self.bias.float()


class PointwiseMLP(nn.Sequential):
    """1x1 convolutions with GELU between them (no activation after the last)."""

    def __init__(self, sizes: Sequence[int]) -> None:
        layers: list[nn.Module] = []
        for i, (a, b) in enumerate(itertools.pairwise(sizes)):
            if i:
                layers.append(nn.GELU())
            layers.append(nn.Conv2d(a, b, 1))
        super().__init__(*layers)


class SoftGate(nn.Module):
    """Per-channel scaling ``g ⊙ x``, initialised to the identity."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x


class FourierLayer(nn.Module):
    def __init__(self, cfg: FNOConfig, last: bool) -> None:
        super().__init__()
        c = cfg.width
        self.last = last
        self.spectral = SpectralConv2d(c, c, cfg.modes_y, cfg.modes_x)
        self.skip = nn.Conv2d(c, c, 1, bias=False)
        self.mlp: nn.Module | None = None
        self.gate: nn.Module | None = None
        if cfg.channel_mlp:
            hidden = round(c * cfg.channel_mlp_expansion)
            self.mlp = PointwiseMLP([c, hidden, c])
            self.gate = SoftGate(c)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z: torch.Tensor = self.spectral(h) + self.skip(h)
        if not self.last:
            z = F.gelu(z)
        if self.mlp is not None and self.gate is not None:
            z = self.mlp(z) + self.gate(h)
            if not self.last:
                z = F.gelu(z)
        return z


class FNO(nn.Module):
    def __init__(self, config: FNOConfig | None = None) -> None:
        super().__init__()
        self.config = cfg = config or FNOConfig()
        lift_hidden = round(cfg.lifting_ratio * cfg.width)
        lift_sizes = [cfg.in_channels, lift_hidden, cfg.width] if lift_hidden else None
        self.lift = PointwiseMLP(lift_sizes or [cfg.in_channels, cfg.width])
        self.layers = nn.ModuleList(
            FourierLayer(cfg, last=i == cfg.layers - 1) for i in range(cfg.layers)
        )
        self.project = PointwiseMLP(
            [cfg.width, round(cfg.projection_ratio * cfg.width), cfg.out_channels]
        )

    def padding_for(self, ny: int, nx: int) -> tuple[tuple[int, int], tuple[int, int]]:
        """Zero padding ``((y_before, y_after), (x_before, x_after))`` for an ``ny x nx`` grid."""
        out = []
        for n in (ny, nx):
            before = round(self.config.padding * n)
            after = before
            if self.config.fast_fft_size and before:
                after = fast_fft_size(n + 2 * before) - n - before
            out.append((before, after))
        return out[0], out[1]

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        ny, nx = x.shape[-2:]
        (y0, y1), (x0, x1) = self.padding_for(ny, nx)
        h = self.lift(x)
        padded = y0 + y1 + x0 + x1 > 0
        if padded:
            h = F.pad(h, (x0, x1, y0, y1))
        for layer in self.layers:
            h = layer(h)
        if padded:
            h = h[..., y0 : y0 + ny, x0 : x0 + nx]
        out: torch.Tensor = self.project(h)
        return out if mask is None else out * mask
