from __future__ import annotations

import math

import pytest

pytest.importorskip("torch")

import torch
from omegaconf import OmegaConf

from opencfd.models.fno import FNO, FNOConfig, SpectralConv2d, fast_fft_size
from opencfd.models.unet import count_parameters

torch.set_default_dtype(torch.float32)


def identity_spectral(channels: int, modes_y: int, modes_x: int) -> SpectralConv2d:
    """A spectral conv that passes every retained mode unchanged (R = I) with no bias."""
    conv = SpectralConv2d(channels, channels, modes_y, modes_x)
    with torch.no_grad():
        conv.weight.zero_()
        for c in range(channels):
            conv.weight[c, c, ..., 0] = 1.0
        conv.bias.zero_()
    return conv


def waves(ny: int, nx: int, terms: list[tuple[int, int, float]]) -> torch.Tensor:
    """``Σ a cos(2π (ky y + kx x))`` on a periodic ``ny x nx`` grid, shape (1, 1, ny, nx)."""
    y = torch.arange(ny, dtype=torch.float64)[:, None] / ny
    x = torch.arange(nx, dtype=torch.float64)[None, :] / nx
    out = sum(a * torch.cos(2 * math.pi * (ky * y + kx * x)) for ky, kx, a in terms)
    assert isinstance(out, torch.Tensor)
    return out.float()[None, None]


# ----------------------------------------------------------------------- spectral layer
def test_retained_modes_pass_exactly_and_others_are_removed() -> None:
    conv = identity_spectral(1, modes_y=4, modes_x=6)
    # Retained: |ky| < 4 (both signs, since cos has ±k), kx < 6.
    kept = waves(32, 64, [(0, 0, 0.7), (1, 2, 1.0), (-3, 5, 0.5), (3, 1, -0.4), (2, 0, 0.3)])
    dropped = waves(32, 64, [(5, 1, 1.0), (1, 9, 0.8), (-6, 3, 0.6)])
    torch.testing.assert_close(conv(kept + dropped), kept, atol=1e-5, rtol=0)
    torch.testing.assert_close(conv(dropped), torch.zeros_like(dropped), atol=1e-5, rtol=0)


def test_negative_y_frequencies_have_their_own_weights() -> None:
    # Dropping the negative-frequency band is the classic FNO bug; it would make a
    # (ky, kx) wave and its mirror (-ky, kx) respond identically.
    conv = identity_spectral(1, modes_y=4, modes_x=4)
    with torch.no_grad():
        conv.weight[..., 4:, :, :] = 0.0  # zero the rows for ky = -4 … -1
    plus = waves(16, 16, [(2, 1, 1.0)])  # cos(2π(2y + x)): modes (2, 1) and (-2, -1)
    minus = waves(16, 16, [(-2, 1, 1.0)])  # modes (-2, 1) and (2, -1)
    # rfft keeps kx >= 0, so 'plus' lives in row ky = +2 and 'minus' in row ky = -2.
    assert conv(plus).abs().max() > 0.4
    assert conv(minus).abs().max() < 1e-6


def test_same_weights_give_the_same_function_at_any_resolution() -> None:
    torch.manual_seed(0)
    conv = SpectralConv2d(2, 3, modes_y=4, modes_x=5)
    terms = [(1, 2, 1.0), (-3, 4, 0.5), (2, 0, 0.8)]
    coarse = torch.cat([waves(16, 32, terms), waves(16, 32, terms[:2])], dim=1)
    fine = torch.cat([waves(64, 128, terms), waves(64, 128, terms[:2])], dim=1)
    with torch.no_grad():
        torch.testing.assert_close(conv(fine)[..., ::4, ::4], conv(coarse), atol=1e-5, rtol=0)


def test_grid_too_coarse_for_the_modes_is_rejected() -> None:
    conv = SpectralConv2d(1, 1, modes_y=8, modes_x=8)
    conv(torch.zeros(1, 1, 16, 14))  # ny = 2 my, nx//2 + 1 = mx: the smallest legal grid
    with pytest.raises(ValueError, match="too coarse"):
        conv(torch.zeros(1, 1, 15, 32))
    with pytest.raises(ValueError, match="too coarse"):
        conv(torch.zeros(1, 1, 32, 12))


def test_spectral_layer_stays_float32_under_autocast() -> None:
    torch.manual_seed(0)
    conv = SpectralConv2d(4, 4, 4, 4)
    x = torch.randn(2, 4, 16, 32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = conv(x.bfloat16())
    assert y.dtype == torch.float32
    torch.testing.assert_close(y, conv(x.bfloat16().float()))


# ----------------------------------------------------------------------- whole model
def test_shapes_mask_gradients_and_batch_independence() -> None:
    torch.manual_seed(0)
    model = FNO(FNOConfig(width=8, modes_y=4, modes_x=6, layers=3))
    x = torch.randn(3, 5, 24, 64, requires_grad=True)
    mask = torch.ones(3, 1, 24, 64)
    mask[:, :, 10:14, 20:24] = 0.0
    out = model(x, mask)
    assert out.shape == (3, 3, 24, 64)
    assert torch.all(out[:, :, 10:14, 20:24] == 0.0)
    out.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    with torch.no_grad():
        torch.testing.assert_close(model(x[1:2]), model(x)[1:2], atol=1e-5, rtol=1e-5)


def test_runs_on_every_dataset_resolution() -> None:
    model = FNO()
    assert 2_000_000 < count_parameters(model) < 8_000_000
    with torch.no_grad():
        for ny, nx in ((48, 256), (96, 512), (192, 1024)):
            assert model(torch.zeros(1, 5, ny, nx)).shape == (1, 3, ny, nx)


def test_fast_fft_padding() -> None:
    assert [fast_fft_size(n) for n in (58, 116, 230, 307, 614, 1229)] == [
        64, 128, 240, 320, 640, 1280,
    ]  # fmt: skip
    (y0, y1), (x0, x1) = FNO().padding_for(96, 512)
    assert (y0, x0) == (10, 51)  # 10 % on the near side
    assert (96 + y0 + y1, 512 + x0 + x1) == (128, 640)
    exact = FNO(FNOConfig(fast_fft_size=False)).padding_for(96, 512)
    assert exact == ((10, 10), (51, 51))
    assert FNO(FNOConfig(padding=0.0)).padding_for(96, 512) == ((0, 0), (0, 0))


def test_original_paper_layer_has_no_channel_mlp() -> None:
    paper = FNO(FNOConfig(width=8, modes_y=4, modes_x=4, channel_mlp=False))
    assert not any("mlp" in k or "gate" in k for k in paper.state_dict())
    assert count_parameters(paper) < count_parameters(FNO(FNOConfig(width=8, modes_y=4, modes_x=4)))


def test_config_validation_and_cli_builder() -> None:
    with pytest.raises(ValueError, match="positive"):
        FNOConfig(modes_x=0)
    with pytest.raises(ValueError, match="padding"):
        FNOConfig(padding=1.0)
    from opencfd.training.cli import build_model

    cfg = OmegaConf.create({"name": "fno", "width": 8, "modes_y": 4, "modes_x": 4, "layers": 2})
    model = build_model(cfg)
    assert isinstance(model, FNO)
    assert model.config.width == 8


# ----------------------------------------------------------------------- oracle
def copy_into_neuralop(ours: FNO, theirs: torch.nn.Module) -> None:
    """Load our weights into ``neuraloperator``'s FNO (same architecture, other layout).

    * 1x1 ``Conv2d`` ↔ ``Conv1d`` on flattened space: drop a trailing singleton dim.
    * Spectral weights: ours are real ``(i, o, 2my, mx, 2)`` with rows in FFT order
      (``0 … my-1, -my … -1``); theirs are complex ``(i, o, 2my, mx)`` with rows
      fft-shifted (``-my … my-1``).
    """
    cfg = ours.config
    sd = ours.state_dict()
    out: dict[str, torch.Tensor] = {}

    def mlp(prefix_ours: str, prefix_theirs: str, n: int) -> None:
        for j in range(n):
            out[f"{prefix_theirs}.fcs.{j}.weight"] = sd[f"{prefix_ours}.{2 * j}.weight"][..., 0]
            out[f"{prefix_theirs}.fcs.{j}.bias"] = sd[f"{prefix_ours}.{2 * j}.bias"]

    mlp("lift", "lifting", 2)
    mlp("project", "projection", 2)
    for i in range(cfg.layers):
        w = torch.view_as_complex(sd[f"layers.{i}.spectral.weight"].contiguous())
        out[f"fno_blocks.convs.{i}.weight.tensor"] = torch.roll(w, cfg.modes_y, dims=2)
        out[f"fno_blocks.convs.{i}.bias"] = sd[f"layers.{i}.spectral.bias"]
        out[f"fno_blocks.fno_skips.{i}.conv.weight"] = sd[f"layers.{i}.skip.weight"][..., 0]
        mlp(f"layers.{i}.mlp", f"fno_blocks.channel_mlp.{i}", 2)
        out[f"fno_blocks.channel_mlp_skips.{i}.weight"] = sd[f"layers.{i}.gate.weight"]
    missing, unexpected = theirs.load_state_dict(out, strict=True)
    assert not missing
    assert not unexpected


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("padding", [0.0, 0.1])
def test_matches_neuraloperator_with_identical_weights(padding: float) -> None:
    neuralop = pytest.importorskip("neuralop")
    torch.manual_seed(0)
    cfg = FNOConfig(width=16, modes_y=6, modes_x=10, layers=3, padding=padding, fast_fft_size=False)
    ours = FNO(cfg).eval()
    theirs = neuralop.models.FNO(
        # neuraloperator counts total modes per axis: 2 my along y; along the halved x
        # axis it keeps n // 2 + 1, so 2 (mx - 1) gives mx.
        n_modes=(2 * cfg.modes_y, 2 * (cfg.modes_x - 1)),
        in_channels=cfg.in_channels,
        out_channels=cfg.out_channels,
        hidden_channels=cfg.width,
        n_layers=cfg.layers,
        lifting_channel_ratio=cfg.lifting_ratio,
        projection_channel_ratio=cfg.projection_ratio,
        positional_embedding=None,  # x, y are already input channels
        use_channel_mlp=True,
        channel_mlp_expansion=cfg.channel_mlp_expansion,
        channel_mlp_skip="soft-gating",
        fno_skip="linear",
        domain_padding=padding or None,
    ).eval()
    copy_into_neuralop(ours, theirs)
    x = torch.randn(2, 5, 40, 96)
    with torch.no_grad():
        expected = theirs(x)
        got = ours(x)
    assert got.abs().max() > 1e-2  # not trivially zero
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
