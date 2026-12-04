from __future__ import annotations

import pytest

pytest.importorskip("torch")

import torch

from opencfd.models.unet import UNet, UNetConfig, count_parameters


def test_shapes_mask_and_gradients() -> None:
    torch.manual_seed(0)
    model = UNet(UNetConfig(base_channels=8, depth=3, groups=4))
    x = torch.randn(2, 5, 24, 64, requires_grad=True)
    mask = torch.ones(2, 1, 24, 64)
    mask[:, :, 10:14, 20:24] = 0.0
    out = model(x, mask)
    assert out.shape == (2, 3, 24, 64)
    assert torch.all(out[:, :, 10:14, 20:24] == 0.0)
    out.sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_full_resolution_grid_and_default_size() -> None:
    model = UNet()
    assert model(torch.zeros(1, 5, 96, 512)).shape == (1, 3, 96, 512)
    assert 1_000_000 < count_parameters(model) < 5_000_000


def test_rejects_indivisible_size_and_bad_config() -> None:
    with pytest.raises(ValueError, match="divisible"):
        UNet(UNetConfig(depth=4))(torch.zeros(1, 5, 20, 64))
    with pytest.raises(ValueError, match="groups"):
        UNetConfig(base_channels=10, groups=4)


def test_output_independent_of_batch_composition() -> None:
    # GroupNorm: a sample's prediction does not depend on the other samples in the batch.
    torch.manual_seed(0)
    model = UNet(UNetConfig(base_channels=8, depth=2, groups=4)).eval()
    x = torch.randn(3, 5, 16, 32)
    torch.testing.assert_close(model(x)[1:2], model(x[1:2]))
