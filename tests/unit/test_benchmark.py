from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from opencfd.evaluation.benchmark import (
    SplitData,
    aggregate_seeds,
    evaluate_fields,
    interior_mask,
    mean_abs_divergence,
    summarise_case_metrics,
)
from opencfd.geometry import DFG_CHANNEL, CartesianGrid, Circle, CylinderInChannel

GRID = CartesianGrid(DFG_CHANNEL, 128, 32)


def make_split(n: int = 3) -> SplitData:
    """Potential-flow-like fields around cylinders: divergence-free up to discretisation."""
    xx, yy = GRID.meshgrid()
    params, fields, masks, sdfs = [], [], [], []
    for i in range(n):
        d, cx, cy = 0.1, 0.4 + 0.1 * i, 0.2
        geom = CylinderInChannel(DFG_CHANNEL, Circle(cx, cy, d))
        mask = geom.fluid_mask(xx, yy)
        # Stream function ψ = y (1 − a²/r²) gives a divergence-free (u, v) = (∂ψ/∂y, −∂ψ/∂x).
        a2 = (d / 2) ** 2
        rx, ry = xx - cx, yy - cy
        r2 = np.maximum(rx**2 + ry**2, 1e-12)
        u = 1 - a2 * (rx**2 - ry**2) / r2**2
        v = -2 * a2 * rx * ry / r2**2
        p = 0.5 * (1 - u**2 - v**2)
        fields.append(np.stack([u, v, p]) * mask)
        params.append([20.0, d, cx, cy])
        masks.append(mask)
        sdfs.append(geom.signed_distance(xx, yy))
    return SplitData(
        name="synthetic",
        params=np.array(params),
        fields=np.array(fields, dtype=np.float32),
        mask=np.array(masks, dtype=np.float32),
        sdf=np.array(sdfs, dtype=np.float32),
        drag=np.ones(n),
        lift=np.zeros(n),
        case_ids=[f"c{i}" for i in range(n)],
        grid=GRID,
    )


DATA = make_split()


def test_perfect_prediction_scores_zero_and_floor_ratios() -> None:
    m = evaluate_fields(DATA.fields.copy(), DATA)
    assert np.all(m["rel_l2"] == 0.0)
    np.testing.assert_allclose(m["drag_rel_error_vs_gt_cv"], 0.0, atol=1e-12)
    np.testing.assert_allclose(m["divergence_ratio"], 1.0)


def test_errors_and_divergence_grow_with_perturbation() -> None:
    rng = np.random.default_rng(0)
    noise = np.asarray(rng.normal(size=DATA.fields.shape), dtype=np.float32)
    noisy = DATA.fields + 0.05 * noise
    noisy *= DATA.mask[:, None]
    m = evaluate_fields(noisy, DATA)
    assert np.all(m["rel_l2"] > 0.0)
    assert np.all(m["divergence_ratio"] > 5.0)  # white noise is far from divergence-free
    with pytest.raises(ValueError, match="shape"):
        evaluate_fields(noisy[:, :2], DATA)


def test_interior_mask_keeps_distance_from_solid_and_edges() -> None:
    mask = np.ones((10, 12))
    mask[4:6, 5:7] = 0
    keep = interior_mask(mask, margin=2)
    assert not keep[:2].any()
    assert not keep[-2:].any()
    assert not keep[:, :2].any()
    assert not keep[:, -2:].any()
    assert not keep[2:8, 3:9][2:4, 2:4].any()  # the solid itself
    assert not keep[4, 3]
    assert not keep[4, 8]
    assert keep[2, 2]


def test_divergence_of_uniform_flow_is_zero() -> None:
    uniform = np.zeros((1, 3, 32, 128), dtype=np.float32)
    uniform[:, 0] = 1.0
    assert mean_abs_divergence(uniform, np.ones((1, 32, 128)), GRID)[0] == pytest.approx(0.0)


def test_seed_aggregation() -> None:
    a = summarise_case_metrics({"rel_l2": np.full((4, 3), 0.1), "rel_l2_mean": np.full(4, 0.1)})
    b = summarise_case_metrics({"rel_l2": np.full((4, 3), 0.3), "rel_l2_mean": np.full(4, 0.3)})
    agg = aggregate_seeds([a, b])
    assert agg["rel_l2_mean"]["median"]["mean"] == pytest.approx(0.2)
    assert agg["rel_l2_mean"]["median"]["std"] == pytest.approx(np.std([0.1, 0.3], ddof=1))
    assert agg["rel_l2"]["p"]["max"]["mean"] == pytest.approx(0.2)
    single = aggregate_seeds([a])
    assert single["rel_l2_mean"]["median"]["std"] == 0.0


def test_predict_split_and_latency(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    import torch

    from opencfd.data.encoding import Normalisation
    from opencfd.data.normalise import ChannelNormaliser
    from opencfd.models.unet import UNet, UNetConfig
    from opencfd.training.predict import measure_latency, predict_split

    norm = Normalisation(
        fields=ChannelNormaliser(("u", "v", "p"), (1.0, 0.0, 0.0), (0.5, 0.1, 0.4)),
        inputs=ChannelNormaliser(("log_reynolds", "sdf"), (3.0, 0.5), (0.3, 0.4)),
    )
    torch.manual_seed(0)
    model = UNet(UNetConfig(base_channels=8, depth=3, groups=4))
    pred = predict_split(model, DATA, norm, batch_size=2)
    assert pred.shape == DATA.fields.shape
    assert np.all(pred[:, :, DATA.mask[0] == 0][0] == 0.0)
    lat = measure_latency(model, torch.zeros(2, 5, 32, 128), warmup=1, repeats=3, threads=1)
    assert lat["batch_size"] == 2
    assert lat["threads"] == 1
    assert lat["median_ms_per_case"] == pytest.approx(lat["median_ms"] / 2)
