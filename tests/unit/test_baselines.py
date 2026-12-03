"""Baselines on a synthetic parametric field family with known structure."""

from __future__ import annotations

import numpy as np
import pytest

from opencfd.evaluation.metrics import relative_l2
from opencfd.models.baselines import (
    MeanFieldBaseline,
    NearestNeighbourBaseline,
    ParameterScaler,
    PODRBFBaseline,
)

H, W = 12, 40
YY, XX = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij")


def family(params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fields that depend smoothly on the parameters through three spatial modes."""
    re, d, cx, cy = params.T
    a = np.log(re)[:, None, None]
    u = 1 + a * np.sin(np.pi * YY) + d[:, None, None] * 10 * np.cos(2 * np.pi * XX)
    v = cx[:, None, None] * np.sin(np.pi * XX) * np.sin(np.pi * YY)
    p = cy[:, None, None] * XX + a * 0.1
    masks = np.ones((len(params), H, W))
    masks[:, 5:7, 3:5] = 0.0
    fields = np.stack([u, v, p], axis=1) * masks[:, None]
    return fields.astype(np.float32), masks


def sample(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    low, high = np.array([10, 0.06, 0.15, 0.15]), np.array([26, 0.12, 0.35, 0.26])
    out: np.ndarray = low + (high - low) * rng.random((n, 4))
    return out


TRAIN, TEST = sample(200, 0), sample(30, 1)
F_TRAIN, M_TRAIN = family(TRAIN)
F_TEST, M_TEST = family(TEST)


def error(model: object) -> float:
    pred = model.predict(TEST, M_TEST)  # type: ignore[attr-defined]
    assert pred.shape == F_TEST.shape
    assert np.all(pred[:, :, M_TEST[0] == 0] == 0.0)
    return float(np.mean(relative_l2(pred, F_TEST, M_TEST)))


def test_pod_rbf_recovers_a_low_rank_smooth_family() -> None:
    model = PODRBFBaseline().fit(TRAIN, F_TRAIN, M_TRAIN)
    assert model.n_modes <= 6
    assert error(model) < 1e-3


def test_baselines_rank_as_expected() -> None:
    mean = error(MeanFieldBaseline().fit(TRAIN, F_TRAIN, M_TRAIN))
    nn = error(NearestNeighbourBaseline().fit(TRAIN, F_TRAIN, M_TRAIN))
    pod = error(PODRBFBaseline().fit(TRAIN, F_TRAIN, M_TRAIN))
    assert pod < nn < mean


def test_nearest_neighbour_is_exact_on_training_cases() -> None:
    model = NearestNeighbourBaseline().fit(TRAIN, F_TRAIN, M_TRAIN)
    np.testing.assert_array_equal(model.predict(TRAIN[:5], M_TRAIN[:5]), F_TRAIN[:5])


def test_mean_field_ignores_solid_cells() -> None:
    fields = np.ones((4, 3, H, W), dtype=np.float32)
    masks = np.ones((4, H, W))
    masks[:2, 0, 0] = 0.0  # cell (0, 0) is fluid in only two cases
    fields[:2, :, 0, 0] = 0.0
    model = MeanFieldBaseline().fit(TRAIN[:4], fields, masks)
    assert model.mean[0, 0, 0] == pytest.approx(1.0)


def test_parameter_scaler_maps_training_range_to_unit_box() -> None:
    z = ParameterScaler(TRAIN)(TRAIN)
    np.testing.assert_allclose(z.min(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(z.max(axis=0), 1.0, atol=1e-12)
