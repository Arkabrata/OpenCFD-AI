from __future__ import annotations

import numpy as np
import pytest

from opencfd.data.encoding import (
    INPUT_CHANNELS,
    Normalisation,
    coordinate_channels,
    decode_targets,
    encode_inputs,
    encode_targets,
)
from opencfd.data.normalise import ChannelNormaliser
from opencfd.evaluation.metrics import mae, relative_l2, rmse, summarise
from opencfd.geometry import DFG_GEOMETRY, CartesianGrid

GRID = CartesianGrid(DFG_GEOMETRY.channel, 64, 16)
NORM = Normalisation(
    fields=ChannelNormaliser(("u", "v", "p"), (1.0, 0.0, 0.5), (0.5, 0.1, 0.4)),
    inputs=ChannelNormaliser(("log_reynolds", "sdf"), (3.0, 0.8), (0.3, 0.6)),
)
XX, YY = GRID.meshgrid()
SDF = DFG_GEOMETRY.signed_distance(XX, YY)
MASK = DFG_GEOMETRY.fluid_mask(XX, YY)


def test_input_channels() -> None:
    x = encode_inputs(SDF, MASK, 20.0, GRID, NORM)
    assert x.shape == (len(INPUT_CHANNELS), 16, 64)
    assert x.dtype == np.float32
    np.testing.assert_allclose(x[0], (SDF - 0.8) / 0.6, atol=1e-6)  # float32
    np.testing.assert_array_equal(x[1], MASK)
    np.testing.assert_allclose(x[2], (np.log(20.0) - 3.0) / 0.3, rtol=1e-6)
    for coord in (x[3], x[4]):
        assert -1.0 < coord.min() < -0.9
        assert 0.9 < coord.max() < 1.0


def test_batched_inputs_match_single() -> None:
    batch = encode_inputs(
        np.stack([SDF, SDF]), np.stack([MASK, MASK]), np.array([20.0, 30.0]), GRID, NORM
    )
    assert batch.shape == (2, 5, 16, 64)
    np.testing.assert_array_equal(batch[1], encode_inputs(SDF, MASK, 30.0, GRID, NORM))
    with pytest.raises(ValueError, match="Reynolds"):
        encode_inputs(np.stack([SDF, SDF]), np.stack([MASK, MASK]), 20.0, GRID, NORM)


def test_target_round_trip_and_zero_solid() -> None:
    rng = np.random.default_rng(0)
    fields = rng.normal(size=(3, 16, 64)).astype(np.float32) * MASK
    enc = encode_targets(fields, MASK, NORM)
    assert np.all(enc[:, MASK == 0] == 0.0)
    np.testing.assert_allclose(decode_targets(enc, MASK, NORM), fields, atol=1e-6)


def test_coordinates_are_cell_centred() -> None:
    x, y = coordinate_channels(GRID)
    np.testing.assert_allclose(x[0, :2], [-1 + 1 / 64, -1 + 3 / 64])
    np.testing.assert_allclose(y[:2, 0], [-1 + 1 / 16, -1 + 3 / 16])


def test_metrics_known_values_and_masking() -> None:
    true = np.ones((2, 3, 4, 4))
    pred = true.copy()
    pred[0, 0] += 0.1
    mask = np.ones((2, 4, 4))
    mask[:, 0, 0] = 0
    pred[:, :, 0, 0] = 1e6  # in the solid: must be ignored
    rel = relative_l2(pred, true, mask)
    assert rel[0, 0] == pytest.approx(0.1)
    assert rel[1, 0] == pytest.approx(0.0)
    assert rmse(pred, true, mask)[0, 0] == pytest.approx(0.1)
    assert mae(pred, true, mask)[0, 0] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="matching"):
        relative_l2(pred[0], true[0], mask)


def test_summarise() -> None:
    s = summarise(np.arange(1, 11, dtype=float))
    assert s == {"mean": 5.5, "median": 5.5, "p90": pytest.approx(9.1), "max": 10.0}
