from __future__ import annotations

import numpy as np
import pytest

from opencfd.data.normalise import ChannelNormaliser, RunningChannelStats

RNG = np.random.default_rng(0)


def test_round_trip_and_unit_statistics() -> None:
    data = RNG.normal([1.0, -3.0, 10.0], [0.5, 2.0, 7.0], size=(40, 16, 8, 3)).transpose(0, 3, 1, 2)
    norm = ChannelNormaliser.fit(data, ("u", "v", "p"))
    encoded = norm.encode(data)
    np.testing.assert_allclose(encoded.mean(axis=(0, 2, 3)), 0.0, atol=1e-12)
    np.testing.assert_allclose(encoded.std(axis=(0, 2, 3)), 1.0, atol=1e-12)
    np.testing.assert_allclose(norm.decode(encoded), data, atol=1e-12)


def test_masked_cells_are_ignored() -> None:
    data = np.ones((4, 1, 5, 5))
    data[:, :, 2, 2] = 1e6  # "solid" placeholder that must not bias the statistics
    mask = np.ones((4, 5, 5))
    mask[:, 2, 2] = 0
    data[:, :, 0, 0] = 3.0
    norm = ChannelNormaliser.fit(data, ("p",), mask=mask)
    fluid = data[:, 0][mask.astype(bool)]
    assert norm.mean[0] == pytest.approx(fluid.mean())
    assert norm.std[0] == pytest.approx(fluid.std())


def test_streaming_matches_batch() -> None:
    data = RNG.normal(5.0, 3.0, size=(30, 2, 6, 7)).astype(np.float32)
    mask = RNG.random((30, 6, 7)) > 0.2
    batch = ChannelNormaliser.fit(data, ("a", "b"), mask=mask)
    stats = RunningChannelStats(2)
    for i in range(0, 30, 7):
        stats.update(data[i : i + 7], mask[i : i + 7])
    streamed = stats.normaliser(("a", "b"))
    np.testing.assert_allclose(streamed.mean, batch.mean, rtol=1e-12)
    np.testing.assert_allclose(streamed.std, batch.std, rtol=1e-12)


def test_dict_round_trip_and_dtype_preserved() -> None:
    norm = ChannelNormaliser(("u", "v"), (0.5, -1.0), (2.0, 4.0))
    again = ChannelNormaliser.from_dict(norm.to_dict())
    assert again == norm
    x = np.ones((2, 2, 3, 3), dtype=np.float32)
    assert norm.encode(x).dtype == np.float32


def test_invalid_std_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        ChannelNormaliser(("u",), (0.0,), (0.0,))
    with pytest.raises(ValueError, match="no data"):
        RunningChannelStats(1).normaliser(("u",))
