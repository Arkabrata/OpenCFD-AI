from __future__ import annotations

import itertools

import numpy as np
import pytest

from opencfd.data.sampling import (
    STEADY_V1,
    DatasetSpec,
    ParameterBox,
    SplitSpec,
    case_ids,
    check_no_leakage,
    geometry_for,
)

BOX = ParameterBox(reynolds=(10.0, 35.0), diameter=(0.06, 0.12), cx=(0.15, 0.35), cy=(0.15, 0.26))


def test_box_rejects_empty_interval() -> None:
    with pytest.raises(ValueError, match="reynolds"):
        ParameterBox(reynolds=(5.0, 5.0), diameter=(0.06, 0.12), cx=(0.1, 0.2), cy=(0.1, 0.2))


def test_sample_is_inside_box_and_deterministic() -> None:
    a = BOX.sample(300, seed=7)
    assert a.shape == (300, 4)
    assert np.all(BOX.contains(a))
    np.testing.assert_array_equal(a, BOX.sample(300, seed=7))
    assert not np.array_equal(a, BOX.sample(300, seed=8))


def test_sobol_prefix_is_stable() -> None:
    # Drawing more points keeps the first ones: adding cases never reshuffles old ones.
    np.testing.assert_array_equal(BOX.sample(100, seed=3), BOX.sample(128, seed=3)[:100])


def test_sobol_covers_box_evenly() -> None:
    pts = (BOX.sample(256, seed=1) - BOX.lows) / (BOX.highs - BOX.lows)
    # Every one of the 4 x 4 bins in the (Re, D) projection is hit.
    counts, _, _ = np.histogram2d(pts[:, 0], pts[:, 1], bins=4, range=[[0, 1], [0, 1]])
    assert np.min(counts) >= 8


def test_steady_v1_split_sizes_and_no_leakage() -> None:
    cases = STEADY_V1.cases()
    assert {k: len(v) for k, v in cases.items()} == {
        "train": 1000,
        "val": 150,
        "test": 150,
        "ood_re": 100,
        "ood_geometry": 100,
    }
    check_no_leakage(STEADY_V1, cases)


def test_steady_v1_cases_are_reproducible() -> None:
    a, b = STEADY_V1.cases(), STEADY_V1.cases()
    for name in a:
        np.testing.assert_array_equal(a[name], b[name])


def test_ood_splits_are_outside_the_id_box() -> None:
    cases = STEADY_V1.cases()
    id_box = STEADY_V1.in_distribution
    assert np.all(cases["ood_re"][:, 0] >= id_box.reynolds[1])
    assert np.all(cases["ood_geometry"][:, 1] >= id_box.diameter[1])


def test_leakage_check_detects_shared_case() -> None:
    cases = STEADY_V1.cases()
    cases["val"] = cases["val"].copy()
    cases["val"][0] = cases["train"][0]
    with pytest.raises(ValueError, match="appears in splits"):
        check_no_leakage(STEADY_V1, cases)


def test_leakage_check_detects_in_distribution_ood_case() -> None:
    cases = STEADY_V1.cases()
    cases["ood_re"] = cases["ood_re"].copy()
    cases["ood_re"][0] = cases["train"][0] * np.array([1.0, 1.0, 1.0, 1.0]) + 1e-9
    with pytest.raises(ValueError, match=r"outside its box|in-distribution"):
        check_no_leakage(STEADY_V1, cases)


def test_spec_rejects_box_outside_family() -> None:
    with pytest.raises(ValueError, match="not inside the family"):
        DatasetSpec(
            name="bad",
            family=BOX,
            in_distribution=BOX,
            id_counts={"train": 4},
            ood=(
                SplitSpec(
                    "ood", ParameterBox((35.0, 40.0), (0.06, 0.12), (0.15, 0.35), (0.15, 0.26)), 2
                ),
            ),
            seed=0,
        )


def test_every_family_corner_is_a_valid_geometry() -> None:
    fam = STEADY_V1.family
    for corner in itertools.product(fam.reynolds, fam.diameter, fam.cx, fam.cy):
        geometry = geometry_for(np.array(corner))  # raises if too close to a wall
        assert 0.14 < geometry.blockage_ratio < 0.35


def test_case_ids() -> None:
    assert case_ids("val", 3) == ["val-00000", "val-00001", "val-00002"]
