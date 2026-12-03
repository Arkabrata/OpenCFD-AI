from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from opencfd.data.io import SplitReader, SplitWriter, file_sha256

SHAPES = {"8x4": (4, 8), "16x8": (8, 16)}


def write_example(path: Path, n: int = 3) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    fields = rng.normal(size=(n, 3, 4, 8)).astype(np.float32)
    with SplitWriter(path, n, SHAPES, {"dataset": "unit", "spec": {"a": [1, 2]}}) as w:
        for i in range(n):
            grids = {
                key: {
                    "fields": fields[i] if key == "8x4" else np.zeros((3, ny, nx), np.float32),
                    "sdf": np.full((ny, nx), i, np.float32),
                    "mask": np.ones((ny, nx), np.uint8),
                }
                for key, (ny, nx) in SHAPES.items()
            }
            params = np.array([10.0 + i, 0.1, 0.2, 0.2])
            targets = {"drag": 5.0 + i, "lift": 0.01}
            meta = {"newton_iterations": 5, "continuation_used": False}
            w.write(i, f"x-{i:05d}", params, grids, targets, meta)
    return {"fields": fields}


def test_round_trip(tmp_path: Path) -> None:
    expected = write_example(tmp_path / "s.h5")
    with SplitReader(tmp_path / "s.h5") as r:
        assert len(r) == 3
        assert r.case_ids == ["x-00000", "x-00001", "x-00002"]
        assert set(r.grid_keys) == set(SHAPES)
        np.testing.assert_array_equal(r.fields("8x4"), expected["fields"])
        np.testing.assert_array_equal(r.fields("8x4", 1), expected["fields"][1])
        assert r.sdf("16x8", 2).shape == (8, 16)
        np.testing.assert_array_equal(r.targets["drag"], [5.0, 6.0, 7.0])
        np.testing.assert_array_equal(r.meta["newton_iterations"], [5, 5, 5])
        assert r.attrs["dataset"] == "unit"
        assert r.params[2, 0] == 12.0


def test_identical_content_gives_identical_hash(tmp_path: Path) -> None:
    write_example(tmp_path / "a.h5")
    write_example(tmp_path / "b.h5")
    assert file_sha256(tmp_path / "a.h5") == file_sha256(tmp_path / "b.h5")


def test_out_of_order_and_incomplete_writes_fail(tmp_path: Path) -> None:
    w = SplitWriter(tmp_path / "c.h5", 2, {"8x4": (4, 8)}, {})
    grids = {
        "8x4": {"fields": np.zeros((3, 4, 8)), "sdf": np.zeros((4, 8)), "mask": np.ones((4, 8))}
    }
    with pytest.raises(ValueError, match="in order"):
        w.write(1, "a", np.zeros(4), grids, {}, {})
    w.write(0, "a", np.zeros(4), grids, {}, {})
    with pytest.raises(ValueError, match="wrote 1 of 2"):
        w.close()
