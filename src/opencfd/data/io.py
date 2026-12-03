"""HDF5 storage of dataset splits (ADR-0006, schema in docs/datasets/steady-v1.md).

One file per split::

    /case_id                      (N,)          UTF-8 strings
    /params                       (N, 4)        float64   Re, D (m), cx (m), cy (m)
    /targets/<name>               (N,)          float64   FEM drag, lift, ...
    /meta/<name>                  (N,)          per-case solver diagnostics
    /grid_<nx>x<ny>/fields        (N, 3, ny, nx) float32  u/Ū, v/Ū, p/(ρŪ²)
    /grid_<nx>x<ny>/sdf           (N, ny, nx)   float32   signed distance (m)
    /grid_<nx>x<ny>/mask          (N, ny, nx)   uint8     1 = fluid

File attributes hold the schema version, dataset spec, grid extents and provenance.
Field datasets are chunked one sample per chunk and gzip-compressed (with byte shuffle),
so random single-sample reads stay cheap.

Datasets are created without HDF5 timestamps, so identical content gives an identical
file hash. Files are written case by case (``SplitWriter``) so a split never has to fit in memory.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import h5py
import numpy as np

SCHEMA_VERSION = 1
FIELD_NAMES: tuple[str, ...] = ("u", "v", "p")
Array = np.ndarray[Any, Any]


def grid_group(key: str) -> str:
    return f"grid_{key}"


class SplitWriter:
    """Write ``n`` cases into a new HDF5 file, one case at a time."""

    def __init__(
        self,
        path: str | Path,
        n: int,
        grid_shapes: Mapping[str, tuple[int, int]],
        attrs: Mapping[str, Any],
        *,
        compression_level: int = 4,
    ) -> None:
        self.path = Path(path)
        self.n = n
        self._file = h5py.File(self.path, "w")
        self._file.attrs["schema_version"] = SCHEMA_VERSION
        self._file.attrs["field_names"] = json.dumps(FIELD_NAMES)
        for key, value in attrs.items():
            self._file.attrs[key] = (
                value if isinstance(value, str | int | float) else json.dumps(value)
            )
        self._file.create_dataset("case_id", (n,), dtype=h5py.string_dtype(), track_times=False)
        self._file.create_dataset("params", (n, 4), dtype=np.float64, track_times=False)
        opts: dict[str, Any] = {
            "compression": "gzip",
            "compression_opts": compression_level,
            "shuffle": True,
            "track_times": False,
        }
        for key, (ny, nx) in grid_shapes.items():
            g = self._file.create_group(grid_group(key))
            g.create_dataset("fields", (n, 3, ny, nx), np.float32, chunks=(1, 3, ny, nx), **opts)
            g.create_dataset("sdf", (n, ny, nx), np.float32, chunks=(1, ny, nx), **opts)
            g.create_dataset("mask", (n, ny, nx), np.uint8, chunks=(1, ny, nx), **opts)
        self._targets: dict[str, list[float]] = {}
        self._meta: dict[str, list[Any]] = {}
        self._written = 0

    def write(
        self,
        index: int,
        case_id: str,
        params: Array,
        grids: Mapping[str, Mapping[str, Array]],
        targets: Mapping[str, float],
        meta: Mapping[str, Any],
    ) -> None:
        if index != self._written:
            raise ValueError(
                f"cases must be written in order: expected {self._written}, got {index}"
            )
        self._file["case_id"][index] = case_id
        self._file["params"][index] = params
        for key, arrays in grids.items():
            g = self._file[grid_group(key)]
            for name in ("fields", "sdf", "mask"):
                g[name][index] = arrays[name]
        for name, value in targets.items():
            self._targets.setdefault(name, []).append(float(value))
        for name, value in meta.items():
            self._meta.setdefault(name, []).append(value)
        self._written += 1

    def close(self) -> None:
        if self._written != self.n:
            self._file.close()
            raise ValueError(f"{self.path}: wrote {self._written} of {self.n} cases")
        for name, values in self._targets.items():
            self._file.create_dataset(
                f"targets/{name}", data=np.asarray(values, dtype=np.float64), track_times=False
            )
        for name, values in self._meta.items():
            self._file.create_dataset(f"meta/{name}", data=np.asarray(values), track_times=False)
        self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.close()
        else:
            self._file.close()


class SplitReader:
    """Read a split file. Small arrays are loaded eagerly; fields are read on demand."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._file = h5py.File(self.path, "r")
        version = int(self._file.attrs["schema_version"])
        if version != SCHEMA_VERSION:
            raise ValueError(f"{path}: schema version {version}, expected {SCHEMA_VERSION}")
        self.case_ids: list[str] = [
            s.decode() if isinstance(s, bytes) else s for s in self._file["case_id"][:]
        ]
        self.params: Array = self._file["params"][:]
        self.targets: dict[str, Array] = {k: v[:] for k, v in self._file["targets"].items()}
        self.meta: dict[str, Array] = {k: v[:] for k, v in self._file["meta"].items()}
        self.grid_keys: tuple[str, ...] = tuple(
            k.removeprefix("grid_") for k in self._file if k.startswith("grid_")
        )

    @property
    def attrs(self) -> dict[str, Any]:
        return dict(self._file.attrs)

    def __len__(self) -> int:
        return len(self.case_ids)

    def fields(self, grid: str, index: int | slice | Array = slice(None)) -> Array:
        return self._read(grid, "fields", index)

    def sdf(self, grid: str, index: int | slice | Array = slice(None)) -> Array:
        return self._read(grid, "sdf", index)

    def mask(self, grid: str, index: int | slice | Array = slice(None)) -> Array:
        return self._read(grid, "mask", index)

    def _read(self, grid: str, name: str, index: int | slice | Array) -> Array:
        data: Array = self._file[grid_group(grid)][name][index]
        return data

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()
