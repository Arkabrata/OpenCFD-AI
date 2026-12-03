"""PyTorch dataset over a steady split file (requires the ``train`` extra).

Each item is a dict of tensors:

* ``inputs``  ``(5, ny, nx)`` float32, see :mod:`opencfd.data.encoding`;
* ``target``  ``(3, ny, nx)`` float32, standardised u, v, p (zero in the solid);
* ``mask``    ``(1, ny, nx)`` float32, 1 in the fluid;
* ``index``   int64, position of the case in the split file.

The HDF5 file is opened lazily in each process (h5py handles cannot be pickled into
DataLoader workers). ``preload=True`` reads the whole split into memory once, which is
faster for small splits and for repeated evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from opencfd.data.encoding import Normalisation, encode_inputs, encode_targets
from opencfd.data.io import SplitReader
from opencfd.geometry import DFG_CHANNEL, CartesianGrid


class SteadyFieldDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        path: str | Path,
        normalisation: Normalisation,
        *,
        grid: str = "512x96",
        limit: int | None = None,
        preload: bool = False,
    ) -> None:
        self.path = Path(path)
        self.norm = normalisation
        self.grid_key = grid
        nx, ny = (int(v) for v in grid.split("x"))
        self.grid = CartesianGrid(DFG_CHANNEL, nx, ny)
        with SplitReader(self.path) as reader:
            if grid not in reader.grid_keys:
                raise ValueError(f"{path} has no grid {grid}; available: {reader.grid_keys}")
            n = len(reader) if limit is None else min(limit, len(reader))
            self.params: np.ndarray[Any, Any] = reader.params[:n].copy()
            self.case_ids = reader.case_ids[:n]
            self.targets = {k: v[:n].copy() for k, v in reader.targets.items()}
            self._cache: tuple[Any, Any, Any] | None = None
            if preload:
                self._cache = (
                    reader.fields(grid, slice(0, n)),
                    reader.sdf(grid, slice(0, n)),
                    reader.mask(grid, slice(0, n)),
                )
        self._reader: SplitReader | None = None

    def __len__(self) -> int:
        return len(self.case_ids)

    def raw(
        self, index: int
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Physical (non-dimensional) fields, SDF and mask of one case."""
        if self._cache is not None:
            f, s, m = self._cache
            return f[index], s[index], m[index]
        if self._reader is None:
            self._reader = SplitReader(self.path)
        r = self._reader
        return (
            r.fields(self.grid_key, index),
            r.sdf(self.grid_key, index),
            r.mask(self.grid_key, index),
        )

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        fields, sdf, mask = self.raw(index)
        inputs = encode_inputs(sdf, mask, float(self.params[index, 0]), self.grid, self.norm)
        target = encode_targets(fields, mask, self.norm)
        return {
            "inputs": torch.from_numpy(inputs),
            "target": torch.from_numpy(np.ascontiguousarray(target)),
            "mask": torch.from_numpy(mask.astype(np.float32))[None],
            "index": torch.tensor(index, dtype=torch.int64),
        }

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_reader"] = None  # reopened lazily in the worker process
        return state

    def close(self) -> None:
        if self._reader is not None:
            self._reader.close()
            self._reader = None
