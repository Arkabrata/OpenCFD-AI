"""Parameter sampling and case splits for the steady cylinder dataset (ADR-0013, ADR-0014).

A case is the 4-vector ``(Re, D, cx, cy)``:

* ``Re = Ū D / ν``, the Reynolds number on the cylinder diameter;
* ``D``, the cylinder diameter (m);
* ``(cx, cy)``, the cylinder centre (m) in the fixed DFG channel ``2.2 x 0.41``.

Splits are by *case*, never by grid point or snapshot, so no part of a test case is
ever seen in training. The two out-of-distribution (OOD) splits are drawn from boxes that
are disjoint from the in-distribution (ID) box by construction.

Points come from scrambled Sobol sequences (``scipy.stats.qmc``), which fill the box much
more evenly than i.i.d. uniform samples at the same count.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.stats import qmc

from opencfd.geometry.shapes import DFG_CHANNEL, Channel, Circle, CylinderInChannel

PARAMETER_NAMES: tuple[str, ...] = ("reynolds", "diameter", "cx", "cy")
ParamArray = np.ndarray[Any, np.dtype[np.float64]]


@dataclass(frozen=True, slots=True)
class ParameterBox:
    """Axis-aligned box in ``(Re, D, cx, cy)``; each entry is a ``(low, high)`` pair."""

    reynolds: tuple[float, float]
    diameter: tuple[float, float]
    cx: tuple[float, float]
    cy: tuple[float, float]

    def __post_init__(self) -> None:
        for name in PARAMETER_NAMES:
            lo, hi = getattr(self, name)
            if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                raise ValueError(f"{name}: need finite low < high, got ({lo}, {hi})")

    @property
    def lows(self) -> ParamArray:
        return np.array([getattr(self, n)[0] for n in PARAMETER_NAMES], dtype=np.float64)

    @property
    def highs(self) -> ParamArray:
        return np.array([getattr(self, n)[1] for n in PARAMETER_NAMES], dtype=np.float64)

    def contains(self, params: ParamArray) -> np.ndarray[Any, np.dtype[np.bool_]]:
        """Row-wise test of ``params`` (shape ``(n, 4)``) against the closed box."""
        p = np.atleast_2d(params)
        return np.all((p >= self.lows) & (p <= self.highs), axis=1)

    def sample(self, n: int, seed: int) -> ParamArray:
        """``n`` scrambled-Sobol points in the box, deterministic for a given ``seed``.

        Draws the next power of two and keeps the first ``n`` points, which preserves the
        low-discrepancy prefix property without SciPy's balance warning.
        """
        if n < 1:
            raise ValueError(f"n must be positive, got {n}")
        sobol = qmc.Sobol(d=len(PARAMETER_NAMES), scramble=True, rng=np.random.default_rng(seed))
        unit = sobol.random_base2(max(0, math.ceil(math.log2(n))))[:n]
        scaled: ParamArray = qmc.scale(unit, self.lows, self.highs)
        return scaled


def geometry_for(params: ParamArray, channel: Channel = DFG_CHANNEL) -> CylinderInChannel:
    """The cylinder-in-channel geometry for one parameter row ``(Re, D, cx, cy)``."""
    _, d, cx, cy = (float(v) for v in params)
    return CylinderInChannel(channel=channel, cylinder=Circle(cx=cx, cy=cy, diameter=d))


@dataclass(frozen=True, slots=True)
class SplitSpec:
    name: str
    box: ParameterBox
    count: int


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    """Everything needed to regenerate the list of cases bit-for-bit."""

    name: str
    family: ParameterBox
    """The full family the ADR-0012 stability check covers; every split lies inside it."""
    in_distribution: ParameterBox
    id_counts: dict[str, int]
    """Sizes of the splits that partition one Sobol set from the ID box (train/val/test)."""
    ood: tuple[SplitSpec, ...]
    seed: int
    resolution_splits: tuple[str, ...] = ()
    """Splits that are also stored at the coarse and fine study grids."""
    notes: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        boxes = [self.in_distribution, *(s.box for s in self.ood)]
        for box in boxes:
            if not (
                np.all(box.lows >= self.family.lows) and np.all(box.highs <= self.family.highs)
            ):
                raise ValueError(f"{box} is not inside the family box {self.family}")

    @property
    def split_names(self) -> tuple[str, ...]:
        return (*self.id_counts, *(s.name for s in self.ood))

    def cases(self) -> dict[str, ParamArray]:
        """Parameter arrays per split, deterministic for ``seed``.

        The ID splits are a seeded random partition of one Sobol set, so train, val and
        test share a distribution but no case.
        """
        n_id = sum(self.id_counts.values())
        id_points = self.in_distribution.sample(n_id, self.seed)
        order = np.random.default_rng(self.seed + 1).permutation(n_id)
        out: dict[str, ParamArray] = {}
        start = 0
        for name, count in self.id_counts.items():
            out[name] = id_points[np.sort(order[start : start + count])]
            start += count
        for k, split in enumerate(self.ood):
            out[split.name] = split.box.sample(split.count, self.seed + 100 + k)
        return out


def case_ids(split: str, n: int) -> list[str]:
    return [f"{split}-{i:05d}" for i in range(n)]


def check_no_leakage(spec: DatasetSpec, cases: dict[str, ParamArray]) -> None:
    """Raise ``ValueError`` if any case appears in two splits or an OOD case is in-distribution.

    Checks:
      * no parameter row is shared between splits (exact match);
      * every OOD case lies outside the ID box;
      * every case lies inside its own split's box and inside the family box.
    """
    seen: dict[tuple[float, ...], str] = {}
    for name, params in cases.items():
        for row in params:
            key = tuple(float(v) for v in row)
            if key in seen and seen[key] != name:
                raise ValueError(f"case {key} appears in splits {seen[key]!r} and {name!r}")
            seen[key] = name
        if not np.all(spec.family.contains(params)):
            raise ValueError(f"split {name!r} has cases outside the family box")
    for name in spec.id_counts:
        if not np.all(spec.in_distribution.contains(cases[name])):
            raise ValueError(f"split {name!r} has cases outside the ID box")
    for split in spec.ood:
        params = cases[split.name]
        if not np.all(split.box.contains(params)):
            raise ValueError(f"split {split.name!r} has cases outside its box")
        if np.any(_strictly_inside(spec.in_distribution, params)):
            raise ValueError(f"OOD split {split.name!r} has in-distribution cases")


def _strictly_inside(box: ParameterBox, params: ParamArray) -> np.ndarray[Any, np.dtype[np.bool_]]:
    p = np.atleast_2d(params)
    return np.all((p > box.lows) & (p < box.highs), axis=1)


# ---------------------------------------------------------------- steady dataset v1
# Steady range [10, 30] (ADR-0014): the least stable family member sheds from Re_c ≈ 36.5.
_RE_ID = (10.0, 26.0)
_RE_OOD = (26.0, 30.0)
_D_ID = (0.06, 0.12)
_D_OOD = (0.12, 0.14)
_CX = (0.15, 0.35)
_CY = (0.15, 0.26)

STEADY_V1 = DatasetSpec(
    name="steady-v1",
    family=ParameterBox(reynolds=(10.0, 30.0), diameter=(0.06, 0.14), cx=_CX, cy=_CY),
    in_distribution=ParameterBox(reynolds=_RE_ID, diameter=_D_ID, cx=_CX, cy=_CY),
    id_counts={"train": 1000, "val": 150, "test": 150},
    ood=(
        SplitSpec("ood_re", ParameterBox(reynolds=_RE_OOD, diameter=_D_ID, cx=_CX, cy=_CY), 100),
        SplitSpec(
            "ood_geometry", ParameterBox(reynolds=_RE_ID, diameter=_D_OOD, cx=_CX, cy=_CY), 100
        ),
    ),
    seed=20261203,
    resolution_splits=("test",),
    notes={
        "ood_re": "Re extrapolation above the training maximum, same geometry range.",
        "ood_geometry": "Diameters (blockage 0.29-0.34) above the training maximum.",
    },
)
