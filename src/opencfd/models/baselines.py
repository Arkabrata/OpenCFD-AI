"""Non-neural baselines ("Model 0", plan §6). Every neural model is compared against these.

All three work on physical non-dimensional fields ``(N, 3, ny, nx)`` and parameters
``(N, 4) = (Re, D, cx, cy)``, and return predictions multiplied by the query's fluid
mask, so solid cells are zero exactly as in the data.

* :class:`MeanFieldBaseline` — the training mean, per grid cell (over the training cases
  in which that cell is fluid). The floor any model must beat.
* :class:`NearestNeighbourBaseline` — the field of the closest training case in scaled
  parameter space. Strong in dense regions; its error measures how much the solution
  changes between neighbouring samples.
* :class:`PODRBFBaseline` — proper orthogonal decomposition of the standardised training
  fields plus radial-basis-function interpolation of the modal coefficients in parameter
  space: a classical reduced-order model. If a network cannot beat it in-distribution,
  that is a finding to report, not hide.

Parameters are scaled to ``[0, 1]`` with the training ranges, using ``log Re`` because
the flow changes roughly geometrically with Re.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

Array = np.ndarray[Any, Any]


class ParameterScaler:
    """``(Re, D, cx, cy) → (log Re, D, cx, cy)`` scaled to ``[0, 1]`` on the fitted range."""

    def __init__(self, params: Array) -> None:
        z = self._features(params)
        self.low = z.min(axis=0)
        self.span = np.maximum(z.max(axis=0) - self.low, 1e-12)

    @staticmethod
    def _features(params: Array) -> Array:
        p = np.asarray(params, dtype=np.float64).copy()
        p[:, 0] = np.log(p[:, 0])
        return p

    def __call__(self, params: Array) -> Array:
        out: Array = (self._features(params) - self.low) / self.span
        return out


def _apply_mask(fields: Array, masks: Array) -> Array:
    m = np.asarray(masks, dtype=np.float32)[:, None]
    out: Array = (fields * m).astype(np.float32)
    return out


class MeanFieldBaseline:
    name = "mean"

    def fit(self, params: Array, fields: Array, masks: Array) -> MeanFieldBaseline:
        m = np.asarray(masks, dtype=np.float64)[:, None]
        total = np.sum(np.asarray(fields, dtype=np.float64) * m, axis=0)
        count = np.sum(m, axis=0)
        self.mean = np.where(count > 0, total / np.maximum(count, 1), 0.0).astype(np.float32)
        return self

    def predict(self, params: Array, masks: Array) -> Array:
        n = len(params)
        return _apply_mask(np.broadcast_to(self.mean, (n, *self.mean.shape)), masks)


class NearestNeighbourBaseline:
    name = "nearest_neighbour"

    def fit(self, params: Array, fields: Array, masks: Array) -> NearestNeighbourBaseline:
        self.scaler = ParameterScaler(params)
        self.tree = cKDTree(self.scaler(params))
        self.fields = np.asarray(fields, dtype=np.float32)
        return self

    def predict(self, params: Array, masks: Array) -> Array:
        _, idx = self.tree.query(self.scaler(params))
        return _apply_mask(self.fields[np.asarray(idx)], masks)


@dataclass
class PODRBFBaseline:
    """POD of standardised fields + thin-plate-spline RBF interpolation of coefficients.

    Args:
        energy: keep the fewest modes that capture this fraction of the variance.
        max_modes: upper limit on the number of modes.
        smoothing: RBF smoothing (0 interpolates the training coefficients exactly).
    """

    energy: float = 0.9999
    max_modes: int = 64
    smoothing: float = 0.0
    kernel: str = "thin_plate_spline"
    name: str = field(default="pod_rbf", init=False)

    def fit(self, params: Array, fields: Array, masks: Array) -> PODRBFBaseline:
        # float32 and in-place updates: the training matrix is ~0.6 GB at 1000 x 512 x 96 x 3.
        x = np.array(fields, dtype=np.float32)
        n, c, h, w = x.shape
        m = np.asarray(masks, dtype=np.float32)[:, None]
        count = float(np.sum(m))
        # Standardise per channel over fluid cells so u, v and p carry comparable weight.
        self.ch_mean = np.array(
            [float(np.sum(x[:, i : i + 1] * m, dtype=np.float64)) / count for i in range(c)]
        )
        self.ch_std = np.array(
            [
                np.sqrt(
                    float(np.sum(m * (x[:, i : i + 1] - self.ch_mean[i]) ** 2, dtype=np.float64))
                    / count
                )
                for i in range(c)
            ]
        )
        x -= self.ch_mean[None, :, None, None].astype(np.float32)
        x /= self.ch_std[None, :, None, None].astype(np.float32)
        x *= m
        x = x.reshape(n, -1)
        self.mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
        x -= self.mean
        # Snapshot POD via the n x n Gram matrix: cheap when n << number of grid values.
        gram = (x @ x.T).astype(np.float64)
        evals, evecs = np.linalg.eigh(gram)
        order = np.argsort(evals)[::-1]
        evals, evecs = np.clip(evals[order], 0.0, None), evecs[:, order]
        cumulative = np.cumsum(evals) / np.sum(evals)
        k = int(min(self.max_modes, np.searchsorted(cumulative, self.energy) + 1, n - 1))
        self.n_modes = k
        self.captured_energy = float(cumulative[k - 1])
        sigma = np.sqrt(evals[:k])
        self.modes = ((x.T @ evecs[:, :k].astype(np.float32)) / sigma).astype(np.float32)
        coeffs = (x @ self.modes).astype(np.float64)  # (n, k)
        self.shape = (c, h, w)
        self.scaler = ParameterScaler(params)
        self.rbf = RBFInterpolator(
            self.scaler(params), coeffs, kernel=self.kernel, smoothing=self.smoothing
        )
        return self

    def predict(self, params: Array, masks: Array) -> Array:
        coeffs = self.rbf(self.scaler(params))
        z = (coeffs @ self.modes.T + self.mean).reshape(len(params), *self.shape)
        f = z * self.ch_std[None, :, None, None] + self.ch_mean[None, :, None, None]
        return _apply_mask(f, masks)


def select_pod_rbf(
    train: tuple[Array, Array, Array],
    val: tuple[Array, Array, Array],
    modes: tuple[int, ...] = (32, 64, 128, 256, 512),
) -> tuple[PODRBFBaseline, list[dict[str, float]]]:
    """Fit POD-RBF for each mode count on ``train``; keep the best on ``val`` (mean rel. L2).

    ``train`` and ``val`` are ``(params, fields, masks)``. The test split is never used
    for this choice. Returns the selected (refitted) model and the sweep.
    """
    from opencfd.evaluation.metrics import relative_l2

    sweep: list[dict[str, float]] = []
    for k in modes:
        model = PODRBFBaseline(energy=1.0, max_modes=k).fit(*train)
        rel = relative_l2(model.predict(val[0], val[2]), val[1], val[2])
        sweep.append(
            {
                "modes": float(k),
                "captured_energy": model.captured_energy,
                "val_rel_l2_mean": float(rel.mean()),
            }
        )
    best = int(min(sweep, key=lambda r: r["val_rel_l2_mean"])["modes"])
    return PODRBFBaseline(energy=1.0, max_modes=best).fit(*train), sweep
