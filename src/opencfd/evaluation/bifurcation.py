"""Locate a Hopf bifurcation from growth rates measured at several Reynolds numbers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from opencfd.physics.nondim import FloatArray


@dataclass(frozen=True, slots=True)
class CriticalReynolds:
    quadratic: float
    """Root of a quadratic fit through the (up to) four points nearest the sign change."""
    bracket: float
    """Linear interpolation between the two points bracketing the sign change."""

    @property
    def spread(self) -> float:
        """Difference of the two estimates: a rough uncertainty, on top of mesh error."""
        return abs(self.quadratic - self.bracket)


def critical_reynolds(reynolds: FloatArray, growth_rate: FloatArray) -> CriticalReynolds | None:
    """Zero crossing of σ(Re) from stable (σ < 0) to unstable (σ > 0), or ``None``.

    With fewer than four points the quadratic estimate falls back to the bracket.
    """
    order = np.argsort(reynolds)
    re = np.asarray(reynolds, dtype=np.float64)[order]
    sigma = np.asarray(growth_rate, dtype=np.float64)[order]
    change = np.flatnonzero(np.diff(np.sign(sigma)) > 0)
    if change.size == 0:
        return None
    k = int(change[0])
    bracket = float(re[k] - sigma[k] * (re[k + 1] - re[k]) / (sigma[k + 1] - sigma[k]))
    if len(re) < 4:
        return CriticalReynolds(quadratic=bracket, bracket=bracket)
    lo = max(0, min(k - 1, len(re) - 4))
    coeffs = np.polyfit(re[lo : lo + 4], sigma[lo : lo + 4], 2)
    roots = [float(r.real) for r in np.roots(coeffs) if abs(r.imag) < 1e-12]
    in_bracket = [r for r in roots if re[k] <= r <= re[k + 1]]
    return CriticalReynolds(quadratic=in_bracket[0] if in_bracket else bracket, bracket=bracket)
