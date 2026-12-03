"""Analysis of force-coefficient time series: peaks, periodic statistics and growth rates.

All functions take uniformly or non-uniformly sampled signals ``y(t)`` as 1D arrays.
Peaks are refined by fitting a parabola through the three samples around each discrete
maximum, so peak times and values are accurate to well below the sampling interval for
smooth signals (error ~ O(Δt³) in the value for a sinusoid).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from opencfd.physics.nondim import FloatArray


@dataclass(frozen=True, slots=True)
class Peaks:
    times: FloatArray
    values: FloatArray


def find_peaks(t: FloatArray, y: FloatArray, *, minima: bool = False) -> Peaks:
    """Strict local maxima (or minima) of ``y``, refined by parabolic interpolation."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if t.shape != y.shape or t.ndim != 1:
        raise ValueError("t and y must be 1D arrays of equal length")
    s = -y if minima else y
    i = np.flatnonzero((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:])) + 1
    if i.size == 0:
        return Peaks(np.empty(0), np.empty(0))
    t0, t1, t2 = t[i - 1], t[i], t[i + 1]
    y0, y1, y2 = s[i - 1], s[i], s[i + 1]
    # Vertex of the parabola through (t0, y0), (t1, y1), (t2, y2).
    d01, d12 = t0 - t1, t1 - t2
    denom = d01 * d12 * (t0 - t2)
    a = (t2 * (y1 - y0) + t1 * (y0 - y2) + t0 * (y2 - y1)) / denom
    b = (t2**2 * (y0 - y1) + t1**2 * (y2 - y0) + t0**2 * (y1 - y2)) / denom
    c = (t1 * t2 * (t1 - t2) * y0 + t2 * t0 * (t2 - t0) * y1 + t0 * t1 * (t0 - t1) * y2) / denom
    with np.errstate(divide="ignore", invalid="ignore"):
        tv = np.where(a != 0.0, -b / (2.0 * a), t1)
    tv = np.clip(tv, t0, t2)
    yv = a * tv**2 + b * tv + c
    return Peaks(times=tv, values=-yv if minima else yv)


@dataclass(frozen=True, slots=True)
class PeriodicStatistics:
    """Statistics of a (near-)periodic signal over its last ``n_periods`` periods."""

    period: float
    frequency: float
    maximum: float
    minimum: float
    mean: float
    amplitude: float
    """Half of peak-to-trough."""
    n_periods: int
    peak_spread: float
    """Relative spread of the maxima used: (max - min) / |mean of maxima|. Small when periodic."""


def periodic_statistics(t: FloatArray, y: FloatArray, n_periods: int = 3) -> PeriodicStatistics:
    """Period, extrema and mean over the last ``n_periods`` full periods of ``y``.

    The period is measured between successive maxima. The mean is the time average over
    exactly ``n_periods`` periods (trapezoidal rule between the bounding maxima).
    """
    maxima = find_peaks(t, y)
    minima = find_peaks(t, y, minima=True)
    if maxima.times.size < n_periods + 1:
        raise ValueError(
            f"need at least {n_periods + 1} maxima for {n_periods} periods, "
            f"found {maxima.times.size}"
        )
    pt, pv = maxima.times[-(n_periods + 1) :], maxima.values[-(n_periods + 1) :]
    period = float(np.mean(np.diff(pt)))
    # Integrate over exactly n_periods: interior samples plus interpolated end points.
    inside = (t > pt[0]) & (t < pt[-1])
    tw = np.concatenate([[pt[0]], t[inside], [pt[-1]]])
    yw = np.concatenate([[np.interp(pt[0], t, y)], y[inside], [np.interp(pt[-1], t, y)]])
    mean = float(np.trapezoid(yw, tw) / (pt[-1] - pt[0]))
    in_window = (minima.times >= pt[0]) & (minima.times <= pt[-1])
    lo = float(np.min(minima.values[in_window])) if np.any(in_window) else float(np.min(y))
    hi = float(np.max(pv))
    return PeriodicStatistics(
        period=period,
        frequency=1.0 / period,
        maximum=hi,
        minimum=lo,
        mean=mean,
        amplitude=0.5 * (hi - lo),
        n_periods=n_periods,
        peak_spread=float((np.max(pv) - np.min(pv)) / abs(np.mean(pv))),
    )


@dataclass(frozen=True, slots=True)
class GrowthRate:
    rate: float
    """σ in 1/s: amplitude ~ exp(σ t). Positive = growing (unstable)."""
    r_squared: float
    n_peaks: int


def oscillation_growth_rate(
    t: FloatArray,
    y: FloatArray,
    *,
    t_start: float = 0.0,
    t_end: float | None = None,
    max_amplitude: float | None = None,
    min_amplitude: float | None = None,
) -> GrowthRate:
    """Exponential growth rate of the oscillation envelope of ``y`` in ``[t_start, t_end]``.

    The envelope is sampled at successive extrema as half the |difference| between each
    maximum and the neighbouring minimum, which removes any slowly varying mean. A
    least-squares line through ``log(envelope)`` vs time gives ``σ``.

    ``max_amplitude`` keeps only the envelope samples before the amplitude first exceeds
    this value, i.e. the linear-growth phase before nonlinear saturation.

    ``min_amplitude`` keeps only the samples before the amplitude first drops below this
    value. A strongly damped oscillation eventually decays into round-off noise, whose
    flat envelope would otherwise bias the fitted rate towards zero.
    """
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    sel = (t >= t_start) & (t <= (t_end if t_end is not None else t[-1]))
    t, y = t[sel], y[sel]
    maxima, minima = find_peaks(t, y), find_peaks(t, y, minima=True)
    times: list[float] = []
    amps: list[float] = []
    for tm, vm in zip(maxima.times, maxima.values, strict=True):
        after = minima.times > tm
        if not np.any(after):
            break
        j = int(np.argmax(after))
        times.append(0.5 * (tm + minima.times[j]))
        amps.append(0.5 * abs(vm - minima.values[j]))
    if max_amplitude is not None:
        above = np.flatnonzero(np.asarray(amps) > max_amplitude)
        if above.size:
            times, amps = times[: above[0]], amps[: above[0]]
    if min_amplitude is not None:
        below = np.flatnonzero(np.asarray(amps) < min_amplitude)
        if below.size:
            times, amps = times[: below[0]], amps[: below[0]]
    if len(times) < 3:
        raise ValueError(f"need at least 3 oscillation cycles in the window, found {len(times)}")
    tt, la = np.asarray(times), np.log(np.asarray(amps))
    slope, intercept = np.polyfit(tt, la, 1)
    residual = la - (slope * tt + intercept)
    ss_tot = float(np.sum((la - la.mean()) ** 2))
    r2 = 1.0 - float(np.sum(residual**2)) / ss_tot if ss_tot > 0 else 1.0
    return GrowthRate(rate=float(slope), r_squared=r2, n_peaks=len(times))
