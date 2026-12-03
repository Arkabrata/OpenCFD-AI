"""Evaluation utilities: time-series analysis now; field metrics and benchmarks later."""

from opencfd.evaluation.timeseries import (
    GrowthRate,
    Peaks,
    PeriodicStatistics,
    find_peaks,
    oscillation_growth_rate,
    periodic_statistics,
)

__all__ = [
    "GrowthRate",
    "Peaks",
    "PeriodicStatistics",
    "find_peaks",
    "oscillation_growth_rate",
    "periodic_statistics",
]
