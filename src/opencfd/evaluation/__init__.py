"""Evaluation utilities: time-series analysis now; field metrics and benchmarks later."""

from opencfd.evaluation.bifurcation import CriticalReynolds, critical_reynolds
from opencfd.evaluation.timeseries import (
    GrowthRate,
    Peaks,
    PeriodicStatistics,
    find_peaks,
    oscillation_growth_rate,
    periodic_statistics,
)

__all__ = [
    "CriticalReynolds",
    "GrowthRate",
    "Peaks",
    "PeriodicStatistics",
    "critical_reynolds",
    "find_peaks",
    "oscillation_growth_rate",
    "periodic_statistics",
]
