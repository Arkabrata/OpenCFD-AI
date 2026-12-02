"""Physics utilities: scaling, governing-equation residuals and force post-processing."""

from opencfd.physics.nondim import (
    FlowScales,
    mean_velocity_of_parabolic_profile,
    parabolic_inlet_profile,
    reynolds_number,
)

__all__ = [
    "FlowScales",
    "mean_velocity_of_parabolic_profile",
    "parabolic_inlet_profile",
    "reynolds_number",
]
