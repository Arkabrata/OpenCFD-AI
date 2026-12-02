"""Tests for opencfd.physics.nondim.

Reference configurations are the Schäfer & Turek (1996) DFG benchmarks:
D = 0.1 m, H = 0.41 m, ρ = 1 kg/m³, ν = 1e-3 m²/s.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from opencfd.physics.nondim import (
    FlowScales,
    mean_velocity_of_parabolic_profile,
    parabolic_inlet_profile,
    reynolds_number,
)

D = 0.1
H = 0.41
RHO = 1.0
NU = 1.0e-3


@pytest.mark.parametrize(
    ("max_inlet_velocity", "expected_re"),
    [(0.3, 20.0), (1.5, 100.0)],  # DFG 2D-1 (steady) and 2D-2 (periodic)
)
def test_dfg_reynolds_numbers(max_inlet_velocity: float, expected_re: float) -> None:
    u_mean = mean_velocity_of_parabolic_profile(max_inlet_velocity)
    scales = FlowScales(length=D, velocity=u_mean, density=RHO, kinematic_viscosity=NU)
    assert scales.reynolds_number == pytest.approx(expected_re, rel=1e-12)
    assert reynolds_number(u_mean, D, NU) == pytest.approx(expected_re, rel=1e-12)


def test_dynamic_and_kinematic_viscosity_agree() -> None:
    a = FlowScales.from_dynamic_viscosity(D, 0.2, density=998.0, dynamic_viscosity=1.0e-3)
    assert a.kinematic_viscosity == pytest.approx(1.0e-3 / 998.0)
    assert a.dynamic_viscosity == pytest.approx(1.0e-3)


def test_from_reynolds_realises_target_for_any_fluid() -> None:
    """Similarity: different (ρ, ν) at the same Re give the same non-dimensional problem."""
    water = FlowScales.from_reynolds(50.0, D, density=998.0, kinematic_viscosity=1.0e-6)
    oil = FlowScales.from_reynolds(50.0, D, density=870.0, kinematic_viscosity=1.0e-4)
    assert water.reynolds_number == pytest.approx(50.0)
    assert oil.reynolds_number == pytest.approx(50.0)
    # The non-dimensional inlet profile is identical once y and u are scaled.
    y = np.linspace(0.0, H, 41)
    profiles = [
        s.to_nondim_velocity(parabolic_inlet_profile(y, H, s.velocity)) for s in (water, oil)
    ]
    np.testing.assert_allclose(profiles[0], profiles[1], rtol=1e-12)


@pytest.mark.parametrize(
    ("to_nd", "to_dim"),
    [
        ("to_nondim_length", "to_dim_length"),
        ("to_nondim_velocity", "to_dim_velocity"),
        ("to_nondim_time", "to_dim_time"),
        ("to_nondim_pressure", "to_dim_pressure"),
    ],
)
def test_round_trip_scalar_and_array(to_nd: str, to_dim: str) -> None:
    scales = FlowScales(D, 1.0, RHO, NU)
    values = np.array([-2.5, 0.0, 0.37, 11.0])
    np.testing.assert_allclose(getattr(scales, to_dim)(getattr(scales, to_nd)(values)), values)
    assert getattr(scales, to_dim)(getattr(scales, to_nd)(0.37)) == pytest.approx(0.37)


def test_derived_scales() -> None:
    scales = FlowScales(length=D, velocity=2.0, density=3.0, kinematic_viscosity=NU)
    assert scales.time == pytest.approx(D / 2.0)
    assert scales.pressure == pytest.approx(3.0 * 4.0)
    assert scales.force_per_unit_span == pytest.approx(0.5 * 3.0 * 4.0 * D)


def test_force_coefficient_definition() -> None:
    scales = FlowScales(D, 1.0, RHO, NU)
    # A force equal to ½ρŪ²D per unit span is, by definition, a coefficient of 1.
    assert scales.force_coefficient(0.5 * RHO * 1.0**2 * D) == pytest.approx(1.0)


def test_strouhal_number() -> None:
    # DFG 2D-2: Ū = 1 m/s, D = 0.1 m, so St = 0.3 corresponds to f = 3 Hz.
    scales = FlowScales(D, 1.0, RHO, NU)
    assert scales.strouhal_number(3.0) == pytest.approx(0.3)


def test_parabolic_profile_shape_and_mean() -> None:
    u_mean = 0.2
    y = np.linspace(0.0, H, 20_001)
    u = parabolic_inlet_profile(y, H, u_mean)
    assert u[0] == pytest.approx(0.0, abs=1e-15)
    assert u[-1] == pytest.approx(0.0, abs=1e-15)
    assert float(np.max(u)) == pytest.approx(1.5 * u_mean, rel=1e-6)
    assert np.trapezoid(u, y) / H == pytest.approx(u_mean, rel=1e-8)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
def test_invalid_scales_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="positive, finite"):
        FlowScales(length=bad, velocity=1.0, density=1.0, kinematic_viscosity=1.0)
    with pytest.raises(ValueError, match="positive, finite"):
        FlowScales(length=1.0, velocity=1.0, density=1.0, kinematic_viscosity=bad)
    with pytest.raises(ValueError, match="positive, finite"):
        reynolds_number(1.0, 1.0, bad)


def test_package_imports_without_simulation_stack() -> None:
    """The core package must never require FEniCSx or gmsh (ADR-0009)."""
    import sys

    import opencfd
    import opencfd.physics

    assert isinstance(opencfd.__version__, str)
    assert "dolfinx" not in sys.modules
    assert "gmsh" not in sys.modules
