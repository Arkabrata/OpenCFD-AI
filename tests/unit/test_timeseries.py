"""Tests for opencfd.evaluation.timeseries on synthetic signals with known answers."""

from __future__ import annotations

import numpy as np
import pytest

from opencfd.evaluation import find_peaks, oscillation_growth_rate, periodic_statistics


def test_parabolic_refinement_beats_sampling() -> None:
    """Coarse sampling (20 samples per period) still locates peaks precisely."""
    f, phase = 3.0, 0.37
    t = np.arange(0.0, 2.0, 1.0 / (20 * f))
    y = np.sin(2 * np.pi * f * t + phase)
    peaks = find_peaks(t, y)
    exact_t = (np.pi / 2 - phase + 2 * np.pi * np.arange(peaks.times.size)) / (2 * np.pi * f)
    np.testing.assert_allclose(peaks.times, exact_t, atol=2e-4)
    np.testing.assert_allclose(peaks.values, 1.0, atol=2e-3)
    # Raw samples would be off by up to 1 - cos(π/20) ≈ 1.2e-2.


def test_minima() -> None:
    t = np.linspace(0.0, 1.0, 401)
    peaks = find_peaks(t, np.cos(2 * np.pi * 2 * t), minima=True)
    np.testing.assert_allclose(peaks.times, [0.25, 0.75], atol=1e-6)
    np.testing.assert_allclose(peaks.values, -1.0, atol=1e-6)


def test_periodic_statistics_of_offset_sinusoid() -> None:
    """Drag-like signal: mean 3.2, amplitude 0.02, frequency 6 Hz (2x the lift frequency)."""
    t = np.arange(0.0, 3.0, 1e-3)
    y = 3.2 + 0.02 * np.sin(2 * np.pi * 6.0 * t)
    stats = periodic_statistics(t, y, n_periods=4)
    assert stats.frequency == pytest.approx(6.0, rel=1e-6)
    assert stats.maximum == pytest.approx(3.22, abs=1e-8)
    assert stats.minimum == pytest.approx(3.18, abs=1e-8)
    assert stats.mean == pytest.approx(3.2, abs=1e-6)
    assert stats.amplitude == pytest.approx(0.02, abs=1e-8)
    assert stats.peak_spread < 1e-8


def test_periodic_statistics_needs_enough_periods() -> None:
    t = np.linspace(0.0, 1.0, 1001)
    with pytest.raises(ValueError, match="maxima"):
        periodic_statistics(t, np.sin(2 * np.pi * 2 * t), n_periods=3)


@pytest.mark.parametrize("sigma", [-0.8, -0.1, 0.0, 0.25, 1.5])
def test_growth_rate_recovers_exponent(sigma: float) -> None:
    t = np.arange(0.0, 6.0, 2e-3)
    y = 0.01 + 1e-3 * np.exp(sigma * t) * np.sin(2 * np.pi * 2.5 * t)
    g = oscillation_growth_rate(t, y, t_start=0.5)
    assert g.rate == pytest.approx(sigma, abs=5e-3)
    assert g.r_squared > 0.999 or abs(sigma) < 1e-9
    assert g.n_peaks >= 10


def test_growth_rate_ignores_saturated_phase() -> None:
    """Landau-type signal: exponential growth, then saturation at amplitude 1."""
    t = np.arange(0.0, 20.0, 2e-3)
    sigma = 0.8
    amp = 1e-4 * np.exp(sigma * t) / np.sqrt(1.0 + (1e-4 * np.exp(sigma * t)) ** 2)
    y = amp * np.sin(2 * np.pi * 2.0 * t)
    g = oscillation_growth_rate(t, y, max_amplitude=1e-2)
    assert g.rate == pytest.approx(sigma, rel=1e-2)
    # Without the cap, the saturated phase biases the rate low and spoils the fit.
    uncapped = oscillation_growth_rate(t, y)
    assert uncapped.rate < 0.75 * sigma
    assert uncapped.r_squared < 0.95


def test_growth_rate_ignores_round_off_floor() -> None:
    """A damped oscillation that decays into a constant-amplitude noise floor."""
    t = np.arange(0.0, 20.0, 2e-3)
    sigma = -1.5
    signal = 1e-2 * np.exp(sigma * t) * np.sin(2 * np.pi * 2.0 * t)
    floor = 1e-9 * np.sin(2 * np.pi * 2.0 * t + 0.3)
    y = signal + floor
    g = oscillation_growth_rate(t, y, min_amplitude=1e-6)
    assert g.rate == pytest.approx(sigma, rel=1e-2)
    assert g.r_squared > 0.999
    # Without the floor cut-off, the flat noise tail biases the rate towards zero.
    assert oscillation_growth_rate(t, y).rate > 0.75 * sigma


def test_growth_rate_needs_cycles() -> None:
    t = np.linspace(0.0, 1.0, 1001)
    with pytest.raises(ValueError, match="cycles"):
        oscillation_growth_rate(t, np.sin(2 * np.pi * 1.5 * t))


def test_critical_reynolds_quadratic_and_bracket() -> None:
    from opencfd.evaluation import critical_reynolds

    re = np.array([40.0, 45.0, 50.0, 55.0, 60.0])
    sigma = 0.01 * (re - 48.0) - 1e-4 * (re - 48.0) ** 2
    est = critical_reynolds(re, sigma)
    assert est is not None
    assert est.quadratic == pytest.approx(48.0, abs=1e-9)
    assert 45.0 < est.bracket < 50.0
    assert est.spread == pytest.approx(abs(est.bracket - 48.0))
    assert critical_reynolds(re, -np.ones(5)) is None
    two = critical_reynolds(np.array([30.0, 40.0]), np.array([-0.1, 0.1]))
    assert two is not None
    assert two.quadratic == pytest.approx(35.0)
