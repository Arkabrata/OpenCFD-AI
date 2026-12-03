"""Control-volume forces on analytic fields with known answers."""

from __future__ import annotations

import numpy as np
import pytest

from opencfd.geometry import DFG_CHANNEL, CartesianGrid
from opencfd.physics.forces import (
    ControlVolume,
    control_volume_around,
    control_volume_coefficients,
)

GRID = CartesianGrid(DFG_CHANNEL, 220, 41)
X, Y = GRID.x_centres(), GRID.y_centres()
XX, YY = GRID.meshgrid()
FLUID = np.ones(GRID.shape)
CV = ControlVolume(i0=20, i1=120, j0=5, j1=35)
D, RE = 0.1, 20.0


def coefficients(
    u: np.ndarray, v: np.ndarray, p: np.ndarray, mask: np.ndarray = FLUID
) -> tuple[float, float]:
    return control_volume_coefficients(u, v, p, mask, X, Y, CV, reynolds_number=RE, diameter=D)


def test_uniform_flow_has_no_force() -> None:
    cd, cl = coefficients(np.ones(GRID.shape), np.zeros(GRID.shape), np.full(GRID.shape, 3.0))
    assert cd == pytest.approx(0.0, abs=1e-12)
    assert cl == pytest.approx(0.0, abs=1e-12)


def test_poiseuille_flow_is_in_balance() -> None:
    # Fully developed channel flow satisfies the momentum equation with no body inside,
    # so the pressure drop exactly balances the wall shear on the CV: zero net force.
    h = DFG_CHANNEL.height
    u = 6.0 * YY * (h - YY) / h**2  # mean 1
    k = D / RE  # non-dimensional viscosity factor ν/Ū in metres
    dp_dx = -12.0 * k / h**2  # from ∂p/∂x = (ν/Ū) ∂²u/∂y²
    p = dp_dx * XX
    cd, cl = coefficients(u, np.zeros(GRID.shape), p)
    assert cd == pytest.approx(0.0, abs=1e-10)
    assert cl == pytest.approx(0.0, abs=1e-10)


def test_pressure_gradient_sign_and_scaling() -> None:
    # p = −G x in a fluid at rest: ∮ −p n ds = G (x1 − x0)(y1 − y0) x̂ per unit ρŪ².
    g = 0.7
    cd, cl = coefficients(np.zeros(GRID.shape), np.zeros(GRID.shape), -g * XX)
    area = (X[CV.i1] - X[CV.i0]) * (Y[CV.j1] - Y[CV.j0])
    assert cd == pytest.approx(2.0 / D * g * area, rel=1e-12)
    assert cl == pytest.approx(0.0, abs=1e-12)

    cd, cl = coefficients(np.zeros(GRID.shape), np.zeros(GRID.shape), -g * YY)
    assert cl == pytest.approx(2.0 / D * g * area, rel=1e-12)
    assert cd == pytest.approx(0.0, abs=1e-12)


def test_body_inside_the_box_is_ignored_but_body_on_gamma_is_rejected() -> None:
    mask = FLUID.copy()
    mask[18:22, 60:65] = 0.0  # a "body" well inside the CV
    cd, _ = coefficients(np.ones(GRID.shape), np.zeros(GRID.shape), np.zeros(GRID.shape), mask)
    assert cd == pytest.approx(0.0, abs=1e-12)

    mask[CV.j0, 60] = 0.0
    with pytest.raises(ValueError, match="too close to the body"):
        coefficients(np.ones(GRID.shape), np.zeros(GRID.shape), np.zeros(GRID.shape), mask)


def test_control_volume_around_clips_to_the_grid() -> None:
    cv = control_volume_around(
        X, Y, (0.2, 0.2), 0.1, upstream=5.0, downstream=3.0, half_height=4.0, margin=2
    )
    assert cv.i0 == 2
    assert cv.j0 == 2
    assert cv.j1 == len(Y) - 3
    assert X[cv.i1] == pytest.approx(0.5, abs=GRID.dx)


def test_empty_control_volume_is_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        ControlVolume(5, 5, 1, 9)
