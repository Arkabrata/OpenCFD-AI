"""Non-dimensionalisation for 2D incompressible flow past a bluff body.

Reference scales (derivation in ``docs/math/nondimensionalisation.md``):

=========  =====================  =========
Quantity   Scale                  SI unit
=========  =====================  =========
length     L = D                  m
velocity   U = Ū (mean inlet)     m/s
time       D / Ū                  s
pressure   ρ Ū²                   Pa
force      ½ ρ Ū² D (per span)    N/m
=========  =====================  =========

With these scales the incompressible Navier–Stokes equations contain a single
parameter, ``Re = Ū D / ν``. Fluid density and viscosity therefore enter the learned
operator only through ``Re``; they are not independent model inputs.

Every function here is generic over Python ``float`` and NumPy floating arrays.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.floating[Any]]
T = TypeVar("T", float, FloatArray)


def _require_positive_finite(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive, finite number; got {value!r}")


def reynolds_number(velocity: float, length: float, kinematic_viscosity: float) -> float:
    """Return ``Re = U L / ν`` (dimensionless)."""
    _require_positive_finite("velocity", velocity)
    _require_positive_finite("length", length)
    _require_positive_finite("kinematic_viscosity", kinematic_viscosity)
    return velocity * length / kinematic_viscosity


def mean_velocity_of_parabolic_profile(max_velocity: float) -> float:
    """Mean velocity Ū of a plane-Poiseuille (parabolic) profile with peak ``U_m``.

    For ``u(y) = 4 U_m y (H - y) / H²`` the cross-section average is ``Ū = 2 U_m / 3``.
    """
    _require_positive_finite("max_velocity", max_velocity)
    return 2.0 * max_velocity / 3.0


def parabolic_inlet_profile(y: T, channel_height: float, mean_velocity: float) -> T:
    """Streamwise velocity of a parabolic inlet profile with mean ``mean_velocity``.

    ``u(y) = 4 U_m y (H - y) / H²`` with ``U_m = 1.5 Ū``. Valid for ``0 <= y <= H``;
    the formula is not clipped outside the channel.
    """
    _require_positive_finite("channel_height", channel_height)
    _require_positive_finite("mean_velocity", mean_velocity)
    max_velocity = 1.5 * mean_velocity
    return 4.0 * max_velocity * y * (channel_height - y) / channel_height**2


@dataclass(frozen=True, slots=True)
class FlowScales:
    """Reference scales for one flow configuration (all values in SI units).

    Attributes:
        length: Reference length ``D`` in m (obstacle diameter).
        velocity: Reference velocity ``Ū`` in m/s (mean inlet velocity).
        density: Fluid density ``ρ`` in kg/m³.
        kinematic_viscosity: Kinematic viscosity ``ν`` in m²/s.
    """

    length: float
    velocity: float
    density: float
    kinematic_viscosity: float

    def __post_init__(self) -> None:
        for name in ("length", "velocity", "density", "kinematic_viscosity"):
            _require_positive_finite(name, getattr(self, name))

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_dynamic_viscosity(
        cls, length: float, velocity: float, density: float, dynamic_viscosity: float
    ) -> FlowScales:
        """Build scales from dynamic viscosity ``μ`` (Pa·s), using ``ν = μ / ρ``."""
        _require_positive_finite("density", density)
        _require_positive_finite("dynamic_viscosity", dynamic_viscosity)
        return cls(length, velocity, density, dynamic_viscosity / density)

    @classmethod
    def from_reynolds(
        cls,
        reynolds: float,
        length: float,
        density: float = 1.0,
        kinematic_viscosity: float = 1.0e-3,
    ) -> FlowScales:
        """Build scales that realise a target ``Re`` by choosing ``Ū = Re ν / D``."""
        _require_positive_finite("reynolds", reynolds)
        _require_positive_finite("length", length)
        _require_positive_finite("kinematic_viscosity", kinematic_viscosity)
        velocity = reynolds * kinematic_viscosity / length
        return cls(length, velocity, density, kinematic_viscosity)

    # ------------------------------------------------------------------ derived scales
    @property
    def reynolds_number(self) -> float:
        """``Re = Ū D / ν``."""
        return self.velocity * self.length / self.kinematic_viscosity

    @property
    def dynamic_viscosity(self) -> float:
        """``μ = ρ ν`` in Pa·s."""
        return self.density * self.kinematic_viscosity

    @property
    def time(self) -> float:
        """Convective time scale ``D / Ū`` in s."""
        return self.length / self.velocity

    @property
    def pressure(self) -> float:
        """Pressure scale ``ρ Ū²`` in Pa (twice the dynamic pressure)."""
        return self.density * self.velocity**2

    @property
    def force_per_unit_span(self) -> float:
        """Force scale ``½ ρ Ū² D`` in N/m used to define drag and lift coefficients."""
        return 0.5 * self.density * self.velocity**2 * self.length

    # ------------------------------------------------------------------ conversions
    def to_nondim_length(self, x: T) -> T:
        return x / self.length

    def to_dim_length(self, x: T) -> T:
        return x * self.length

    def to_nondim_velocity(self, u: T) -> T:
        return u / self.velocity

    def to_dim_velocity(self, u: T) -> T:
        return u * self.velocity

    def to_nondim_time(self, t: T) -> T:
        return t / self.time

    def to_dim_time(self, t: T) -> T:
        return t * self.time

    def to_nondim_pressure(self, p: T) -> T:
        """Convert gauge pressure (Pa, relative to the outlet) to ``p / (ρ Ū²)``."""
        return p / self.pressure

    def to_dim_pressure(self, p: T) -> T:
        return p * self.pressure

    def force_coefficient(self, force_per_unit_span: T) -> T:
        """Drag or lift coefficient ``C = 2 F / (ρ Ū² D)`` from a force per unit span."""
        return force_per_unit_span / self.force_per_unit_span

    def strouhal_number(self, frequency: T) -> T:
        """Strouhal number ``St = f D / Ū`` from a shedding frequency in Hz."""
        return frequency * self.time
