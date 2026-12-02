# Governing equations

This page states the physical model OpenCFD-AI learns, every assumption behind it, and
where those assumptions stop being valid.

## Assumptions

| # | Assumption | Consequence | Where it breaks |
|---|---|---|---|
| A1 | Two-dimensional flow | Fields depend on $(x, y, t)$ only; forces are per unit span | Real cylinder wakes become 3D (mode-A instability) near $Re \approx 190$ for an unconfined cylinder. 2D results above that are a model, not physics. |
| A2 | Incompressible | $\rho$ constant, $\nabla\cdot\mathbf{u}=0$ | Mach number $\gtrsim 0.3$ |
| A3 | Newtonian, constant viscosity | $\boldsymbol{\tau} = \mu(\nabla\mathbf{u} + \nabla\mathbf{u}^\top)$ | Non-Newtonian fluids; strong temperature variation |
| A4 | Isothermal, no body forces | No energy equation, no gravity/buoyancy term | Mixed or natural convection |
| A5 | Laminar, no turbulence model | The PDE is solved directly (no RANS/LES closure) | Turbulent regimes; out of MVP scope |
| A6 | Rigid, stationary obstacle | No-slip $\mathbf{u}=\mathbf{0}$ on the body | Moving or deforming bodies |

**Steady vs unsteady is not an assumption.** Whether a steady solution is stable depends
on $Re$ and geometry. The project measures the onset of vortex shedding for its own
confined geometry (Week 3) instead of assuming a threshold.

## Equations (dimensional form)

On the fluid domain $\Omega_f = \Omega_{\text{channel}} \setminus \Omega_{\text{body}}$:

$$
\nabla\cdot\mathbf{u} = 0
\qquad \text{(continuity / mass conservation)}
$$

$$
\rho\left(\frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u}\cdot\nabla)\mathbf{u}\right)
= -\nabla p + \mu \nabla^2 \mathbf{u}
\qquad \text{(momentum conservation)}
$$

The viscous term is written as $\mu\nabla^2\mathbf{u}$. That is equivalent to
$\nabla\cdot\boldsymbol{\tau}$ because $\nabla\cdot(\nabla\mathbf{u}^\top) = \nabla(\nabla\cdot\mathbf{u}) = 0$
for incompressible flow. The two forms differ only in their natural boundary condition
(see [Boundary conditions](boundary-conditions.md)).

The Cauchy stress tensor is $\boldsymbol{\sigma} = -p\mathbf{I} + \mu(\nabla\mathbf{u} + \nabla\mathbf{u}^\top)$.

**Pressure is defined only up to a constant** in incompressible flow: it appears only
through $\nabla p$. The outlet boundary condition fixes that constant (gauge). All pressures
in this project are gauge pressures relative to the outlet.

## Variables and units

| Symbol | Meaning | SI unit |
|---|---|---|
| $\mathbf{u} = (u, v)$ | Velocity | m/s |
| $p$ | Gauge pressure | Pa |
| $\rho$ | Density | kg/m³ |
| $\mu$ | Dynamic viscosity | Pa·s |
| $\nu = \mu/\rho$ | Kinematic viscosity | m²/s |
| $D$ | Obstacle diameter (reference length) | m |
| $H$, $L$ | Channel height, length | m |
| $\bar U$ | Mean inlet velocity (reference velocity) | m/s |
| $\omega = \partial_x v - \partial_y u$ | Vorticity (scalar in 2D) | 1/s |
| $C_D$, $C_L$ | Drag, lift coefficients | – |
| $St = fD/\bar U$ | Strouhal number | – |

## Derived fields

- **Velocity magnitude** $|\mathbf{u}| = \sqrt{u^2 + v^2}$.
- **Vorticity** $\omega = \partial v/\partial x - \partial u/\partial y$.

Both are computed *from* the predicted $u, v$ (finite differences on the grid), never
predicted independently. That keeps them consistent with the velocity field (ADR-0008).

## What the model learns

- **Steady:** the operator $\mathcal{G}: (Re, \chi_{\text{geom}}) \mapsto (u, v, p)$.
  Here $\chi_{\text{geom}}$ is the geometry, encoded as a signed distance function and a
  fluid mask on a regular grid.
- **Transient:** a time-advance operator $\mathcal{G}_{\Delta t}$ that maps recent states
  to the next one and is applied autoregressively.

See [Non-dimensionalisation](nondimensionalisation.md) for why $Re$ and the geometry are the
*only* physical inputs.
