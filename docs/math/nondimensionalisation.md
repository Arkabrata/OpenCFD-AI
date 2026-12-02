# Non-dimensionalisation

## Scales

| Quantity | Scale | Non-dimensional variable |
|---|---|---|
| Length | $D$ | $\mathbf{x}^* = \mathbf{x}/D$ |
| Velocity | $\bar U$ | $\mathbf{u}^* = \mathbf{u}/\bar U$ |
| Time | $D/\bar U$ (convective) | $t^* = t\bar U/D$ |
| Pressure | $\rho\bar U^2$ | $p^* = p/(\rho\bar U^2)$ |

Pressure is scaled by $\rho\bar U^2$, not by $\mu\bar U/D$. The convective (inertial) scale
is appropriate for $Re = O(10\text{–}10^2)$. Viscous scaling suits only creeping flow,
$Re \ll 1$.

## Derivation

Substitute $\mathbf{x} = D\mathbf{x}^*$, $\mathbf{u} = \bar U\mathbf{u}^*$,
$t = (D/\bar U)t^*$ and $p = \rho\bar U^2 p^*$. Each derivative then picks up a factor
$1/D$, so $\nabla = \nabla^*/D$.

**Continuity:** $\nabla\cdot\mathbf{u} = (\bar U/D)\,\nabla^*\cdot\mathbf{u}^* = 0$, which
gives $\nabla^*\cdot\mathbf{u}^* = 0$.

**Momentum** (divide every term by $\rho\bar U^2/D$):

$$
\frac{\rho\bar U^2}{D}\left(\partial_{t^*}\mathbf{u}^* + (\mathbf{u}^*\cdot\nabla^*)\mathbf{u}^*\right)
= -\frac{\rho\bar U^2}{D}\nabla^* p^* + \frac{\mu\bar U}{D^2}\nabla^{*2}\mathbf{u}^*
$$

$$
\boxed{\;\partial_{t^*}\mathbf{u}^* + (\mathbf{u}^*\cdot\nabla^*)\mathbf{u}^*
= -\nabla^* p^* + \frac{1}{Re}\nabla^{*2}\mathbf{u}^*,
\qquad Re = \frac{\rho\bar U D}{\mu} = \frac{\bar U D}{\nu}\;}
$$

$Re$ is the ratio of inertial to viscous forces.

## Why the model inputs reduce to Re + geometry

The requested user inputs are inlet velocity, density, viscosity, Reynolds number and geometry.
After scaling, the boundary-value problem contains:

- the single physical parameter $Re$;
- the non-dimensional geometry: $H/D$, $L/D$, obstacle position $/D$, and shape;
- the non-dimensional inlet profile shape. For a parabolic profile it is fixed once
  scaled by $\bar U$.

This is the Buckingham-π theorem in action. In 2D there are 6 dimensional quantities
$(u, \bar U, D, \rho, \mu, \text{position})$ in 3 base units (kg, m, s). They collapse to 3
groups: $u/\bar U$, $Re$, and position$/D$.

**Practical consequences:**

1. **The model takes $Re$ and geometry, not $(\rho, \mu, \bar U)$.** Two flows with
   different fluids but equal $Re$ and geometry have *identical* non-dimensional solutions.
   Feeding $\rho$ and $\mu$ separately would let the model learn spurious dependencies. It
   would also waste training data, since cases that vary $\rho$ at fixed $Re$ carry no new
   information.
2. **The SDK accepts dimensional inputs** for convenience. It converts them to $Re$ and
   non-dimensional geometry, predicts $(u^*, v^*, p^*)$, and converts back
   (`opencfd.physics.FlowScales`).
3. **$Re$ is supplied to networks as $\log Re$.** Flow features vary roughly with
   $\log Re$ over the ranges used, and the log stays well-conditioned across a decade.
4. **Validation of user inputs** happens on $Re$ and geometry. Out-of-distribution
   warnings are defined in this space.

## Scales for the DFG benchmark

$D = 0.1\,$m, $\rho = 1\,$kg/m³, $\nu = 10^{-3}\,$m²/s. The parabolic inlet has peak
$U_m$ and mean $\bar U = \tfrac{2}{3}U_m$.

| Case | $U_m$ (m/s) | $\bar U$ (m/s) | $Re$ | $D/\bar U$ (s) |
|---|---|---|---|---|
| 2D-1 (steady) | 0.3 | 0.2 | 20 | 0.5 |
| 2D-2 (periodic) | 1.5 | 1.0 | 100 | 0.1 |

These values are checked in `tests/unit/test_nondim.py`.

## Normalisation is not non-dimensionalisation

Two separate steps are applied, in this order:

1. **Non-dimensionalise.** A physics transform, and part of the problem definition.
2. **Standardise** each channel to zero mean and unit variance. A purely numerical step
   for optimisation. Its statistics come from the **training split only**, and it is
   inverted before any physical metric is computed.

Physics-informed losses (PINO) are evaluated on non-dimensional, *un-standardised* fields,
so the residual has the form of the equation above.
