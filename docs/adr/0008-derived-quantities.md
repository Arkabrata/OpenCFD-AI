# ADR-0008: Derived quantities and forces computed from predicted fields

**Status:** Accepted (Week 1)

## Context

Required outputs:
- $u$, $v$, $p$;
- velocity magnitude and vorticity;
- drag and lift coefficients.

Predicting every one of them with separate network outputs can give mutually inconsistent
answers. For example, a predicted vorticity that does not match the curl of the predicted
velocity.

## Decision

- Networks predict **$u, v, p$ only**.
- Velocity magnitude and vorticity are computed from them: finite differences on the grid
  for vorticity.
- $C_D$ and $C_L$ are computed from predicted fields with a **control-volume momentum
  balance** on rectangles around the body (`docs/math/forces.md`).
- The same procedure applied to ground-truth gridded fields defines a **post-processing
  floor**. Force errors are reported both against the FEM reference and against that floor.
- **Later, optional comparison:** a scalar regression head that predicts $C_D$ and $C_L$
  directly. It is reported side by side with the field-derived values; it never replaces
  them.

## Alternatives considered

- **Direct surface integral on the grid.** Inaccurate on a staircased boundary.
- **Separate scalar heads only.** Opaque, and inconsistent with the predicted fields.

## Consequences

- Force accuracy is limited by field accuracy away from the wall and by the floor. Both
  are measured, not assumed.
- Transient forces need the time-derivative term, so they use consecutive snapshots.
