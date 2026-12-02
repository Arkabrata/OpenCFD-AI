# ADR-0004: Non-dimensional model inputs — Re + geometry

**Status:** Accepted (Week 1)

## Context

The project brief lists inlet velocity, density, viscosity, Reynolds number and geometry as
model inputs. For incompressible flow these quantities are not independent.

## Decision

- Models operate entirely in **non-dimensional variables**: length scale $D$, velocity
  scale $\bar U$, time scale $D/\bar U$, pressure scale $\rho\bar U^2$.
- The only physical scalar input is **$\log Re$**, plus the geometry encoding.
- The SDK and API accept dimensional inputs and convert them with
  `opencfd.physics.FlowScales`. Outputs are returned in both non-dimensional and SI units.
- **Standardisation** (per-channel mean and std from the training split only) is a separate,
  invertible numerical step applied after non-dimensionalisation.

Full derivation: `docs/math/nondimensionalisation.md`.

## Alternatives considered

- **Feed $\rho$, $\mu$ and $\bar U$ as separate inputs.** This is physically redundant
  (Buckingham-π). It invites spurious dependencies and wastes data on cases that differ
  only by a scale factor.
- **Linear $Re$ input.** Poorly conditioned across a decade of $Re$.

## Consequences

- Smaller input space, so less data is needed for the same coverage.
- Out-of-distribution checks are defined in ($Re$, geometry) space.
- Physics losses take the canonical form with a single $1/Re$ coefficient.
