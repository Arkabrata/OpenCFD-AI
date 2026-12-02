# ADR-0001: Initial benchmark — DFG confined cylinder

**Status:** Accepted (Week 1)

## Context

The neural models are only as trustworthy as their training data. So the first CFD problem
must have independent, published reference values, letting us verify the solver before
generating any data. The scope is 2D, incompressible, laminar flow around a circular
cylinder.

## Decision

Use the Schäfer & Turek (1996) DFG benchmark:
- a $2.2 \times 0.41$ channel;
- $D = 0.1$, centred at $(0.2, 0.2)$;
- parabolic inlet, $\nu = 10^{-3}$.

Two cases:
- **2D-1** (steady, $Re = 20$) validates the steady solver.
- **2D-2** (periodic, $Re = 100$) validates the transient solver.

The learning dataset is a parametric family built around this configuration, varying:
- $Re$;
- diameter, 0.06–0.14;
- centre position;
- later, ellipse shape, as an out-of-distribution geometry test.

The steady $Re$ range is fixed **only after** the shedding onset has been measured for this
geometry (Week 3). That measurement is recorded in a follow-up ADR.

## Alternatives considered

- **Unconfined cylinder** (large far-field domain). It is physically cleaner, but has no
  equally tight reference intervals for drag and lift, needs large domains, and puts more
  mesh cells far from the region of interest.
- **Lid-driven cavity.** Well referenced, but has no obstacle, no drag or lift, and no
  geometry variation.
- **External dataset only** (PDEBench, AirfRANS). Faster to start, but we could not
  control or verify the physics, and licences restrict redistribution.

## Consequences

- Clear, quantitative Phase 1 acceptance criteria (see `docs/math/benchmark.md`).
- Confinement (blockage 0.24 at the reference diameter) means drag values and
  regime thresholds differ from unconfined-cylinder textbook values. Docs must say so.
- The off-centre cylinder produces nonzero lift even in steady flow. That is a useful
  sanity check for sign conventions.
