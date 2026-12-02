# ADR-0009: Apache-2.0 core; copyleft tools isolated

**Status:** Accepted (Week 1)

## Context

The project's own code is released under Apache-2.0. Some tools have copyleft licences:
- dolfinx is LGPL-3.0;
- gmsh is GPL-2.0-or-later.

External datasets carry their own terms.

## Decision

- **Original code:** Apache-2.0. **Generated datasets:** CC-BY-4.0.
- **The core package must import and run without FEniCSx or gmsh.** Simulation code lives
  in `opencfd.simulation` and is imported only inside the separate simulation environment
  (a conda environment or Docker image). A unit test asserts that importing the core does
  not load these modules.
- No third-party code is vendored. Where an algorithm is adapted from a paper or project,
  the source is cited in the docstring.
- Before integrating an external dataset (PDEBench, AirfRANS, ...), record its licence,
  version and any redistribution limits in its dataset card. Derived data is redistributed
  only where the licence allows.
- Model checkpoints are released only when the licences of their training data permit it.

## Consequences

- Users of trained models never need the solver stack.
- The licence status of every dependency and dataset is documented in one place, the
  dataset and model cards.

*This ADR is an engineering decision, not legal advice. Verify licence terms against the
upstream sources at the time of integration.*
