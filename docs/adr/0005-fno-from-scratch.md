# ADR-0005: Implement FNO from scratch; test against `neuraloperator`

**Status:** Accepted (Week 1)

## Context

Mature FNO implementations exist:
- the `neuraloperator` library;
- NVIDIA PhysicsNeMo.

The project's purpose includes demonstrating, and being able to defend, a real
understanding of neural operators.

## Decision

- Implement `SpectralConv2d` and `FNO` in `src/opencfd/models/fno.py` from the paper's
  equations (one module; the design details are in ADR-0017). That covers:
  - `rfft2`;
  - the learnable complex weights on the retained low modes (both positive and negative
    frequency bands along the non-halved axis);
  - the pointwise skip path;
  - lifting and projection;
  - domain padding for non-periodic boundaries.
- Spectral layers always run in **float32**. Autocast applies to pointwise layers only.
- Use `neuraloperator` as a **test-time oracle** only, as a dev dependency. With identical
  weights copied in, outputs must agree to a tolerance of 1e-5.
- Do not adopt PhysicsNeMo for the MVP.

## Alternatives considered

- **Use `neuraloperator` directly.** Faster, but hides exactly the parts that need to be
  understood and explained (mode truncation, aliasing, padding).
- **PhysicsNeMo.** A large, opinionated framework, and heavy for a 2D research MVP.
  Reconsider for MeshGraphNets in Phase 7.

## Consequences

- More code to test. In return, every design choice is ours and documented.
- The oracle test protects against subtle bugs, for example dropping the
  negative-frequency modes.
- The library's version and licence are recorded when the dev dependency is added:
  `neuraloperator==2.0.0` (MIT), in the `oracle` extra.
