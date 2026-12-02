# ADR-0002: Ground-truth CFD solver — FEniCSx

**Status:** Accepted (Week 1). The solver version is pinned in Week 2.

## Context

We need a scriptable solver that:
- reproduces the DFG reference values;
- runs locally on an Apple-silicon laptop (no CUDA);
- can be driven from Python to generate thousands of parametric cases.

## Decision

Use **FEniCSx (dolfinx)** with **gmsh** meshing, installed from conda-forge in a separate
simulation environment, with the dolfinx Docker image as a fallback.

- **Discretisation:** Taylor–Hood P2–P1 elements (inf-sup stable, so no spurious pressure
  modes).
- **Steady:** Newton's method on the full nonlinear problem, with continuation in $Re$
  from a nearby converged solution.
- **Transient:** an incremental pressure-correction (IPCS) splitting scheme, or a fully
  coupled BDF2 scheme if IPCS fails the 2D-2 bands. $\Delta t$ is chosen by a convergence
  study.
- **Viscous term:** written in gradient (Laplacian) form, so the natural outlet condition
  is the benchmark's "do-nothing" condition (see `docs/math/boundary-conditions.md`).

## Alternatives considered

- **OpenFOAM** (finite volume). The industry standard and robust at scale, but:
  - case setup is file- and dictionary-driven, which is harder to parametrise from Python;
  - it is not native on macOS (Docker only);
  - it is less transparent for teaching.
  Kept as an optional cross-check on 2–3 cases later.
- **A custom NumPy/PyTorch finite-difference or lattice-Boltzmann solver** on the learning
  grid. Fast, and the data would already be on the grid. But a staircased cylinder limits
  force accuracy, and validating a home-grown solver is a project in itself.

## Consequences

- dolfinx is LGPL-3.0 and gmsh is GPL-2.0+. They are kept out of the core package (ADR-0009).
- The dolfinx API changes between minor versions, so the version is pinned and solver
  code is covered by `@pytest.mark.sim` tests.
- FEM outputs live on unstructured meshes and must be interpolated onto the learning grid
  (ADR-0003).
