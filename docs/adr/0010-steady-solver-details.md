# ADR-0010: Steady solver details and mesh family

**Status:** Accepted (Week 2). Refines ADR-0002.

## Context

ADR-0002 chose FEniCSx with Taylor–Hood elements. Week 2 had to settle four details:
- the exact versions;
- how the mesh is graded;
- the nonlinear solver;
- which force evaluation counts as the reference value.

## Decision

- **Versions.** dolfinx 0.11.0 and gmsh 4.15, from conda-forge (`environment-sim.yml`).
  The dolfinx version is pinned because its Python API changes between minor releases.
- **Mesh family** (`opencfd.simulation.mesh.MeshSizes.for_level`). Triangles from gmsh
  (Frontal-Delaunay) with three target sizes:
  - on the cylinder: $\pi D/32$ at level 0, i.e. 32 elements around it;
  - in a wake box $10D$ long and $\pm 1.5D$ high: $D/5$;
  - elsewhere: $D/2$.

  Every size halves from one level to the next (refinement ratio 2), which is what a
  convergence study needs.
- **Quadratic geometry.** Elements are second order, so the cylinder boundary is curved,
  not polygonal. With P2 velocity, a polygonal boundary would cap the accuracy of the
  forces.
- **Nonlinear solver.** Full Newton (PETSc SNES, no line search) with MUMPS LU,
  converging to rtol = atol = 1e-10. The first iterate from rest is a Stokes solve. An
  `initial_guess` argument allows continuation in $Re$ when Newton from rest fails.
- **Reference forces.** The volume (residual) method is the reference value. The surface
  integral is reported alongside it as an independent check. Both are described in
  `docs/math/forces.md`.
- **Validation artefact.** `scripts/validate_dfg_2d1.py` writes `benchmarks/dfg-2d1/`
  (JSON plus Markdown). Only that script may change those numbers.

## Alternatives considered

- **Picard (Oseen) iteration.** More robust far from the solution, but converges only
  linearly. At $Re \le 40$, Newton from rest already converges in a handful of iterations.
- **Iterative linear solver** (GMRES with block preconditioning). Needed for large 3D
  problems; unnecessary at 2D sizes (≤ about 10⁶ DoFs), where MUMPS is fast and robust.
- **Surface integral as the reference.** It converges more slowly, especially for lift,
  which is a small difference of large pressure contributions.

## Consequences

- Each steady case is a single deterministic solve. Its cost and Newton iteration count
  are logged, and Week 4 dataset generation reuses the same data.
- Results are serial-only for now, because point evaluation assumes one MPI rank.
  Parallel runs need ownership-aware evaluation, to be added if dataset generation
  needs MPI. (The planned parallelism is across cases, not within a case.)
