# Dataset card: steady-v1

Steady, laminar, incompressible 2D flow past a circular cylinder in a channel. Each case
gives the velocity and pressure fields on a regular grid, together with the FEM drag and
lift coefficients.

**Numbers on this page that describe the generated data are not copied by hand.** Counts,
failures, timings, force floors, normalisation statistics and file hashes are in the
generated report:
[`benchmarks/steady-dataset-v1/README.md`](https://github.com/Arkabrata/OpenCFD-AI/blob/main/benchmarks/steady-dataset-v1/README.md).
Design decisions are in [ADR-0013](../adr/0013-steady-dataset-design.md).

## Intended use

- Training and evaluating surrogate models of the map
  $(Re, D, c_x, c_y) \mapsto (u, v, p)$: the U-Net, FNO and PINO models of this project
  and their baselines.
- Studying generalisation in Reynolds number and geometry with the two OOD splits, and
  resolution transfer with the test split at three grid sizes.

**Not for:**
- engineering design;
- certification;
- anything outside the parameter ranges below.

These are numerical solutions of an idealised 2D model. See *Limitations*.

## Physics

- **Equations:** incompressible Navier–Stokes, Newtonian fluid with constant density and
  viscosity, steady and 2D ([governing equations](../math/governing-equations.md)).
- **Domain:** the DFG channel, $[0, 2.2] \times [0, 0.41]$ m, with a circular cylinder of
  diameter $D$ centred at $(c_x, c_y)$.
- **Boundary conditions** ([details](../math/boundary-conditions.md)):
  - parabolic inlet with mean velocity $\bar U$;
  - no-slip on the channel walls and the cylinder;
  - "do-nothing" outflow.
- **Fluid:** $\rho = 1$ kg/m³ and $\nu = 10^{-3}$ m²/s. $Re = \bar U D/\nu$ is set
  through $\bar U$. By [non-dimensionalisation](../math/nondimensionalisation.md), the
  non-dimensional solution depends only on $Re$ and the geometry.
- **Regime:** $Re \le 30$. The steady state was checked to be *stable* there for the
  extreme geometries of the family (`benchmarks/steady-stability/`,
  [ADR-0014](../adr/0014-steady-range-revision.md)). The least confined cylinder sheds from
  $Re_c \approx 36.5$, so the steady bound sits below that with a margin. Every case is
  a physically realisable steady flow, on the assumption that stability varies
  monotonically between the checked corners of the family.

## Parameter ranges and splits

| Split | Cases (planned) | Re | D (m) | cx (m) | cy (m) |
|---|---|---|---|---|---|
| train | 1000 | 10–26 | 0.06–0.12 | 0.15–0.35 | 0.15–0.26 |
| val | 150 | 10–26 | 0.06–0.12 | 0.15–0.35 | 0.15–0.26 |
| test | 150 | 10–26 | 0.06–0.12 | 0.15–0.35 | 0.15–0.26 |
| ood_re | 100 | 26–30 | 0.06–0.12 | 0.15–0.35 | 0.15–0.26 |
| ood_geometry | 100 | 10–26 | 0.12–0.14 | 0.15–0.35 | 0.15–0.26 |

- Sampling is scrambled Sobol, and splits are by case.
- train, val and test share one distribution; the OOD boxes are disjoint from it.
- Cases that failed to converge are excluded and listed in the report. The number of
  stored cases per split is therefore at most the planned number.

## Generation

- **Solver:** FEniCSx (dolfinx 0.11):
  - Taylor–Hood P2–P1 elements with quadratic geometry;
  - Newton's method with MUMPS LU, falling back to continuation in Re.
- **Mesh:** level 1 of the gmsh family (ADR-0010), scaled with $D$.
- **Validation:** the same code is validated on DFG 2D-1 (`benchmarks/dfg-2d1/`).
- **Grids:** every grid point is evaluated in the FEM solution. The P2 velocity and P1
  pressure are interpolated exactly within each element.
- **Command:** `scripts/generate_steady_dataset.py`, using the spec `STEADY_V1` in
  `opencfd.data.sampling`.

## Format

One HDF5 file per split, `steady-v1_<split>.h5`:

| Dataset | Shape | Type | Content |
|---|---|---|---|
| `case_id` | (N,) | string | e.g. `train-00042` |
| `params` | (N, 4) | float64 | Re, D (m), cx (m), cy (m) |
| `targets/drag`, `targets/lift` | (N,) | float64 | FEM $C_D$, $C_L$ (volume method) |
| `targets/drag_surface`, `targets/lift_surface` | (N,) | float64 | surface-integral cross-check |
| `meta/*` | (N,) | various | Newton iterations, continuation flag, DoFs, timings |
| `grid_512x96/fields` | (N, 3, 96, 512) | float32 | $u/\bar U$, $v/\bar U$, $p/(\rho\bar U^2)$ |
| `grid_512x96/sdf` | (N, 96, 512) | float32 | signed distance to the cylinder (m), negative inside |
| `grid_512x96/mask` | (N, 96, 512) | uint8 | 1 = fluid |
| `grid_256x48/*`, `grid_1024x192/*` | | | test split only |

**Grid conventions:**
- The grid is cell-centred: point $(i, j)$ is at $x = (i+\tfrac12)\Delta x$,
  $y = (j+\tfrac12)\Delta y$.
- Arrays are indexed `[..., y, x]`.
- No grid point lies on a channel wall.

**Solid cells:**
- They hold zeros.
- **Always apply the mask**: pressure there is undefined.

**Other files:**
- `normalisation.json`: per-channel mean and standard deviation, fitted on train only.
  Fields use fluid cells only.
- `manifest.json`: SHA-256 hashes, the spec and the list of failures.

Read the files with `opencfd.data.io.SplitReader`.

## Quality checks (results in the report)

- **Convergence rate:** at least 95 % of planned cases must converge.
- **Leakage:** the stored parameters are re-checked. No case is in two splits, and no
  OOD case is in-distribution.
- **Force post-processing floor:** drag recomputed from the gridded ground truth by the
  control-volume method ([forces](../math/forces.md)), compared with the FEM value.
  Model force errors are reported against this floor. It is measured for three
  control-volume sizes and, on the test split, three grid resolutions.
- **FEM self-consistency:** the volume and surface drag agree.

## Limitations

- **2D, laminar, steady.** Real flow at these Re is 2D and steady, but the dataset says
  nothing about 3D effects, turbulence or unsteady flow.
- **Single shape family.** Circles only. OOD-geometry tests larger blockage only, not
  new shapes.
- **Fixed channel.** The channel length and height, and the inlet profile, never vary.
- **Grid resolution near the wall.** The cylinder is a staircase on the grid, so the
  surface itself is resolved only at grid scale. Do not compute wall shear from the grid.
  Use the control-volume method for forces.
- **Mesh error.** This is not zero, but it is small: about $10^{-5}$ relative in
  $C_D$ for the DFG case at level 1. It is not measured per case.
- **Narrow Re extrapolation.** OOD-Re spans only 26–30, because the steady regime of the
  least confined geometries ends near Re ≈ 36.5.

## Licence and citation

- Generated data: **CC-BY-4.0**. Code: Apache-2.0.
- Please cite the project via `CITATION.cff`, and Schäfer & Turek (1996) for the
  benchmark geometry.
