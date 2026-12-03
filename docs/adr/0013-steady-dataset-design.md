# ADR-0013: Steady dataset v1 — parameter space, splits and generation

**Status:** Accepted. Builds on ADR-0003 (grid), ADR-0006 (HDF5), ADR-0012 and ADR-0014 (Re ranges).

## Context

The first learning problem is the steady map $(Re, D, c_x, c_y) \mapsto (u, v, p)$ for a
cylinder in the fixed DFG channel. Decisions are needed on:
- which part of parameter space is in-distribution and which is held out;
- how cases are sampled and split;
- solver resolution, field storage and normalisation;
- how failures are handled.

The evaluation protocol (plan §7) requires honest out-of-distribution tests and
splitting by case.

## Decision

**Parameter space.** Everything lies inside the family that the stability check covers
(`benchmarks/steady-stability/`). The Re range follows ADR-0014, which lowered the
original bound of 40 after the check found the least confined geometries unstable there:

| Box | Re | D (m) | cx (m) | cy (m) |
|---|---|---|---|---|
| Family | [10, 30] | [0.06, 0.14] | [0.15, 0.35] | [0.15, 0.26] |
| In-distribution (ID) | [10, 26] | [0.06, 0.12] | same | same |
| OOD-Re | [26, 30] | [0.06, 0.12] | same | same |
| OOD-geometry | [10, 26] | [0.12, 0.14] | same | same |

- The diameter range gives blockage $D/H$ from 0.15 to 0.34. The centre range allows
  offsets of up to ±0.055 m from the channel centreline.
- The fluid ($\nu = 10^{-3}$) is fixed. $Re$ is set through the mean inlet velocity,
  $\bar U = Re\,\nu/D$. By ADR-0004 this loses no generality.

**Splits and sizes.**

| Split | Cases | Source |
|---|---|---|
| train | 1000 | ID box |
| val | 150 | ID box |
| test | 150 | ID box |
| ood_re | 100 | OOD-Re box |
| ood_geometry | 100 | OOD-geometry box |

- train, val and test are a seeded random partition of **one** scrambled-Sobol set from
  the ID box, so they share a distribution but no case. Each OOD split has its own Sobol
  set.
- Everything follows from `STEADY_V1` in `opencfd.data.sampling` (seed 20261203), so the
  case list is reproducible bit for bit.
- A leakage check runs both on the spec and on the stored files. It enforces three
  things:
  - no parameter row appears in two splits;
  - every case lies in its split's box;
  - no OOD case lies strictly inside the ID box.

**Solver.**
- Steady Newton solver (ADR-0010) on mesh **level 1** (about 64k DoFs at D = 0.1). In
  the DFG 2D-1 study, $C_D$ on this level is within $10^{-4}$ of the finest mesh.
- Mesh sizes scale with $D$, so resolution per diameter is the same for every case.
- If Newton from rest fails, continuation in $Re$ is used. The case records whether it
  needed continuation.

**Fields.**
- All cases are stored on the **512 × 96** base grid.
- The test split is also stored on **256 × 48** and **1024 × 192** for the resolution
  study. Every resolution is sampled from the same FEM solution.
- Fields are stored non-dimensional: $u/\bar U$, $v/\bar U$, $p/(\rho\bar U^2)$.
  Coordinates and the SDF stay in metres.
- The fluid mask comes from the analytic SDF.
- Solid cells hold zeros; pressure there has no meaning.

**Reference forces.**
- $C_D$ and $C_L$ come from the FEM volume method; the surface integral is stored as a
  cross-check.
- The *post-processing floor* is the control-volume force (ADR-0008) applied to the
  gridded ground truth. It is measured for every case and for three control-volume
  sizes.

**Normalisation.**
- Per-channel mean and standard deviation, fitted on **train only**.
- Field statistics use fluid cells only; input statistics ($\log Re$, SDF) use all cells.
- The statistics are stored with the data, in `normalisation.json`.

**Failures.**
- A case that does not converge, or that raises an error, is written as
  `<id>.failed.json` with the reason.
- It is excluded from the HDF5 files and listed in the manifest and the report.
- It is never dropped silently. Acceptance requires at least 95 % of cases to converge.

**Generation.**
- Worker processes write one `.npz` and `.json` per case, so a run is resumable.
- A merge step writes one HDF5 file per split. These files carry no HDF5 timestamps, so
  identical content gives identical hashes.
- The merge step also writes a manifest with SHA-256 hashes. The data stays under
  `data/` (git-ignored); the generated report under `benchmarks/steady-dataset-v1/` is
  committed.

## Alternatives considered

- **One Sobol set over the whole family, assigned to splits by region.** OOD split
  sizes would then follow the volume of each region rather than being chosen.
  Separate sets make the sizes explicit.
- **Random (i.i.d.) sampling.** It leaves gaps and clusters at these sample sizes. Sobol
  covers the box much more evenly for the same cost.
- **A held-out interior Re band.** It tests interpolation rather than extrapolation.
  It is deferred: the test split already measures in-distribution interpolation.
- **All splits at all three resolutions.** This would triple storage for little gain;
  the resolution study needs only test cases.
- **NaN for solid pressure.** It is explicit, but one missed mask turns every loss into
  NaN. Zeros plus a mandatory mask are safer.

## Consequences

- OOD-Re tests extrapolation over only 4 Re units, because the steady range is capped
  by the onset of shedding (ADR-0014). Stronger Re extrapolation would need an unstable branch,
  which is unphysical.
- OOD-geometry tests larger blockage only, not shape changes. Ellipses come later
  (plan §4).
- Storage is about 0.8 MB per case on the base grid (fields, SDF, mask). It is larger
  for test cases because they also hold the study grids.
- Every number in the dataset card comes from the generated report, not from this ADR.
