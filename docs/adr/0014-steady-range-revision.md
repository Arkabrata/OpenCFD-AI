# ADR-0014: Steady Reynolds range lowered to [10, 30]

**Status:** Accepted. Supersedes the steady range of ADR-0012. The transient range and the
excluded band of ADR-0012 move accordingly (see *Decision*).

## Context

ADR-0012 set the steady dataset range to $Re \in [10, 40]$. That followed from
$Re_c \approx 48.8$, measured for the DFG geometry (blockage 0.244). It also made a check
mandatory before data generation: the perturbed-steady-state test at $Re = 40$ for the
extreme geometries of the dataset family.

The check failed (`benchmarks/steady-stability/`):

| Geometry (corner of the family) | Blockage | σ D/Ū at Re = 40 |
|---|---|---|
| D = 0.06, centred | 0.146 | **+0.030** |
| D = 0.06, centred, furthest downstream | 0.146 | **+0.013** |
| D = 0.06, offset 0.055 m | 0.146 | −0.018 |
| D = 0.14, centred | 0.341 | −0.28 |
| D = 0.14, offset 0.055 m | 0.341 | −0.40 |

Low blockage near the centreline is the least stable configuration. Confinement and an
off-centre position both stabilise the wake strongly. A sweep of the least stable corner
(Re = 30, 33, 36, 40, all fits $r^2 = 1.0000$) gives **$Re_c \approx 36.5$**. A quadratic
fit and bracket interpolation agree to 0.05.

The 1,500 cases already generated with the old range were discarded before merging. Some
of them were unstable steady states, which are never observed physically.

## Decision

- **Steady range: $Re \in [10, 30]$.**
  - In-distribution: $[10, 26]$.
  - OOD-Re: $[26, 30]$.
  - The geometry ranges of ADR-0013 are unchanged.
- **Verification.** Every corner of the family is stable at $Re = 30$. The least stable
  corner has $\sigma D/\bar U = -0.07$, an e-folding time of about 14 convective times.
  This is the same margin as the DFG geometry at the old bound ($-0.09$ at $Re = 40$).
  In $Re$, the bound is 6.5 below the lowest measured $Re_c$, about 18 % (ADR-0012 used
  about 18 % below the DFG value).
- **Excluded band.** It becomes $(30, 60)$ for MVP training. Transient data still starts
  at $Re = 60$, because that is where the DFG geometry sheds reliably. Transient cases
  for low-blockage geometries could start lower; that is decided with the transient
  dataset.
- **Required check.** The check of ADR-0012 stays in force for any future change of the
  family. It is now part of `scripts/check_steady_stability.py`, which reports its
  verdict at the top $Re$ of the current dataset spec.

## Alternatives considered

- **Raise the minimum diameter instead** (keep $Re \le 40$). This keeps a wider $Re$
  range but removes the least confined geometries. Geometry variety is a main
  generalisation axis of the project, and the onset for a larger minimum diameter
  would itself need measuring.
- **A geometry-dependent upper bound** $Re_{max}(D, c_y)$. This keeps the most data,
  but makes the parameter space non-rectangular, and needs $Re_c$ over the whole family,
  not just at its corners.
- **Keep the unstable steady solutions.** They are valid solutions of the steady
  equations, but not of the physical problem. A model trained on them learns a flow that
  does not occur.

## Consequences

- The steady range is narrower: 20 Re units instead of 30. OOD-Re extrapolates by 4
  units instead of 5.
- The check rests on the five corners plus monotonic behaviour between them (σ falls with
  blockage and with offset in every measurement). The interior of the family is not
  sampled. This assumption is stated in the dataset card.
- $Re_c$ was measured on mesh level 1 only, as in ADR-0012.
