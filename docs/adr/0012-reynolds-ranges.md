# ADR-0012: Reynolds-number ranges for the steady and transient datasets

**Status:** Accepted. Fulfils the follow-up promised in ADR-0001.

## Context

ADR-0001 said the steady-data $Re$ range would be fixed only after the onset of vortex
shedding had been measured for our confined geometry, not assumed from the
unconfined-cylinder literature value ($Re_c \approx 47$). A steady solution exists above
$Re_c$, but it is unstable and never observed. Training a "steady" model there would teach
it a non-physical flow.

**Measurement** (`scripts/find_shedding_onset.py` → `benchmarks/shedding-onset/`):
- Start from the steady Newton solution, add an antisymmetric wake perturbation, integrate
  in time, and fit the growth rate $\sigma$ of the lift oscillation in its linear phase.
- Five values, $Re = 40$–$60$, all with fit $r^2 = 1.0000$. $\sigma$ changes sign between
  $Re = 45$ and $50$.
- Result: $Re_c \approx 48.8$. A quadratic fit and linear bracket interpolation agree to
  about 0.1.
- Limits of the measurement: a single mesh (level 1), and the DFG geometry only.

## Decision

| Dataset | $Re$ range | Rationale |
|---|---|---|
| Steady | **[10, 40]** | At $Re = 40$ a perturbation decays with $\sigma D/\bar U \approx -0.09$ (e-folding in about 11 convective times). The margin of about 9 below $Re_c$ covers the unknown shift of $Re_c$ across the geometry family. |
| Transient (periodic shedding) | **[60, 180]** | At $Re = 60$ the growth rate is $\sigma D/\bar U \approx +0.085$, so shedding develops within a practical simulation time. 180 stays below the 2D→3D wake transition (about 190 unconfined). |
| Excluded from MVP training | (40, 60) | Near-critical dynamics: very slow growth or decay makes cases long to simulate and ambiguous to label. Reserved as a later out-of-distribution test across the regime boundary. |

**Required check before generating the steady dataset.** The geometry family (diameter
0.06–0.14, varying centre) changes the blockage and the offset from the centreline, and
both shift $Re_c$. Before generation, run the onset check at $Re = 40$ for the extreme
geometries: the smallest and largest diameters, and the largest offset. If any is unstable
at $Re = 40$, lower the steady upper bound and amend this ADR.

## Alternatives considered

- **Use the textbook value, $Re_c \approx 47$.** That value is for an unconfined
  cylinder. Confinement and the off-centre position change it. It happens to be close
  here, but that was not knowable without measuring.
- **Steady range up to $Re_c$.** Leaves no margin for geometry-induced shifts, and puts
  training data where the steady state is only marginally stable.
- **Run transient cases right from $Re_c$.** Growth near onset is so slow that reaching the
  limit cycle would dominate the cost of the dataset.

## Consequences

- Steady and transient models are trained on disjoint, physically unambiguous regimes.
- The 2D transient data above $Re \approx 150$ is increasingly a 2D *model* of a flow that
  is 3D in reality. This is documented in the dataset card.
- The mesh dependence of $Re_c$ is not quantified. The margins above are meant to absorb
  it, and the required check above is the safeguard.
