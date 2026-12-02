# ADR-0003: Regular-grid representation of fields and geometry

**Status:** Accepted (Week 1)

## Context

U-Net and FNO need fields on a regular Cartesian grid. The solver produces fields on an
unstructured, body-fitted mesh. Geometry also has to be given to the networks in a form
they can consume.

## Decision

- **Grid.** The whole channel $[0, 2.2]\times[0, 0.41]$ on a uniform base grid of
  **512 × 96** cells, with $\Delta x \approx \Delta y \approx 0.0043$, about 23 cells per
  reference diameter. For the resolution study, **256 × 48** and **1024 × 192** grids are
  interpolated from the *same* FEM solutions.
- **Interpolation.** Evaluate the FEM solution at grid points with dolfinx point
  evaluation, so P2 velocity is interpolated exactly within each element. Points inside
  the obstacle get $\mathbf{u} = 0$ and pressure marked invalid.
- **Geometry encoding.** Three channels:
  - the exact analytic signed distance function (negative inside the body);
  - a binary fluid mask;
  - normalised $x, y$ coordinates, which give FNO positional information.
- **Masking.** Pressure losses and metrics ignore solid cells. PDE residuals ignore cells
  within about 2 cells of any wall or of the domain boundary.

## Alternatives considered

- **Learn on the mesh directly** (graph networks, GINO). That is the natural long-term
  answer for complex geometry, and is Phase 7. A grid keeps the MVP simple and makes FNO
  directly applicable.
- **Body-fitted (curvilinear) grid mapped to a square**, as in Geo-FNO. Accurate near the
  wall, but adds a mapping step that is unnecessary for one family of shapes.
- **Mask only, no SDF.** Cheaper, but a binary mask gives the network no information
  about distance to the wall, which governs boundary-layer behaviour.

## Consequences

- A staircased wall limits the accuracy of near-wall gradients. Forces are therefore
  computed with a control-volume method, and a "post-processing floor" is measured
  (ADR-0008).
- Storage at the base grid is about 0.6 MB per steady sample (3 fields, float32).
- Resolution-transfer experiments are legitimate because every resolution comes from the
  same continuous FEM solution.
