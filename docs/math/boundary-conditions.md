# Domain and boundary conditions

The initial problem is the Schäfer–Turek "DFG" confined-cylinder benchmark (ADR-0001).

## Domain

- Channel: $[0, L]\times[0, H]$ with $L = 2.2\,$m and $H = 0.41\,$m.
- Obstacle: a circle of diameter $D = 0.1\,$m centred at $(0.2, 0.2)\,$m.

The centre is **0.005 m below the channel centreline** ($H/2 = 0.205$). That asymmetry is
deliberate in the benchmark, and it is why the steady case has a small nonzero lift.

For the learning dataset, the diameter, centre position and (later) shape are varied. The
channel stays fixed so every sample shares one grid.

## Boundary conditions

| Boundary | Condition | Type |
|---|---|---|
| Inlet $x = 0$ | $u = \dfrac{4U_m\,y(H-y)}{H^2},\; v = 0$, with $\bar U = \tfrac{2}{3}U_m$ | Dirichlet |
| Walls $y = 0, H$ | $\mathbf{u} = \mathbf{0}$ (no-slip) | Dirichlet |
| Obstacle surface | $\mathbf{u} = \mathbf{0}$ (no-slip) | Dirichlet |
| Outlet $x = L$ | $\nu\,\partial_n\mathbf{u} - (p/\rho)\,\mathbf{n} = \mathbf{0}$ ("do-nothing") | Natural |

### The outlet condition

The "do-nothing" condition is the natural boundary condition of the weak form when the
viscous term is written as $\nu\nabla^2\mathbf{u}$ (gradient form). It:

- needs no extra term in the variational problem;
- fixes the pressure constant, so mean outlet pressure ≈ 0 for fully developed flow;
- lets vortices leave the domain with little reflection.

If the symmetric-stress form $\nabla\cdot\boldsymbol{\tau}$ is used instead, the natural
condition becomes zero traction, $\boldsymbol{\sigma}\cdot\mathbf{n} = \mathbf{0}$. That
gives slightly different outlet behaviour and can visibly change results near the outlet.
**The solver must use the gradient form to match the benchmark.** This choice is recorded
in the solver ADR.

## Initial conditions (transient)

- Start from rest, $\mathbf{u}(\mathbf{x}, 0) = \mathbf{0}$.
- The inlet amplitude is ramped smoothly, for example $U_m(t) = U_m\,\tfrac{1}{2}(1 - \cos(\pi t/T_r))$
  for $t < T_r$. This avoids an impulsive start, which needs very small time steps.
- The symmetry-breaking that triggers shedding comes from the off-centre cylinder and
  numerical round-off. The **onset time** of shedding is therefore not physically
  meaningful. Only the developed periodic state (the limit cycle) is used for validation
  and training.

## Encoding boundary conditions for the networks

On the regular learning grid:

- **Geometry:** a signed distance function to the obstacle (negative inside), plus a binary
  fluid mask.
- **Inlet:** fixed parabolic shape. After non-dimensionalisation it carries no free
  parameter beyond $Re$.
- **Inside the obstacle:** the velocity target is $\mathbf{0}$, and **pressure is
  undefined**. Pressure is excluded from every loss and metric there.
- **Physics losses** (PINO) add explicit penalties for no-slip and inlet violations. They
  evaluate PDE residuals only on fluid cells at least about two cells from any wall, because
  a staircased wall creates spurious residuals (see ADR-0003).
