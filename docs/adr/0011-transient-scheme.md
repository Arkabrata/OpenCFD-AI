# ADR-0011: Transient scheme — monolithic semi-implicit BDF2/EXT2

**Status:** Accepted. Refines ADR-0002, which listed IPCS as the default and BDF2 as the
fallback.

## Context

Transient flow is needed to:
- validate the solver against DFG 2D-2 (periodic shedding at $Re = 100$);
- measure the onset of shedding;
- later, generate transient training data.

The scheme must satisfy three requirements:
- be second-order accurate in time;
- use the same spatial discretisation and outflow condition as the validated steady
  solver (ADR-0010), so steady and transient data are comparable;
- be cheap enough for hundreds of trajectories on a laptop.

## Decision

Use **semi-implicit BDF2 with second-order extrapolation of the advecting velocity
(BDF2/EXT2)**, with monolithic Taylor–Hood P2–P1:

$$
\frac{\tfrac32 u^{n+1} - 2u^n + \tfrac12 u^{n-1}}{\Delta t} + (u^*\cdot\nabla)u^{n+1}
- \nu\nabla^2 u^{n+1} + \nabla p^{n+1} = 0,\quad \nabla\cdot u^{n+1} = 0,\quad
u^* = 2u^n - u^{n-1}
$$

The first step uses BDF1, with $u^* = u^n$.

- **One linear solve per step.** Each step is a single linear saddle-point solve (MUMPS LU).
  PETSc reuses the symbolic factorisation, because the sparsity pattern never changes.
- **Consistent outflow.** The outflow keeps the natural do-nothing condition of the
  gradient-form weak formulation, exactly as in the steady solver.
- **Consistent forces.** They use the volume method with the *discrete* time derivative and
  the same $u^*$, so they are consistent with the discrete equations.
- **Start-up.** Runs start from rest with a smooth inlet ramp,
  $\tfrac12(1 - \cos(\pi t/T_r))$, or from a supplied state (for example a steady
  solution plus a perturbation).

## Alternatives considered

- **IPCS / Chorin–Temam projection.** Cheaper per step: three smaller solves with
  constant matrices, factorised once. However:
  - it has a splitting error;
  - it needs an artificial pressure condition at the outflow, $p = 0$. That differs from
    the do-nothing condition and introduces a boundary layer in the pressure.
  - Steady and transient results would then not share a discrete problem.
- **Fully implicit BDF2 (Newton every step).** Same accuracy, several linear solves per
  step, and no stability benefit at $Re \le 200$.
- **Crank–Nicolson.** Second order, but only A-stable, not L-stable, so it can let
  high-frequency start-up oscillations ring. BDF2 damps them.

## Consequences

- **Consistency check.** At a fixed point the scheme reduces exactly to the steady
  equations. The transient solver started from rest at $Re = 20$ reproduces the steady
  Newton drag to about $10^{-8}$ (`tests/sim/test_transient_solver.py`).
- **Cost.** One matrix assembly and numeric LU factorisation per step: about 0.09 s,
  0.25 s and 1.3 s per step on mesh levels 0, 1 and 2 (17k, 65k and 257k DoFs, Apple M3
  Pro, one core). The DFG 2D-2 validation is therefore the most expensive check in the
  project.
- **Stability.** The scheme is not unconditionally stable for convection-dominated flow.
  A convective CFL diagnostic is recorded for every run.
