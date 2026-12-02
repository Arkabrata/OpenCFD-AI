# Validation benchmark: DFG cylinder

Source: M. Schäfer and S. Turek, *Benchmark computations of laminar flow around a cylinder*.
In: E.H. Hirschel (ed.), *Flow Simulation with High-Performance Computers II*, Notes on
Numerical Fluid Mechanics 52, Vieweg, 1996, pp. 547–566.

Setup: see [Boundary conditions](boundary-conditions.md). $\rho = 1$, $\nu = 10^{-3}$,
$D = 0.1$.

## Acceptance bands

These are the intervals published in the original benchmark. They are the **Phase 1
acceptance criteria** for our solver.

### 2D-1 — steady, $U_m = 0.3$, $Re = 20$

| Quantity | Lower | Upper |
|---|---|---|
| $C_D$ | 5.57 | 5.59 |
| $C_L$ | 0.0104 | 0.0110 |
| $\Delta p = p(0.15, 0.2) - p(0.25, 0.2)$ | 0.1172 | 0.1176 |

High-accuracy reference values reported in later literature are $C_D \approx 5.5795$,
$C_L \approx 0.010619$ and $\Delta p \approx 0.11752$. *These must be checked against the
cited sources before being quoted in results (Week 2 task).*

### 2D-2 — periodic, $U_m = 1.5$, $Re = 100$

| Quantity | Lower | Upper |
|---|---|---|
| $C_{D,\max}$ | 3.22 | 3.24 |
| $C_{L,\max}$ | 0.99 | 1.01 |
| $St = fD/\bar U$ | 0.295 | 0.305 |

Quantities for the periodic case are taken over one period of the developed limit cycle,
after start-up transients have decayed.

## Convergence studies required (Week 2–3)

- **Mesh:** at least 3 meshes with a constant refinement ratio. Report $C_D$, $C_L$ and
  $\Delta p$, and the observed order of convergence. Use Richardson extrapolation where the
  data are in the asymptotic range.
- **Time step (2D-2):** at least 3 values of $\Delta t$. Report $C_{D,\max}$, $C_{L,\max}$
  and $St$.
- **Solver tolerances** are recorded with every result.
