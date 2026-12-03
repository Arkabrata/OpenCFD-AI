# Aerodynamic forces

## Definitions

The force per unit span exerted by the fluid on the body is

$$
\mathbf{F} = \oint_{S} \boldsymbol{\sigma}\cdot\mathbf{n}_b \, dS,
\qquad \boldsymbol{\sigma} = -p\mathbf{I} + \mu(\nabla\mathbf{u} + \nabla\mathbf{u}^\top).
$$

Here $S$ is the body surface and $\mathbf{n}_b$ is the unit normal **pointing out of the body,
into the fluid**.

Sign check: at the front stagnation point $\mathbf{n}_b = -\hat{\mathbf{x}}$ and pressure is
high, so $-p\,\mathbf{n}_b = +p\,\hat{\mathbf{x}}$. That is a positive (downstream) drag.

$$
C_D = \frac{2F_x}{\rho\bar U^2 D},\qquad C_L = \frac{2F_y}{\rho\bar U^2 D}.
$$

The force has a **pressure** (form) part and a **viscous** (skin-friction) part. At
$Re = 20$ both are significant. As $Re$ grows, the pressure part dominates.

## Reference values (FEM)

In the finite-element solver, forces are evaluated on the true curved boundary. Two methods
are available:

- a surface integral of $\boldsymbol{\sigma}\cdot\mathbf{n}_b$;
- a volume-integral formulation (testing the residual with a function equal to the
  unit vector on $S$). It converges faster under mesh refinement.

These FEM values are the ground truth for $C_D$ and $C_L$.

## Forces from gridded fields: control-volume momentum balance

Network predictions live on a regular Cartesian grid. There the cylinder is a staircase,
and near-wall gradients are poorly resolved, so a direct surface integral would be
inaccurate. Instead, apply momentum conservation to a rectangular control volume
$\mathcal{V}$ that encloses the body, with outer boundary $\Gamma$ and outward normal
$\mathbf{n}$:

$$
\boxed{\;
\mathbf{F} = \oint_{\Gamma}\left[-p\,\mathbf{n} + \boldsymbol{\tau}\cdot\mathbf{n}
- \rho\,\mathbf{u}\,(\mathbf{u}\cdot\mathbf{n})\right] dS
\;-\; \frac{d}{dt}\int_{\mathcal{V}}\rho\,\mathbf{u}\,dV
\;}
$$

**Derivation sketch.** Write the integral momentum balance for the fluid between $S$ and
$\Gamma$. The force the fluid exerts on the body is equal and opposite to the surface force
the body exerts on the fluid. Solve for $\mathbf{F}$. The body is stationary with $\mathbf{u}=0$
inside, so the volume integral may run over the whole rectangle, solid cells included.

**Why this is better on a grid:**

- $\Gamma$ lies in the well-resolved fluid away from the wall.
- It uses only first derivatives (in $\boldsymbol{\tau}$) and undifferentiated fields.

**Its weaknesses:**

- The time-derivative term needs consecutive snapshots in transient flow.
- The result depends somewhat on the placement of $\Gamma$. We report sensitivity over
  several rectangle sizes.

Implementation: `opencfd.physics.forces` (steady form; Γ along grid lines, trapezoidal
rule, second-order differences).

## The post-processing floor

The control-volume (CV) method has its own discretisation error, so we keep two errors apart:

1. **Floor error.** Apply the CV method to the *ground-truth* FEM fields interpolated onto
   the grid, and compare with the FEM reference forces.
2. **Model error.** Apply the same CV method to the *predicted* fields, and compare with
   (a) the FEM reference and (b) the ground-truth CV value.

Reporting (b) isolates what the network got wrong. Reporting (a) is the honest end-to-end
number. A model can never be credited with accuracy below the floor.
