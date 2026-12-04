# ADR-0015: Model inputs, loss, baselines and the training loop

**Status:** Accepted. Refines ADR-0005 (models), ADR-0007 (Hydra and MLflow) and
ADR-0008 (forces from fields).

## Context

The first models (the U-Net and three non-neural baselines) need:
- a fixed input and target encoding;
- a loss;
- one definition of each error metric, shared by training curves and benchmark
  tables;
- a training loop whose runs can be reproduced and resumed exactly.

All of this has to be settled before model comparisons (plan §7) mean anything.

## Decision

**Inputs** (`opencfd.data.encoding`): five channels on the 512 × 96 grid.

| Channel | Encoding |
|---|---|
| SDF | standardised with train statistics |
| mask | 1 fluid, 0 solid |
| log Re | standardised, constant over the grid |
| x | mapped to [−1, 1] over the channel |
| y | mapped to [−1, 1] over the channel |

The diameter and the centre are not separate inputs: the SDF and the mask encode them
completely.

**Targets.**
- $u/\bar U$, $v/\bar U$ and $p/(\rho\bar U^2)$, standardised per channel with train
  statistics over fluid cells.
- Solid cells of the encoded target are exactly zero, and networks multiply their
  output by the mask.

**Loss.** Mean squared error over fluid cells, in standardised space.

**Metrics** (`opencfd.evaluation.metrics`):
- Relative L2 error per case and per field, over fluid cells, on *physical
  non-dimensional* fields (never standardised ones).
- Reported as mean, median, p90 and maximum over a split.
- The training loop's validation metric uses the same definition, so the number used
  for early stopping and the number in the benchmark tables are the same quantity.
- Force errors come from control-volume forces on the predicted fields, compared with
  the FEM reference and with the ground-truth floor.

**Baselines** (`opencfd.models.baselines`), fitted on train only:
- **Mean field:** the training mean per grid cell.
- **Nearest neighbour:** in $(\log Re, D, c_x, c_y)$ scaled to [0, 1].
- **POD-RBF:**
  - snapshot POD of the standardised fields;
  - thin-plate-spline RBF interpolation of the coefficients;
  - the mode count is chosen on the **validation** split.

**Training loop** (`opencfd.training`):
- Written by hand.
- AdamW with linear warm-up and cosine decay, stepped per optimiser update.
- Gradient clipping and gradient accumulation.
- Mixed precision on CUDA only.
- Early stopping on the validation relative L2 error.

**Reproducibility contract.**
- The sample order of each epoch is a pure function of `(seed, epoch)`.
- A checkpoint holds the model, optimiser, scheduler, loss scaler, all RNG states,
  counters and history.
- Resuming refuses a checkpoint written with a different training config.
- **On CPU, a resumed run reproduces the uninterrupted run bit for bit.** A unit test
  enforces this.
- On GPUs (CUDA, MPS), deterministic kernels are requested. Some MPS backward kernels
  have no deterministic version, so GPU runs are close but not bit-identical.

**Configuration and tracking.**
- The Hydra configs live **inside the package** (`opencfd/conf`), so an installed copy
  can run `opencfd-train`.
- Every run writes its resolved config, checkpoints and `metrics.json` to its Hydra
  output directory.
- MLflow logs to a local SQLite store (`mlruns/mlflow.db`, git-ignored). The file
  store is in maintenance mode in MLflow 3.

## Alternatives considered

- **Diameter and centre as extra scalar input channels.** They are redundant with the
  SDF. Leaving them out keeps the inputs a function of the geometry itself, which also
  works for shapes that have no "diameter" (the planned ellipses).
- **Loss in physical units.** Pressure would dominate, because its variance is the
  largest. Standardised channels weight u, v and p evenly.
- **A relative-L2 loss.** It is closer to the headline metric, but per-sample
  normalisation weights easy low-Re cases as heavily as hard ones, and it is
  ill-conditioned for small fields such as v. MSE is the standard starting point; a
  loss ablation can follow.
- **PyTorch Lightning.** It hides the loop, which is the part this project wants to show
  and test (plan §7).
- **Top-level `configs/` directory** (as in the plan). It would not be included in the
  wheel.

## Consequences

- Baseline numbers, U-Net numbers and validation curves are directly comparable.
- The POD-RBF baseline is tuned on validation data with the same care as the neural
  models, so comparisons are not flattered by a weak baseline.
- CPU-only CI installs the CPU PyTorch wheel. GPU behaviour is not tested in CI.
