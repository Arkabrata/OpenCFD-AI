# ADR-0016: Evaluation protocol for model benchmarks

**Status:** Accepted. Makes plan §7 concrete for the steady dataset.

## Context

Neural PDE surrogates are often over-reported (McGreivy & Hakim, 2024). The usual causes:
- weak baselines;
- one lucky seed;
- test data used for tuning;
- error measured only where it looks good;
- speed-ups computed without the cost of data and training.

A benchmark here must make each of these failure modes visible, not just avoid them
privately.

## Decision

**Data use.**
- train is used for fitting.
- val is used for every choice: early stopping, checkpoint selection and the POD-RBF
  mode count.
- **test, ood_re and ood_geometry are touched only to report.** The report says so
  explicitly.

**Seeds.**
- Every neural configuration is trained with **3 seeds**.
- Each statistic is reported as the mean ± standard deviation over seeds.
- Per-seed values are kept in `results.json`.

**Baselines.**
- Mean field, nearest neighbour and POD-RBF (ADR-0015) are evaluated on every split in
  the same run.
- POD-RBF is tuned on val, like the neural models.

**Metrics** (`opencfd.evaluation.benchmark`, per case, physical non-dimensional fields,
fluid cells only):

| Category | Metric | Reported as |
|---|---|---|
| Field | relative L2 per field and the mean over u, v, p | median, p90, **max** |
| Engineering | drag from the predicted fields (control volume) vs FEM; lift absolute error | median, p90, max, beside the ground-truth floor |
| Physics | mean \|∇·u\| on interior cells ÷ the same for the gridded ground truth | median |
| Paired | share of cases where the model beats POD-RBF | per split |

- **Worst-case errors are reported, not only means.** OOD splits are always reported,
  including when they look bad.
- Field accuracy and force accuracy are **reported separately**: a model can be better
  at one and worse at the other.

**Cost.**
- Parameter count and training wall time, with the device.
- Inference latency: the median of repeated forward passes, including transfer to the
  device:
  - on one CPU thread;
  - on all CPU threads;
  - on the GPU;
  - at batch sizes 1 and 16.
- **Speed-up** compares the surrogate on **one CPU core** with the FEM case time on one
  core (meshing, solve and gridding), on the same machine.
- The **amortised break-even** is (dataset generation core-time + training time) divided
  by the time saved per query: the number of predictions before the surrogate pays for
  itself.

**Provenance.**
- The report records the git commit of each training run and of the report itself.
- Every number is computed by `scripts/benchmark_steady.py` from saved runs and dataset
  files. Nothing is typed by hand.

## Alternatives considered

- **Mean relative L2 only.** It is the usual headline metric, but it hides
  long tails, force errors and unphysical fields.
- **Speed-up against the FEM on many cores, or the surrogate on a GPU.** Either can be
  made arbitrarily favourable. Single-core against single-core is the least flattering
  like-for-like comparison. GPU latency is reported separately.
- **Statistical tests between models.** With 3 seeds, a mean ± standard deviation plus
  per-case paired win rates is more informative than p-values.

## Consequences

- Benchmark reports are longer, but each claim can be checked against a specific
  number and figure.
- Training cost grows threefold (seeds). On the development machine, one U-Net seed
  takes about 1.7 h for 100 epochs.
