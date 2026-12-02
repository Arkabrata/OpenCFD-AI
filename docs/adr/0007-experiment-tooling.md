# ADR-0007: Hydra + MLflow; Optuna later; DVC deferred

**Status:** Accepted (Week 1)

## Context

Experiments must be reproducible from a configuration and comparable across models,
seeds and hyperparameters. The brief lists Hydra, MLflow, Optuna and DVC, and also asks to
avoid unnecessary infrastructure.

## Decision

- **Hydra** for configuration, from Week 5, with composable groups:
  `data/`, `model/`, `train/`, `experiment/`.
- **MLflow** with a local file store, from Week 5. It logs:
  - the resolved configuration;
  - the git SHA;
  - the dataset hash;
  - metrics and artefacts.
- **Optuna** only once the training pipeline is stable (Week 8), with a fixed, reported
  trial budget. Hyperparameters are tuned on the validation split only.
- **DVC deferred.** Datasets are reproducible from (generator git SHA, config, seed), and
  their content hashes are recorded. Released datasets are archived with a DOI.
  Reconsider DVC if collaborators need shared remote data.
- Training loops are **hand-written PyTorch** (no Lightning), so they stay transparent and
  easy to explain.

## Alternatives considered

- **Weights & Biases.** A hosted service with an account dependency. MLflow runs fully
  locally.
- **Plain YAML + argparse.** Simpler, but has no composition or multi-run sweeps.

## Consequences

- Every reported number traces back to an MLflow run. A script generates the benchmark
  tables in `benchmarks/`.
- Each tool is added in the week it is first needed, not before.
