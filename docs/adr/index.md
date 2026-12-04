# Architecture decision records

An ADR records one significant decision. Each ADR covers:
- the context;
- the alternatives considered;
- the consequences.

ADRs are immutable once accepted. To change a decision, add a new ADR that supersedes the
old one.

| ADR | Title | Status |
|---|---|---|
| [0001](0001-initial-benchmark.md) | Initial benchmark: DFG confined cylinder | Accepted |
| [0002](0002-cfd-solver.md) | Ground-truth CFD solver: FEniCSx | Accepted |
| [0003](0003-grid-representation.md) | Regular-grid representation of fields and geometry | Accepted |
| [0004](0004-nondimensionalisation.md) | Non-dimensional model inputs: Re + geometry | Accepted |
| [0005](0005-fno-from-scratch.md) | Implement FNO from scratch, test against `neuraloperator` | Accepted |
| [0006](0006-data-storage.md) | HDF5 for datasets | Accepted |
| [0007](0007-experiment-tooling.md) | Hydra + MLflow; Optuna later; DVC deferred | Accepted |
| [0008](0008-derived-quantities.md) | Derived quantities and forces computed from predicted fields | Accepted |
| [0009](0009-licensing.md) | Apache-2.0 core; copyleft tools isolated | Accepted |
| [0010](0010-steady-solver-details.md) | Steady solver details and mesh family | Accepted |
| [0011](0011-transient-scheme.md) | Transient scheme: monolithic semi-implicit BDF2/EXT2 | Accepted |
| [0012](0012-reynolds-ranges.md) | Reynolds-number ranges for the steady and transient datasets | Accepted; steady range superseded by 0014 |
| [0013](0013-steady-dataset-design.md) | Steady dataset v1: parameter space, splits and generation | Accepted |
| [0014](0014-steady-range-revision.md) | Steady Reynolds range lowered to [10, 30] | Accepted (supersedes the steady range of 0012) |
| [0015](0015-training-stack.md) | Model inputs, loss, baselines and the training loop | Accepted |
| [0016](0016-evaluation-protocol.md) | Evaluation protocol for model benchmarks | Accepted |
| [0017](0017-fno-design.md) | FNO design: layer variant, modes, padding, precision | Accepted |

**Template:** Status · Context · Decision · Alternatives considered · Consequences.
