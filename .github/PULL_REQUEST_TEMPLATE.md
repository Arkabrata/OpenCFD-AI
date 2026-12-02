## What and why

<!-- What does this change, and why? Link the issue or ADR it relates to. -->

## How it was verified

<!-- Tests added or run, numerical checks, benchmark runs (with MLflow run IDs where relevant). -->

## Checklist

- [ ] `ruff check .`, `ruff format --check .`, `mypy` and `pytest` pass locally
- [ ] New physics or numerics code has a numerical test (analytical solution, convergence order or reference band)
- [ ] Assumptions, units and limitations are documented
- [ ] No hand-typed results: any reported number comes from a script or tracked run
- [ ] No proprietary code or data; licences of any new dependency or dataset are recorded
- [ ] Docs updated (and a new ADR added if this changes an architectural decision)
