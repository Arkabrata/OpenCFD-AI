# OpenCFD-AI

Neural-operator surrogates for 2D incompressible Navier–Stokes flow, trained on and
validated against a conventional finite-element CFD solver.

!!! warning "Not a replacement for CFD"
    OpenCFD-AI produces **AI-generated approximations**. They are not validated numerical
    CFD results, carry no certification, and must not be used for safety-critical design
    decisions. Every prediction is labelled as a neural surrogate output.

## Status

Pre-alpha, **Phase 0 (research and architecture)**. No models have been trained and no
benchmark results exist yet. Any number that appears in these docs later will link to the
benchmark artefact that produced it.

## Where to start

- [Governing equations](math/governing-equations.md): the physical model and its assumptions.
- [Non-dimensionalisation](math/nondimensionalisation.md): why the model inputs are $Re$
  plus geometry.
- [Validation benchmark](math/benchmark.md): the acceptance bands for the CFD solver.
- [Architecture decisions](adr/index.md): every significant design choice, with
  alternatives and trade-offs.
