# ADR-0006: HDF5 for datasets

**Status:** Accepted (Week 1)

## Context

Datasets hold gridded fields, geometry encodings, scalar targets (drag and lift
coefficients, Strouhal number) and per-case metadata. Expected sizes:
- about 1–2 GB for the steady set;
- about 10–20 GB for the transient set.

Training reads random mini-batches locally.

## Decision

- Store each dataset split as **one HDF5 file** (`h5py`), with chunked datasets and
  per-case attributes:
  - parameters;
  - mesh size;
  - solver tolerances;
  - wall time;
  - converged flag;
  - generator git SHA.
- A dataset manifest records a content hash per file.
- Raw FEM outputs are kept as XDMF/VTK for visual inspection in ParaView or PyVista. They
  are never committed.

## Alternatives considered

- **Zarr.** Better for cloud object storage and parallel writes, but less familiar and not
  needed at this scale. Revisit if datasets move to cloud buckets.
- **NumPy `.npz`.** Simple, but no partial reads, so the full file is loaded.
- **VTK only.** Good for visualisation, slow for training I/O.

## Consequences

- Single-file splits are easy to version, hash and publish (Zenodo or the Hugging Face Hub).
- Concurrent writes are not supported. Generation workers write per-case files, which
  a merge step then combines.
