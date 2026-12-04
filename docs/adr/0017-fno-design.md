# ADR-0017: FNO design: layer variant, modes, padding and precision

**Status:** Accepted. Implements ADR-0005 (`src/opencfd/models/fno.py`).

## Context

ADR-0005 fixed *that* the FNO is written from scratch and checked against
`neuraloperator`. Several design details remained open. Each one changes accuracy, cost or
whether the oracle comparison is possible:
- which Fourier-layer variant to use;
- how retained modes are indexed;
- how a non-periodic channel is padded;
- which precision the spectral products run in;
- how complex weights are stored.

## Decision

**Layer.**
- `z = σ(K h + W h)` is the layer of the original paper (Li et al., 2021):
  - `K` is the spectral convolution, with a bias;
  - `W` is a 1x1 linear skip without bias;
  - there is no activation after the last layer.
- With `channel_mlp: true` (the default), each layer then adds a two-layer pointwise MLP
  (expansion 0.5) with a per-channel soft-gated skip from the layer input. This is the
  default FNO block of `neuraloperator` 2.x.
- `channel_mlp: false` gives the paper's layer, for ablations.
- Lifting and projection are two-layer pointwise MLPs with a hidden width of 2 × `width`.
- `x` and `y` are already input channels, so there is no extra positional embedding.

**Modes.**
- `modes = (my, mx)` retains:
  - frequencies `-my … my-1` along `y` (the full-FFT axis): rows `[0, my)` and
    `[ny-my, ny)` of the unshifted spectrum;
  - frequencies `0 … mx-1` along `x` (the `rfft` half-spectrum axis).
- These are the original paper's conventions. In `neuraloperator` the same set is
  `n_modes = (2 my, 2 (mx - 1))`.
- The weights are indexed by frequency, and the FFT uses `norm="forward"`, so the same
  weights run on any grid with `ny ≥ 2 my` and `nx ≥ 2 (mx - 1)`.
- The default `(12, 24)` retains:
  - ¼ of the `y` spectrum on the 512 × 96 grid;
  - about 9 % of the `x` half-spectrum.

  The high modes are regenerated only by the pointwise nonlinearities. That is the FNO's
  inductive bias, and it is the reason thin boundary layers are expected to be harder for
  it than for the U-Net.

**Padding.**
- Hidden features are zero-padded by `padding` (default 10 %) of each axis on each side,
  so the FFT's implied periodicity does not couple the inlet to the outlet or the two
  walls.
- With `fast_fft_size: true` (the default), the far side gets extra cells so that each
  padded axis is a multiple of 16 with no prime factor above 5.
  - On 512 × 96 this gives 640 × 128 instead of 614 × 116 (614 = 2 · 307).
  - That made an FFT round trip about 5× faster on the Apple GPU (MPS) and 3× faster on
    one CPU, and a full training step about 1.6× faster on MPS.
  - The oracle test turns this off, because `neuraloperator` pads symmetrically.

**Precision.**
- Spectral layers run in float32 inside `torch.autocast(enabled=False)`, also under
  mixed precision.
- Pointwise layers follow autocast.
- Half-precision FFTs are restricted to power-of-two sizes, and the mode products lose
  accuracy in them.

**Weights.**
- Spectral weights are stored as real tensors `(C_in, C_out, 2my, mx, 2)` and viewed as
  complex in the forward pass.
- Optimisers, gradient clipping, `weights_only` checkpoints and the MPS backend therefore
  only see real parameters.

**Default size.**
- `width 32`, `4` layers, modes `(12, 24)`: 4.73 M parameters. The U-Net has 2.14 M.
- The spectral weights dominate: `C² · 2my · mx · 2` per layer.
- `(8, 16)` would match the U-Net's count (2.11 M). The parameter-matched comparison and
  the mode and padding ablations belong to the FNO-versus-U-Net study, which is tuned on
  val. They are not settled by this ADR.

**Oracle test** (`tests/unit/test_fno.py`).
- Our weights are mapped onto `neuraloperator==2.0.0`'s FNO, configured as above, and
  the outputs are compared at 1e-5 absolute and relative tolerance, with and without
  padding.
- The two models currently agree exactly (difference 0.0).
- A deliberately wrong mapping of the negative-frequency rows fails the test, by up to
  1e-2.
- CI installs the oracle on one Python version, through the `oracle` extra.
- The paper variant (`channel_mlp: false`) cannot be compared as a whole model: in that
  configuration `neuraloperator` applies the activation twice per layer. Its parts are
  the same, already-compared modules.

**Other tests.** Without the oracle, the tests check:
- an identity spectral layer passes retained modes exactly and removes all others;
- the negative-`y` band has its own weights;
- the same weights give the same function at 4× resolution for a band-limited input;
- too-coarse grids are rejected;
- the spectral layer stays float32 under bfloat16 autocast;
- the mask and gradients behave correctly, and predictions do not depend on the rest of
  the batch.

## Alternatives considered

- **The paper's layer only.** It is simpler, but it is not the variant people use today,
  and it cannot be checked end to end against the library. It is kept as an option.
- **Symmetric padding to the exact fraction.** It is slower for no modelling benefit.
  The padded region is outside the domain and is cropped.
- **Complex `nn.Parameter`s.** They work on CPU and CUDA, but some optimiser and MPS
  paths have had gaps. Real storage costs nothing.
- **Tensor-factorised spectral weights** (Tucker or CP, as in `neuraloperator`). They
  cut parameters, but they are an optimisation to try only once the dense model is
  understood.

## Consequences

- One FNO training step on MPS takes about 0.6 s at batch 8 on 512 × 96, including the
  optimiser step: roughly 2× the U-Net (0.28 s). Most of the time is in the pointwise
  layers on the padded grid, not in the FFT.
- Resolution transfer (256 ↔ 512 ↔ 1024) needs no code change, only a different grid
  key. Whether accuracy transfers is measured, not assumed (plan §6).
