# Muse Glimmer 1.5 text model in Breeze

## Implemented

- `crates/breeze-models/src/muse_glimmer/` adds a text-only Muse Glimmer 1.5
  model implementation:
  - validated `MuseGlimmerConfig` (52-layer defaults, layer type derivation,
    per-layer RoPE/NoPE thetas, sliding window, QK scale, output multiplier,
    logit softcap, centered post-norm epsilon);
  - dense `MuseWeights`/`MuseLayerWeights` validation against the text config;
  - portable forward math: weightless embedding RMS norm, centered pre/post
    RMS norms, SwiGLU MLP, QK normalization, GQA, sliding/full causal
    attention, gated attention output, RoPE on non-NoPE layers, final RMS norm,
    output multiplier and tanh logit softcap;
  - `MuseState` KV caches, checkpoint/restore serialization and the `Model`
    trait implementation.
- `tools/reference/muse_glimmer_reference.py` is an independent pure-Python
  reference used to freeze tiny-model expected logits.
- `crates/breeze-models/tests/muse_glimmer.rs` verifies config validation,
  tiny-model logits against the Python reference across prefill, decode,
  multi-token and checkpoint/restore paths, sliding-window behavior, and invalid
  input/context/weight rejection (3 integration tests).

## Verified

- `cargo test -p breeze-models --test muse_glimmer` passes 3 tests.
- The tiny config uses 4 layers, hidden 16, 4 Q heads, 2 KV heads, head width 4,
  intermediate 24, vocab 32 and window 3; expected logits are stored in the test
  from the Python reference.

## Limits / next steps

- This is the portable text-only model core. It is not yet wired into the CLI
  (`run`, `bench`, `serve`), the tokenizer/chat encoder, or the safetensors /
  converted-artifact loader.
- Muse Glimmer 1.5 production weights are BF16 (~60 GB) and exceed the 48 GiB
  M3 Max unified-memory budget when materialized as f32; quantized/streamed
  loading and the Metal kernels remain a separate implementation step.
- Vision input is intentionally out of scope for the first text-only port.
