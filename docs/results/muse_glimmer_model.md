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
- `crates/breeze-cli/src/muse_tokenizer.rs` loads Muse's `tokenizer.json`
  through the host `tokenizers` crate, recognizes the 200k BPE vocabulary plus
  2048 added tokens, and renders the text-only Muse chat markers.
- `crates/breeze-cli/src/muse_backend.rs` parses Muse `config.json`, loads
  BF16 safetensors (single-file or sharded index) into validated dense weights,
  and `breeze run` dispatches to the Muse path when `config.json` identifies a
  Muse model. `fixtures/muse/` holds a tiny config/weights/tokenizer fixture;
  `crates/breeze-cli/tests/muse_run.rs` exercises loading and generation
  through `breeze run`.

## Verified

- `cargo test -p breeze-models --test muse_glimmer` passes 3 tests.
- `cargo test -p breeze-cli --test muse_tokenizer` passes 3 tests,
  `cargo test -p breeze-cli --test muse_run` passes 3 tests (dense and INT4
  tiny fixtures), `cargo test -p breeze-cli --test muse_bench` passes 1 test,
  and `cargo test -p breeze-cli --features serve,structured --test muse_serve`
  passes 1 test.
- The tiny config uses 4 layers, hidden 16, 4 Q heads, 2 KV heads, head width 4,
  intermediate 24, vocab 32 and window 3; expected logits are stored in the test
  from the Python reference.

## Limits / next steps

- This is the portable text-only model core plus tokenizer, loader and
  `run`/`bench`/`serve` integration. Tool use, images/video and the full
  multimodal projectors are not implemented.
- The BF16 safetensors path materializes weights as f32 and cannot fit a
  production Muse checkpoint in 48 GiB. The packed INT4 path does fit: Meta's
  `Muse-Glimmer-1.5-30B-INT4` (4 shards, ~16 GB) loaded on the M3 Max and ran
  `breeze bench --prompt-len 2 --gen-len 1 --runs 1 --context 64 --json`:
  56.72 s wall, 13.9 GB RSS, 1 committed token (CPU reference, f32
  activations). INT8 activation quantization, Metal kernels and batched
  prefill are still required for practical speed and quality parity with the
  trained QAT setup. Tiny fixtures and sharded-index parsing are supported.
- Muse Glimmer 1.5 production weights are BF16 (~60 GB) and exceed the 48 GiB
  M3 Max unified-memory budget when materialized as f32; quantized/streamed
  loading and the Metal kernels remain a separate implementation step.
- Vision input is intentionally out of scope for the first text-only port.
