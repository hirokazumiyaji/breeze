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
    trait implementation;
  - `MuseMatrix` weight abstraction supporting dense f32, packed fractional_q4
    INT4 (U8 low-nibble-even with F16 scale/offset per 256 columns), and GGUF
    Q4_K/F32 tensors dequantized per row.
- `tools/reference/muse_glimmer_reference.py` is an independent pure-Python
  reference used to freeze tiny-model expected logits.
- `crates/breeze-models/tests/muse_glimmer.rs` verifies config validation,
  tiny-model logits against the Python reference across prefill, decode,
  multi-token and checkpoint/restore paths, sliding-window behavior, invalid
  input/context/weight rejection, packed INT4 matvec and GGUF Q4_K block
  dequantization (5 integration tests).
- `crates/breeze-cli/src/muse_tokenizer.rs` loads Muse's `tokenizer.json`
  through the host `tokenizers` crate, recognizes the 200k BPE vocabulary plus
  2048 added tokens, and renders the text-only Muse chat markers.
- `crates/breeze-cli/src/muse_backend.rs` parses Muse `config.json`, loads
  BF16 safetensors (single-file or sharded index), Meta packed INT4 and GGUF
  weights, and `breeze run` dispatches to the Muse path when `config.json`
  identifies a Muse model.
- `crates/breeze-cli/src/muse_metal.rs` packs any Muse matrix (dense/INT4/GGUF
  Q4_K) into Breeze affine4 rows and exposes it through `MatrixSource` for the
  existing `breeze-metal` `GemvExecutor`.
- `crates/breeze-metal/src/gemv.rs` adds a `ResidentMatrix` and
  `GemvExecutor::load_resident`/`linear_resident` API that keeps packed rows
  in Metal buffers instead of re-uploading them through the two transfer slots
  for every token. Resident chunks use the adapter's storage-buffer binding
  limit (capped at 256 MiB).
- `crates/breeze-metal/shaders/dequant_gemv.wgsl` has a specialized affine4
  group-64 path processing 32 rows per 256-thread workgroup with unrolled
  8-nibble word decoding and `vec4` dot products.
- The first resident GEMV is run as a warmup during model load so Metal
  pipeline compilation is outside the first measured prefill; resident
  input/output/params buffers are reused across calls.
- `crates/breeze-cli/src/muse_cache.rs` caches the converted affine4 weight set
  (default macOS `~/Library/Caches/breeze`, override
  `BREEZE_MUSE_CACHE_DIR`, disable with `BREEZE_MUSE_CACHE=0`). Large GGUF
  loads reuse the cache and skip both GGUF parsing and affine4 conversion.
- The Metal forward fuses q/k/v/attention-gate projections into one resident
  matrix and MLP gate/up into one resident matrix.
- `crates/breeze-cli/src/muse_gpu.rs` (macOS) is the full GPU-resident forward:
  RMS norms, GEMV, QK norm/RoPE, attention/gating, SwiGLU and residuals are
  recorded into a **single compute pass in one command encoder per token**,
  with KV caches and activations staying on the GPU; only final logits are read
  back.
  `crates/breeze-cli/shaders/` holds the norm, QK/RoPE, attention and SwiGLU
  kernels. The Metal weight path uploads affine4 matrices directly into GPU
  buffers; the old resident-GEMV host round-trip path remains as a fallback
  implementation in `muse_metal_forward.rs`.
- `crates/breeze-cli/src/muse_metal_forward.rs` implements the full Metal
  Muse forward with affine4 GEMV, KV cache, norms, RoPE, attention and output
  softcap; loaded matrices are uploaded to resident Metal buffers. On macOS `run`/`bench`/`serve` default to this path when the Metal
  device opens; `BREEZE_MUSE_BACKEND=cpu` forces the portable CPU reference,
  and `BREEZE_MUSE_BACKEND=metal` makes Metal failures fatal. Tiny CPU and
  Metal runs produce the same first tokens for the dense/INT4/GGUF fixtures.
- `crates/breeze-cli/src/muse_gguf.rs` parses GGUF v3 metadata/tensor infos,
  validates F32 norms and Q4_K shapes, checks the folded QK-norm weights
  (Unsloth stores `qk_scale_factor` in `attn_q_norm` and 1.0 in
  `attn_k_norm`), and maps `blk.N.*` / `token_embd` / `output` tensors to the
  Muse text weights. The GGUF model directory needs `config.json` and
  `tokenizer.json` alongside the `.gguf` file.
- `fixtures/muse/` (dense), `fixtures/muse_int4/` and `fixtures/muse_gguf/`
  hold tiny config/weights/tokenizer fixtures; `tests/muse_run.rs` exercises
  all three loaders through `breeze run`. `tests/muse_bench.rs` and
  `tests/muse_serve.rs` cover bench/serve dispatch, JSONL records and
  HTTP/SSE diagnostics.

## Verified

- `cargo test -p breeze-models --test muse_glimmer` passes 5 tests.
- `cargo test -p breeze-cli --test muse_tokenizer` passes 3 tests,
  `cargo test -p breeze-cli --test muse_run` passes 4 tests (dense, INT4 and
  GGUF tiny fixtures), `cargo test -p breeze-cli --test muse_bench` passes 1
  test, `cargo test -p breeze-cli --test muse_metal` passes the macOS Metal
  GEMV integration test, and `cargo test -p breeze-cli --features
  serve,structured --test muse_serve` passes 1 test. The tiny run tests pass
  both with default Metal and `BREEZE_MUSE_BACKEND=cpu`.
- The tiny config uses 4 layers, hidden 16, 4 Q heads, 2 KV heads, head width 4,
  intermediate 24, vocab 32 and window 3; expected logits are stored in the test
  from the Python reference.

## Limits / next steps

- This is the portable text-only model core plus tokenizer, loader and
  `run`/`bench`/`serve` integration. Tool use, images/video and the full
  multimodal projectors are not implemented.
- The BF16 safetensors path materializes weights as f32 and cannot fit a
  production Muse checkpoint in 48 GiB. Two quantized paths fit and were run on
  the M3 Max with `breeze bench --prompt-len 2 --gen-len 1 --runs 1
  --context 64 --json` (CPU reference, f32 activations, 1 committed token):
  - Meta packed INT4 `Muse-Glimmer-1.5-30B-INT4` (~16 GB): 56.72 s wall,
    13.9 GB RSS.
  - Unsloth `UD-Q4_K_XL` GGUF
    (`/Users/hirokazumiyaji/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL`): 104.29 s
    wall, 15.9 GB RSS.
- The Metal path was also measured on the same M3 Max with the Unsloth
  `UD-Q4_K_XL` GGUF (`BREEZE_MUSE_BACKEND=metal breeze bench --prompt-len 2
  --gen-len 1 --runs 1 --context 64 --json`). The resident-weight path keeps
  packed affine4 rows in Metal buffers and reuses them across tokens:
  - resident weights, cold conversion cache: 88.46 s total, ~11.25 s prefill,
    30.6 GB peak RSS;
  - full GPU-resident forward, warm affine4 cache (bench `prompt-len 2
    gen-len 2`, context 64, 5 repetitions): prefill median **8.258 tok/s**
    (range 7.52–11.33; one-pass single submission), decode median
    **8.196 tok/s** (range 6.755–9.178); every repetition beats the llama.cpp
    reference below.
  - earlier streaming path: 81.57 s total, 24.17 s prefill, 31.6 GB peak RSS;
  - CPU reference: 104.29 s total, 97.76 s prefill, 15.9 GB peak RSS.
  The full GPU-resident forward beats the recorded llama.cpp Metal reference on
  the same Unsloth UD-Q4_K_XL GGUF: Breeze prefill median 8.258 tok/s vs
  llama-bench pp2 7.30 tok/s, and Breeze decode median 8.196 tok/s (2-token
  decode measurement) vs llama-bench tg1 5.19 tok/s. This is a self/baseline
  throughput comparison, not a paired controlled qualification; CPU fallback
  and tiny-fixture parity tests remain green. Full-model load/upload (~17 s
  with a warm affine4 cache, 14.8 GB peak RSS) is now the largest remaining
  end-to-end cost.
- A quick same-artifact reference on the M3 Max with llama.cpp's Metal backend
  (`llama-bench -m ...UD-Q4_K_XL.gguf -p 2 -n 1 -r 1 -ngl 99`) reported
  pp2 7.30 t/s and tg1 5.19 t/s, versus Breeze's CPU reference pp2
  ~0.020 t/s (97.8 s for the 2-token prefill). This is not a controlled
  comparison (different backends and protocol), but it quantifies the Metal
  kernel gap.
- INT8 activation quantization, Metal kernels and batched prefill are still
  required for practical speed and quality parity with the trained QAT setup.
  The GGUF Q4_K path only implements the types present in Unsloth's
  `UD-Q4_K_XL` (F32 norms, Q4_K matrices) and does not implement k-quants such
  as Q6_K/Q5_K/Q8_0.
- Vision input is intentionally out of scope for the first text-only port.
