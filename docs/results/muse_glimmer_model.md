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
  dequantization, and the conversion of BF16 matrices (6 integration tests).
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
- On macOS, `run`, `bench` and `serve` use the GPU-resident Muse model in
  `crates/breeze-cli/src/muse_gpu.rs` by default. Set `BREEZE_MUSE_BACKEND=metal`
  to require Metal or `BREEZE_MUSE_BACKEND=cpu` for the portable reference.
  The Metal path requires subgroup operations and mappable storage buffers.
- The Metal loader reads Q4_K projections [in small
  parts](#weights-straight-from-the-file) and copies them into mapped weight
  buffers as lane-ordered 64-row tiles.
  Headers are grouped by eight rows with even rows before odd rows; each code
  plane is ordered so a decode warp reads one contiguous 512-byte region for
  each row of its row pair. Every eight bytes hold two neighboring columns of
  each of the four 8-column groups, and the kernels that write projection inputs
  use the same order. All projection kernels read the same tiles.
  Q/K/V/gate and MLP gate/up are fused, and each projection has one weights
  buffer. A model with matrices in other formats uses affine4 throughout.
  The embeddings of the words stay in the GGUF file.
- Up to eight workers each read a layer and upload it, and tokenizer
  parsing runs concurrently. Layers retain
  their original order. Each GPU submission processes up to 512 tokens.
  Whole tiles of 64 prompt tokens and the rest of a prompt run in separate
  batches. For a single token, a Q4_K workgroup computes 32 or 64 rows with two or
  three warps, chosen from the projection's shape.
  Every lane scores four rows against one read of its inputs, and the
  warps split the columns. Codes are multiplied and summed before the group
  scale and bias apply. Subgroup shuffles and shared memory combine the
  partial sums in f32.
- Whole prompt tiles run on a [Metal
  kernel](#larger-prompt-tiles-and-matrix-attention) that works in FP16 and
  reads activations packed as FP16. Smaller batches use [another Metal
  kernel](#small-batches-on-matrix-instructions), which computes 16 rows for
  eight tokens in FP32. With `BREEZE_MUSE_F16_PREFILL=0` it covers whole prompt
  tiles too.
- Each layer writes the batch's keys and values before applying causal
  attention. By default, sliding layers keep the window plus up to 512 positions so
  the last write cannot overwrite a key still needed by the first query.
  Full layers retain the configured context. The cache holds FP16 values. For
  this checkpoint, a 32,768-token context allocates 0.50 GiB for keys and values.
  With `--prefix-cache`, sliding layers retain the full context so that the worker
  can go on with [several conversations](#several-conversations) and share their
  beginnings in tiles of 64 tokens. Attention still respects the configured
  window. The KV buffers then use 1.63 GiB at 32,768 positions or 0.41 GiB at
  8,192. `BREEZE_MUSE_F16_PREFILL=0` keeps the cache in FP32, which doubles these
  sizes.
- One [Metal attention kernel](#larger-prompt-tiles-and-matrix-attention) serves
  every batch size. A SIMD group scores eight queries that share their keys:
  eight tokens of one head, or eight heads of a single token. [Scores are
  bounded](#bounded-softmax-and-shared-norm-reductions), so the softmax needs no
  running maximum and the keys can be split into partial sums. A second dispatch
  adds the sums, normalizes and applies the output gate. Heads that do not have
  128 channels, or KV heads that do not serve a multiple of eight query heads, use
  a plain WGSL kernel.
- On intermediate prompt batches, the last layer only computes its keys and
  values. Only the final batch needs its attention, output projection
  and MLP. Only the final position needs the vocabulary projection and CPU
  readback. Cancellation checks occur between batches.
- A [DFlash2 draft model](#dflash2-draft-model) in a `dflash-*.gguf` file next to
  the model guesses seven tokens per pass. `muse_draft.rs` holds its weights and
  the selector, and `muse_gpu/draft.rs` runs it on the kernels and buffers of its
  target. Its KV cache adds 50 MiB, or 0.63 GiB with `--prefix-cache` at 32,768
  positions.
- An encoder in an `mmproj*.gguf` file next to the model lets `serve` [read
  pictures](#pictures). `pictures.rs` decodes PNG and JPEG files and shrinks them.
  `muse_gpu/vision.rs` turns every 28 × 28 pixels into the embedding of a token. Its
  matrices stay in the formats of the file, and the kernels for their products and for
  attention use the matrix instructions of Metal.
- The CPU maps the logits buffer directly. It scans the full valid vocabulary
  for the 64 best scores and applies the monotonic softcap to them. Equal scores
  keep the order of their IDs. The full logits path remains available for
  constrained generation.
- The separate `muse_metal_forward.rs` implementation uses the affine4 cache
  in `muse_cache.rs`. The default GPU path skips this cache entirely. Existing
  cache files stay on disk. The cache key for the separate implementation
  changed because the GGUF layer weights now use the corrected layout.
- `crates/breeze-cli/src/muse_gguf.rs` parses GGUF v3 metadata/tensor infos,
  validates F32 norms and Q4_K shapes, checks the folded QK-norm weights
  (Unsloth stores `qk_scale_factor` in `attn_q_norm` and 1.0 in
  `attn_k_norm`), and maps `blk.N.*` / `token_embd` / `output` tensors to the
  Muse text weights. The loader removes the unit offset folded into the four
  per-layer norms and restores split-half Q/K rows from interleaved rotary pairs.
  The GGUF model directory needs `config.json` and
  `tokenizer.json` alongside the `.gguf` file.
- `fixtures/muse/` (dense), `fixtures/muse_int4/` and `fixtures/muse_gguf/`
  hold tiny config/weights/tokenizer fixtures; `tests/muse_run.rs` exercises
  all three loaders through `breeze run`. `tests/muse_bench.rs` and
  `tests/muse_serve.rs` cover bench/serve dispatch, JSONL records and
  HTTP/SSE diagnostics.

## Verified

- `cargo test -p breeze-models --test muse_glimmer` passes 6 tests.
- `muse_run` checks the GGUF norm offsets and Q/K ordering against the dense
  fixture. `muse_metal` compares native Q4_K GPU logits with a synthetic CPU
  reference on a two-layer model with sliding and full attention. The test
  covers batches of 1 to 128 tokens on both sides of each tile size. Drafts of 2
  and 8 tokens must be accepted up to their first error. Logits must agree within
  4e-4, or 1e-5 with `BREEZE_MUSE_F16_PREFILL=0`. A 600-token prompt that wraps
  around the KV ring must match the same prompt in batches of 32, and eleven splits
  of a 128-token input must match a single submission.
  The dense fixture also checks batched against
  serial Metal execution across batch and attention tile boundaries. A
  4,096-token test compares the last token of a full batch against a separate
  decode step. The cache tests cover an exact
  match, edits on either side of a batch boundary, a shortened input,
  cancellation, external model access and context overflow. Two conversations
  that fill the ring must match cold runs bit for bit wherever they start, and
  3,000 random turns of four conversations must match a scripted model without a
  cache. Streaming
  tests cover multi-token UTF-8 and cache accounting in diagnostics.
- `muse_draft` writes a tiny model and a draft model to GGUF files. The draft model
  must load with its BF16 matrices converted, follow its context independently of
  the batch sizes, and leave the generated tokens unchanged. Texts of different
  lengths that share a pass must get the scores of passes of their own, from both
  models.
- The encoder for pictures must match a calculation on the CPU for a small model of five
  layers. In `muse_draft`, another tiny encoder turns white into one word and black into
  another. Prompts with such pictures must give the same scores as those with the words,
  wherever a batch, a tile of the cache or an earlier prompt ends. Shrunken pictures must
  match those of Pillow.
- The portable reference test uses 4 layers, hidden 16, 4 Q heads, 2 KV heads, head width 4,
  intermediate 24, vocab 32 and window 3; expected logits are stored in the test
  from the Python reference.

## M3 Max measurements

Breeze ran the same local Unsloth Muse Glimmer 1.5 30B UD-Q4_K_XL GGUF on
a 40-core GPU with 48 GiB unified memory. Tables report medians of completed
release-build repetitions unless specified otherwise. The CLI benchmark repeats token ID 2
and uses greedy decoding. CLI times start after loading and warmup. Total time
ends at the last generated token.

### Hardware and workload ceilings

For a single sequence with native Q4_K projections and f32 activations, the
roofline model uses 400 GB/s of unified memory bandwidth from
[Apple's 40-core M3 Max specifications](https://support.apple.com/en-us/117737).
The 14.1 TFLOP/s FP32 peak is a
[third-party estimate](https://nanoreview.net/en/gpu/apple-m3-max-gpu-40-core).
Neither number is a sustained rate for Low Power Mode. GB and TFLOP use
decimal units. Each multiply-add counts as two floating-point operations.

The GGUF tensor directory contains 731 tensors. The input embedding requires
a single row per token. The readout scans all vocabulary rows. For hidden
width H = 6,656, intermediate width F = 19,968, query width Q = 4,096, KV
width K = 256 and vocabulary V = 202,048, the projection weight counts are

- `body = 52 × H × (3Q + 2K + 3F) = 25,163,726,848` for the attention
  projections (including the gate) and MLP
- `head = H × V = 1,344,831,488` for the vocabulary
- `(body + head) × 144 / 256 = 14,911,064,064` packed bytes per decode step.
  This matches the sum of all Q4_K matrices except the input embedding.
  The three feed-forward projections account for 78.2% of those bytes.

**Decode.** Streaming these weights exactly once per token at full bandwidth
takes 37.28 ms, an optimistic 26.83 tok/s. This assumes dense autoregressive
execution without speculative decoding or concurrent requests. The estimate
omits activation and KV traffic, normalization, unpacking, scheduling and
sampling. The effective weight bandwidth below is inferred from throughput.

**Prefill.** Each GPU batch contains up to 512 input tokens. For a batch of
`b` tokens, count `2 × body × b` projection FLOPs and
`4 × Q × sum(13t + 39 × min(t, 2048))` attention FLOPs, where `t` is each
one-based position in the entire prompt. The latter covers query-key and weighted
value products for 13 full and 39 sliding layers. For each intermediate
batch, subtract the last layer's attention products and the cost of
`H × (3Q + 3F)` query, gate, output and MLP weights. For each batch, take the larger of the ideal
one-read weight time and the FP32 time. Add the vocabulary projection
once per prompt. This assumes perfect reuse across the batch and omits
work on padded positions. At 2,048 tokens the current estimate is 103.37
TFLOP and 279.30 tok/s. It was 103.53 TFLOP while the last layer still
computed its queries. Measurements below from before the 512-token batches
used 128 (12.81 TFLOP and 281.36 tok/s at 256 tokens). The earliest ones also
used all layers for every position and a readout per 128 tokens including the
tail (12.92 TFLOP and 278.41 tok/s at 256 tokens).

**Low Power Mode.** With AC power connected, three calibration runs each
measured two sets of reductions over a 61.34 MB buffer and two sets of
independent FP32 fused multiply-add chains. Each set took the median of
11 timed submissions after warmup. The six bandwidth results ranged from
347.57 to 370.88 GB/s and the six compute results from 5.68 to 6.12 TFLOP/s.
Substituting their medians (354.7 GB/s and 5.70 TFLOP/s) gives reference
rates of 23.79 tok/s for decode and 113.87 tok/s for 256-token prefill.
These short probes are sensitive to caching and clock changes. They cannot
establish a sustained limit. The tables use the hardware peaks.

### Rust completion without prompt lookup

These runs used AC power, Low Power Mode, an 8,192-token context, and the
same UD-Q4_K_XL file (SHA-256
`638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa`).
The short task continued a slice merge function. The long task supplied
`crates/breeze-cli/src/muse_gguf.rs` and requested tests for the header
reader and tensor dimensions. The [individual runs](muse_completion.csv)
record a digest of each 128-token completion. All ten outputs matched
their respective task's reference text. The fixed cutoffs measure speed,
and the generated fragments have not been evaluated for correctness.

Each request processed its entire input after model loading. A temporary
release harness called Breeze Metal directly with greedy selection,
no prompt lookup and no prefix reuse. The comparison used a single slot
on localhost, llama.cpp build 13496 (`e922afc6e`) with token IDs and
`cache_prompt=false`, and Ollama 0.40.25 with the same rendered prompt in
raw mode. Ollama selected its llama.cpp runner for this GGUF. Both servers
reported zero cached tokens. Their times include local streaming.
The generation rate covers 127 steps after the first token.

| Engine | Input tokens | First token (s) | Generation (tok/s) | Total (s) |
| --- | ---: | ---: | ---: | ---: |
| Breeze, previous | 206 | 3.04 | 11.89 | 13.73 |
| Breeze, updated | 206 | 3.04 | 12.22 | 13.44 |
| llama.cpp | 206 | 1.73 | 10.67 | 13.63 |
| Ollama | 206 | 1.64 | 12.35 | 11.92 |
| Breeze, previous | 4,671 | 70.67 | 10.46 | 82.81 |
| Breeze, updated | 4,671 | 66.17 | 11.97 | 76.78 |
| llama.cpp | 4,671 | 32.99 | 11.97 | 43.60 |
| Ollama | 4,671 | 34.82 | 11.75 | 45.63 |

The short Breeze rows use medians of two runs per build. All other rows
are single runs. Clock variation affects these results. The updated long
run reached 70.59 input tok/s and 45.5% of the 26.31 tok/s single-token
bandwidth estimate. Its 33.18 s gap to llama.cpp occurred almost entirely
before the first token. The 80% generation target is 21.05 tok/s.

The new build submits up to 128 input tokens at once, keeping the Q4_K
projection tiles at 8, 16 and 32 tokens. In a rotating-order comparison
on the same 15 segments of 128 IDs, 64-token submissions processed
67.87 tok/s, 128-token submissions processed 72.14 tok/s and 128-token
submissions with wider 64-token projection tiles processed 71.43 tok/s.
All three variants agreed on the next token for each segment. The bigger
submission retains the existing cancellation interval and 64-token
prefix reuse granularity. Independent key loads in the attention shader
let the GPU overlap memory access with dot products.

**Paired check.** A second harness kept one model resident and alternated
which implementation ran first at each position. Both processed the same
input IDs and wrote their own results back at that position. Full KV
storage allowed rewinding without overwriting earlier keys. This isolates
the batch size and attention changes from loading and most clock drift.
The [paired durations](muse_prefill_pairs.csv) include all 4,671 input
positions and the 127 steps after the first prediction. The 128 output
IDs agreed with both standalone runs.

| Stage | Previous (s) | Updated (s) | Previous (tok/s) | Updated (tok/s) | Updated faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| Input through first prediction | 70.03 | 64.84 | 66.70 | 72.04 | 34 of 37 |
| Serial generation | 11.03 | 11.00 | 11.51 | 11.54 | 64 of 127 |

Input throughput rose 8.0%. The 0.3% difference during generation falls
within the observed variation. The summed times fell from 81.07 to
75.84 seconds. These sums exclude the harness's work between steps.

### Half-precision prefill tiles

This section records the setting when it was opt-in. It is now
[the default](#four-row-decode-and-fp16-prefill-by-default).
`BREEZE_MUSE_F16_PREFILL=1` enabled an experimental Metal pipeline for
GGUF Q4_K prompt batches of 33–128 tokens. A workgroup stages a 64 × 32
weight tile and a 32 × 32 input tile in 6 KiB of shared memory, down from
12 KiB. Both tiles convert back to FP32 for the matrix products and
accumulation. The model file, KV storage, serial generation and verification
of up to 32 draft tokens stay unchanged. Rounding the inputs and weights
can change predictions. FP32 remained the default.

For an edited prompt, the FP16 path reuses whole 128-token batches. This
keeps the final batch on the same precision path as a fresh request.
Exact prompt matches still reuse the entire prompt and first prediction.

**Rust completion.** We repeated the two coding tasks above with the same
model, 8,192-token context, AC power and Low Power Mode. The release harness
processed the entire input on each request with prefix reuse and prompt
lookup disabled. It ran FP16 first in the first comparison and FP32 first
in the second. Each process handled the short, long and short tasks in order
after loading and warmup. The [individual runs](muse_prefill_precision.csv)
include the SHA-256 of each completion. The table gives medians of four
short and two long requests per mode.

| Tile storage | Input tokens | First token (s) | Generation (tok/s) | Total (s) |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 206 | 3.15 | 12.31 | 13.49 |
| FP16 | 206 | 2.38 | 11.86 | 13.08 |
| FP32 | 4,671 | 65.50 | 11.49 | 76.55 |
| FP16 | 4,671 | 53.21 | 11.38 | 64.40 |

On the long input, first-token latency fell 18.8% and total latency fell
15.9%. Serial generation was 1.0% slower in these runs. The earlier
llama.cpp and Ollama runs finished in 43.60 and 45.63 seconds. All 12
Breeze completions matched the previous 128 token IDs for their task.
Two prompts cannot establish general quality or BF16 parity.

**Cache and verification checks.** A separate run with FP16 tiles enabled
started from a 320-token prefix of the long task. Edits at offsets 192,
256, 192, 63 and 155 produced prompts of 289, 257, 225, 128 and 193 tokens.
The cache reused 128, 256, 128, 0 and 128 tokens respectively. In each case
all 202,048 final logits matched a fresh run bit for bit. On the short
task three consecutive 32-token verification batches agreed with the
serial completion.

**Ceilings.** The long FP16 run medians correspond to 87.78 input tok/s and 11.38
generated tok/s. The hardware estimates for this length are 276.61 and
26.31 tok/s, giving 31.7% and 43.2% respectively. The 21.71 s estimated
minimum total time is 33.7% of the measured 64.40 s. Using the separate
short Low Power Mode probes gives reference rates of 111.83 and 23.33
tok/s. The observed rates reached 78.5% and 48.7% of those references.

### Partial Q4_K tiles and paired attention

We measured the same GGUF on AC power in Low Power Mode. The previous
kernel rounded batches above 32 tokens up to the next multiple of 32.
For example, the last 78 tokens of the 206-token task previously used
96 slots. Two full tiles and one 16-token tile now use 80 slots. The
precision choice still applies to the whole batch. Attention also loads
two adjacent FP32 value channels together.

**Prototype.** The first version shared one shader entry point for full
and partial tiles. The [paired measurements](muse_tile_pairs.csv) alternate
which version ran first, with both using the same resident weights.
Each `prompt` pair starts at position zero with a prefix of the Rust
merge task and times through the final logits. Each of the 202,048 scores
matched bit for bit in every pair. The table sums elapsed times across
the specified lengths.

| Prompt lengths | Pairs per mode | FP32 previous → prototype (s) | FP16 previous → prototype (s) |
| --- | ---: | ---: | ---: |
| 33, 40, 41, 48, 65, 72, 73, 78, 80, 97, 104, 105, 112 | 13 | 23.11 → 21.09 | 14.66 → 13.95 |
| 49, 81, 113, 127, 128 | 5 | 10.34 → 10.37 | 5.99 → 6.09 |
| 206 | 2 | 8.24 → 7.88 | 4.76 → 5.02 |

All 13 FP32 and 12 of 13 FP16 pairs with a smaller final tile finished
sooner. Total time for those lengths fell 8.7% and 4.8% respectively.
The five lengths in the second row kept the same tile count and sizes.

The 4,671-token task ended in 63 tokens, so every batch retained its
previous tile sizes. We measured all 37 input batches and 127 generation
steps in pairs at matching positions. Each version processed every input
ID, with no prompt lookup or cached prefix shortcut. Both modes reproduced
all 128 reference output IDs.

| Tile storage | First token, previous → prototype (s) | Generation, previous → prototype (tok/s) | Total, previous → prototype (s) |
| --- | ---: | ---: | ---: |
| FP32 | 88.63 → 88.72 | 10.98 → 11.04 | 100.20 → 100.23 |
| FP16 | 57.37 → 57.12 | 9.22 → 9.21 | 71.14 → 70.92 |

The differences in long-task totals were below 0.4%. Machine load varied
during these runs. Compare the two versions within each pair. Absolute
times across sessions or precision modes reflect different conditions.
In two isolated attention tests with 128 queries starting at position
8,064, paired value loads reduced time by 8.5% and 13.9%. That gain did
not establish an end-to-end speedup on this long prompt.

**Final implementation.** On the 206-token task the shared entry point
increased aggregate FP16 time to first token by 1.5% over eight pairs.
Separate entry points now keep the batch length read out of the full
32-token tile. We repeated [eight pairs per mode](muse_prompt_tiles.csv)
with alternating order, using the CLI's 128-token prefill followed by
78 tokens and greedy selection. Each run processed the whole prompt
with the same resident model. Every run returned token 1289 first.

| Tile storage | Median first token, previous → final (s) | Sum of eight times, previous → final (s) | Faster pairs |
| --- | ---: | ---: | ---: |
| FP32 | 3.60 → 3.65 | 28.90 → 29.07 | 5/8 |
| FP16 | 3.23 → 3.08 | 25.08 → 23.73 | 7/8 |

The last 78 tokens took 2.6% less time in aggregate with FP32 and 5.8%
less with FP16. Including the first 128 tokens, time to first token rose
0.6% with FP32 and fell 5.4% with FP16. The measurements include variation
in the first batch, where the tile sizes stayed the same.

**Full completions.** A separate run of the final release library used
an 8,192-token context, no prefix reuse and no prompt lookup. All three
128-token sequences matched the reference IDs exactly. These single
runs exclude model loading and warmup.

| Tile storage | Input tokens | First token (s) | Generation (tok/s) | Total (s) |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 4,671 | 69.36 | 9.51 | 82.71 |
| FP16 | 206 | 3.14 | 8.90 | 17.41 |
| FP32 | 206 | 4.25 | 8.84 | 18.62 |

The long run reached 67.34 input tok/s and 9.51 generated tok/s,
24.3% and 36.2% of the respective hardware estimates. The estimated
minimum of 21.71 s was 26.3% of elapsed time. Reaching 80% for the
whole request would require 27.14 s or less. This run was slower than
the earlier FP16 median of 64.40 s. The measurements came from separate
sessions with varying system load.

**Long prompt, final FP16 comparison.** We alternated the two versions
at each position with the same resident weights. The [rows marked
`final`](muse_tile_pairs.csv) cover the entire input and each generation
step after the first prediction. Full KV storage allowed both versions
to run at the same position. Both produced the same 128 reference IDs.
The sums exclude the time spent switching versions.

| Stage | Previous (s) | Final (s) | Previous (tok/s) | Final (tok/s) | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Input through first prediction | 64.15 | 64.97 | 72.81 | 71.90 | 15/37 |
| Serial generation | 11.58 | 11.52 | 10.97 | 11.02 | 66/127 |

Time increased 1.0% overall, from 75.73 to 76.49 s. The final build
reached 26.0% of the estimated input ceiling, 41.9% of the generation
ceiling and 28.4% overall. None of the 37 input batches could use a
smaller tile. One paired run cannot establish a reliable difference
of this size.

For scale, substituting the short Low Power Mode measurements of
5.70 TFLOP/s and 354.7 GB/s into the same model gives 41.77 s for
input and 5.44 s for generation. Even the input estimate alone exceeds
the 27.14 s target. These short probes do not measure a sustained limit.

### First native Q4_K implementation

The baseline used its existing affine4 cache. The first native Q4_K
implementation read the original weights directly.

| Build | Input | Output | Runs | Prefill tok/s | Decode tok/s | First token (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 41478f2 | 32 | 16 | 5 | 8.69 | 8.61 | 3.68 | 5.39 |
| Native Q4_K | 32 | 16 | 5 | 23.14 | 11.34 | 1.38 | 2.75 |
| 41478f2 | 256 | 32 | 3 | 8.83 | 8.32 | 28.99 | 32.67 |
| Native Q4_K | 256 | 32 | 3 | 22.81 | 10.20 | 11.22 | 14.23 |

The GGUF fixes change model outputs, so these numbers compare throughput
for equal token counts. They do not establish full-model BF16 quality parity,
a hardware maximum or a controlled comparison with other engines.

For the five short runs in one process, `/usr/bin/time -l` measured 45.03 s
before and 20.29 s after, including startup. Peak memory footprint went from
30.84 to 19.62 GB. Maximum RSS went from 16.29 to 19.58 GB. These are separate
macOS counters from one invocation per build. OS file caches were uncontrolled.

### Tiled Q4_K implementation

A subsequent comparison used the saved first native Q4_K binary and the tiled
implementation with split attention. The Mac was plugged in with Low Power
Mode enabled. The two builds used the corrected GGUF layout and f32
activations. Only one model was loaded at a time. For the short prompt,
each build ran twice with the order reversed for the second pair. The table
reports the median across both sets of three repetitions per build.

| Build | Input | Output | Runs | Prefill tok/s | Decode tok/s | First token (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First native Q4_K | 32 | 16 | 6 | 20.40 | 10.05 | 1.57 | 3.06 |
| Tiled Q4_K | 32 | 16 | 6 | 55.54 | 11.39 | 0.58 | 1.89 |
| First native Q4_K | 256 | 32 | 3 | 22.71 | 10.38 | 11.27 | 14.27 |
| Tiled Q4_K | 256 | 32 | 3 | 64.76 | 11.16 | 3.95 | 6.68 |

For three repetitions of the 256-token prompt in a single process, wall
time including startup decreased from 48.81 to 25.98 s. Peak memory footprint
rose from 19.72 to 19.91 GB. Maximum RSS decreased from 19.17 to 18.78 GB.
These are the same macOS counters as above.

A longer prompt exercised the sliding KV ring beyond its first wrap. With
2,176 input tokens and 16 generated tokens, the tiled build took 43.47 s
after warmup, with 51.74 tok/s prefill and 10.61 tok/s decode. The same
build before splitting attention took 43.39 s, with 52.84 tok/s prefill and
6.80 tok/s decode. These are single runs. Prefill dominates the total at this
ratio of input to output tokens.

The first native and fixed-tile builds produced identical output for one
Rust coding prompt with a 32-token generation limit. This single comparison
does not establish quality parity across prompts.

To reproduce on a Mac with the model installed, run the following from the
workspace root.

```sh
model="$HOME/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL"
cargo build --release --locked -p breeze-cli
target=$(cargo metadata --no-deps --format-version 1 | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')
export BREEZE_MUSE_BACKEND=metal
/usr/bin/time -l "$target/release/breeze" bench "$model" --prompt-len 32 --gen-len 16 --runs 3 --context 256 --json
/usr/bin/time -l "$target/release/breeze" bench "$model" --prompt-len 256 --gen-len 32 --runs 3 --context 1024 --json
/usr/bin/time -l "$target/release/breeze" bench "$model" --prompt-len 2176 --gen-len 16 --runs 1 --context 4096 --json
```

### Adaptive prompt tiles and decode unpacking

For this comparison, one process kept the same model on the GPU and
alternated between the previous fixed 32-token prefill tile and the new
8/16/32-token tiles. The previous two-row decoder shifted each upper nibble
down by four bits. The new one masks it in place and divides the scale by
16, preserving the value. Both use the same raw 4-bit weights and f32
activations. A 64-token batch uses two 32-token tiles. A tail of
8 tokens uses a single 8-token tile, avoiding 24 padded positions.

A temporary release test switched the projection pipelines for four pairs
per shape, reversing order between pairs. It used a fresh position counter
and the same prompt, chunk size, and greedy selection as the CLI. Each
pair checked the complete sequence of generated token IDs for equality.
The table reports separate medians from the
[32 individual runs](muse_roofline.csv). The percentages compare useful rates
to the ideal ceilings above. GPU contention and clock changes still affect
these measurements, especially small differences.

| Prompt / output | Prefill before → after (tok/s) | Prefill ceiling used | Decode before → after (tok/s) | Decode ceiling used | First token before → after (s) | Total before → after (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 / 16 | 13.92 → 24.50 | 11.4% | 10.94 → 11.47 | 42.7% | 0.575 → 0.327 | 1.94 → 1.64 |
| 12 / 16 | 20.36 → 32.29 | 12.0% | 10.88 → 11.44 | 42.6% | 0.590 → 0.372 | 1.97 → 1.68 |
| 32 / 16 | 55.78 → 57.51 | 20.9% | 10.83 → 10.87 | 40.5% | 0.574 → 0.557 | 1.97 → 1.96 |
| 256 / 32 | 63.40 → 67.41 | 24.2% | 10.71 → 10.84 | 40.4% | 4.038 → 3.798 | 6.90 → 6.70 |

The largest improvement was on short prompts. For 256 input tokens the
new pipelines delivered 3.40 useful TFLOP/s during prefill and an effective
161.7 GB/s of packed weights during decode. All 16 pairs returned identical
greedy token IDs. The test does not measure BF16 quality parity.

As a separate check, three CLI runs per build with 256 input and 32 output
tokens gave median prefill rates of 62.41 and 63.43 tok/s, and decode rates
of 10.38 and 10.38 tok/s. Total time fell from 7.09 to 6.98 s. The runs
used separate processes for the two builds. The small change in decode
speed in the paired test was within the variation between CLI runs.
Both builds also gave byte-identical output for the Rust coding prompt
with a 32-token limit.

To estimate the ceilings for a fresh run, pass the matching model config
and unmodified CLI JSON Lines to the calculator. Use one artifact and one
prompt/output shape per invocation. The calculator assumes that the dense
projection matrices use Q4_K and only estimates the logged workload. It
does not infer the weight format from the config.

```sh
BREEZE_MUSE_BACKEND=metal "$target/release/breeze" bench "$model" \
  --prompt-len 256 --gen-len 32 --runs 3 --context 1024 --json > runs.jsonl
python3 tools/bench/muse_roofline.py "$model/config.json" runs.jsonl
python3 tools/bench/muse_roofline.py "$model/config.json" runs.jsonl \
  --bandwidth-gbs 354.7 --fp32-tflops 5.70
```

For an estimate without loading any weights, pass the intended input and
output lengths. The calculator counts the first prediction in prefill.
The remaining outputs require one decode step each. `total_min_s` excludes
startup, tokenization and transport. It assumes a cold prompt.

```sh
python3 tools/bench/muse_roofline.py "$model/config.json" --prompt-len 8192 --gen-len 512
```

| Input / output | Ideal prefill (tok/s) | Ideal decode with KV (tok/s) | Minimum prefill (s) | Minimum decode (s) | Minimum total (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4,096 / 128 | 277.04 | 26.34 | 14.78 | 4.82 | 19.61 |
| 8,192 / 512 | 274.08 | 26.14 | 29.89 | 19.55 | 49.43 |
| 16,384 / 1,024 | 269.48 | 25.77 | 60.80 | 39.70 | 100.50 |
| 30,720 / 2,048 | 262.24 | 25.13 | 117.14 | 81.47 | 198.61 |

With the short low-power calibration rates in place of hardware peaks,
the 4,096 / 128 estimate becomes 112.00 tok/s at input and 23.36 tok/s at
decode, or 42.01 s in total. All these numbers are estimates.

### Long coding prompts

The following runs used the same 40-core M3 Max and Q4_K checkpoint with
Low Power Mode still enabled. The baseline already had adaptive 8/16/32-token
projections. Grouped attention applies automatically in Muse Metal.

**One-shot benchmark.** Each build ran `bench --prompt-len 4096 --gen-len 128
--context 8192 --runs 1 --json` once in a separate process without prefix
reuse. These builds used 212.04 TFLOP of useful work for 4,096 tokens. The
corresponding ideal rates were 271.40 tok/s for prefill and 26.83 tok/s for
decode. The latter is a weights-only bound. For example, at position 4,096
the 13 full and 39 sliding layers also have 0.273 GB of distinct K/V data
in their active windows, even before repeated reads across query heads.
The calculator also reports `decode_with_kv_tok_s` and `percent_with_kv`.
For each of the 127 decode steps it charges one f32 K/V scan across the
active positions, shared across all query heads for each KV head. The
scan averages 274,333,696 bytes and the resulting estimate is 26.34 tok/s.
This scenario accounts for attention dot products and weighted value sums.
It omits KV writes, cache residency effects, sampling and scheduling.

| Attention | Prefill (tok/s) | Decode (tok/s) | First token (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: |
| One query head | 49.03 | 9.55 | 83.54 | 96.85 |
| Up to four query heads | 59.86 | 8.72 | 68.43 | 83.00 |

This saved 14.3% of total time. The observed prefill rate reached 22.1%
of the ideal peak, or 54.4% of the 109.95 tok/s reference derived from
the two Low Power Mode probes. Decode was slower in these independent runs.

**Matched timing.** Separate runs showed substantial drift. For example,
four pairs of 48 successive decode steps with the same resident weights
gave median rates of 7.98 → 8.82 tok/s after 4,096 tokens and 7.15 → 6.17
tok/s after 8,192. The latter result prompted a closer comparison.

A second temporary release test alternated execution order for each pair,
ran both attention pipelines from the same position, and checked that they
chose the same greedy token before continuing. The model stayed in memory
with a 32,768-position KV allocation. Both pipelines processed every fourth
128-token input chunk and each of 96 subsequent single-token steps at each
length. The extra decodes at 4,096 positions were overwritten when prefill
resumed. The [paired durations](muse_long_context.csv) group consecutive
decode pairs into sets of 12. Rates divide tokens by total measured time
for each variant. Sampled chunks are a subset of the prompt.

| Phase | Positions at start of step | Tokens per variant | Before (tok/s) | After (tok/s) | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| Sampled input | 384–3,968 | 1,024 | 29.45 | 38.07 | +29.3% |
| Sampled input | 4,480–8,064 | 1,024 | 25.70 | 43.85 | +70.6% |
| Generation | 4,096–4,191 | 96 | 7.79 | 8.69 | +11.6% |
| Generation | 8,192–8,287 | 96 | 7.12 | 8.19 | +15.1% |

All 16 chunk pairs and 192 decode pairs agreed on the next token. Grouped
attention was faster on 81 of 96 steps after 4,096 tokens and 87 of 96
steps after 8,192. The respective KV-aware estimates are 26.34 and 26.15
tok/s, putting these measured rates at 33.0% and 31.3% of the estimates.
The variation between trials limits conclusions about sustained generation.
The strongest result is the reduction in repeated prompt processing.

**Two questions about a source file.** A temporary release harness passed
`crates/breeze-cli/src/muse_gguf.rs` through the Muse chat tokenizer.
Each build ran the two requests sequentially in one 8,192-position worker
with a 64-token output limit. The first asked about loading Q4_K tensors,
the second asked for a test of the folded norm offsets. Both prompts began
with `Review this Rust file.`, two line breaks, the same file contents and
two more line breaks. They shared 4,615 initial token IDs. Times start in
the worker after model loading and prompt tokenization. First token here
includes committing it to the model state in these earlier builds.

| Request | Input | Reused | Prefill before → after (s) | First token before → after (s) | Total before → after (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial | 4,636 | 0 | 105.81 → 78.78 | 105.88 → 78.84 | 112.42 → 86.89 |
| Follow-up | 4,632 | 4,608 | 110.11 → 0.78 | 110.18 → 0.84 | 117.54 → 7.92 |

The second build enabled grouped attention and `--prefix-cache`. Each row
is one measurement per build. Both 64-token output sequences matched the
baseline exactly. The follow-up processed just 24 new tokens, so dividing
its entire input length by the time would overstate GPU throughput.

The cache is off by default. The Muse Metal `run` and `serve` workers retain
the IDs of [several conversations](#several-conversations) alongside the KV
buffers, and the first prediction after the last prompt of each.
For a changed prompt, they reuse whole matching blocks of 64 tokens, also from
[the reply](#follow-up-questions), and process a nonempty suffix to obtain the
next prediction. For an exact match they reuse the whole prompt and recheck its
prediction against the new stop list. A failed generation invalidates all reuse.
A cancelled one [leaves what the model has read](#follow-up-questions), and one
that does not fit into the context changes nothing. All requests to the same
server share the worker, so enable this only for a single trusted user. The cache
goes [to disk](#conversations-on-disk) only on request.
Benchmarks remain independent. Usage counts the entire prompt, including
the part reported as `cached_prompt_tokens` in `breeze_diagnostics`.

**Serving long answers.** The Muse server now uses the tokenizer's incremental
decoder. A separate release test passed Rust source containing Japanese
comments and emoji through the local 30B tokenizer. Decoding the first
8,192 IDs took 0.94 ms incrementally versus 253.66 ms decoding the entire
prefix each time. The complete 12,601-token stream reproduced all 42,750
bytes of the original UTF-8 text. These timings cover only detokenization,
excluding inference, transport and JSON serialization.

To measure an uncached prompt with the same local model, set `model` and
`target` as above and run the following.

```sh
BREEZE_MUSE_BACKEND=metal "$target/release/breeze" bench "$model" \
  --context 8192 --prompt-len 4096 --gen-len 128 --runs 1 --json > long.jsonl
python3 tools/bench/muse_roofline.py "$model/config.json" long.jsonl
```

To exercise prefix reuse, start one server with `--features serve` and
`--prefix-cache` as shown in the [README](../../README.md#long-coding-sessions).
Send the same source file in two consecutive requests and change only the
question at the end. Request `breeze_diagnostics` and compare `prefill_ns`,
`ttft_ns` and `cached_prompt_tokens`.

### Reducing work during coding requests

The build measured here used 64-token batches. For 4,096 input tokens, it
ran one vocabulary projection and skipped the last layer's attention,
output projection and MLP on 63 of the 64 batches. Together these changes
reduced compulsory projection reads in the ideal model by 38.55 GB and
useful work from 212.04 to 208.38 TFLOP. With 128-token batches, the
current path skips these operations on 31 of 32 batches and requires
208.44 TFLOP. Both builds check cancellation every 128 input tokens.

A temporary release test used the same 4,636-token Rust prompt described
above. It kept one model resident, rewound to the same positions and varied
execution order. Each of nine 128-token segments compared the previous
full forward with prefill that only builds state. The decode comparison
used four variants in rotating order at the same 64 positions. They all
chose the same next IDs. The comparison used the same preceding KV state
at each position. The [timings](muse_coding_pairs.csv) list each input
segment and groups of eight decode steps. Rates below divide the total
token count by the sum of durations.

| Work | Earlier (tok/s) | Optimized (tok/s) | Change |
| --- | ---: | ---: | ---: |
| 9 intermediate segments, 1,152 tokens | 42.08 | 44.08 | +4.7% |
| 64 decode steps after 4,636 inputs | 6.64 | 6.97 | +4.8% |

The previous two-row kernel and full softcap took 9.634 s to decode 64
steps. Applying softcap only to successive raw maxima took
9.704 s. The eight-row and sixteen-row variants with this selection took
9.188 and 9.422 s. The eight-row kernel won 47 of 64 comparisons with the
original. Its reduction order can change rounding. The sample tests
equivalence on this input only. Clock variation and competing workloads
affect the absolute rates.

**Standalone server runs.** The worker now publishes the current ID before
predicting the next one and skips the last advance when the request ends.
The stateful generation API still commits its final ID, including a stop.
An exact cache hit can publish its first prediction without a GPU submission.
Subsequent tokens still require inference.

Two separate release servers ran the two Rust prompts above through a local
Unix socket, using `--context 8192 --prefix-cache`. Each received the initial
prompt, the changed question and an exact repeat with a 64-token limit, then
three identical requests and four alternating requests with a one-token
limit. Both servers returned the same 199 output IDs across all ten requests.
Times include request handling and tokenization after loading the model.

| Request | Output | Reused before → after | Earlier wall time | Final wall time |
| --- | ---: | ---: | ---: | ---: |
| Initial source | 64 | 0 → 0 | 119.24 s | 145.04 s |
| Changed question | 64 | 4,608 → 4,608 | 8.54 s | 12.53 s |
| Exact repeat | 64 | 4,608 → 4,632 | 8.01 s | 11.40 s |
| Exact repeat, median of 3 | 1 | 4,608 → 4,632 | 1,061.4 ms | 4.6 ms |
| Alternating questions, median of 4 | 1 | 4,608 → 4,608 | 1,135.5 ms | 1,283.8 ms |

System load varied substantially across the two processes. The separate
server runs show a clear benefit for exact one-token repeats. They do not
establish an end-to-end improvement for long answers or changed questions.
The first prediction on the final server took 133.85 s for the initial
source and 1.18 s for the follow-up, measured inside the worker.

**Uncached CLI result.** A separate release invocation with 4,096 input
and 128 output tokens, context 8,192 and no prefix reuse took 177.79 s
after warmup. The first token took 156.56 s. The measured peak process
footprint was 19.98 GB. This single run was slower than the earlier
83.00 s run under different load.

| Stage | Measured (tok/s) | Hardware estimate (tok/s) | Fraction | Work rate |
| --- | ---: | ---: | ---: | ---: |
| Prompt | 26.16 | 277.12 | 9.4% | 1.33 useful TFLOP/s |
| Generation | 5.98 | 26.34 | 22.7% | 89.22 GB/s of packed weights |

With Breeze stopped after testing, the Metal device utilization counter
ranged from 52% to 56% across 12 samples one second apart. The subsequent
short calibration gave medians of 310.25 GB/s and 2.712 TFLOP/s across
three sets each. Using these in the calculator gives 53.31 and 20.43 tok/s
for the same prompt and generation lengths. Background activity during
inference was uncontrolled. The later samples cannot tell us how much of
the elapsed time was due to other applications.

### Verified prompt lookup

The [current rule](#drafts-from-the-longest-match) is simpler and drafts more often.

The Muse Metal worker in `run` and `serve` searches the current prompt
and generated IDs for the last six output IDs. The most recent eligible
prompt match takes precedence. A match supplies up to 31 proposed IDs.
One causal forward pass scores the last known token and the proposals.
The worker emits only greedy predictions, ending the block at the first
disagreement. It keeps the corrected prediction and rewinds the cursor
past the last accepted input. The KV ring has room for the whole batch
without overwriting required history.

Lookup requires at least eight remaining positions. A block returning
fewer than a quarter of its predictions delays the next lookup by the
attempted block length. The single-token path handles the rest. This
works without the cross-request `--prefix-cache`. The regular CLI benchmark
still runs with speculation disabled. Both interactive and one-shot
`run` flush complete UTF-8 fragments during generation.

The [release measurements](muse_lookup.csv) used the same 40-core M3 Max,
low power setting, model and 8,192-position context. A temporary test kept
one model resident. Each case populated the prompt once, then used the
same KV state and first ID at the start of every trial. The CSV records
the order and times. The reused tokens column refers to the initial
prefill for that case. Median generation rates use the remaining output
count divided by each trial's decode time. All compared token sequences
matched. Batched and serial reductions can differ in floating-point
rounding on other inputs.

| Input / output | Pairs | Serial (tok/s) | Lookup (tok/s) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Rust source, 4,636 / 128 | 3 | 6.62 | 21.96 | 3.32× |
| Changed question, 4,632 / 64 | 1 | 7.11 | 19.97 | 2.81× |
| Short question, 160 / 64 | 1 | 7.37 | 8.07 | 1.10× |
| New merge function, 175 / 128 | 2 | 7.46 | 8.93 | 1.20× |
| Rust excerpt, 4,096 / 128 | 3 | 7.21 | 22.74 | 3.15× |

The first two prompts used the same Rust file and questions as the
long-input tests above. The short question used the first 138 and last
22 IDs of the second prompt. The excerpt kept the first 4,069 and last
27 IDs of the first prompt. The new function request asked for a Rust
merge of two sorted i32 slices preserving duplicates and testing empty
inputs. Both tests of the shorter requests had less reusable material.

For the 4,096-token excerpt, 126 of 128 output IDs formed a continuous
span from the input. Four batches returned 120 predictions, with another
seven predicted serially after the first ID. The median of 22.74 tok/s
is 86.3% of the earlier 26.34 tok/s single-token reference. Lookup shares
reads across positions, so this ratio measures output speed against a
fixed reference. It cannot estimate hardware utilization. In the merge
function case only one block supplied 29 predictions. The other 98
positions after the first prediction ran serially.

Initial prefill remains expensive. The excerpt reused 128 IDs and took
125.83 s for 3,968 fresh positions. Adding median decode time gives
143.44 s for serial generation and 131.41 s with lookup after loading.
The complete 4,636-token cold prompt took 140.99 s before decoding.
These are single prefill measurements. A separate short probe in the
same session observed 2.01–2.91 TFLOP/s and 292–326 GB/s. Reaching 80%
of the 4,096-token prefill estimate would require roughly 11.3 useful
TFLOP/s for the current algorithm.

For a separate CLI check, each release binary started its own process and
received the same 175-token merge-function prompt with the same 128-token
limit. A local reader timed the first byte and process exit, including
model loading. Time to first byte fell from 36.85 to 19.12 s with streaming.
Total time fell from 37.20 to 33.49 s. All 564 output bytes matched. This
was one run per binary with the older build first, so file caches and
system load could affect the timings.

```sh
BREEZE_MUSE_BACKEND=metal "$target/release/breeze" run "$model" \
  --context 8192 --max-tokens 128 \
  --prompt "Write a Rust function that merges two sorted slices of i32 into a new sorted Vec, preserving duplicates. Include a unit test for empty inputs. Return only Rust code."
```

### Lane-contiguous Q4_K weight tiles

The native Q4_K projection buffers are no longer uploaded in GGUF row order.
At load time each projection is copied into 64-row tiles. Within every
256-value block of a tile, the 64 headers are stored in eight groups of eight
rows with even rows before odd rows. The eight 16-byte code vectors of each
row are stored as `group, parity, code index, row pair` slots. This is a pure
permutation of the existing 144 bytes per block; it adds no bytes for a
64-row multiple of rows and performs the same dequantization and f32
accumulation as before. Rows in a partial final tile are padded to 64, which
only affects the tiny test fixtures and not this checkpoint's dimensions.

In the single-token kernel the 32 lanes of a workgroup handle four row pairs.
With the new layout, each of the two code loads per row pair is a contiguous
512-byte region instead of four separate 128-byte regions, and each header
load stays within a 128-byte region. Prefill uses the same tiled buffers
through the header and code slot functions in `q4k.wgsl`.

`cargo test --release --locked -p breeze-cli --test muse_metal` passed all
seven tests, including CPU comparison of native Q4_K logits across tile and
batch boundaries and the split-prefill comparisons. The complete release
binary also produced the same 137 output bytes as the previous build for the
32-token `reverse a string` coding prompt (SHA-256
`8898e82f06b701bfd342a64679234fb30c98d0eba26245328865a34bd94e69e6`).

The table records two separate release processes per build in alternating
order on the same 40-core M3 Max, each with a 32-token prompt, 128 generated
tokens and a 512-position context. Rates are the benchmark's internal decode
rate; system load varied between the runs.

| Build | Trial 1 decode (tok/s) | Trial 2 decode (tok/s) | Median (tok/s) |
| --- | ---: | ---: | ---: |
| Previous row-order weights | 6.634 | 7.288 | 6.961 |
| Lane-contiguous tiles | 6.687 | 7.510 | 7.099 |

Both tile trials were faster, by 0.8% and 3.0%, and the median increased by
2.0%. Shorter runs during higher background load varied more and are not used
to claim a gain. Prefill differences were within run-to-run variation, so
this change is reported only as a decode improvement. Two startup-only runs
per build (`--prompt-len 2 --gen-len 1`) took 9.48 and 10.05 s before versus
10.71 and 10.62 s after, a median overhead of about 0.9 s for the host-side
repack and upload. The reordered buffer keeps the same memory footprint and
FP32 arithmetic.

### 64-token prefill workgroups

Full prompt batches now use a 128-thread Q4_K projection workgroup covering
64 rows and 64 tokens. Each thread keeps the earlier kernel's 4-row by
8-token accumulator block, so the register footprint per thread is unchanged.
The larger workgroup has two effects: each weight row is unpacked from the
packed tiles once for 64 tokens rather than once for every 32 tokens, and the
device has four warps per workgroup to schedule instead of two. The f32 path
uses 16 KiB of shared memory per workgroup, exactly the default wgpu limit;
the experimental FP16 staging path uses 8 KiB. Arithmetic within each output
is unchanged.

Batch dispatch still submits at most 128 tokens. A 128-token batch runs two
64-token workgroups. Shorter tails use the existing 32/16/8-token kernels at
the correct token offset, so a 206-token prompt uses three 64-token tiles and
one 16-token tail rather than six 32-token tiles and a tail. Decode is
unchanged.

**Paired FP32 measurements.** A temporary release harness kept one model
resident and alternated the previous 32-token workgroup and the new
64-token workgroup in both orders. Each trial processed a fresh 256-token
prompt and measured through the final logits. Both variants produced the
same greedy first token. System load was high and varied during this run
(load averages roughly 10–75), so the table reports each paired trial and
its within-pair speedup; absolute rates are lower than the earlier
low-load tables.

| Pair | Previous 32-token (tok/s) | New 64-token (tok/s) | New / previous |
| ---: | ---: | ---: | ---: |
| 1 | 45.218 | 50.553 | 1.118× |
| 2 | 33.827 | 34.578 | 1.022× |
| 3 | 40.183 | 47.929 | 1.193× |
| 4 | 34.393 | 46.184 | 1.343× |
| 5 | 40.441 | 45.847 | 1.134× |
| 6 | 34.987 | 38.098 | 1.089× |

The new workgroup was faster in all six pairs. The median within-pair
speedup was 1.126× (geometric mean 1.146×). Medians of the absolute rates
were 37.585 tok/s before and 46.016 tok/s after. This isolates the prefill
change on the same resident weights and lane-ordered layout described above.

**Paired FP16 staging measurements.** The same harness ran four pairs with
`BREEZE_MUSE_F16_PREFILL=1`, so both variants rounded shared tiles to FP16
and accumulated in f32. The 64-token workgroup was faster in all four pairs:
43.902 → 45.036, 42.637 → 45.078, 48.776 → 50.128 and 46.061 → 66.393
tok/s. The first three gains were 2.6–5.7%; the last pair ran during a load
change and is not used as a representative effect. All paired variants
returned the same greedy token.

`cargo test --release --locked -p breeze-cli --test muse_metal` passed all
seven tests in both default FP32 and `BREEZE_MUSE_F16_PREFILL=1` modes.
The release binary also produced the same 137-byte output as the round-one
binary for the 32-token `reverse a string` prompt (SHA-256
`8898e82f06b701bfd342a64679234fb30c98d0eba26245328865a34bd94e69e6`).

### Parallel weight unpacking in 64-token tiles

The first 64-token workgroup left half of its 128 threads idle while staging
weight rows: each of the first 64 threads unpacked both the low and high
nibble tiles for one row. Now the lower half of the workgroup writes the four
low-nibble tiles for rows 0–63 while the upper half writes the four
high-nibble tiles for the same rows. Both halves load the same header and
packed codes, which the cache broadcasts, and every thread performs half as
many nibble conversions per K step. Activation staging already used both
halves. The shared-memory layout, arithmetic, barriers and batch dispatch are
unchanged.

**Paired FP32 measurements.** The same resident-model harness alternated the
previous and new unpacking inside the 64-token workgroup for six pairs of
256-token prompts. Background load remained high and variable. The new
unpacking was faster in four pairs, essentially tied in one and slower in one.

| Pair | Previous unpack (tok/s) | Parallel unpack (tok/s) | New / previous |
| ---: | ---: | ---: | ---: |
| 1 | 39.956 | 38.888 | 0.973× |
| 2 | 38.975 | 38.945 | 0.999× |
| 3 | 39.503 | 41.471 | 1.050× |
| 4 | 35.783 | 40.993 | 1.146× |
| 5 | 37.627 | 39.145 | 1.040× |
| 6 | 38.220 | 39.001 | 1.020× |

The median within-pair speedup was 1.030× and the geometric mean 1.037×.
Medians of the absolute rates moved from 38.598 to 39.073 tok/s (+1.2%).
This is a small improvement, and the single slower pair is within the
observed run-to-run variation. With `BREEZE_MUSE_F16_PREFILL=1`, three of
four pairs were faster (paired ratios 1.049×, 1.031× and 1.027×) and one was
slower (0.917×); the median paired ratio was 1.029×, but no absolute FP16
gain is claimed. All paired runs returned the same greedy token.

**Rejected 128-token workgroup.** A further variant used 256 threads and a
64-row by 128-token tile with the same 4 × 8 per-thread block. It required
24 KiB of shared memory in FP32 and was slower in five of six paired trials,
with a median paired speedup of 0.894× (about 10.6% slower). The extra shared
memory and larger workgroup evidently reduced occupancy more than the halved
weight-staging frequency helped, so the 128-token variant was not retained.

**Rejected low-register 256-thread workgroup.** A different way to use the
same 16 KiB was a 64-token workgroup with 256 threads, each owning one 4 × 4
block (16 f32 accumulators instead of 32). All 256 threads also participated
in staging two shared tiles each. It was slower in all six paired FP32
trials: previous rates were 40.540, 36.435, 38.867, 44.283, 40.163 and
39.421 tok/s versus 30.590, 25.722, 32.037, 27.756, 29.417 and 29.532 tok/s.
The median paired speedup was 0.741× (about 26% slower; geometric mean
0.730×). The smaller accumulator block doubled the shared-memory operand
traffic per multiply-add, which outweighed the additional warps.

**Rejected decode ALU rewrite.** A decode-only variant hoisted the invariant
group and code index from the K loop, folded the high-nibble 1/16 scale into
the block factors, and replaced the matrix-shaped pair product with explicit
`dot` calls. It passed the native CPU comparison and produced identical
greedy IDs, but was slower in three of six paired trials, nearly tied in one,
and faster in two. Rates were 7.828 → 7.357, 7.587 → 7.060, 8.216 → 7.865,
7.385 → 7.783, 7.338 → 7.345 and 7.699 → 7.746 tok/s. The median paired
speedup was 0.979× (about 2.1% slower; geometric mean 0.981×). The original
matrix-shaped expression and factors were retained.

**Rejected coalesced activation staging.** Another prefill variant changed
only the activation staging mapping: eight adjacent lanes loaded the eight
`vec4` inputs of one token so each warp touched four token rows in contiguous
64-byte sectors, instead of each lane loading one token's four inputs. It
returned identical greedy tokens but was slower in four of six paired FP32
trials. Rates were 31.817 → 30.541, 31.035 → 30.979, 32.085 → 32.964,
33.155 → 34.258, 33.056 → 31.353 and 32.691 → 31.840 tok/s. The median paired
speedup was 0.986× (about 1.4% slower; geometric mean 0.990×). The original
staging mapping was retained.

**Rejected padded 64-token tail.** Batches of 49–63 tokens previously used
two 32-token workgroups, padding to 64 slots. A variant routed those tails
through one 64-token workgroup instead, keeping the same padded work but
staging weights once. The native CPU comparison passed, but on 63-token
prompts the variant was slower in four of six paired FP32 trials. Rates were
33.029 → 32.778, 32.240 → 31.123, 33.244 → 32.787, 32.824 → 33.181,
33.772 → 32.529 and 31.552 → 31.725 tok/s. The median paired speedup was
0.989× (about 1.1% slower; geometric mean 0.987×). The two 32-token
workgroups were retained for these tails.

### Eight-worker model loading

Model loading previously split the 52 layers across four host workers for
both GGUF reads and GPU-resident weight upload. The loader now uses eight
workers, which better matches this Mac's 12 performance cores and the
page-cache read path. Layer order, tensor layout and the uploaded bytes are
unchanged. Since 2027-01-01, a worker [reads and
uploads](#weights-straight-from-the-file) a layer in one step.

A release test loaded the full 30B model through `load_muse_gpu` in the same
process, alternating four and eight workers for four pairs. The values are
wall-clock seconds for model loading and pipeline warmup. Background load
was high and variable, so each pair is listed separately.

| Pair | Four workers (s) | Eight workers (s) | Four / eight |
| ---: | ---: | ---: | ---: |
| 1 | 7.0260 | 5.2718 | 1.333× |
| 2 | 7.3712 | 5.6061 | 1.315× |
| 3 | 8.8980 | 7.4738 | 1.191× |
| 4 | 8.4425 | 9.6297 | 0.877× |

Eight workers were faster in three of four pairs. The median within-pair
speedup was 1.253× and the geometric mean 1.163×. A separate four-pair
comparison of eight versus twelve workers was slower with twelve in every
pair: 10.9592 → 14.7187, 9.0737 → 14.2227, 7.8062 → 12.0576 and
9.7083 → 13.1301 seconds. Twelve workers were therefore not retained.
These figures measure startup only; decode and prefill kernels are
unaffected.

**Tokenizer parsing overlap.** Loading the 27 MiB `tokenizer.json` takes
about half a second: four standalone release loads took 543.06, 507.41,
505.84 and 494.70 ms. That work previously ran after the weights had been
read and uploaded. `load_muse_parts` now parses the tokenizer on one scoped
thread while the eight layer workers read the GGUF and the GPU upload path
prepares weights. The tokenizer is joined before the parts are returned, so
error handling and the returned values are unchanged.

Six paired release loads through `load_muse_gpu`, alternating sequential
and overlapped tokenizer loading in the same process, gave:

| Pair | Sequential (s) | Overlapped (s) | Sequential / overlapped |
| ---: | ---: | ---: | ---: |
| 1 | 5.1508 | 3.2958 | 1.563× |
| 2 | 3.9281 | 3.1567 | 1.244× |
| 3 | 4.4427 | 4.2603 | 1.043× |
| 4 | 4.6540 | 4.1249 | 1.128× |
| 5 | 4.5911 | 4.1888 | 1.096× |
| 6 | 4.2979 | 3.8924 | 1.104× |

All six pairs were faster. The median within-pair speedup was 1.116× and
the geometric mean 1.185×. The median wall time fell by about 0.51 seconds
(4.517 to 4.009 s in this run). This is startup-only work; decode and
prefill kernels are unchanged.

**Rejected extra loader concurrency.** Two further startup variants were
measured in the same-process load harness and were not retained. First,
loading `token_embd`, `output` and the final norm on three additional threads
while the eight layer workers read the GGUF was slower in all four pairs:
11.0508 → 11.6306, 10.1367 → 12.1610, 9.6848 → 11.1723 and
3.9482 → 6.8414 seconds. The median within-pair speedup was 0.850× and the
geometric mean 0.793×. Second, uploading the large output projection on a
ninth thread alongside the eight layer-upload workers was mixed: it was
faster in two pairs and slower in two (7.3638 → 6.9365, 6.9616 → 5.8645,
6.1363 → 7.7714 and 4.8911 → 5.3796 seconds), with a median paired speedup
of 0.985×. Adding threads beyond the eight-worker loader increased
contention and did not give a reproducible startup gain, so the sequential
endpoint path was kept.

**Rejected factor reuse across K slices.** Adjacent even/odd K slices in a
256-value block share the same header and quantization group. A prefill
variant cached the decoded factors from the even slice and reused them for
the odd slice, halving factor decodes and header loads in staging. It
returned identical greedy tokens but was slower in four of six paired FP32
trials. Rates were 40.312 → 39.019, 39.694 → 40.027, 39.981 → 39.740,
41.811 → 40.006, 41.068 → 44.237 and 49.015 → 41.814 tok/s. The median
paired speedup was 0.981× (about 1.9% slower; geometric mean 0.974×).
Keeping four extra factor values live across the compute loop evidently cost
more than the saved decoding work, so the original loop was retained.

**Rejected 64-token prompt-lookup window.** A variant doubled the GPU logits
capacity and verified-prompt window from 32 to 64 tokens to amortize lookup
verification over longer repeated spans. It passed all Metal tests and
produced identical 96-token greedy completions on a 944-token Rust coding
prompt, but the wall-clock effect was inconclusive. Four alternating pairs
took 27.823 → 27.058, 26.113 → 25.347, 24.911 → 26.870 and
27.262 → 27.009 seconds. The median paired speedup was 1.019× but the
geometric mean was 0.998×, with two pairs faster and two slower. The larger
window also doubled logits storage without a demonstrated general gain, so
the 32-token verification batch was retained.

### Four-row decode and FP16 prefill by default

**Decode.** The previous kernel converted each code to an integer vector,
then applied scale and bias per weight before multiplying by the input. The
new one multiplies raw codes, sums 32 of them and applies the scale and bias
once. `unpack4x8unorm` converts four codes in one operation. Each lane covers
four rows instead of two, and the warps of a workgroup split the columns.
Weight layout and memory footprint are unchanged. On synthetic
matrices the largest error against an f64 reference fell from 1.2e-6 to
3.4e-7 of the row norm.

**Dispatch size.** Speed also depends on how many warps one dispatch launches.
On synthetic matrices about 600 warps was fastest on this 40-core GPU. Fewer
left cores idle, and more ran slower, probably because they evict each other's
inputs. A projection chunk is therefore capped at 19,968 rows, and the
workgroup shape follows the projection:

| Projection (columns × rows) | Rows per workgroup | Warps | Change from 32 rows, two warps |
| --- | ---: | ---: | ---: |
| MLP gate/up, 6,656 × 39,936 in two chunks | 64 | 2 | +19% |
| MLP down, 19,968 × 6,656 | 32 | 3 | +15% |
| Q/K/V/gate, 6,656 × 8,704 | 32 | 2 | unchanged |
| Attention output, 4,096 × 6,656 | 32 | 2 | unchanged |

**Norms.** The RMS norm shader now reads four values per access. In a profile
that skipped the projections, the rest of a decode step fell from 14.6 to
10.2 ms. With projections running, skipping the norms altogether no longer
changed the step time.

**Prefill.** naga bounds every loop, which stops Metal from unrolling the
64-token tile's inner loops. An unrolled entry point served the FP16 path until
the [matrix kernel](#matrix-instructions-for-prefill) replaced it. The FP32 path
keeps its loops because unrolling slowed it by 5–15%.

**End to end.** Four rounds of separate release processes, in varying order, ran
2,048 input and 128 output tokens at each build's defaults, on AC power in Low
Power Mode. The [individual runs](muse_warp_decode.csv) feed these medians. The
middle row has the four-row kernel and FP16 prefill without the dispatch and
norm changes.

| Build | Prefill (tok/s) | Decode (tok/s) | Useful prefill (TFLOP/s) | Packed weights read in decode (GB/s) |
| --- | ---: | ---: | ---: | ---: |
| Previous (FP32 prefill) | 76.53 | 12.69 | 3.86 | 189 |
| Four-row kernel, FP16 prefill | 113.22 | 13.78 | 5.70 | 206 |
| Updated | 113.63 | 14.76 | 5.72 | 220 |

Prefill rose 48% and decode 16%. Most of the prefill gain comes from the
change of default. At 4,096 tokens the FP16 path alone went from 94.31 to
106.37 tok/s in single runs. Two coding prompts with 128-token limits produced
byte-identical output in the previous and updated builds. llama.cpp build 13496
measured 147.19 tok/s for prefill and 12.33 tok/s for decode afterwards.

**Tiled attention.** Attention took 10–11% of prefill time. Scoring each token
separately needs a subgroup reduction for every key. The tiled shader replaces
those reductions with matrix products. Paired batches with the same resident
weights, in random order, gave these prefill changes:

| Batch | Start position | Change |
| ---: | ---: | ---: |
| 128 | 128–1,536 | +2.7% ± 0.4 |
| 128 | from 1,920 | +4.1% ± 0.3 |
| 96 | from 4,096 | +1.6% to +2.2% |
| 64 | from 4,096 | +0.8% ± 0.2 |
| 8–32 | from 4,096 | −3.7% to −5.7% |

Small batches launch too few of the larger workgroups, so they keep the earlier
shader. In four alternating pairs of release processes with 4,096 input tokens,
the median prefill rate rose from 111.7 to 114.0 tok/s and every pair improved.
The table above predates this change. The new summation order moves logits by up
to 6e-7 in FP32 and 2e-5 in FP16 when a prompt is split at a different point.
Both coding prompts still matched the previous build's output. Another
application was using the GPU during these runs, so only the comparisons between
variants are meaningful.

**Distance to the ceilings.** Decode reaches 62–67% of read probes that measured
328–356 GB/s on the same machine and power mode, or 55% of the nominal 400 GB/s.
Prefill at 5.72 TFLOP/s is 41% of the nominal 14.1 TFLOP/s.

Arithmetic probes vary by up to 1.8 times with the GPU clock, so they only give
a ceiling when interleaved with the kernel. Measured that way, the FP16 tile ran
at 84–89% of the fastest FP16 multiply-add loop we found in WGSL. A kernel
modelled on llama.cpp's, using Metal's `simdgroup_matrix`, ran 26–32% faster than
the tile and also beat that loop. The multiply-add loop is therefore a limit for
shaders without matrix operations, not for the hardware. The next section
describes the kernel that followed from this.

In all four runs the first three decode steps averaged 53 ms, about 281 GB/s,
and steps after the twentieth averaged 68 ms. The previous build slowed the
same way, from 65 to 79 ms. The work per step barely changes over that span, so
the GPU probably lowers its clock under sustained load. This has not been
confirmed with clock readings or outside Low Power Mode. On synthetic matrices,
removing the input loads made the kernel only 10–14% faster, which still left it
well below the read probe.

**Precision.** Before the dispatch, norm and attention changes, both settings
processed 640 tokens from each of 27 source and
documentation files in this repository, then scored the next 32 positions
with the FP32 path. All 864 most likely tokens agreed. The mean KL divergence
was 1.6e-6 and the maximum 4.5e-4. Mean negative log-likelihood differed by
3e-7 ± 6.5e-5. This compares the two tile formats on one checkpoint. It does
not establish BF16 parity.

**Rejected variants.**

- FP16 decode arithmetic ran at 0.6–0.9 times the speed of the FP32 kernel
  with errors about three orders of magnitude larger.
- Repacking the 6-bit scales for cheaper extraction gave 0.79–1.00 times the
  speed. Access-ordered weights and precomputed input sums gained 2–5%, too
  little to justify another layout or dispatch.
- Packing decode inputs as pairs of halves gained 1–8%, too little for the lost
  precision. Eight rows per lane was slower on most shapes.
- Joining each residual norm to the norm that follows it made no measurable
  difference (60.6 ± 0.9 ms against 61.1 ± 1.0 ms per step).
- Polling for readback every 50 µs instead of 1 ms made no measurable difference.
- Sharing key and value loads between two tokens in the earlier attention shader
  made no clear difference, and four tokens doubled its time.
- Disabling automatic zeroing of workgroup memory made no measurable difference.
- Subgroup-broadcast prefill operands ran at 0.54–0.92 times the speed of the
  unrolled tile. 8 × 4 thread blocks and 128-token tiles were no faster.

**Remaining prefill gap.** Closing most of the distance to llama.cpp needs
`simdgroup_matrix`. wgpu 26 only reaches it through unsafe shader passthrough,
and wgpu 30 requires an unsafe acknowledgement of experimental features. The
[Rust policy](../design/rust.md) forbids both.

### Matrix instructions for prefill

FP16 prompt batches now use a Metal kernel built on `simdgroup_matrix`, which
WGSL cannot express. Four subgroups share a tile of 64 rows by 32 tokens. Each
multiplies 8 × 8 blocks of FP16 weights and inputs and accumulates in FP32. It
reads the existing weight layout, and one kernel replaces the FP16 32-token and
64-token tiles. Final tiles of 16 tokens or fewer still use WGSL. Loading Metal
source needs the [one `unsafe` block](../design/rust.md#the-unsafe-exception)
in the workspace.

Four rounds alternated the order of four programs with 2,048 input and 128
output tokens, on AC power in Low Power Mode. These are medians of the
[individual runs](muse_warp_decode.csv), rounds 5–8:

| Build | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: |
| Before this series (FP32 prefill) | 68.49 | 11.95 |
| WGSL FP16 tiles, tiled attention | 102.96 | 13.78 |
| Matrix kernel | 135.34 | 13.63 |
| llama.cpp build 13496 | 130.77 | 11.31 |

The matrix kernel raises prefill by 31% over the WGSL tiles, and it was faster
than llama.cpp in every round. At 4,096 input tokens, two pairs of runs improved
by 38% and 31%. Decode does not use the kernel. The machine ran slower than for the earlier
tables, so compare builds within one table.

**Distance to the ceiling.** Projections take 86–89% of prefill time and
attention 8–12%. On synthetic matrices the kernel reached 88% of the speed of
the same matrix operations without weight unpacking or barriers. Prefill at 6.81
TFLOP/s is 48% of the nominal 14.1 TFLOP/s, which assumes the full GPU clock.
Low Power Mode was on, so the two figures are not directly comparable.

Decode loses speed under sustained load rather than in the kernel. Three
synthetic runs each, on 6,656 × 19,968 matrices after 20 idle seconds, gave
these rates in Low Power Mode:

| Loop | First three batches (GB/s) | After about two seconds (GB/s) |
| --- | ---: | ---: |
| Decode kernel | 371–372 | 226–232 |
| Read only | 385–390 | 294–301 |

The decode kernel starts at about 96% of the read probe and settles at about
77%. Removing wgpu's bounds checks and loop limits made no clear difference on
any projection shape. [Turning Low Power Mode off](#full-power-measurements)
removed the drop.

**Precision.** With the final kernels, FP32 and FP16 prefill processed 640
tokens from each of 27 source and documentation files, then scored the next 32
positions with the FP32 path. All 864 most likely tokens agreed. The mean KL
divergence was 4.8e-7 and the maximum 8.9e-5. Mean negative log-likelihood
differed by 1.1e-5 ± 4.6e-5. Both coding prompts still matched the output from
before this series.

**Rejected variants.** FP32 operands kept about half of the gain. Tiles of
64 tokens, 64-column steps and staging one step ahead were no faster.

### Full-power measurements

With Low Power Mode off, the synthetic decode kernel held 340–359 GB/s for the
whole run and the read probe 366–372 GB/s. Low Power Mode therefore explains the
sustained drop. Repeated runs also agree to within about 0.1 ms per decode step,
which exposed costs that were lost in noise before.

**Fixed decode costs.** These changes cut a step from 47.38 to 44.88 ms in
interleaved runs. Projections alone take about 41 ms.

| Change | Saved per step |
| --- | ---: |
| Poll for completion every 50 µs; wgpu's blocking wait sleeps for 1 ms | 1.35 ms |
| Fuse each residual norm with the norm that follows it | 0.71 ms |
| Submit the first layer before recording the others | 0.44 ms |

The first two had shown no measurable gain in Low Power Mode.

**Prompt batches of 512 tokens.** Each dispatch leaves cores idle at its end, so
fewer, larger dispatches are faster. On synthetic matrices, 512 tokens ran 6–12%
faster than 128. A final part of fewer than 64 tokens past a 128-token block
gets its own batch, and attention now sums keys in blocks at fixed positions. As
a result a cached 128-token prefix gives bit-identical logits to a cold run.
Activation buffers grow from about 60 to 240 MB.

Four alternating rounds with 2,048 input and 128 output tokens, on AC power with
Low Power Mode off, gave these medians
([individual runs](muse_warp_decode.csv), rounds 9–12):

| Build | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: |
| Before this series | 113.25 | 19.43 |
| Matrix kernel | 201.80 | 20.59 |
| Updated | 214.88 | 21.84 |
| llama.cpp build 13496 | 215.26 | 22.23 |

Prefill matches llama.cpp and decode is 2% slower. llama-bench decodes from an
empty context, while Breeze decodes after the 2,048-token prompt.

**Distance to the ceilings.** Decode reads about 326 GB/s of weights, 88% of the
read probe. Prefill runs at 10.8 TFLOP/s, 77% of the nominal 14.1 TFLOP/s. The
matrix operations alone, without unpacking or barriers, reached 11.2–12.2
TFLOP/s on synthetic matrices. The largest remaining costs outside the
projections are attention, at 1.8–2.0 ms per decode step and 4–10% of prefill,
and the norms.

**Precision.** The 864-position comparison again agreed on every most likely
token, with a mean KL divergence of 4.2e-7 and a maximum of 3.9e-5. Both coding
prompts still matched the output from before this series.

**Rejected.** Attention on `simdgroup_matrix` was up to three times slower when
it reread queries for every key block. The best variant took 5% less attention
time at 512 tokens, about 0.5% of prefill, which does not justify a second Metal
kernel. A [later kernel](#larger-prompt-tiles-and-matrix-attention) keeps the
queries in registers and takes about half the time.

### Bounded softmax and shared norm reductions

Skipping one kind of dispatch at a time showed where decode steps lose time.
These changes cut a step at position 2,048 from about 45.5 to 43.9 ms. The
savings are means of paired steps in random order.

| Change | Saved per step |
| --- | ---: |
| Attention sums its keys without tracking a running maximum | 0.7 ms |
| Both norms at a block boundary share one reduction | 0.46 ms |
| Poll for completion every 20 µs instead of 50 µs, at the same 6% CPU use | 0.14 ms |
| Vectorized argmax | 0.09 ms |

**Attention.** A softmax usually subtracts the largest score so that `exp` stays
in range. Muse normalizes queries and keys, so no score exceeds
`qk_scale_factor` × √`head_dim`, or 43.8 for this checkpoint. `exp(43.8)` is far
below the FP32 limit. Each warp can therefore sum its own keys without barriers.
Loading rejects a model whose bound exceeds 64.

**Norms.** With y the weighted block output, r the residual and p the first
inverse RMS, Σ(py + r)² = p²Σy² + 2pΣyr + Σr². One pass over the inputs collects
every sum that both norms need.

Four alternating rounds, set up as before but with llama.cpp decoding from
position 2,048 too, gave these medians
([individual runs](muse_warp_decode.csv), rounds 13–16):

| Build | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: |
| 512-token batches | 214.09 | 21.84 |
| Updated | 214.18 | 22.41 |
| llama.cpp build 13496 | 214.06 | 21.56 |

A browser was active during these runs. In three earlier rounds on a quieter
machine, the same decode path and llama.cpp both ran at 22.8 tok/s.

**What remains.** A 43.9 ms step spends 40.9 ms in projections, 1.8 ms in
attention, 1.1 ms in norms and 0.3 ms in other shaders. Reading the weights at
the read probe's 371 GB/s takes 40.2 ms, so decode runs at 92% of that ceiling.
Both coding prompts still matched the output from before this series.

**Rejected.** An FP16 key and value cache made no measurable difference at 2,048
tokens, so attention is limited by latency rather than bandwidth. Decode tiles
of 128 rows gained 3–7% on synthetic matrices but nothing in the model.
Recording the commands of the next step in advance was no faster than submitting
the first layer early.

### Larger prompt tiles and matrix attention

The target was 90% of the GPU's nominal 14.1 TFLOP/s for prompts. With the
[work estimate above](#hardware-and-workload-ceilings), that is 251 tok/s for a
2,048-token prompt.

Four rounds with 2,048 input and 128 output tokens, set up as before, gave these
medians ([individual runs](muse_warp_decode.csv), rounds 17–20):

| Build | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: |
| Bounded softmax | 217.04 | 22.70 |
| One weights buffer per projection | 216.93 | 22.70 |
| Tiles of 64 × 64 | 250.72 | 22.71 |
| Matrix attention, FP16 cache | 257.57 | 22.95 |
| Whole tiles | 257.71 | 22.96 |
| llama.cpp build 13496 | 218.34 | 22.14 |

Prefill now does 13.0 TFLOP/s, 92% of the nominal peak.

**Projections.** Three changes raised the speed of the 64 × 32 tile:

- Four SIMD groups share a tile of 64 rows by 64 tokens, so each unpacked row
  serves twice as many tokens.
- [Apple GPUs run FP32, FP16, integer and matrix work in
  parallel](https://developer.apple.com/videos/play/tech-talks/111375/), but the
  tile left the FP16 units idle. Matrix products now cover 48 of the 64 tokens and
  FP16 multiply-adds the other 16.
- A separate pass packs the activations as FP16 once per projection, in the order
  the tile reads them. Every tile used to convert them itself.

On synthetic matrices the kernel reaches 13.2 TFLOP/s, the same as a loop of its
arithmetic alone.

**Attention.** One Metal kernel replaces three WGSL shaders. Eight queries that
share their keys stay in registers as 8 × 8 matrices, and so do their sums. The
keys split into any number of partial sums. A single token uses 40 of them to
fill the GPU. Whole prompt tiles use one, so their results do not depend on the
batch size. The cache stores its channels in the order in which the lanes read
them, and rounds them to FP16.

**Whole tiles.** The FP16 tile only runs on whole tiles of 64 tokens. The rest of
a prompt gets its own batch on the FP32 kernels. A cached prefix can therefore
end on any multiple of 64 tokens and still give bit-identical logits.

**Precision.** Unpacked codes are centered on zero before they are rounded to
FP16. Read as `q / 255`, every odd code from 9 up was rounded up. On 27 text and
source files, 864 of 864 most likely tokens agreed with a run in FP32. The mean
KL divergence was 1.1e-6 and the maximum 8.9e-5. Mean negative log-likelihood
differed by 2.3e-5 ± 6.8e-5.

**Sustained load.** These rates need a cool GPU, so the rounds paused for a minute
between programs. After several minutes of back-to-back runs, prefill fell to
about 190 tok/s for every build.

**Rejected.** FP32 activations cost 15%. Batches of 1,024 tokens gained 1% but
doubled the activation buffers and the delay before a cancellation takes effect.
Reading the next codes one step ahead did not help these tiles, and neither did
limiting how many workgroups run at once. For decode, spare workgroups read the
next weights into the system cache while the norms and attention ran. That saved
at most 0.2 of 43.9 ms.

### Small batches on matrix instructions

Checking a draft takes a batch of a few tokens, and most prompts end with one. The
WGSL tiles needed more time for eight tokens than five decode steps take. A Metal
kernel now runs every batch between a single token and a whole prompt tile.

Times at position 2,048, including readback. They are means of two
[rounds](muse_small_batches.csv), each the median of six repeats:

| Tokens | WGSL tiles (ms) | Metal kernel (ms) |
| ---: | ---: | ---: |
| 1 | 43.6 | 43.8 |
| 2 | 55.8 | 48.3 |
| 4 | 245.7 | 48.6 |
| 8 | 243.9 | 48.9 |
| 16 | 231.6 | 87.6 |
| 24 | 384.4 | 128.6 |
| 32 | 386.1 | 168.1 |
| 48 | 650.2 | 250.4 |
| 63 | 655.0 | 331.4 |

Eight tokens take only 12% longer than one, because they share each read of the
weights. Every further eight add about 40 ms, so drafts should not be longer.

A workgroup computes 16 rows for eight tokens. Each of its 13 SIMD groups takes
every 13th block of 256 columns, unpacks the codes in registers and multiplies
them as 8 × 8 matrices. The partial sums meet once, at the end.

- **No staging.** The WGSL tiles copy each step's weights to workgroup memory
  behind a barrier, so all threads wait for the slowest read. SIMD groups without
  shared data only wait for their own.
- **Matching orders.** An 8 × 8 matrix is spread over the lanes of a SIMD group.
  Codes and inputs are stored so that each lane finds its share at consecutive
  addresses.

**FP32 prompts.** Whole prompt tiles run on this kernel with
`BREEZE_MUSE_F16_PREFILL=0`. That reaches 162 tok/s for 2,048 tokens. The FP32 tile
in WGSL reached 129. Over the same 864 positions as above, the mean KL divergence
between the old and the new FP32 kernels was 5e-11.

**Rejected.** A tile of 32 rows that staged its weights one step ahead took 67 ms
for eight tokens. Exact integer codes in FP16 were slower and needed twice the
code. A tile of 16 tokens was no faster than two of eight.

### Drafts from the longest match

[Prompt lookup](#verified-prompt-lookup) needed six equal tokens, drafted up to 31
and paused after a poor match. Checking eight tokens now costs little more than a
decode step, so every step drafts. It copies the text after the longest match of
the latest tokens, up to 16 long, in the prompt or the output. The most recent
match wins a tie. A copy that reaches the end of the text starts over, which
covers runs of the same pattern.

Over ten greedy runs of up to 512 tokens ([values](muse_drafts.csv)), generation
reached 31.3 tok/s. The earlier lookup reached 26.6 on the same kernels, timed
from the first to the last output, and generation without drafts 23.1. The gain
over no drafts depends on repetition, from 5% for an essay to 6.9 times for
explaining a shader. Nine of the ten outputs matched generation without drafts
token for token.

### DFlash2 draft model

A DFlash2 model guesses the next seven tokens in one pass, and one pass through
Muse then checks all of them. The [file for this
model](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) has five layers. It
reads the hidden states that enter five layers of Muse and shares the embeddings
and the output head. A selector picks each guess by its score and by how well it
follows the guess before it. If the reply is [chosen by
chance](#replies-that-repeat-themselves), so are the guesses.

Breeze loads the `dflash-*.gguf` file in the model directory. A copy still goes
first when at least eight tokens match, because it costs nothing and was right as
often as the draft model in replays of recorded outputs.

Greedy generation of up to 512 tokens in tok/s ([values](muse_drafts.csv)). The
last line divides all tokens by the total time:

| Prompt | Breeze, no drafts | Breeze, copies | Breeze, copies and DFlash2 | llama.cpp, no drafts | llama.cpp, `ngram-mod` | llama.cpp, DFlash2 | llama.cpp, both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Commit message for a diff | 23.0 | 33.9 | 67.7 | 22.5 | 22.5 | 41.1 | 40.4 |
| Rename a function in a file | 23.0 | 33.0 | 63.9 | 22.5 | 22.4 | 38.0 | 36.4 |
| Explain a shader | 23.0 | 159.8 | 156.2 | 22.6 | 102.1 | 85.1 | 118.9 |
| Change a shader | 23.0 | 44.6 | 81.5 | 22.6 | 24.8 | 50.2 | 43.3 |
| Rust ownership, in Japanese | 23.2 | 25.6 | 47.3 | 22.9 | 22.9 | 30.6 | 30.6 |
| Merge function in Rust | 23.2 | 31.1 | 85.0 | 22.9 | 22.8 | 54.5 | 52.2 |
| French Revolution | 23.2 | 24.3 | 50.9 | 22.9 | 22.9 | 31.9 | 31.8 |
| Log parser in Python | 23.1 | 25.4 | 51.6 | 22.9 | 22.9 | 32.4 | 32.3 |
| Database schema and queries | 23.1 | 25.7 | 48.6 | 22.9 | 22.9 | 30.7 | 30.6 |
| Tests for a Rust file | 23.0 | 24.6 | 52.6 | 22.2 | 22.2 | 33.7 | 33.7 |
| **All** | **23.1** | **31.3** | **62.3** | **22.7** | **24.8** | **38.8** | **38.4** |

llama.cpp is build 13496 with `--spec-draft-n-max 7`, its fastest setting on three
of the prompts among 2, 3, 4, 5, 7, 10 and 15. Breeze generates 2.7 times as fast
as without drafts and 1.6 times as fast as the fastest llama.cpp column.

Nine of the ten outputs matched generation without drafts token for token. A
batch rounds differently from a single token, so an output can change where two
tokens score almost the same. llama.cpp's drafted outputs also matched its plain
ones nine times out of ten.

**Time per round.** The draft takes 8.1 ms and the check 48.5 ms. A round yields 3.2
tokens from the draft model and 7.0 from copies. Reading the weights of both
passes at the read probe's 371 GB/s would take 46.3 ms, so a drafted round runs at
82% of that ceiling. The check also needs most of the GPU's arithmetic: after a long
prompt it slowed from 48 to 55 ms within 500 tokens as the GPU warmed up.

**Costs.** The file has 1.88 GB. Every batch also computes the draft model's keys
and values. Prompts of 2,048 tokens therefore run at 256 instead of 258 tok/s
(medians of runs 17–20 and 17–19 in the [list](muse_warp_decode.csv)). Starting
Breeze takes 1.9 seconds longer with the file in the page cache.

**Formats.** The draft file stores some matrices in BF16. Loading converts those
that run on the GPU to Q4_K, the only format of the fast kernels.

**Rejected.** Replays showed no gain from blocks of 16 tokens, trees of guesses or
a learned choice between copies and the model. Agents read files with line numbers,
which end a copy of several lines. In 264 recorded replies, copies from the same files
without the numbers would save 1.8% of the checks, but only without the draft model. It
already guesses these lines well.

### Reasoning effort

The official chat template writes the effort into the instructions as a strength
of 8, 32, 256 or 512. The model reads it as a hint and not as a limit. On
2026-12-23, one request for a Rust function that merges two sorted slices needed
these tokens:

| Effort | Before the answer | Whole reply |
| --- | ---: | ---: |
| `low` | 45 | 282 |
| `medium` | 462 | 695 |
| `high` | 723 | 956 |
| `xhigh` (default) | 585 | 818 |

The answers had 233 to 237 tokens at every level. One request does not show how
the effort changes the quality.

### Follow-up questions

A chat sends the whole conversation in every turn. With `--prefix-cache`, the
worker used to reuse the last prompt and process the reply to it again. Now it
also reuses the reply, whose keys and values are still in the KV cache.

Six chats with two turns ran in `serve` on 2026-12-23, once per build, on AC
power and next to other programs. The client sent the `reasoning_content` of the
first reply back. In all six, the second prompt repeated the first prompt and its
reply token for token.

| Chat | First reply (tokens) | Reused before → after | First token before → after (s) |
| --- | ---: | ---: | ---: |
| Rust function | 282 | 128 → 448 | 1.48 → 0.19 |
| Python function | 1,500 | 128 → 1,664 | 7.37 → 0.16 |
| Explanation | 1,059 | 128 → 1,216 | 5.48 → 0.17 |
| Japanese text | 311 | 128 → 448 | 1.98 → 0.31 |
| Markdown table | 628 | 128 → 768 | 3.97 → 0.31 |
| JSON | 406 | 128 → 512 | 2.92 → 0.52 |

The rest is the new question and up to 63 tokens before it, because reuse ended at
a multiple of 64.

**From the last token on.** Now a follow-up goes on exactly where the last reply
ended. One conversation of 25 short questions about functions of Python's standard
library ran twice with each version on 2026-12-28, in both orders and on AC power.
Muse wrote the same replies in all four runs. Each follow-up read 117 instead of 146
tokens on average, and its first token came after 0.60 instead of 0.73 s.

Coding agents gain as much with each step. In ten sessions of Codex and Claude Code with
128 requests, Muse read 49 of 75,980 later tokens a second time. In 18 earlier sessions of
Claude Code, it read 8,281 of 141,681 tokens again because of the multiples of 64.

**Unusual tokens.** Muse sometimes splits a text in another way than the tokenizer. In a
test for a parser it wrote `` `" `` and `',`, while the tokenizer makes `` ` `` and `"',` of
the same characters. The next prompt had other tokens from there on, and Muse read the rest
of its reply again. In eight of 896 recorded requests of coding agents, these were up to
3,714 tokens, which took more than ten seconds.

Now the server uses the tokens that Muse wrote. In 16 conversations, Muse wrote 1,200 tokens
of tests for code with many symbols and then answered a question about them. The version
before both changes read 38 to 53 tokens again for this question, but 300 and 489 in two of
the conversations. Now Muse read only the last token of each reply again, although it had
split one of the texts in its own way.

**Rounding.** Generation rounds less than the FP16 tiles that process a prompt. A
follow-up can therefore differ from the same request to a fresh server. Five of
the six second replies were identical, up to 300 tokens long. The sixth, about
the Python function, changed after 261 tokens.

**Without the reasoning.** A client that sends back only the answer changes the
text right after the first prompt. The worker then processes the answer again, as
before.

**Stopped replies.** A client stops a reply when it closes the connection. This
used to clear the cache. Now the worker keeps what the model has read. A coding
agent's request of 8,258 tokens was stopped after 80 pieces of output. The next
answer began after 0.5 instead of 43 s and reused 8,320 of 8,363 tokens. OpenCode
continued a stopped answer after 0.9 instead of 86 s and reused 15,552 of 15,620
tokens. The answers were the same as before.

The server used to notice a closed connection only when it sent something. A
client that left during a prompt, during a tool call or without streaming kept
the next request waiting until the model had finished. Now the server reads from
the connection, and the model stops at the next token or batch of the prompt. The
next request was a short question. Two runs per build, in turns, on battery in low
power mode:

| The client left | First token of the next answer, before (s) | After (s) |
| --- | ---: | ---: |
| while a file was written with a tool | 40.5, 47.3 | 1.6, 1.6 |
| 4 s into a reply without streaming | 63.4, 83.7 | 0.4, 0.5 |
| 3 s into a prompt of 8,258 tokens | 67.6, 84.9 | 3.1, 2.3 |

Two coding agents were stopped while Muse wrote a file for them. Both closed the
connection at once, and the server was free again after 0.2 s.

**Chats with `run`.** These leave the reasoning out, too. With `--prefix-cache`,
the chat now processes an answer right after printing it, while the user reads.
For the numbers below, it processed whole tiles only, and two chats produced the
same reasoning and answers as before. Now it processes the last tokens, too.

| Chat, `--reasoning-effort low` | Answer (characters) | Pause (s) | First output before → after (s) |
| --- | ---: | ---: | ---: |
| Rust function | 749 | 5 | 1.68 → 0.57 |
| Explanation | 1,156 | 5 | 1.74 → 0.50 |
| Python module | 10,376 | 15 | 11.85 → 0.63 |

Most of the half second was the wait for the memory of the model. Now the chat
[keeps it ready](#after-a-pause) while the user reads and types. On 2026-12-28, short chats
had pauses of 3 to 10 seconds, and the first output came after 0.16 to 0.17 instead of 0.35
to 0.50 seconds. After answers of up to 3,700 characters, it took 0.16 to 0.23.

A question that comes too early waits for the rest: 5.9 seconds for the Python
module after a pause of six. The chat also processes its last answer before it
ends. That took 0.3 seconds after two sentences and ten after the Python module.
Ctrl-C ends it at once.

### After a pause

macOS takes memory away from the GPU about a second after its last work. The weights and
the KV cache were 25 GiB with 131,072 positions, and the next request had to wait until they
were ready again. People take longer than a second for almost every question, and so do
some tools of agents.

Now the GPU copies four bytes from each of these buffers every half second while no request
runs. Five minutes after the last request, the server stops this, so that other programs can
have the memory. A short question on 2026-12-28, on battery and with 131,072 positions:

| Pause (s) | First token before (s) | After (s) |
| --- | ---: | ---: |
| 0 | 0.14 | 0.14 |
| 2 | 0.47 to 0.59 | 0.16 |
| 5 | 0.55 to 0.59 | 0.17 |
| 10 | 0.56 to 0.60 | 0.16 |
| 30 | 0.52 | 0.16 |

**Power.** The GPU needs 4 mW for this. The whole Mac took 2.3 W with and without a prototype
that did a little more. The standard error of the difference was 0.1 W.

**Other programs.** They have 25 GiB less during the five minutes. A build that took ten
seconds was as fast as before. A program that filled 6 GiB took 1.0 instead of 1.9 s, because
macOS no longer compressed the memory of the server for it. The next question then got its
first token after 0.15 instead of 1.05 s.

A command that only binds the buffers does not help. macOS keeps what a command uses.

### Coding agents

`serve` puts the tools of a client into the prompt and returns the calls that the
model writes. Two recorded requests with 12 and 34 tools produced the same text
as the official chat template.

On 2026-12-23, three agents worked with `serve --prefix-cache` on AC power and
next to other programs. OpenCode ran with the default effort and the other two
with `low`. All four tasks succeeded.

| Agent | Task | First prompt | Later prompts (s) | Whole task (s) |
| --- | --- | ---: | ---: | ---: |
| OpenCode 2.5.1 | Fix a bug and run the tests | 12,877 tokens, 57.4 s | 0.3–3.3 | 83 |
| Another coding agent | Fix the same bug | 8,267 tokens, 39.3 s | 1.4–5.9 | 65 |
| The same agent | Write a todo program with ten tests | 8,310 tokens, 34.7 s | 0.2–10.5 | 88 |
| A review agent | Report two bugs in a change | 3,827 tokens, 15.5 s | 0.2–1.1 | 33 |

**Reuse.** The clients sent the calls back word for word, so the next prompt
reused the reply with its calls. The second agent leaves the reasoning out. The
worker then processed a reply with reasoning again, which took 10.5 s after a new
file of 1,109 tokens.

**Title.** OpenCode first asks for a title of the session. This took 9.3 s and
replaced the agent's instructions in the cache. They [now
stay](#several-conversations) for the next session. The request names no effort and
gets the highest. A second entry for the same model with a lower effort avoids that.
In this example, the provider is called `local`:

```json
{
  "small_model": "local/quick",
  "provider": {
    "local": {
      "models": {
        "quick": {
          "id": "Muse-Glimmer-1.5-30B-UD-Q4_K_XL",
          "name": "quick",
          "reasoning": true,
          "options": { "reasoningEffort": "low" },
          "limit": { "context": 32768, "output": 8192 }
        }
      }
    }
  }
}
```

On 2026-12-24, titles then took 1.0 to 2.6 instead of 7 to 14 s. Three sessions like
those [below](#several-conversations) took 67.8, 8.2 and 23.2 instead of 73.5, 13.2
and 28.3 s and gave the same answers.

**Arguments.** The schema of a tool does not constrain the model. One of the 24
calls left out a required parameter. The agent returned an error, and the model
repeated the call correctly.

### Several conversations

OpenCode opens each session with a short request for a title. That request used to
replace the agent's instructions in the KV cache. Now the worker remembers every
conversation that is still in the cache.

**Place.** At first, each conversation had its own place in the cache, and a new
one could only go on with the conversation that had most of it. The numbers below
are from that time. Now conversations [share their beginnings](#several-requests-at-once).

**OpenCode.** Three sessions per build asked about a small Python file on
2026-12-24, on AC power and next to other programs. Each build had one server with
32,768 positions.

| Session | Prompt processed before → after (tokens) | Before → after (s) | Whole session before → after (s) |
| --- | ---: | ---: | ---: |
| First | 12,878 → 12,878 | 66.6 → 64.0 | 85.9 → 85.1 |
| Second, same folder | 12,887 → 23 | 66.3 → 0.3 | 88.3 → 16.4 |
| Third, another folder | 12,878 → 3,726 | 66.2 → 19.2 | 86.9 → 34.5 |

The chat template puts the tools after the system prompt, which names the folder.
A session in another folder therefore processes the tools again. The request for
the title still comes first and took 10 to 14 s in each session.

**Two agents.** Recorded requests of OpenCode and another coding agent ran in
turns with 32,768 positions and replies of 20 tokens. Their first prompts had
12,876 and 8,267 tokens, and answers began after 55 and 36 s. Both stayed in the
cache: in the next session of each agent, this took 0.5 s.

The system prompt of the other agent is short and names the folder, so sessions in
two folders share only 448 tokens. Both stay in the cache, and a switch between them
took 0.4 to 0.6 instead of 35 s.

The same requests got the same answers from both builds, at the same speed: 1,024
prompt tokens ran at 215 tokens/s before and 213 after in eight runs of `bench`
each, taken in turns, with a spread of 202 to 226.

### Conversations on disk

After each start, the server used to read everything again: the instructions of the first
session, and all of a conversation that went on. The same happened to what had left the KV
cache. With `serve --prefix-cache --disk-cache 20G`, the worker keeps the KV cache on disk,
too.

**Files.** Each file holds 256 tokens for all layers of the model and its draft
model, which are 18 MiB. Its name is a hash of the build, the model and all tokens
up to the end of the block. Conversations therefore share the files before their first
difference, such as those with the tools, and no other build or model reads them. The files
are in `~/Library/Caches/breeze/conversations`, which only the user can open.

**When.** The worker writes a file as soon as the model has read or written its tokens. It
reads the files when the disk has more of a prompt than the memory. Above the limit, the
files that were not used for the longest time go first, and the end of a conversation goes
before its start.

**Limit.** A thousand tokens take 74 MB. So 20 GiB have room for 290,000 tokens, such as ten
conversations of 40,000 with the same instructions. A context of 131,072 positions takes
9 GiB. With a limit below that, conversations can fit into the memory but not on the disk.
They would replace each other there in every request, so the worker does not write what
follows a missing file.

**Going on.** On 2026-12-28, Claude Code and Codex explained a function in `configparser.py`.
Then the server was started again, and `claude --continue` and `codex exec resume` asked one
more question. Both builds got the same recorded requests, on AC power and next to other
programs, with 131,072 positions:

| Conversation | Prompt (tokens) | Processed before → after (tokens) | First words before → after (s) |
| --- | ---: | ---: | ---: |
| Claude Code | 20,364 | 8,588 → 140 | 40.0 → 3.7 |
| Codex | 19,389 | 11,197 → 189 | 50.8 → 3.7 |

Before the change, the disk only had the instructions. Now the files took 0.9 to 1.8 s to read.
Most of the rest was the first pass of the model, which waited for its memory. The server now
[keeps it ready](#after-a-pause). The agents gave right answers with both builds.

**In turns.** Three conversations of about 7,500 tokens each went on in turns in a cache with
16,384 positions, which has room for two. Before, the model read about 5,700 tokens again for
each question, and its first words came after 23.5 to 25.4 s. Now this takes 0.5 to 1.4 s.

**Saving.** The worker used to write all files after the last word of a reply. After 5,400 to
5,600 new tokens, the client then waited 0.3 to 0.7 s for the end of the stream. Now a thread
writes each file while the model goes on, and the stream ends with the last word. On
2026-12-28, on AC power and next to other programs, both builds took turns with prompts of
5,100 to 5,300 tokens. The old one read 242 to 256 tokens/s and the new one 239 to 255. They
wrote the same replies equally fast.

**Unusual tokens.** Muse sometimes [splits a text in its own way](#follow-up-questions). The
server keeps the tokens of the last 100 such texts in the same folder. In 13 conversations,
Muse wrote tests for code with many quotes, and split one of the texts in its own way. After a
restart, each conversation went on behind its last whole file. Without the list, Muse read 616
instead of 104 tokens of this one, and its first words came after 3.2 instead of 0.8 s.

**New sessions.** At first, only the system messages at the start of a prompt went to disk.
Four sessions of OpenCode per build asked about a small Python file on 2026-12-24,
on AC power and next to other programs. The server was started again before each of
them, with 32,768 positions. Titles used the low effort.

| Session | Prompt processed before → after (tokens) | Before → after (s) | Whole session before → after (s) |
| --- | ---: | ---: | ---: |
| First | 12,882 → 12,878 | 55.6 → 56.9 | 66.7 → 70.2 |
| Second, same folder | 12,891 → 87 | 54.9 → 0.8 | 67.8 → 9.0 |
| Third, another folder | 12,882 → 3,918 | 63.6 → 16.9 | 77.8 → 23.6 |
| Fourth, that folder | 12,891 → 87 | 64.4 → 0.8 | 80.0 → 9.9 |

Both builds gave the same answers. Their prompts differ by four tokens because the
names of the test folders do.

**Other ways.** The sliding layers only need their last 2,048 positions. Files with just
those would take less than half the space, but a conversation could only go on at its end, and
sessions would not share their instructions. Commands to save and restore need clients that
send them.

### Less memory

39 of the 52 layers and the draft model only see the last 2,048 tokens of a text. They used
to keep all of it like the other layers, because the next prompt may go on from any place.
This took 82% of the KV cache.

Now a [disk cache](#conversations-on-disk) keeps these places. In memory, the 39 layers and
the draft model have room for 32,768 tokens of all conversations together. Every request
keeps what it needs for its next tokens. What was not used for the longest time makes room for
others, and comes back from the files when a prompt goes on there. This needs a limit with
room for a whole context, which takes 72 KiB per position. With less or without a disk cache,
all layers keep everything as before. If the disk is full and takes no more files, the model
reads again what had to make room.

| Positions | KV cache with the draft model, before (GiB) | After (GiB) |
| ---: | ---: | ---: |
| 32,768 | 2.25 | 2.25 |
| 65,536 | 4.50 | 2.66 |
| 131,072 | 9.00 | 3.47 |

**Same replies.** On the night of 2026-12-28, both builds read four conversations of 9,300
tokens and one of 35,600. They went on with most of them, went back to earlier places in the
long one, and asked again after a restart. All 16 replies were the same at a temperature of 0.
Then the recorded requests of a session of Claude Code and one of Codex came in turns. In two
runs each, both builds read the same 37,688 of 290,553 tokens and gave the same 19 replies.

**Memory.** While they read the conversations of 9,300 tokens, the wired memory of the Mac was
27.8 GiB with the old build and 22.3 GiB with the new one. Other programs had 3 GiB of it.

**Times.** On AC power and next to other programs, with 131,072 positions:

| First words of the reply to the next question | Before (s) | After (s) |
| --- | ---: | ---: |
| 9,300 tokens | 0.22 | 0.22 |
| The same after 36,000 tokens of other conversations | 0.22 | 1.19 |
| 9,300 tokens, after a restart | 1.3 to 1.8 | 1.2 to 1.6 |
| 35,800 tokens, after a restart | 2.9 | 1.6 |

In the second row, the end of the conversation had made room for others. Only whole files come
back, so the model read 181 instead of 17 tokens. Its reply was the same. After a restart,
the 39 layers and the draft model only need the last 2,048 tokens. So the server loads 3.25
instead of 18 MiB from every file before these.

New prompts and replies are as fast as before. Apart from the first run of each, both builds
read 3,900 tokens at 256 to 258 tokens/s. The recorded requests took 179 s with the new build
and 181 s with the old one. This was after a minute of rest. Without it, the second build took
213 s instead of the 189 s of the first one, probably because the Mac was hot.

**Reading again.** A simulation replayed 2,659 recorded requests of coding agents with a limit
of 20 GiB on the disk. No request had to read more than 252 additional tokens. All of them
together read 0.2% more in the recorded order, and 1.1% more when eight conversations took
turns.

### Weights straight from the file

The loader used to read whole layers into ordinary memory, arrange them there and copy them to
the GPU. Then it freed this memory, but the allocator of macOS kept about 2.8 GiB of it. The
table with the embeddings of all words took another 0.70 GiB, although a pass only needs one
row for each of its tokens.

Now each of the eight threads reads 128 rows at a time, arranges them and copies them into a
buffer of the GPU. These are the rows of one attention head, which change places on the way.
The table of the words stays in the file. A pass reads the rows that it needs, and macOS keeps
them in its page cache while there is room. Matrices in other formats than Q4_K still go
through ordinary memory.

**Memory.** On 2027-01-01, with the draft model, a disk cache and `--context 131072`. Three runs
of each build differed by less than 0.05 GiB, and only one of them rested for so long:

| Memory of the server | Before (GiB) | After (GiB) |
| --- | ---: | ---: |
| When it is ready | 23.1 | 19.6 |
| After a prompt of 5,031 tokens | 23.3 | 19.8 |
| After five and a half minutes of rest | 20.8 | 19.6 |

After the prompt, 15.3 GiB were weights on the GPU, and 4.0 GiB the KV cache and other buffers
there. The ordinary memory went from 4.0 to 0.5 GiB. During the long rest, macOS took most of
what the allocator had kept.

**Other programs.** Starting the old build made macOS compress 2.5 to 3.6 GiB of memory, and the
new one 0.2 to 0.6 GiB. The wired memory of the whole Mac is the same with both. It was 3.2 to
3.9 GiB before the start, about 23 GiB while the server worked, and 3.5 to 3.7 GiB after the
long rest.

**Start.** Both builds took turns. The table has the seconds until the server answered:

| Files | Before (s) | After (s) |
| --- | ---: | ---: |
| In the page cache, five starts | 5.4 to 6.0 | 2.3 to 3.1 |
| On the disk, four starts | 5.1 to 6.8 | 3.4 |

**Same replies.** At a temperature of 0, the replies of both builds had the same text, and came
at 50 to 56 tokens/s. Eight new prompts of 5,036 to 5,273 tokens took 21.2 s on average before
and 21.1 s after.

**Words.** A row takes 1 µs from the page cache and 0.11 ms from the disk. Right after a start
from the disk, four prompts took 20.5 to 21.1 s, and 21.3 to 23.5 s with the build before. The
server keeps the file open. So you can rename or delete it, but do not write into it.

**Rejected.** With twelve threads, or a ninth one for the output head, the server answered after
1.96 and 1.95 instead of 2.08 s, in the median of four starts. Each build alone varied more.

### Several requests at once

`serve` used to answer one request after the other. Agents send several of them:
OpenCode asks for titles and summaries next to its main request, and subagents work
side by side. Now up to nine requests [share the
model](../design/serving.md#requests-that-share-the-model). They take turns on the
GPU, their replies go on in the same passes, and texts with the same beginning keep it
once in the KV cache.

**Several agents.** OpenCode sessions started together, on AC power and next to other
programs: with the version before on 2026-12-24, and with this one a day later. Each had
a folder with the same modules of the Python library. The first one added an option to
`configparser.py`, the second one a function to `textwrap.py`, and both wrote and ran
tests. In another run, one agent let two subagents explain a module each and summed up
their answers. The server had 65,536 positions.

| | One after the other | At the same time |
| --- | ---: | ---: |
| First of two agents | not ready after 900 s | 310 s |
| Second of two agents | not ready after 900 s | 450 s |
| Prompt tokens of both | 127,785 | 61,060 |
| Agent with subagents | 664 s | 441 s |
| Prompt tokens of all three | 98,706 | 25,715 |

The requests of one agent used to push the text of the other one out of the cache,
so both processed their files again and again. Now both stay. The tests that the agents
wrote pass. The first task alone took 218 s. Replies differ from run to run: the agent
with subagents and its helpers wrote 8,417 tokens before and 31,304 after. Three replies
that [repeated themselves](#replies-that-repeat-themselves) made up 24,576 of the latter.

**Short requests.** A request for a title with 628 tokens came while another request
processed a prompt of 42,000 tokens or wrote a long reply. Times are seconds until
its first token, for a title prompt that is still in the cache and for a new one. The
two long waits are from one request each, the other times are means of five.

| Meanwhile | One after the other, in the cache | At the same time, in the cache | At the same time, new |
| --- | ---: | ---: | ---: |
| Nothing | 0.4 | 0.4 | 3.2 |
| Long prompt | 204.0 | 2.3 | 4.7 |
| Long reply | 221.8 | 0.6 | 3.6 |

While it writes, a short request shares the model with the long one. The reply of about
90 tokens to a new prompt was complete after 4.8 s alone, after 6.3 s next to a long
prompt and after 6.8 s next to a long reply.

**One agent.** Eight recorded requests of one session with up to 19,680 tokens got the
same replies from both builds. They took 116.7 and 120.1 s before and 110.0 and
110.8 s after, in the order before, after, after, before.

**Memory.** A simulation drew random sessions with 32,768 positions. The first two
columns are the seconds that the model needs for all prompts, before and after. The
others are the same with instructions on disk.

| Sessions | Before | After | Before, with disk | After, with disk |
| --- | ---: | ---: | ---: | ---: |
| An agent with subagents | 3,031 | 1,605 | 1,322 | 1,038 |
| Two agents at once | 2,794 | 1,710 | 1,198 | 1,061 |
| Two folders at once | 1,987 | 1,080 | 1,080 | 759 |
| Two sessions at once | 1,287 | 953 | 1,029 | 698 |

A single agent processes as many tokens as before. Looking up the tiles costs nothing
measurable. The next 512 tokens after 2,048 to 57,344 others ran at 222 to 173 tokens/s
before and at 235 to 173 with tiles in random places.

**Too little room.** An earlier version gave the room of an agent to a waiting request
as soon as a reply was complete. Its tool was ready a moment later, and the agent had to
process its text again. Three agents took turns like this for 900 s, and none was ready.
In recorded sessions, nine out of ten tools took less than two seconds and the slowest
one about three. So now a text [keeps its
room](../design/serving.md#requests-that-share-the-model) for five seconds, and other
requests leave it as much free room as they take. Agents that do not fit together run
one after the other. The same three agents were then ready after 474, 615 and 1,459 s,
and their tests pass. The third one added a Markdown table to `calendar.py`. With 131,072
positions and room for all, they were ready after 340, 526 and 906 s. The server took 26
instead of 22 GB.

The table has the mean seconds until a session was ready in simulations with 65,536
positions.

| Sessions at the same time | Before | After | With room for all |
| --- | ---: | ---: | ---: |
| Two that grow to 57,000 tokens | 1,508 | 599 | 603 |
| Three that grow to 57,000 tokens | 2,785 | 1,001 | 871 |
| An agent with four subagents | 796 | 687 | 681 |
| Two with tools of 5 to 40 s | 1,621 | 1,448 | 786 |

Of 300 random sets of two to five agents, made of recorded steps, 216 were ready earlier
and 18 later, six of these by more than 10%. All sets together took 34% less time and
processed 42% fewer tokens. Room for all would save 40 and 53%. An agent without room
waits for its first token until others are done. The longest wait of a set became longer
by more than ten seconds in 56 cases, at worst 233 s instead of 67 s, and shorter in 122.

A free room of fixed size for each text that rests was not better. With 4,096 tokens,
the 300 sets took 9% longer. With 8,192 they took as long, but short requests next to an
agent that filled about 90% of the cache waited 15 s on average instead of 13 s.

**Order.** After its turn, a request lets others go first, the longer the more tokens it
still has to read or has written. Simulations compared this with other orders: 100 random
sets of two to five agents, made of recorded steps, 100 sets of agents with short
requests of 620 tokens next to them, and a prompt of 13,000 tokens next to eight clients
that send one short request after the other. There was room for all. The times until the
sessions were ready are relative to the second row. The longest wait of a set for a
first token is a mean, too. A reply is late by the time that it took longer than alone.
Pairs are the mean and the slowest in a hundred.

| Order | Sessions ready | Longest wait | Replies late by | Short requests start after | Long prompt starts after |
| --- | ---: | ---: | ---: | ---: | ---: |
| By the tokens left, as described | 97% | 238 s | 8, 81 s | 1.3, 5 s | 410 s |
| Least use of the model first | 100% | 213 s | 11, 207 s | 1.3, 3 s | 618 s |
| Equal shares | 105% | 194 s | 11, 79 s | 1.2, 3 s | 488 s |
| First come, first served | 104% | 112 s | 0, 0 s | 32, 150 s | 104 s |
| Fewest tokens left first | 102% | 195 s | 0, 0 s | 2.8, 13 s | 6,853 s |

The first order lets long prompts wait in favor of the other agents. In the run with
131,072 positions, the third agent sent a prompt of 44,075 tokens with 13,376 of them in
the cache. It got its first token after 566 s, because the others went first. In a
simulation of this run, equal shares made this wait 11% shorter, but the first agent was
ready after 534 s instead of 285 s. The third one was ready at the same time.

An earlier version used the second order. In a run with subagents, a reply of 166 tokens
after a prompt of 14,466 took 162 s then, although the model needs about 3 s for it,
because the time for its prompt counted.

**Several replies.** Reading the weights takes most of the time of a pass, so one for
eight tokens takes hardly longer than one for a single token. A reply that is written
alone fills it with guesses of the [draft model](#dflash2-draft-model), and five of
seven are wrong on average. Replies to several clients used to do this in turns. Now
they [share each pass](../design/serving.md#requests-that-share-the-model). The table
has the tokens per second of all replies together. The clients asked different questions
and got 400 tokens each, chosen by chance.

| Replies at the same time | In turns | In the same passes | llama.cpp |
| --- | ---: | ---: | ---: |
| 1 | 45 | 44 | 26 |
| 2 | 43 | 70 | 35 |
| 4 | 41 | 95 | 50 |
| 8 | 40 | 132 | 103 |

The values of Breeze are means of two runs on a warm GPU, in the order after, before,
before, after. On a cool one, the new version reached up to 90, 104 and 141 tokens/s
with two, four and eight replies. llama.cpp is build 13496 in one run each. It was
faster with its draft model for one and two replies, and without it for more.

Six replies of 300 tokens with a temperature of 0 were the same from both versions, and
also when they were written at the same time. This took 17.8 instead of 42.9 s. Between
two passes, the GPU waits for 0.1 to 0.2 ms.

Agents gain less, because they spend most of their time on reading and seldom write at
the same time. In simulations of recorded runs, the last of several separate agents was
ready 1% earlier, and an agent with subagents 6%. If all prompts went first, more
replies would meet. Then the last agent would be ready 13% earlier, but the average one
11% later. So the order stays.

**Waiting clients.** Next to another agent, a prompt of 32,126 tokens got its first
token after 286 s, although 13,376 of them were in the cache. Many clients give up
after five minutes without a word, so a streamed reply now begins with a comment after
five seconds.

### Replies that repeat themselves

Breeze used to take the most likely token every time. Three of 734 recorded replies to
OpenCode then repeated a few words until their limit of 8,192 tokens. All three were in
the run with subagents [above](#several-requests-at-once), and one subagent failed
because of them. The same request got the same endless reply again.

**Choice by chance.** The publisher recommends a temperature of 1 and a `top_p` of
0.95 in the model file. `run` and `serve` [follow it](../design/serving.md#choosing-tokens)
now, and requests may set their own values. This alone does not end such replies,
because the model gets surer with each round. In three of them, the chance to leave
the loop was 68% to 85% in the second round and below 0.1% after 7 to 22 rounds.

**A rule against repetition.** So from the third time in a row, the score of the token
that goes on with a passage falls. It must not fall if the user wants the repetition.
An earlier version lowered it by 1 for every 64 repeated tokens, and an array of 256
bytes ended after 8 to 12 of its 16 lines. What tells a loop from a wish is how
unlikely the model found the repeated tokens. The negative logarithm of their
probability was 2.4 to 9.3 in four loops. It was at most 0.7 in 14 replies that had to
repeat something, eight of them with a text that the model chose itself. The score now
falls by this number, times the number of repeated tokens, divided by 256.

| Replies | Most likely token | By chance | By chance, with the rule |
| --- | ---: | ---: | ---: |
| To prompts for long lists, tables and pictures: stuck | 2 of 30 | 2 of 30 | 0 of 9 |
| To the recorded requests: stuck | 3 of 3 | not tried | 0 of 9 |
| To prompts that ask for repetition: right | 6 of 6 | 17 of 18 | 18 of 18 |

The nine replies with the rule are to the three prompts that led to loops before, three
times each. The recorded requests now get a tool call after 115 to 349 tokens. With a
temperature of 0, the rule holds, too: they get one after 233 to 364 tokens, and the six
prompts that ask for repetition get the right reply. The rule does not see a loop that
changes a little each time. When asked for all MIME types, every version makes up names
with rising numbers until the limit. Lists of numbers are often wanted, so there is no
rule against them.

**Speed.** A guess of the draft model saves time only if the model chooses the same
token. On ten recorded requests, its best tokens would be right in 79.7% of the cases
when the model chooses by chance. So it guesses by chance, too, and is right in 83.8%.
In four runs with both versions, two in each order, the replies to these requests came
at 70.1 tokens/s, and at 67.9 before. The replies differ, so this is no real difference.

**Agents.** Four tasks for OpenCode ran at the same time, with 131,072 positions. Two of
them are the changes to `configparser.py` and `textwrap.py` from above. The others were a
Markdown table for `calendar.py` and a question about `configparser.py`. The table has
the seconds until each one was ready.

| | By chance | By chance, again | Temperature 0 |
| --- | ---: | ---: | ---: |
| `configparser.py` | 820 | 395 | 339 |
| `textwrap.py` | 476 | 687 | 619 |
| Question | 282 | 519 | 431 |
| `calendar.py` | 1,177 | 1,108 | 990 |
| Prompt tokens of all four | 162,584 | 140,846 | 138,046 |
| Tokens written | 20,838 | 23,029 | 19,829 |

All twelve ended well: no tool call failed, the tests that the agents wrote pass, and the
answers are right. By chance, they took 15% longer on average. Most of it comes from the
first task. With a temperature of 0, this agent always looks for the right lines and reads
only those. By chance, it listed the files first in 7 of 20 replies, and then it reads two
long files as a whole. Alone, the task took 371 and 373 s this way and 203 s the other way.

The task with subagents [above](#several-requests-at-once) took 427 and 495 s. No reply
repeated itself, and the longest one had 3,923 tokens.

### Claude Code

`serve` also answers the [Messages API](../design/serving.md#messages-api), so Claude
Code can use Muse without a program in between. Version 2.1.358 worked with the command
and the settings [in the README](../../README.md#claude-code) on 2026-12-27, on AC power
and next to other programs. For the measurements, it ran in a sandbox and did not ask before
commands.

**First words.** Claude Code sends about 12,200 tokens of instructions, tools and reminders,
and more with extensions. A conversation can use the cache up to its first difference to an
earlier one. The instructions name a folder for notes on the project before the tools come,
and the output of hooks stands before the other reminders. So the server now
[moves](../design/serving.md#messages-api) what lasts behind the tools and keeps it on disk,
too. Sessions with a short question before and after this change:

| Session | Processed (tokens) | First words (s) | With extensions: processed | First words (s) |
| --- | ---: | ---: | ---: | ---: |
| First one | 12,252 → 12,266 | 51.1 → 53.0 | 19,103 → 19,116 | 84.4 → 81.0 |
| Same folder | 28 → 42 | 0.5 → 0.6 | 9,311 → 1,324 | 42.8 → 6.2 |
| Another folder | 11,355 → 937 | 47.8 → 4.7 | 18,207 → 2,861 | 79.5 → 12.6 |
| Same folder, after a restart of the server | 2,524 → 490 | 11.2 → 5.5 | 9,375 → 1,452 | 44.7 → 8.4 |
| New folder, after a restart | 11,484 → 1,003 | 47.6 → 7.8 | 18,334 → 2,989 | 78.1 → 14.8 |

The extensions are made up: 120 skills, 12 agents, three MCP servers with 40 tools each, a
`CLAUDE.md` of 11,000 characters and four hooks. One hook prints 6,400 characters with the
time, so each conversation has to process them again. The first folder takes 0.8 GiB on the
disk without extensions and 1.2 GiB with them. Each further one adds 36 and 108 MiB instead
of 0.6 GiB. On the screen with extensions, the first question after `/clear` processed 1,459
tokens and the one after `/compact` 2,429 of 21,373. With `CLAUDE_CODE_SIMPLE=1`, Claude Code
has three tools and short instructions. All of them have 1,527 tokens, and the first words
came after 6.5 s.

**Answers.** A reminder farther from the question might count less. So both versions gave 90
answers each to seven questions behind the same recorded beginning with extensions. The
project had rules in its `CLAUDE.md`, and both versions followed them equally often: they ran
the tests with `make checks` in 28 of 30 replies, searched with `rg` instead of `grep` in 10
of 10 and answered in Japanese in 19 of 20. Both always named the folder, the branch, the
date and the time in the output of the hook, and found the skill or the later tool that the
question asked for.

**Tasks.** Claude Code did the tasks that OpenCode did [above](#several-requests-at-once).
Alone, the change to `configparser.py` took 165, 175, 181 and 217 s, and 203, 371 and 373 s
with OpenCode. The task with two subagents took 364, 373 and 402 s, and 427 and 495 s with
OpenCode. Some of these runs used earlier versions of `serve`. Three tasks at the same time
were ready after 304, 351 and 698 s: the question about `configparser.py`, the new function
in `textwrap.py` and the Markdown table in `calendar.py`. The tests that Claude Code wrote
pass, and the answers are right.

**Effort.** Without a setting, Claude Code asks for the effort `high`. Muse reasons less with
`medium` and much less with `low`. In each row, four tasks ran at the same time, and those that
were not ready after 25 minutes were stopped. Tests that Claude Code did not see judged the
results:

| Four tasks | Effort | All ready after (s) | Written (tokens) | Hidden tests |
| --- | --- | ---: | ---: | --- |
| Two new functions, two bug fixes | `high` | 708 | 29,428 | all passed |
| | `medium` | 495 | 17,737 | all passed |
| | `low` | 457 | 11,591 | all passed |
| Four times the harder bug fix | `high` | 594 | 24,134 | 4 of 4 fixes |
| | `medium`, three runs | 403 | 13,152 | 8 of 12 fixes |
| | `low`, two runs | 307 | 8,060 | 8 of 8 fixes |
| Four modules from specifications | `high` | 2 of 4 in 1,500 | 106,578 | 181 of 181 cases, one module missing |
| | `medium` | 683 | 52,332 | 270 of 276 cases |
| | `low` | 410 | 29,623 | 274 of 276 cases |
| Four harder tasks | `high` | 2 of 4 in 1,500 | 84,998 | 465 of 465 cases, one module missing |
| | `medium` | 1,105 | 50,349 | 766 of 767 cases |
| | `low` | 516 | 31,024 | 766 of 767 cases |
| Two of these modules, twice each | `medium` | 3 of 4 in 1,500 | 85,775 | 766 of 770 cases |
| | `low` | 797 | 53,846 | 695 of 770 cases |

The modules are cron expressions, version ranges of npm, unified diffs and the rules of
`.gitignore`. The harder tasks are a matcher for regular expressions, the shortest path that
two patterns have in common, a function that was far too slow, and two faults of a
spreadsheet. The version ranges and the matcher ran again. With `high`, one reply reached the
limit of 32,000 tokens, and one session only tried out Git until it was stopped.

An earlier round used the build before the changes to edits below. The first group was ready
after 779 s with `high` and after 580 s with `medium`, and all tests passed. The third group
was ready after 1,353 and 778 s, with 273 and 276 of 276 cases.

Random inputs tell `medium` and `low` apart. Compared with npm, `medium` got 1,489 to 1,500 of
1,500 version ranges right in four runs, and `low` 1,457 to 1,491 in three. Compared with the
`re` module of Python, `medium` got 1,496 to 1,498 of 1,500 regular expressions right in three
runs, and `low` 1,143, 1,490 and 1,498. Codex also ranked the results of the first and the
third group without knowing the effort. For `high`, it got the modules of the earlier round.
The average ranks were 1.5 for `high`, 1.8 for `medium` and 2.4 for `low`, where 1 is the best.

So the README recommends `medium` as a compromise. Its weak point is the harder bug fix. Over
all rounds, it was complete in 10 of 14 tries with `medium`, in 6 of 6 with `high` and in 9 of
9 with `low`. Alone, the change to `configparser.py` took 93 to 115 s in five runs with
`medium`.

**Limits for results.** Claude Code can give Muse less to read, but the README does not
recommend it. With `BASH_MAX_OUTPUT_LENGTH=10000`, a test log of 18,000 characters went into a
file, and four bug fixes with `low` were ready after 245 instead of 296 and 318 s. But if a
command fails, this limit cuts off the end of its output, where the summary of the tests
stands. With at most 6,000 tokens for each read of a file, two groups of tasks were ready 10
and 14% sooner, but the harder bug fix stayed incomplete in both.

**Edits.** Two things made Muse read its own text again. Claude Code adds `replace_all: false`
to many edits when it sends them back, and `serve` now leaves such defaults out. The official
chat template adds a space to `<|`, `<image>` and `<video>` in texts, so that nobody can write
special tokens. `serve` now leaves the texts as they are and does not look for special tokens
in them. In later requests of these tasks, Muse read 31,760 of 214,588 tokens again before the
two changes and 2,845 of 148,210 after them. What was left came from words that Muse splits in
another way than the tokenizer. The server [keeps these now, too](#follow-up-questions).

The space also damaged files. Claude Code failed three times to change a line with `<video>`
and then wrote `< video controls>`. Three small changes to files with such texts took 57
requests before and 25 after the change. Five edits failed before and none after it.

**Waiting.** Claude Code stops waiting for a reply when nothing new has come for five minutes.
The comments that the server sends every five seconds add five more. It then asked once more
without a stream, and gave up for good after another five minutes. This can happen while
several sessions share the server, or when Muse has to read a full context at once, which
takes about ten minutes. With `CLAUDE_STREAM_IDLE_TIMEOUT_MS=1800000`, Claude Code waited for
a reply that came after 11 minutes.

**Long contexts.** Breeze and llama.cpp (build 13496) read the same recorded conversation,
which grew from 12,286 to 41,052 tokens. At 315 of 320 places, both gave the same token the
highest probability. The mean negative log-likelihood of the recorded text was 1.889 and 1.890.
With 40,960 positions, the attention for eight tokens reached 65 and 70% of the GPU's peak rate
in two runs, and matrix instructions alone reach about 70%. Reading the keys once for several
heads did not help and was up to 2.4 times slower.

**Beginning of a call.** Muse writes a header with the name of the tool, and then a text that
begins with the same name in a fixed form. It sometimes went on with the first parameter too
early: after `name="B`, or after `name="Bash` and a mark that starts the text anew. The server
could not read such a call and sent it as text, and Claude Code stopped in the middle of its
work. This happened in 11 of 48 replies to one recorded request and in 2 of 48 to another
one. llama.cpp gives the wrong tokens the same shares, so Breeze does not cause it. Now the
server writes this beginning itself. No call was broken in 48 replies to each of the two
requests, and none of the 104 calls in the sessions and tasks of this section.

**Later tools.** Claude Code loads some tools only when it needs them, among them all tools
of MCP servers. The definition then follows the text that is already in the cache. It added
156 tokens for a small tool of an MCP server and 518 for the tool that edits notebooks. After 2
of 14 recorded summaries, Muse searched for tools such as `Bash`, which it had already. The
server refused the result of the first search. Claude Code then gave up searching and sent the
definitions of all 145 tools. So Muse read 41,809 tokens, which took 200 s. Now the server
shows the definitions again. The same result needed 2,421 tokens and 11 s.

**Long sessions.** With `--context 65536` and the same number in the settings, Claude Code
summed up the conversation twice while it read four modules and took notes on them. It was
ready after 392 s, and the notes are right. The summaries took 43 and 46 s, and reading the
shorter conversations again 70 and 100 s. So 131,072 positions are better if there is memory
for them. The server then took 27 GB. With a [disk cache](#less-memory) and [weights straight
from the file](#weights-straight-from-the-file), it takes 21 GB now.

**After a summary.** When the context is nearly full, Claude Code sums up the conversation and
goes on with the summary. If this happens in the middle of its work, it sends its lists of
agents, skills and tools again behind the result of the last tool. The server only looked for
them in the first message, so Muse read them again. Now the server
[takes them from there, too](../design/serving.md#messages-api). On 2026-12-29, both versions
got three requests of a recorded session with the extensions from above. Each version began
with an empty cache:

| Request | Prompt (tokens) | Processed (tokens) | First words (s) |
| --- | ---: | ---: | ---: |
| First one | 18,244 | 18,244 → 18,244 | 77.9 → 78.7 |
| After the first summary | 30,543 | 20,431 → 13,775 | 91.9 → 62.8 |
| After the second summary | 28,060 | 16,668 → 11,228 | 74.4 → 51.2 |

The rest is new: the summary, the last result, the state of Git and the output of hooks. After
`/compact` between two questions, the lists come with the summary, and the server used them
already.

**Shorter summaries.** A `PreCompact` hook can add words to the request for a summary. We asked
for at most 900 words without code. Two summaries of a long session had taken 152 and 154 s,
and six with these words took 49 to 81 s. But Muse then read more files again. To compare, we
went back to the same point of a session four times and let Claude Code go on with the same
two tasks:

| | With these words | Without them |
| --- | ---: | ---: |
| Summary (s) | 54 and 70 | 75 and 101 |
| Processed after it (tokens) | 73,587 and 92,726 | 46,999 and 59,063 |
| Further summaries | 1 and 1 | 0 and 0 |

So the README does not suggest such words.

**Small requests.** Claude Code also asks for a title of the terminal and, about every 30 s,
for a few words on what a subagent is doing. In a recorded session, this took 20 s. The
settings in the README turn it off.

**Twelve tasks.** We gave the same twelve requests to three sessions: explain, change, test and
review the code of `breeze serve`. The last two sessions used the words for shorter summaries.
We waited for 45, 50 and 59 minutes in all, not counting our own pauses. Reading took 31 to 43%
of this, reasoning 22 to 23%, commands such as tests 11 to 17%, and summaries 5 to 11%. Most of
the difference comes from reading. Muse chose other files each time and read between 150,000
and 246,000 tokens. In the second session, 42,000 of 238,000 came from the refused search
above. All three left code that passed our checks and tests, apart from one test that needs a
shorter path of the folder.

**Stopping.** After Esc in the middle of a reply, the next question used 13,440 tokens of the
cache, and its first words came after 0.4 s.

**Not working.** The web search runs on the servers of the original service, and Claude Code
said that it does not work. In the auto mode for permissions, which is the default on the
screen, the original service checks actions before they run. Without this check, Claude Code
stopped at the first one with a notice. With the settings in the README, it asks for
permission instead and then goes on. Without the [file for pictures](#pictures), Muse is told
that a picture was left out. Claude Code then examined one with programs of its own and
described it correctly.

### Codex

`serve` also answers the [Responses API](../design/serving.md#responses-api), so Codex can
use Muse, too. Version 0.179.0 worked with the settings
[in the README](../../README.md#codex) on 2026-12-28, on AC power and next to other programs.
For the measurements, it ran in a sandbox and did not ask before commands.

**First words.** Codex sends about 8,200 tokens of instructions and tools with `codex exec`,
10,500 on the screen with its usual permissions, and more with extensions. Sessions on the screen
with a short question, one after the other:

| Session | Processed (tokens) | First words (s) | With extensions: processed | First words (s) |
| --- | ---: | ---: | ---: | ---: |
| First one | 10,549 | 43.3 | 33,813 | 151.0 |
| Same folder | 53 | 0.6 | 21 | 0.5 |
| Another folder | 501 | 2.5 | 469 | 2.6 |
| Same folder, after a restart of the server | 53 | 1.5 | 21 | 1.7 |
| New folder, after a restart | 501 | 2.5 | 469 | 2.6 |

The extensions are made up: 120 skills, three MCP servers with 40 tools each, an `AGENTS.md` of
11,000 characters for all projects and one of 2,000 for this project. Before the server
[changed the order](../design/serving.md#responses-api) of these texts, another folder took 10.4 s
and the same one 11.9 s after a restart, even without the rules for this project. The first
folder takes 0.7 GiB on the disk without extensions and 2.3 GiB with them, and each further one
36 MiB. A new version of `serve` does not use what an earlier one left there, so its first
session takes as long as the very first one.

**Rules.** Rules in another place might count less. So the versions before and after this change
gave 100 answers each to five questions behind the same recorded beginning with extensions. Five
rules stood among the others in `AGENTS.md`: the language, the last line of an answer, the command
for the tests, `rg` for searches and no commit to `main`. Before the change, 96 answers followed
them, and after it all 100. Both versions always named the folder, the date, the command for the
tests and a skill when a question asked for them.

**Tasks.** Codex did the tasks that [Claude Code](#claude-code) did, both with the effort
`medium`. Alone, the change to `configparser.py` took 82 s, and 93 to 115 s with Claude Code.
The new function in `textwrap.py` took 79 s. The task with two subagents took 225 s. In each
row of this table, four tasks ran at the same time:

| Four tasks | Program | All ready after (s) | Written (tokens) | Hidden tests |
| --- | --- | ---: | ---: | --- |
| Two new functions, two bug fixes | Codex | 473 | 14,641 | all passed |
| | Claude Code | 495 | 17,737 | all passed |
| Four times the harder bug fix | Codex | 367 | 11,859 | 4 of 4 fixes |
| | Claude Code, three runs | 403 | 13,152 | 8 of 12 fixes |
| Four modules from specifications | Codex | 761 | 54,409 | 274 of 276 cases |
| | Claude Code | 683 | 52,332 | 270 of 276 cases |

These runs of Codex used the version before the new order of the instructions. With the new
one, the first row took 461 s, and all tests passed again.

Muse changed files with `apply_patch` in a shell command 23 times, and no patch failed. Codex
sent all 345 items of the replies back as they were. After the first request of a session, Muse
read a median of 36 tokens again. In three of 171 requests, it read 1,771 to 3,285 tokens of
its own text again, probably because it had split a word in another way than the tokenizer.
Newer versions [read neither again](#follow-up-questions).

**Summaries.** Codex asks for a summary when a conversation fills 90% of the context. Its usual
way leaves out the tools, so the prompt begins in another way, and Muse reads everything again.
With `remote_compaction = "v2"`, Codex adds the request for a summary at the end instead. Both
ways, one session each, with a context of 40,000 tokens in the settings while Codex read four
modules and wrote an overview:

| `remote_compaction` | Read for the summary (tokens) | First words (s) | Summary ready (s) | Session (s) |
| --- | ---: | ---: | ---: | ---: |
| not set | 29,090 | 137 | 183 | 438 |
| `"v2"` | 2,566 | 13 | 62 | 373 |

With the settings in the README, Codex read four large modules, 12,974 lines in all. At 107,532
tokens it asked for a summary. Muse read 140 new tokens for it, and the summary was ready after
42 s. The next command read on where the last one had ended, and the session was ready after
791 s. The same conversation in the usual form took 598 s for the summary alone.

**No room for a summary.** Codex counts the tokens of the last reply and estimates what the
commands have printed since then, up to about 10,000 characters for each command. It takes four
characters for a token, but a list of numbers can have 2.7 times as many tokens. So the request
for a summary may not fit into the context of the server. In its usual way, Codex leaves out the
oldest items until the rest fits. But with `"v2"`, it sent the same request again with each new
question and could not go on. Now the server leaves out the newest results until 4,096 tokens are
free. The 20 summaries that we have measured had 326 to 2,607 tokens.

On 2027-01-02, we tried this with Codex 0.179.0, a context of 16,384 tokens and three questions in
each session. A script wrote the replies, and Muse the summaries:

| What did not fit | Before | After |
| --- | --- | --- |
| The summary after three lists of 1,240 numbers | No answer, always the same error | Summary after 15 s, three answers |
| The end of a summary, after 286 tokens | One answer, then the same error twice | Three answers |
| A question after two such lists | No answer, also after `/compact` | `/compact` took 37 s, then two answers |

In the last session, Codex took the lists for shorter than they were and sent them without a
summary. After an error for such a request, it only asks for one with `/compact`.

In four sessions with 24,576 tokens, Muse went on by itself. It had to print four files with
1,240 random numbers each and write down the largest number of each. The server left out two of
the four outputs. Muse noticed it each time, and all 16 numbers were right.

The settings in the README leave room for about seven long outputs at once, or for two lists of
numbers. Muse called three tools at once at most in 375 steps, and what they printed had up to
6,057 tokens. Right after Muse had read a conversation of 107,513 tokens, a summary took 47 s.
Behind four more lists of numbers, the server left out one of them. Muse read the others, 15,456
tokens, in 131 s, and the summary was ready after 164 s.

The server begins these summaries as a text to the user. So Muse neither reasons nor calls a
tool, which would end the session with an error. Four such summaries named the same files,
commands and open points as those with reasoning.

**Instructions of tool servers.** Codex sends them as the description of a group of tools, and
Muse has no such groups. The server puts them before the description of the first tool. A server
for notes demanded that Muse reads the note `rules` before all others. Muse did so in 5 of 5
replies, and in 0 of 5 without this text.

**Going on.** After Esc in the middle of the reasoning, the next question used the cache for all
but 89 tokens. `codex resume` read 56 of 14,328 tokens again. A `/compact` by hand was ready after
7 s, and Muse still knew a word that it had to remember. `codex review` found the fault that was
put into `textwrap.py`, with the right reason, after 58 s.

**Not working.** The web search runs on the servers of the original service. Codex asks for the
title of a conversation with a JSON schema, which the server refuses, and then shows the question
instead. It does not know the model and warns about that, and it only shows the reasoning with
`show_raw_agent_reasoning = true`.

### Pictures

The encoder for pictures comes in [a file of its
own](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF). It is a vision transformer with
50 layers and an adapter to the embeddings of Muse. The [design](../design/serving.md#pictures)
says how `serve` treats pictures. These measurements are from 2026-12-30 and 2027-01-01, on AC
power and next to other programs, with a temperature of 0 and the effort `low`.

**Questions.** Six of these pictures were drawn for the test, so the right answers are known. The
seventh is a photo of a newspaper. Breeze answered all questions correctly, and so did llama.cpp
(2bbde6c) with the same files, the same draft model and the same limit of 2,048 tokens for a
picture:

| Question | Pixels | Prompt (tokens) | First word (s) | Whole reply (s) | llama.cpp: first word (s) | Whole reply (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| What a photo of a newspaper shows | 640 × 488 | 535 | 2.8 | 6.2 | 3.8 | 9.1 |
| Shapes and their colors | 300 × 200 | 238 | 0.8 | 1.6 | 1.1 | 2.4 |
| The values of a chart with six bars | 1,200 × 800 | 1,346 | 7.0 | 8.4 | 8.3 | 11.8 |
| Five facts from a dialog in Japanese | 1,100 × 620 | 1,036 | 5.2 | 7.0 | 6.3 | 8.9 |
| The bug in an editor with a terminal | 2,000 × 1,250 | 2,170 | 12.3 | 14.1 | 15.4 | 19.5 |
| The text of that terminal | 2,000 × 1,250 | 2,163 | 3.9 | 8.6 | 0.4 | 5.5 |
| The files in the side bar, as JPEG | 2,000 × 1,250 | 2,155 | 12.6 | 14.5 | 14.7 | 17.2 |
| Ten rows from the middle of a long list | 900 × 3,000 | 2,132 | 12.2 | 14.5 | 14.8 | 18.2 |

The replies took 75 s in all, and with llama.cpp 93 s, or 142 s without its draft model. The sixth
question began a new conversation about the picture of the fifth. llama.cpp had all of the picture
in its cache. Breeze had most of it, but ran the encoder again for the rest.

**Encoder.** Loading took 0.4 s. Pictures of 77, 374, 1,000 and 1,995 tokens took 0.13, 0.52, 1.40
and 3.08 s. The embeddings of the first three had mean cosine similarities of 0.9988, 0.9998 and
0.9977 with those of llama.cpp on Metal. The CPU and Metal backends of llama.cpp differ a little
more from each other, with 0.9967 for the first and 0.9951 for the third.

**Small text.** Muse copied four blocks of 12 lines from each of four full screens of 2,000 × 1,250
pixels with code in letters of 13 to 18 pixels. Breeze shrinks such a picture to the limit of
tokens, so the limit decides how much Muse can read:

| Tokens for a picture, at most | Right lines of 192 | First word about a screen (s) |
| ---: | ---: | ---: |
| 1,024 | 127 | 6.4 |
| 1,536 | 166 | 9.4 |
| 2,048 | 190 | 12.1 |
| 4,096 | 192 | 19.6 |

The limit of 2,048 is a compromise, because every 500 tokens take about three seconds. Two lines
were not right with it: Muse wrote `template` instead of `temple`, and 9323 instead of 9232. With
1,536 it misread 14 lines, and 12 others were missing, because it reasoned about one block until
the reply was full. llama.cpp with that limit had the same number of right lines in each of the 16
blocks.

**Conversations.** The first answer about a screen began after 12.1 s and the next one in this
conversation after 0.2 s. Right after the start of the server, the first answer took 13 to 14 s. A
second picture of the same size took 11.8 s, and another question about the first one 0.2 s. With
`--disk-cache` and after a restart of the server, the same question took 4.3 s, because the encoder
ran again for the end of the second picture. Every request repeats all pictures of its
conversation, and reading them again took 2 to 8 ms for each.

**Agents.** Claude Code 2.1.358 and Codex 0.179.0 got tasks with pictures and the settings of the
README. In one task, a customer had sent a screenshot of a dialog in Japanese. Both agents named the
line of the program that raised this error, and said in Japanese what the customer has to change.
Claude Code also fixed a bug that a screenshot of a failed test showed, in 27 s. To copy 12 lines of
small text from a screenshot, it cut them out and enlarged them by itself, and all were exactly
right after 110 s. Codex opened a picture with its tool `view_image` and answered a question about
it correctly after 12 s. The next requests of a conversation did not need the encoder again. They
began after 0.3 to 0.7 s if they had little new text.

**Texts.** The encoder changes nothing for requests without pictures. A prompt of 5,031 tokens
took 20.1 s twice, compared to 20.9 and 20.1 s with the version before. The reply had the same
text and came at 53 to 54 tokens/s with both.

**Memory.** The encoder keeps its weights in 1.5 GiB of memory, as much as its file has. With it
and `--context 131072`, the server took 21.5 GiB when it was ready on 2027-01-01, and at most 22.6
GiB while it read 16 large pictures. [Without it](#weights-straight-from-the-file), these were 19.6
and 19.8 GiB.

## Historical measurements and limits

- The portable model core, `run` and `bench` only read text. [Pictures](#pictures) need
  `serve` on Metal. Video is not implemented.
- The BF16 safetensors path materializes weights as f32 and cannot fit a
  production Muse checkpoint in 48 GiB. Two quantized paths fit and were run on
  the M3 Max with `breeze bench --prompt-len 2 --gen-len 1 --runs 1
  --context 64 --json` (CPU reference, f32 activations, 1 committed token):
  - Meta packed INT4 `Muse-Glimmer-1.5-30B-INT4` (~16 GB): 56.72 s wall,
    13.9 GB RSS.
  - Unsloth `UD-Q4_K_XL` GGUF
    (`/Users/hirokazumiyaji/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL`): 104.29 s
    wall, 15.9 GB RSS.
- The earlier affine4 Metal path was measured on the same M3 Max with the Unsloth
  `UD-Q4_K_XL` GGUF (`BREEZE_MUSE_BACKEND=metal breeze bench --prompt-len 2
  --gen-len 1 --runs 1 --context 64 --json`). The resident-weight path keeps
  packed affine4 rows in Metal buffers and reuses them across tokens:
  - resident weights, cold conversion cache: 88.46 s total, ~11.25 s prefill,
    30.6 GB peak RSS;
  - full GPU-resident forward, warm affine4 cache (bench `prompt-len 2
    gen-len 2`, context 64, 5 repetitions): prefill median **8.258 tok/s**
    (range 7.52–11.33; one-pass single submission), decode median
    **8.196 tok/s** (range 6.755–9.178).
  - earlier streaming path, 81.57 s total, 24.17 s prefill, 31.6 GB peak RSS.
  These measurements predate the GGUF layout corrections. They cannot
  establish equivalent output quality or qualify a release.
- A quick same-artifact reference on the M3 Max with llama.cpp's Metal backend
  (`llama-bench -m ...UD-Q4_K_XL.gguf -p 2 -n 1 -r 1 -ngl 99`) reported
  pp2 7.30 t/s and tg1 5.19 t/s, versus Breeze's CPU reference pp2
  ~0.020 t/s (97.8 s for the 2-token prefill). This is not a controlled
  comparison (different backends and protocol), but it quantifies the Metal
  kernel gap.
- Activations remain F32. Quality parity with the trained INT8 activation
  setup still needs evaluation.
  The text model in a GGUF file can only have F32, BF16 and Q4_K tensors, and no other
  k-quants such as Q6_K/Q5_K/Q8_0.
