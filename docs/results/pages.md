# Paged QSA state and Q8 experiment evidence

## Page pool and paged QSA

- `breeze-core::pages` defines `PagePool::{reserve, pin, unpin, retire, retain}`,
  `PageId`, `KvEncoding::{Bf16, Q8}` and checked payload accounting. Pages span
  16 positions; handles carry `(slot, generation)` so stale handles fail after
  slot reuse. Pins keep retired pages unreusable until the fence completes;
  owner references, double release, partial/duplicate writes and position
  wraparound are checked. `PageError` distinguishes stale, retired, out-of-pages,
  write and overflow failures.
- `crates/breeze-core/tests/pages.rs` (6 tests) covers the acceptance stale-pin
  case, delayed fences, shared-owner release, partial writes and wraparound,
  randomized allocation histories compared with an independent reference live
  set, pool configuration/reset, and payload size arithmetic. The suite failed
  first before `pages` was implemented.
- `breeze-models::qwen4::qsa` adds explicit paged KV state
  (`QsaState::enable_paged`/`new_paged`) with 16-position pages allocated by
  slot and generation. Paged BF16 attention matches contiguous BF16 outputs and
  direct paged key/value reads across page boundaries, chunked prefill and
  state serialization/restore. Restoring a snapshot copies the partial last
  page into fresh private pages on divergence; a divergence test feeds different
  suffixes to the base and restored branches and checks both against replays
  from zero. The compressed indexer keys and tail stay in their separate
  contiguous index state.
- The paged WGSL entry point `qsa_attention_paged` supports direct paged BF16
  and Q8 reads from slot tables and raw page bytes. The existing contiguous
  entry point is unchanged. Metal pipeline construction validates both entry
  points, including rejection paths for missing slots, out-of-range page bytes,
  non-finite BF16 values, nonzero codes with zero scale and code -128. Direct
  GPU execution parity against CPU paged reads is explicitly **blocked** (no
  paged GPU dispatch harness in this baseline); hardware measurements remain
  blocked as well.

## Q8 group experiment and memory measurement

Q8 is explicit opt-in (`KvEncoding::Q8`) and stores groups of 32 consecutive
channels (the final group is partial when a shape has fewer than 32 channels in
a group) with `scale = f16(max(abs(x))/127)`, signed round-to-nearest-even codes
in `[-127, 127]`, zero scale and zero codes for all-zero groups, and rejection
of zero scale with nonzero codes, code -128, or non-finite/non-positive scales.
For a nonzero group the encoder rounds `max/127` to f16 and then increments the
f16 scale until `scale * 127 >= max` (including subnormal scales), so codes do
not saturate and decoded values stay within half a scale step. Unit tests in
`qsa.rs` cover two groups, round-to-even, subnormal boundary maxima (1.128e-5,
1e-4, 5e-4) with half-step error, tiny valid values, zero-scale/code
validation, code -128 rejection and scale failure cases; paged Q8 tests cover
explicit opt-in, bounded direct-read error versus paged BF16, state round-trip
and zero-weight groups.

At 10 layers, 2 KV heads, head dimension 256 and 4096 tokens:

| Encoding | Bytes per position (K+V) | Payload at 4096 tokens | Bytes per token |
| --- | ---: | ---: | ---: |
| BF16 | 2,048 | 83,886,080 (80 MiB) | 20,480 |
| Q8 | 1,088 = 32 groups × (2-byte scale + 32 code bytes) | 44,564,480 (42.5 MiB) | 10,880 |

The Q8 per-position payload is 32 groups × 34 bytes = 1,088 bytes; payload
figures exclude page headers, page tables, pins/fences, staging buffers and
index state. Exact payload arithmetic is asserted in
`crates/breeze-core/tests/pages.rs`.

### Overhead reported separately

Component sizes are asserted in tests (`PagePool::metadata_bytes` = 20,509
bytes, `PagePool::page_table_entry_bytes` = 24 bytes, and the QSA staging/page
data/index accessors are asserted in `qsa` paged tests). For the same example
shape (10 layers, 2 KV heads, head_dim 256, indexer_dim 128, max_positions
4096), per-layer and total overhead are:

| Component (per layer) | BF16 | Q8 |
| --- | ---: | ---: |
| `PagePool` metadata (fixed MAX_PAGES=1024 arrays + scalars) | 20,509 | 20,509 |
| Page table (`256 × Option<PageId>`, 24 bytes each) | 6,144 | 6,144 |
| Staged position bytes + pending f32 decode values | 2,048 + 4,096 = 6,144 | 1,088 + 4,096 = 5,184 |
| Indexer compressed keys (1024 groups × 128 × u16) + tail/saved-tail (4 × 128 × u16 each) | 264,192 | 264,192 |
| **Overhead per layer** | **296,989** | **296,029** |
| **Overhead × 10 layers** | **2,969,890** | **2,960,290** |
| KV payload × 10 layers | 83,886,080 | 44,564,480 |
| **Payload + overhead × 10 layers** | **86,855,970 (82.8 MiB)** | **47,524,770 (45.3 MiB)** |

The index state stays outside KV pages as required. Page metadata is bounded
per slot; this table is a production-shape accounting example because the full
Qwen4 checkpoint/config is unavailable, and the fixture-shape component values
are the ones directly asserted in tests. Pins/fences and staging copies are
counted in the staging row; page data allocation is rounded to whole 16-position
pages (exactly 256 pages at 4096 tokens). Actual task-quality gating for Q8 is
blocked on the missing full checkpoint/oracle; Q8 remains explicit opt-in with
no quality or performance claim. Direct GPU paged-attention execution parity is
also blocked; only pipeline construction/validation is tested.

## Checks

- `cargo test -p breeze-core --test pages` (6)
- `cargo test -p breeze-models --test qsa` (14 tests, including 4 paged)
- `cargo test -p breeze-models --lib q8_groups` (Q8 group unit test)
- Metal pipeline construction test via `cargo test -p breeze-metal --lib` (validates
  both contiguous and paged WGSL entry points)
- Full workspace fmt/clippy/tests both modes, bare-metal, Linux metal check,
  policy and Python suites.
