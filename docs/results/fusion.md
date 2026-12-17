# Kernel fusion profiling and selection evidence

## Selection policy

`breeze-metal::pipeline` exposes `DeviceCaps`, `Shape`, `Policy`, `PipelineId`
and `select_pipeline(&DeviceCaps, &Shape, &Policy) -> Result<PipelineId>`.
Selection is conservative and opt-in:

- `Policy::reference()` and any unsupported or invalid trial retains
  `PipelineId::Reference`.
- Isolated trials (`trial_norm_projection`, `trial_gated_injection`,
  `trial_gdn_update`) select only when the required workgroup size, threadgroup
  storage, storage-binding byte budget (computed from the exact shader indexing,
  including squared injection weights and stream×hidden×lowrank up/down
  matrices) and shape constraints are supported by the supplied device
  capabilities. Tails are accepted (arbitrary positive columns, hidden sizes and
  key/value dimensions); the GDN trial requires `value_heads % key_heads == 0`
  and at least 8 bytes of workgroup storage.
- `trial_combined()` requires all three fused variants to be supported, otherwise
  it falls back to the reference pipeline.
- Invalid caps/shape or multiple isolated trials are errors; no silent clamp.
- A tiled subgroup multi-row variant is **not implemented**; the policy exposes
  no tiled mode, and subgroup/f16 capability fields are recorded only as future
  inputs. The workgroup-reduction versus tiled-subgroup comparison is therefore
  blocked, not claimed.

## Fused shader entry points

- `dequant_gemv.wgsl::gemv_bf16_norm` fuses RMSNorm (BF16-rounded normalized
  values with learned norm offsets) into the BF16 projection GEMV. It uses one
  64-lane workgroup per output row and a 64-float (256-byte) reduction scratch.
  The kernel has no batch dimension: tests exercise tail columns and multiple
  token vectors as separate per-token dispatches. Tiled subgroup multi-row work
  is not implemented and is recorded as blocked.
- `streams.wgsl::streams_mix` remains the fused stream-mixing kernel with gated
  injection, while `streams_gated_injection` is the isolated injection trial.
  Workgroup storage is the existing `inv_rms` (8 floats, 32 bytes) and
  `activated` (256 floats, 1,024 bytes): 1,056 bytes total. Four-stream gains,
  tails and small/large batches are covered.
- `gdn_state.wgsl::gdn_state_update_fused` shares the per-head decay and beta
  preparation across the workgroup through 8 bytes of workgroup storage
  (`shared_decay`/`shared_beta`) and preserves the recurrence update equations
  and BF16 output rounding.

The Metal pipeline constructors create all fused entry points alongside the
reference kernels, so device startup validates their WGSL compilation.

## Differential evidence

`crates/breeze-metal/tests/fusion.rs` (6 tests) covers:

- fail-first: the test importing `pipeline`/`select_pipeline` failed before the
  module existed;
- selection fallback for missing threadgroup storage (norm and 7-byte GDN),
  unsupported GDN divisibility, oversized injection bindings and combined
  fallback, plus error cases;
- CPU differential norm/projection with tail columns (63/64/65) and multiple
  token vectors (single-token dispatches), exact parity and identical greedy IDs;
- CPU differential gated injection over four streams (plus two-stream tail
  cases) with multi-token `tokens > 1` inputs, exact parity and greedy IDs;
- CPU differential GDN recurrence for tails and multi-token updates, exact
  output and state parity and greedy IDs;
- Metal device startup validating both reference and fused shader entry points.

**GPU execution parity is not verified.** The differential checks compare two
Rust implementations of the fused/unfused equations; they do not dispatch the
fused WGSL entry points, and the reference-vs-fused GPU read-back comparison and
greedy-ID check are blocked. The tests therefore cannot catch wrong indexing,
rounding or barrier behavior inside the shader beyond WGSL compilation.

## Blocked measurements and selection decision

The request requires isolated and combined latency, energy and quality on both
target Macs, plus memory traffic, occupancy, threadgroup bytes and waits from
GPU counters, GPU parity and tiled subgroup operations. Those are **blocked**:
full Qwen4-35B-A3B weights, paired power-meter runs, a second target Mac, the
GPU counter workflow and a tiled subgroup kernel are not available in this
environment. No fused variant is therefore claimed as a winner and no
energy-per-joule claim is made. The default policy keeps the reference pipeline;
fused trials must be explicitly enabled and qualified by measurements before
becoming defaults. Threadgroup storage is recorded above; actual GPU parity,
waits, occupancy and hardware energy/latency remain blocked.

## Checks

- `cargo test -p breeze-metal --test fusion` (6)
- `cargo test --workspace --locked` and `--all-features`
- `cargo clippy --workspace --all-targets --all-features --locked --no-deps -- -D warnings`
- bare-metal, Linux metal check, policy and Python regression suites
