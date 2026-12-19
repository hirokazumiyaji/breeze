# Breeze Implementation Plan

**Goal** Ship a local text inference engine that completes the same work faster than both comparison engines, preserves reference quality and stays inside the target memory budgets. Energy measurement is an optional diagnostic and is not required for qualification.

**Architecture** One Rust worker interprets pure state transitions and owns Metal resources. Four crates separate formats and policy, GPU execution, model behavior and the CLI/server. An independent oracle, a finite Quint model and property tests check different failure modes.

**Tech stack** Rust 2024, portable `no_std` libraries, a safe Metal backend, Quint and offline Python evaluation.

**Spec** [Breeze design](breeze_rust_metal.md) · [Quint specification](specs/session.qnt) · [Evaluation rules](design/evaluation.md) · GitHub roadmap [#1](https://github.com/hirokazumiyaji/breeze/issues/1)

## Global constraints

- Follow the [Rust policy](design/rust.md) in every task. Forbid unsafe code and cloning. Keep both portable libraries free of third-party runtime dependencies. Each new host dependency requires a feature and cost review.

- Deliver one `breeze` executable. Keep host-only tests independent of Metal and production model downloads.
- Select EcoStream at 18 GiB on the 32 GiB M2 Pro and BalancedFast at 28 GiB on the 48 GiB M3 Max. Respect the 20 and 32 GiB absolute maxima.
- Preserve source precision and serial greedy semantics by default. Compare both systems on the same workload and record all failed or blocked cells.
- Keep decisions pure and typed. Retain resource ownership until completion. Change the executable model and replay tests together when changing a modeled rule.
- Run at least 256 property cases on pull requests and 4096 in scheduled checks. Save minimized failures and replay them before random cases.
- Write documentation, diagnostics, issue updates and measurement reports in English.

## Review Focus

- B02 and B19 must prevent a late device completion from freeing a page already leased to another request.
- B04 and B08 must reject a corrupt shard or interrupted conversion before exposing a usable artifact.
- B05 and B25 must preserve literal protocol markers in user text and leading zeros in string arguments.
- B22 through B24 must preserve recurrent and grammar state after prefix divergence and draft rejection.
- B27 and B29 must reject a win assembled from different configurations or an unavailable baseline.

---

## How to execute the plan

Start with B01. After the workspace exists B02, B03 and B07 can proceed independently. After B09, split the four model blocks B10–B13 across contributors. B14 joins those blocks. B16 establishes the measurement baseline. Keep baseline failures visible while iterating on memory and speed. The last issue consolidates evidence. Each issue's direct dependencies are authoritative. A phase groups related work and does not create extra prerequisites.

All paths are relative to the repository root. Braces group siblings, for example `src/{a,b}.rs` means `src/a.rs` and `src/b.rs`. Create missing files, register modules and update the owning manifest and lockfile in the same task. The assertions below specify behavior using local fixture helpers that the task creates. They are test sketches. The interfaces and numerical rules are defined in the linked design. Run the focused check with a compiling test harness first, then implement the missing behavior.

Before each Rust handoff run `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --all-features --locked --no-deps -- -D warnings` and `cargo test --workspace --locked` on the supported host. Run the bare-metal and source checks from the Rust policy. Validate Apple-only tests on a Metal Mac and record which tests ran. For reference or measurement changes run the relevant Python discovery command from the root. Record the toolchain and fixture digest with results. A skip remains visible as missing hardware evidence. Never promote a profile based on a synthetic test.

## Work queue

### Phase 1 · Reference and baseline

- [#2](https://github.com/hirokazumiyaji/breeze/issues/2) [B01 · Bootstrap the Rust workspace and portable checks](#b01)
- [#3](https://github.com/hirokazumiyaji/breeze/issues/3) [B02 · Refine the Quint session model into pure Rust transitions](#b02)
- [#4](https://github.com/hirokazumiyaji/breeze/issues/4) [B03 · Freeze the Qwen4 oracle and quality corpus](#b03)
- [#5](https://github.com/hirokazumiyaji/breeze/issues/5) [B04 · Validate and stream sharded Qwen4 checkpoints](#b04)
- [#6](https://github.com/hirokazumiyaji/breeze/issues/6) [B05 · Preserve Qwen4 text and chat token identity](#b05)
- [#7](https://github.com/hirokazumiyaji/breeze/issues/7) [B06 · Enforce profile budgets before allocating memory](#b06)
- [#8](https://github.com/hirokazumiyaji/breeze/issues/8) [B07 · Validate safe Metal dispatch and fenced buffer ownership](#b07)
- [#9](https://github.com/hirokazumiyaji/breeze/issues/9) [B08 · Define the affine Q4 format and streaming converter](#b08)
- [#10](https://github.com/hirokazumiyaji/breeze/issues/10) [B09 · Stream BF16 and Q4 matrix products through Metal](#b09)
- [#11](https://github.com/hirokazumiyaji/breeze/issues/11) [B10 · Implement exact PLE hashing and bounded row gathering](#b10)
- [#12](https://github.com/hirokazumiyaji/breeze/issues/12) [B11 · Implement recurrent GDN with chunk-stable state](#b11)
- [#13](https://github.com/hirokazumiyaji/breeze/issues/13) [B12 · Implement causal indexed QSA and the BF16 KV baseline](#b12)
- [#14](https://github.com/hirokazumiyaji/breeze/issues/14) [B13 · Implement gated residual streams and exact MoE routing](#b13)
- [#15](https://github.com/hirokazumiyaji/breeze/issues/15) [B14 · Deliver serial greedy text generation and interactive run](#b14)
- [#16](https://github.com/hirokazumiyaji/breeze/issues/16) [B15 · Add benchmark events and a calibrated energy integrator](#b15)
- [#17](https://github.com/hirokazumiyaji/breeze/issues/17) [B16 · Establish full-model quality and hardware baselines](#b16)

### Phase 2 · Memory and kernels

- [#18](https://github.com/hirokazumiyaji/breeze/issues/18) [B17 · Evaluate mixed precision without silent quality loss](#b17)
- [#19](https://github.com/hirokazumiyaji/breeze/issues/19) [B18 · Plan a reusable Metal scratch arena](#b18)
- [#20](https://github.com/hirokazumiyaji/breeze/issues/20) [B19 · Page QSA state and isolate the Q8 KV experiment](#b19)
- [#21](https://github.com/hirokazumiyaji/breeze/issues/21) [B20 · Profile kernel fusion and tune for useful work per joule](#b20)
- [#22](https://github.com/hirokazumiyaji/breeze/issues/22) [B21 · Reclaim idle memory and test developer workloads](#b21)

### Phase 3 · Reuse and speculation

- [#23](https://github.com/hirokazumiyaji/breeze/issues/23) [B22 · Share full hybrid prefix checkpoints in a radix tree](#b22)
- [#24](https://github.com/hirokazumiyaji/breeze/issues/24) [B23 · Verify native MTP proposals with exact target rollback](#b23)

### Phase 4 · Agent integration and qualification

- [#25](https://github.com/hirokazumiyaji/breeze/issues/25) [B24 · Constrain JSON and advance forced spans safely](#b24)
- [#26](https://github.com/hirokazumiyaji/breeze/issues/26) [B25 · Map constrained Qwen tool calls to typed agent turns](#b25)
- [#27](https://github.com/hirokazumiyaji/breeze/issues/27) [B26 · Serve local chat over loopback HTTP and Unix sockets](#b26)
- [#28](https://github.com/hirokazumiyaji/breeze/issues/28) [B27 · Compare paired jobs against Ollama and llama.cpp](#b27)
- [#29](https://github.com/hirokazumiyaji/breeze/issues/29) [B28 · Exercise a real coding agent and deterministic tool jobs](#b28)
- [#30](https://github.com/hirokazumiyaji/breeze/issues/30) [B29 · Decide release eligibility on both target Macs](#b29)


## B01

**[#2](https://github.com/hirokazumiyaji/breeze/issues/2) · Bootstrap the Rust workspace and portable checks** · [Design](design/rust.md)

**Depends on** None

**Files** `Cargo.toml`, `Cargo.lock`, `clippy.toml`, `tools/check-rust-policy.sh`, `crates/{breeze-core,breeze-metal,breeze-models,breeze-cli}/Cargo.toml`, `crates/{breeze-core,breeze-metal,breeze-models}/src/lib.rs`, `crates/breeze-cli/src/main.rs`, `.github/workflows/ci.yml`, `README.md`

**Test** `crates/breeze-cli/tests/version.rs`

**Consumes** Rust stable, Clippy, the bare-metal target and the Rust policy

**Produces** `breeze --version and the four-member dependency graph`

### Acceptance example

```rust
assert!(stdout.starts_with("breeze "));
```

### Work and verification

- [ ] Create minimal manifests first. Add a process test for version, help and an unknown command returning 2. Check package edges with cargo metadata. Add negative fixtures for unsafe code, Clone derives and calls, cloned adapters and forbidden dependencies.
- [ ] Run `cargo test -p breeze-cli --test version` and confirm the new assertion fails for the missing behavior.
- [ ] Use edition 2024, resolver 3, one binary and only workspace dependencies. Set workspace lints to forbid unsafe_code, disallowed_methods and disallowed_types in every member. Add the source check for Clone declarations and aliases. Keep breeze-core allocator-free and breeze-models limited to alloc and core logic. Both libraries use `#![no_std]`.
- [ ] Run `cargo test -p breeze-cli --test version` again. Require a passing suite with the new cases executed.
- [ ] Require `cargo check --locked --lib --no-default-features --target thumbv7em-none-eabi -p breeze-core -p breeze-models`, all-feature Clippy, the negative fixtures and host tests on Linux and macOS. Verify a clean checkout prints the package version and requires no model download.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Bootstrap the Rust workspace and portable checks`.

## B02

**[#3](https://github.com/hirokazumiyaji/breeze/issues/3) · Refine the Quint session model into pure Rust transitions** · [Design](design/correctness.md)

**Depends on** [B01](#b01)

**Files** `docs/specs/session.qnt`, `crates/breeze-core/src/session.rs`, `crates/breeze-core/src/lib.rs`, `tools/check-spec.sh`, `.github/workflows/ci.yml`

**Test** `crates/breeze-core/tests/session.rs`

**Consumes** Quint session.init, session.step and session.safe

**Produces** `decide(&Session, Command) -> Result<Transition, DomainError>`

### Acceptance example

```rust
assert_eq!(replay(&[Cold, Submit(0), Complete]).output, [1]);
```

### Work and verification

- [ ] Export 64 ITF traces and compare the Rust projection at every state. Assert all transition labels appear. Try stale completion, premature release, double cancellation and invalid admission.
- [ ] Run `cargo test -p breeze-core --test session` and confirm the new assertion fails for the missing behavior.
- [ ] Use enums for phases and commands, private lease and committed-token constructors and bounded effects. Interpret the independent pending-work witness using a fake device. Generate histories and shrink failures in the test harness. Verify all decisions use fixed storage.
- [ ] Run `cargo test -p breeze-core --test session` again. Require a passing suite with the new cases executed.
- [ ] Run the pinned Quint typecheck, examples, simulation and TLC check. Replay the traces in CI. Demonstrate that a premature release mutation fails before merging the correct implementation.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Refine the Quint session model into pure Rust transitions`.

## B03

**[#4](https://github.com/hirokazumiyaji/breeze/issues/4) · Freeze the Qwen4 oracle and quality corpus** · [Design](design/evaluation.md)

**Depends on** [B01](#b01)

**Files** `tools/reference/export.py`, `tools/reference/requirements.lock`, `fixtures/tiny/config.json`, `fixtures/tiny/manifest.json`, `fixtures/quality/manifest.json`, `tools/reference/README.md`

**Test** `tools/reference/test_export.py`

**Consumes** Pinned BF16 checkpoint and reference encoder

**Produces** `export(source, output, seed) -> manifest with tensor, token, logit and corpus hashes`

### Acceptance example

```python
self.assertEqual(first["digest"], second["digest"])
```

### Work and verification

- [ ] Create a repeat-export test with seed 17, the four-layer fixture and the 13-ID sequence. Change one ID and require a different digest.
- [ ] Run `python3 -m unittest discover -s tools/reference -p test_export.py` and confirm the new assertion fails for the missing behavior.
- [ ] Lock the independent Python environment. Export tokenizer assets, layer defaults, PLE constants, selected experts, attention groups, state boundaries, logits and greedy output. Define held-out suites and a separate tuning split with provenance.
- [ ] Run `python3 -m unittest discover -s tools/reference -p test_export.py` again. Require a passing suite with the new cases executed.
- [ ] Recreate the tiny traces twice and compare hashes. Document how to collect the full BF16 oracle on a high-memory host. Record inaccessible full-model evidence as blocked and never substitute synthetic quality data.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Freeze the Qwen4 oracle and quality corpus`.

## B04

**[#5](https://github.com/hirokazumiyaji/breeze/issues/5) · Validate and stream sharded Qwen4 checkpoints** · [Design](design/model.md)

**Depends on** [B01](#b01), [B03](#b03)

**Files** `crates/breeze-core/src/{tensor,index}.rs`, `crates/breeze-cli/src/shards.rs`, `crates/breeze-models/src/qwen4/{mod,config,weights}.rs`

**Test** `crates/breeze-cli/tests/import.rs`

**Consumes** Local safetensors index, config and shard headers

**Produces** `inspect(&Path) -> Result<ValidatedIndex> and Shard::read_into(&self, ByteRange, &mut [u8]) -> Result<()>`

### Acceptance example

```rust
assert!(inspect(&truncated_shard).is_err());
```

### Work and verification

- [ ] Generate overlapping ranges, aliasing paths, missing tensors, duplicate keys, bad layer types, overflow dimensions and valid multi-shard expert slices.
- [ ] Run `cargo test -p breeze-cli --test import` and confirm the new assertion fails for the missing behavior.
- [ ] Normalize one-based PLE IDs and indexed attention names. Check all required shapes and tensor roles. Keep vision and draft sections separate. Use FileExt::read_exact_at into bounded windows and tie views to borrows. Fail on early EOF without exposing stale bytes.
- [ ] Run `cargo test -p breeze-cli --test import` again. Require a passing suite with the new cases executed.
- [ ] Load the complete tiny index without reading weight payloads. Inventory full-model metadata without allocating model-sized buffers. Compare logical names, shapes and hashes with the oracle.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Validate and stream sharded Qwen4 checkpoints`.

## B05

**[#6](https://github.com/hirokazumiyaji/breeze/issues/6) · Preserve Qwen4 text and chat token identity** · [Design](design/model.md)

**Depends on** [B03](#b03), [B04](#b04)

**Files** `crates/breeze-cli/src/tokenizer.rs`, `fixtures/tiny/chat.json`

**Test** `crates/breeze-cli/tests/tokenizer.rs`

**Consumes** Pinned byte ranks, protocol markers and reference chat vectors

**Produces** `encode_chat(&[Message], &[Tool]) -> Result<Vec<TokenId>> and token_bytes(TokenId) -> Result<&[u8]>`

### Acceptance example

```rust
assert_eq!(encode_chat(&messages, &[])?, oracle_ids);
```

### Work and verification

- [ ] Cover literal control text, multilingual byte boundaries, empty spans, whitespace, history and tools. Generate arbitrary Unicode strings and compare decoded bytes with the original.
- [ ] Run `cargo test -p breeze-cli --test tokenizer` and confirm the new assertion fails for the missing behavior.
- [ ] Implement separate ordinary and protocol encoders. Build valid-vocabulary and stop sets, a raw byte table and an incremental UTF-8 decoder. Reject unsupported modes.
- [ ] Run `cargo test -p breeze-cli --test tokenizer` again. Require a passing suite with the new cases executed.
- [ ] Match the original encoder exactly and prove every split of a multi-byte fixture produces the same final text. Reject padded and unknown IDs.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Preserve Qwen4 text and chat token identity`.

## B06

**[#7](https://github.com/hirokazumiyaji/breeze/issues/7) · Enforce profile budgets before allocating memory** · [Design](design/runtime.md)

**Depends on** [B01](#b01), [B02](#b02)

**Files** `crates/breeze-core/src/budget.rs`, `crates/breeze-cli/src/{hardware,options}.rs`

**Test** `crates/breeze-core/tests/budget.rs`

**Consumes** Hardware, component byte counts and explicit overrides

**Produces** `plan(&Hardware, &Requirements, &Options) -> Result<MemoryPlan>`

### Acceptance example

```rust
assert_eq!(plan(&m2, &needs, &defaults)?.cap, Bytes::gib(18));
```

### Work and verification

- [ ] Test 18/20 and 28/32 GiB boundaries, an unknown GPU count, a request one byte over cap, arithmetic overflow and two views of one allocation.
- [ ] Run `cargo test -p breeze-core --test budget` and confirm the new assertion fails for the missing behavior.
- [ ] Separate hardware discovery from pure admission. Include overlapping staging, snapshots, draft slots, process headroom and per-device limits. Return a typed deficit before allocation.
- [ ] Run `cargo test -p breeze-core --test budget` again. Require a passing suite with the new cases executed.
- [ ] Generate component vectors and compare to a u128 oracle. Verify accepted plans preserve the reserve, report each component and never change precision or truncate context.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Enforce profile budgets before allocating memory`.

## B07

**[#8](https://github.com/hirokazumiyaji/breeze/issues/8) · Validate safe Metal dispatch and fenced buffer ownership** · [Design](design/runtime.md)

**Depends on** [B01](#b01)

**Files** `crates/breeze-metal/Cargo.toml`, `crates/breeze-metal/shaders/copy.wgsl`, `crates/breeze-metal/src/{lib,device,queue}.rs`

**Test** `crates/breeze-metal/tests/queue.rs`

**Consumes** Metal device and embedded WGSL

**Produces** `Device::open() -> Result<Device>, Queue::submit(Batch) -> Result<Ticket> and Ticket::wait(self) -> Result<()>`

### Acceptance example

```rust
assert_eq!(read_after_wait(ticket)?, [3, 1, 4]);
```

### Work and verification

- [ ] Test a three-element copy with guard bytes, missing pipeline name and simulated failed completion. Verify a pending batch retains the input after client cancellation.
- [ ] Run `cargo test -p breeze-metal --test queue` and confirm the new assertion fails for the missing behavior.
- [ ] Trial a safe Metal backend via macOS-only wgpu with unnecessary defaults disabled. Embed validated WGSL, cache pipelines and move buffer leases into completion tickets. Report transitive dependency count, binary size and dispatch cost. Reject adapters requiring unsafe code or cloning in Breeze.
- [ ] Run `cargo test -p breeze-metal --test queue` again. Require a passing suite with the new cases executed.
- [ ] On Apple Silicon run from a different directory without external shader files. Edit the test shader and confirm a rebuild. Keep a portable fake-queue lifetime test.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Validate safe Metal dispatch and fenced buffer ownership`.

## B08

**[#9](https://github.com/hirokazumiyaji/breeze/issues/9) · Define the affine Q4 format and streaming converter** · [Design](design/model.md)

**Depends on** [B04](#b04), [B06](#b06)

**Files** `crates/breeze-core/src/quant.rs`, `crates/breeze-models/src/qwen4/convert.rs`, `crates/breeze-cli/src/convert.rs`

**Test** `crates/breeze-cli/tests/convert.rs`

**Consumes** ValidatedIndex and row-aligned source windows

**Produces** `pack_row(&[f32], Encoding, &mut [u8]) -> Result<()> and convert(&Path, &Path, Recipe) -> Result<()>`

### Acceptance example

```rust
assert_eq!(row_bytes(4, 64, 4)?, 36);
```

### Work and verification

- [ ] Generate constant groups, partial rows, endpoints, halfway rounding, underflow, NaN, interrupted output and an existing destination.
- [ ] Run `cargo test -p breeze-cli --test convert` and confirm the new assertion fails for the missing behavior.
- [ ] Implement little-endian scale/minimum groups and the versioned manifest. Stream Q4 in bounded tiles, preserve protected tensors, audit hashes, reopen the result and atomically publish a new directory.
- [ ] Run `cargo test -p breeze-cli --test convert` again. Require a passing suite with the new cases executed.
- [ ] Compare packed bytes against independent vectors. Reload every row with checked offsets, confirm deterministic metadata and leave no usable partial artifact on injected failure.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Define the affine Q4 format and streaming converter`.

## B09

**[#10](https://github.com/hirokazumiyaji/breeze/issues/10) · Stream BF16 and Q4 matrix products through Metal** · [Design](design/runtime.md)

**Depends on** [B06](#b06), [B07](#b07), [B08](#b08)

**Files** `crates/breeze-metal/shaders/dequant_gemv.wgsl`, `crates/breeze-metal/src/{gemv,upload}.rs`, `crates/breeze-models/src/qwen4/linear.rs`

**Test** `crates/breeze-metal/tests/gemv.rs`

**Consumes** Shard::read_into, MemoryPlan, packed rows and Queue::submit

**Produces** `linear(&Matrix, &Activations, &mut Activations) -> Result<Ticket>`

### Acceptance example

```rust
assert_eq!(dot_fixture(&[1., 2., 3.], &[4., 5., 6.])?, 32.);
```

### Work and verification

- [ ] Compare BF16 and Q4 matrices with a scalar FP32 oracle. Generate column counts 1, 31, 32, 63, 64 and 65 and split a matrix across a slot boundary.
- [ ] Run `cargo test -p breeze-metal --test gemv` and confirm the new assertion fails for the missing behavior.
- [ ] Use two bounded upload slots, tiled rows, guarded SIMD reads and stable reduction. Decode directly in registers. Pin each slot to its completion and reject an oversized row.
- [ ] Run `cargo test -p breeze-metal --test gemv` again. Require a passing suite with the new cases executed.
- [ ] Meet the operator envelope on both Macs. Check output guards, record tile transfer bytes and show a full-sized decoded matrix is never allocated.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Stream BF16 and Q4 matrix products through Metal`.

## B10

**[#11](https://github.com/hirokazumiyaji/breeze/issues/11) · Implement exact PLE hashing and bounded row gathering** · [Design](design/model.md)

**Depends on** [B03](#b03), [B05](#b05), [B09](#b09)

**Files** `crates/breeze-models/src/qwen4/ple.rs`, `crates/breeze-cli/src/windows.rs`, `crates/breeze-metal/shaders/ple.wgsl`

**Test** `crates/breeze-models/tests/ple.rs`

**Consumes** Pinned multipliers and primes, token history, window pool and linear projections

**Produces** `ple_rows(&History, TokenId) -> [u64; 16] for production and inject_ple(&mut Streams, &mut PleState) -> Result<()>`

### Acceptance example

```rust
assert_eq!(ple_rows(&after_eos, id), ple_rows(&empty, id));
```

### Work and verification

- [ ] Check oracle row IDs at start, after EOS and across chunk splits. Include repeated page addresses, split shards and cancellation during prefetch.
- [ ] Run `cargo test -p breeze-models --test ple` and confirm the new assertion fails for the missing behavior.
- [ ] Use an order-parameterized row list for the tiny fixture. Gather rows in head order, norm and gate each stream, run the dilated convolution and preserve nine inputs. Bound the lookahead worker by profile.
- [ ] Run `cargo test -p breeze-models --test ple` again. Require a passing suite with the new cases executed.
- [ ] Compare row indices and all four streams with the fixture. Prove cold reads and prefetch produce equal results and that cancelled reads release their slots.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Implement exact PLE hashing and bounded row gathering`.

## B11

**[#12](https://github.com/hirokazumiyaji/breeze/issues/12) · Implement recurrent GDN with chunk-stable state** · [Design](design/model.md)

**Depends on** [B03](#b03), [B09](#b09)

**Files** `crates/breeze-models/src/qwen4/gdn.rs`, `crates/breeze-metal/shaders/gdn_state.wgsl`

**Test** `crates/breeze-models/tests/gdn.rs`

**Consumes** Projected QKV, gates and per-layer histories

**Produces** `gdn(&mut GdnState, &Activations) -> Result<Activations>`

### Acceptance example

```rust
assert_eq!(chunked(&ids, &[3, 1, 9])?.cursor, 13);
```

### Work and verification

- [ ] Generate chunk partitions and compare state and output with a sequential FP32 recurrence. Include zero keys, large decay, new sequences and one-token chunks.
- [ ] Run `cargo test -p breeze-models --test gdn` and confirm the new assertion fails for the missing behavior.
- [ ] Implement causal convolution, Q/K normalization and grouping, decay before delta update, gated normalization and projection. Preserve full FP32 recurrent state.
- [ ] Run `cargo test -p breeze-models --test gdn` again. Require a passing suite with the new cases executed.
- [ ] Compare every boundary with the oracle and check fixed state bytes independent of context. Confirm a fresh sequence matches a clean process.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Implement recurrent GDN with chunk-stable state`.

## B12

**[#13](https://github.com/hirokazumiyaji/breeze/issues/13) · Implement causal indexed QSA and the BF16 KV baseline** · [Design](design/model.md)

**Depends on** [B03](#b03), [B09](#b09)

**Files** `crates/breeze-models/src/qwen4/qsa.rs`, `crates/breeze-metal/shaders/qsa_attention.wgsl`

**Test** `crates/breeze-models/tests/qsa.rs`

**Consumes** Rotary settings, attention weights and absolute positions

**Produces** `qsa(&mut QsaState, &Activations) -> Result<Activations>`

### Acceptance example

```rust
assert_eq!(visible_positions(2051)?.len(), 2051);
```

### Work and verification

- [ ] Test group boundaries 3/4/5 and 2047 through 2053, equal scores, the incomplete tail and a future-token perturbation that cannot change earlier outputs.
- [ ] Run `cargo test -p breeze-models --test qsa` and confirm the new assertion fails for the missing behavior.
- [ ] Build compressed keys, causal selection, grouped KV reads, stable softmax and sigmoid-gated projection. Retain all BF16 KV and the raw index tail.
- [ ] Run `cargo test -p breeze-models --test qsa` again. Require a passing suite with the new cases executed.
- [ ] Compare positions with exhaustive ranking and logits with the reference across chunk boundaries. At 2052 tokens prove only 512 complete groups are selected.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Implement causal indexed QSA and the BF16 KV baseline`.

## B13

**[#14](https://github.com/hirokazumiyaji/breeze/issues/14) · Implement gated residual streams and exact MoE routing** · [Design](design/model.md)

**Depends on** [B03](#b03), [B09](#b09)

**Files** `crates/breeze-models/src/qwen4/{moe,streams}.rs`, `crates/breeze-metal/shaders/{moe_routing,streams}.wgsl`

**Test** `crates/breeze-models/tests/routing.rs`

**Consumes** Four input streams, router and expert matrices, linear

**Produces** `mix(&Streams, &Mixer) -> Mixed and moe(&Activations, &Experts) -> Result<Activations>`

### Acceptance example

```rust
assert_eq!(top_k(&[1., 1., 0.], 2), [0, 1]);
```

### Work and verification

- [ ] Test ties, extreme finite logits, all rows choosing the same expert, a nonzero shared gate and independent attention/MLP injection.
- [ ] Run `cargo test -p breeze-models --test routing` and confirm the new assertion fails for the missing behavior.
- [ ] Mix per-stream normalized inputs through the low-rank gates. Renormalize selected probabilities, group loads by expert, restore row order and add the shared branch once. Expose the final no-injection mixer.
- [ ] Run `cargo test -p breeze-models --test routing` again. Require a passing suite with the new cases executed.
- [ ] Check exact expert IDs and scalar output tolerances. Compare batched routing with token-by-token execution and verify skipped experts have zero reads.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Implement gated residual streams and exact MoE routing`.

## B14

**[#15](https://github.com/hirokazumiyaji/breeze/issues/15) · Deliver serial greedy text generation and interactive run** · [Design](design/serving.md)

**Depends on** [B02](#b02), [B05](#b05), [B10](#b10), [B11](#b11), [B12](#b12), [B13](#b13)

**Files** `crates/breeze-models/src/{lib,qwen4/forward}.rs`, `crates/breeze-cli/src/{main,backend,generate,run}.rs`

**Test** `crates/breeze-cli/tests/run.rs`

**Consumes** ValidatedIndex, MemoryPlan, decide and the Qwen4 layer operators

**Produces** `Architecture::load, Model::{start,advance,checkpoint,restore} and breeze run`

### Acceptance example

```rust
assert_eq!(run_greedy(&tiny, 8)?.tokens, expected_ids);
```

### Work and verification

- [ ] Compare the 13-token fixture one position at a time. Cover exact limits, prompt overflow, early stop, one-shot output, two interactive turns and cancellation.
- [ ] Run `cargo test -p breeze-cli --test run` and confirm the new assertion fails for the missing behavior.
- [ ] Bind the model execution trait to the device with a CLI-owned adapter. Compose PLE, both mixers, layer-specific attention, MoE and the final head. Implement greedy commitment through the pure transition API and a single worker. Require explicit opt-in to lossy artifacts.
- [ ] Run `cargo test -p breeze-cli --test run` again. Require a passing suite with the new cases executed.
- [ ] Match all tiny-model intermediate selections and output IDs. Check help, exit codes, stderr separation and that restoring a checkpoint yields the same continuation.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Deliver serial greedy text generation and interactive run`.

## B15

**[#16](https://github.com/hirokazumiyaji/breeze/issues/16) · Add benchmark events and a calibrated energy integrator** · [Design](design/evaluation.md)

**Depends on** [B06](#b06), [B14](#b14)

**Files** `crates/breeze-cli/src/bench.rs`, `tools/bench/{events,energy}.py`, `fixtures/bench/power.csv`

**Test** `tools/bench/test_energy.py`

**Consumes** Model::advance, completed token events, OS observations and timestamped watts

**Produces** `breeze bench MODEL --prompt-len 4096 --gen-len 256 --json and integrate(samples, start_ns, end_ns) -> joules`

### Acceptance example

```python
self.assertEqual(integrate(samples, 0, 30000000000), 300.0)
```

### Work and verification

- [ ] Test constant 10 W, ramps, interpolated boundaries, nonmonotonic samples, gaps, missing boundaries, one-token output and cancellation.
- [ ] Run `python3 -m unittest discover -s tools/bench -p test_energy.py` and confirm the new assertion fails for the missing behavior.
- [ ] Emit versioned run records with monotonic clocks, prefill and decode counts, memory peaks, cache/draft counters, device and artifact identity. Integrate wall energy once per block and count useful work once.
- [ ] Run `python3 -m unittest discover -s tools/bench -p test_energy.py` again. Require a passing suite with the new cases executed.
- [ ] Reproduce 100 J/job for three jobs in the 30 s example. Parse tiny bench JSONL in a CLI test. Leave unavailable measurements null with a reason.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Add benchmark events and a calibrated energy integrator`.

## B16

**[#17](https://github.com/hirokazumiyaji/breeze/issues/17) · Establish full-model quality and hardware baselines** · [Design](design/evaluation.md)

**Depends on** [B03](#b03), [B14](#b14), [B15](#b15)

**Files** `tools/quality/{score,run}.py`, `tools/bench/baseline.py`, `docs/results/baseline.md`

**Test** `tools/quality/test_score.py`

**Consumes** Frozen oracle, JSONL events, paired prompts and full checkpoint

**Produces** `score(reference, candidate) -> QualityReport and a per-machine baseline matrix`

### Acceptance example

```python
self.assertFalse(score(reference, changed_id).passed)
```

### Work and verification

- [ ] Inject one wrong ID, changed finish reason, higher NLL, lost unit-test pass and missing oracle. Distinguish failure from missing evidence.
- [ ] Run `python3 -m unittest discover -s tools/quality -p test_score.py` and confirm the new assertion fails for the missing behavior.
- [ ] Score exact continuations, teacher-forced positions and coding cases. Run release builds with speculation off on both Macs. Record BF16 and explicit Q4 separately, including first token, 4096/256 and reference engine availability.
- [ ] Run `python3 -m unittest discover -s tools/quality -p test_score.py` again. Require a passing suite with the new cases executed.
- [ ] Publish reproducible commands, manifests and measured or blocked rows. Show the first mismatch and cap deficit where applicable. Keep performance claims closed until the end-to-end comparisons.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Establish full-model quality and hardware baselines`.

## B17

**[#18](https://github.com/hirokazumiyaji/breeze/issues/18) · Evaluate mixed precision without silent quality loss** · [Design](design/model.md)

**Depends on** [B08](#b08), [B09](#b09), [B10](#b10), [B13](#b13), [B16](#b16)

**Files** `crates/breeze-core/src/quant.rs`, `crates/breeze-models/src/qwen4/convert.rs`, `crates/breeze-metal/shaders/dequant_gemv.wgsl`, `docs/results/precision.md`

**Test** `crates/breeze-core/tests/packing.rs`

**Consumes** Q4 converter, scalar oracle and quality report

**Produces** `Recipe::Mixed and Encoding::Affine with 2, 3, 4 or 6 bits`

### Acceptance example

```rust
assert_eq!(pack_codes(3, &[0,1,2,3,4,5,6,7]), [0x88,0xc6,0xfa]);
```

### Work and verification

- [ ] Property-test all legal codes, 32/64 groups, partial groups and word crossings. Pin a case where packed parity passes but BF16 output diverges.
- [ ] Run `cargo test -p breeze-core --test packing` and confirm the new assertion fails for the missing behavior.
- [ ] Add 3-bit experts, 6-bit sensitive matrices and independently selectable 2/3-bit PLE trials. Preserve source routers initially. Add device readers and per-role byte reports.
- [ ] Run `cargo test -p breeze-core --test packing` again. Require a passing suite with the new cases executed.
- [ ] Compare each change alone and in combination with source and Q4 for quality, peak residency, latency and energy. Keep every lossy artifact explicit even if it passes this corpus.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Evaluate mixed precision without silent quality loss`.

## B18

**[#19](https://github.com/hirokazumiyaji/breeze/issues/19) · Plan a reusable Metal scratch arena** · [Design](design/runtime.md)

**Depends on** [B06](#b06), [B07](#b07), [B14](#b14)

**Files** `crates/breeze-core/src/lifetime.rs`, `crates/breeze-metal/src/arena.rs`, `crates/breeze-models/src/qwen4/forward.rs`

**Test** `crates/breeze-core/tests/layout.rs`

**Consumes** First and last encoder uses, required sizes, alignments and device fences

**Produces** `layout(&[Interval], Bytes) -> Result<ArenaPlan> and Arena::allocate(&ArenaPlan) -> Result<Arena>`

### Acceptance example

```rust
assert!(disjoint_while_live(&intervals, &layout(&intervals, cap)?));
```

### Work and verification

- [ ] Generate adjacent and overlapping lifetimes, unusual alignments, delayed completions and overflow. Check every live pair independently.
- [ ] Run `cargo test -p breeze-core --test layout` and confirm the new assertion fails for the missing behavior.
- [ ] Apply stable first-fit placement with checked buffer limits and storage binding alignment. Bind persistent states separately and precreate scratch slices. Block aliasing until the last consumer is fenced.
- [ ] Run `cargo test -p breeze-core --test layout` again. Require a passing suite with the new cases executed.
- [ ] Run repeated prefill and decode with allocation counters. Show no post-warm-up scratch allocations, no growth, intact sentinels and parity with the original path.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Plan a reusable Metal scratch arena`.

## B19

**[#20](https://github.com/hirokazumiyaji/breeze/issues/20) · Page QSA state and isolate the Q8 KV experiment** · [Design](design/runtime.md)

**Depends on** [B12](#b12), [B16](#b16), [B18](#b18)

**Files** `crates/breeze-core/src/pages.rs`, `crates/breeze-models/src/qwen4/qsa.rs`, `crates/breeze-metal/shaders/qsa_attention.wgsl`

**Test** `crates/breeze-core/tests/pages.rs`

**Consumes** MemoryPlan, indexed attention and fence tickets

**Produces** `PagePool::{reserve,pin,retire} with PageId and KvEncoding::{Bf16,Q8}`

### Acceptance example

```rust
assert!(pool.pin(stale_id).is_err());
```

### Work and verification

- [ ] Generate page allocation histories, partial writes, wraparound attempts, delayed fences and double release. Compare live slots with an independent reference set.
- [ ] Run `cargo test -p breeze-core --test pages` and confirm the new assertion fails for the missing behavior.
- [ ] Allocate 16-position pages by slot and generation. Copy partial tails on divergence. Add direct paged attention reads, then Q8 groups of 32 behind explicit opt-in. Keep compressed index state separate.
- [ ] Run `cargo test -p breeze-core --test pages` again. Require a passing suite with the new cases executed.
- [ ] Match contiguous BF16 outputs and measure 80 MiB versus 42.5 MiB of KV payload at 4096 tokens. Report overhead separately and gate Q8 on actual task quality.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Page QSA state and isolate the Q8 KV experiment`.

## B20

**[#21](https://github.com/hirokazumiyaji/breeze/issues/21) · Profile kernel fusion and tune for useful work per joule** · [Design](design/runtime.md)

**Depends on** [B15](#b15), [B16](#b16), [B18](#b18)

**Files** `crates/breeze-metal/shaders/{dequant_gemv,streams,gdn_state}.wgsl`, `crates/breeze-metal/src/pipeline.rs`, `docs/results/fusion.md`

**Test** `crates/breeze-metal/tests/fusion.rs`

**Consumes** Unfused kernels, arena plan and paired energy measurements

**Produces** `select_pipeline(&DeviceCaps, &Shape, &Policy) -> Result<PipelineId>`

### Acceptance example

```rust
assert_eq!(fused.greedy_ids, unfused.greedy_ids);
```

### Work and verification

- [ ] Differentially test tails, small and large batches, four-stream gains and recurrent updates. Fail any unexpected selection or numerical drift.
- [ ] Run `cargo test -p breeze-metal --test fusion` and confirm the new assertion fails for the missing behavior.
- [ ] Trial norm/projection, gated injection and GDN fusion separately. Compare workgroup reductions and tiled subgroup operations for multi-row work. Record memory traffic, occupancy, threadgroup bytes and waits.
- [ ] Run `cargo test -p breeze-metal --test fusion` again. Require a passing suite with the new cases executed.
- [ ] On both Macs record isolated and combined latency, energy and quality. Select only supported winners under a fixed policy and retain the reference choice when no variant qualifies.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Profile kernel fusion and tune for useful work per joule`.

## B21

**[#22](https://github.com/hirokazumiyaji/breeze/issues/22) · Reclaim idle memory and test developer workloads** · [Design](design/runtime.md)

**Depends on** [B06](#b06), [B10](#b10), [B15](#b15), [B18](#b18), [B19](#b19)

**Files** `crates/breeze-core/src/pressure.rs`, `crates/breeze-cli/src/worker.rs`, `tools/bench/coexist.py`, `docs/results/coexistence.md`

**Test** `crates/breeze-core/tests/pressure.rs`

**Consumes** OS samples, outstanding tickets, page pool and monotonic time

**Produces** `reclaim(&Residency, Observation) -> Result<Effects>`

### Acceptance example

```rust
assert!(effects_at(9999).is_empty());
```

### Work and verification

- [ ] Drive a fake clock through 9999/10000 ms, a stale timeout after restart, 90% pressure, cap breach, missing telemetry and a cancelled in-flight gather.
- [ ] Run `cargo test -p breeze-core --test pressure` and confirm the new assertion fails for the missing behavior.
- [ ] Implement event-driven idle scheduling, prefetch suspension, fenced eviction, release of owned file windows and typed refusal. Record physical and process metrics separately.
- [ ] Run `cargo test -p breeze-core --test pressure` again. Require a passing suite with the new cases executed.
- [ ] Validate no idle polling, no use after retirement and identical resumed output. Run the 30-minute build, container and agent scenario against its control and publish memory and build deltas.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Reclaim idle memory and test developer workloads`.

## B22

**[#23](https://github.com/hirokazumiyaji/breeze/issues/23) · Share full hybrid prefix checkpoints in a radix tree** · [Design](design/runtime.md)

**Depends on** [B02](#b02), [B14](#b14), [B19](#b19), [B21](#b21)

**Files** `crates/breeze-models/src/radix.rs`, `crates/breeze-models/src/qwen4/checkpoint.rs`, `crates/breeze-cli/src/worker.rs`

**Test** `crates/breeze-models/tests/prefix.rs`

**Consumes** Page leases, Model::checkpoint and Model::restore

**Produces** `lookup(&CacheKey, &[TokenId]) -> Option<Lease> and publish(CacheKey, Checkpoint) -> Result<()>`

### Acceptance example

```rust
assert_eq!(warm(&prompt)?.tokens, cold(&prompt)?.tokens);
```

### Work and verification

- [ ] Generate shared and divergent histories around 511/512/513, exact hits, hash collisions, mismatched model settings and all-pinned eviction.
- [ ] Run `cargo test -p breeze-models --test prefix` and confirm the new assertion fails for the missing behavior.
- [ ] Split token edges, store up to four complete snapshots, validate key identity and project logits on exact hits. Borrow immutable pages and evict only unpinned entries by last use.
- [ ] Run `cargo test -p breeze-models --test prefix` again. Require a passing suite with the new cases executed.
- [ ] Compare full state with cold replay and the Quint lease projection. Show no duplicate full pages, no grammar leakage and report TTFT, snapshot cost and joules for reused turns.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Share full hybrid prefix checkpoints in a radix tree`.

## B23

**[#24](https://github.com/hirokazumiyaji/breeze/issues/24) · Verify native MTP proposals with exact target rollback** · [Design](design/serving.md)

**Depends on** [B02](#b02), [B13](#b13), [B16](#b16), [B22](#b22)

**Files** `crates/breeze-models/src/qwen4/mtp.rs`, `crates/breeze-cli/src/speculate.rs`, `fixtures/tiny/draft.json`

**Test** `crates/breeze-models/tests/mtp.rs`

**Consumes** Target pre-mixer streams, separate draft weights, Model::restore and session transitions

**Produces** `verify(&mut State, &[Candidate]) -> Result<VerifiedBatch>`

### Acceptance example

```rust
assert_eq!(verify_ids(&[1, 1], &[1, 0]), [1, 0]);
```

### Work and verification

- [ ] Generate acceptance lengths zero through two, EOS at each position, cache hits, cancellation, missing weights and mismatches after a page boundary.
- [ ] Run `cargo test -p breeze-models --test mtp` and confirm the new assertion fails for the missing behavior.
- [ ] Align draft state during prefill. Verify proposals using the preceding target logits. Restore and replay accepted tokens plus the replacement on rejection. Account for draft KV and scratch before admission.
- [ ] Run `cargo test -p breeze-models --test mtp` again. Require a passing suite with the new cases executed.
- [ ] Require exact serial output and state after each batch. Compare depths 0/1/2 on M3 Max including draft acceptance, transfers, replay cost, peak memory and gross energy.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Verify native MTP proposals with exact target rollback`.

## B24

**[#25](https://github.com/hirokazumiyaji/breeze/issues/25) · Constrain JSON and advance forced spans safely** · [Design](design/serving.md)

**Depends on** [B05](#b05), [B14](#b14), [B23](#b23)

**Files** `crates/breeze-cli/src/{grammar,generate,speculate}.rs`, `fixtures/quality/schema.json`

**Test** `crates/breeze-cli/tests/schema.rs`

**Consumes** Tokenizer byte table, serial generation and verified drafting

**Produces** `Constraint::{allowed,commit,checkpoint,restore} and forced_span(&Constraint, usize) -> Result<Vec<TokenId>>`

### Acceptance example

```rust
assert_eq!(fast_forward(&case)?.tokens, serial_masked(&case)?.tokens);
```

### Work and verification

- [ ] Generate nested schemas, escaped delimiters, duplicate byte encodings, empty masks, illegal EOS, partial spans and a draft rejected midway through an object.
- [ ] Run `cargo test -p breeze-cli --features structured --test schema` and confirm the new assertion fails for the missing behavior.
- [ ] Keep the grammar engine behind the structured feature. Evaluate llguidance with only required features. Verify a default build excludes it. Force only singleton IDs up to 32 at a time. Consume them in target state, align draft history, restore grammar on rollback and independently validate final values.
- [ ] Run `cargo test -p breeze-cli --features structured --test schema` again. Require a passing suite with the new cases executed.
- [ ] Match serial constrained decoding with MTP and forced spans toggled independently. Check all positive and negative cases, length behavior and counts of forced versus evaluated IDs.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Constrain JSON and advance forced spans safely`.

## B25

**[#26](https://github.com/hirokazumiyaji/breeze/issues/26) · Map constrained Qwen tool calls to typed agent turns** · [Design](design/serving.md)

**Depends on** [B05](#b05), [B24](#b24)

**Files** `crates/breeze-models/src/qwen4/tools.rs`, `crates/breeze-cli/src/tools.rs`, `fixtures/quality/tools.json`

**Test** `crates/breeze-cli/tests/tools.rs`

**Consumes** Chat protocol vectors and Constraint

**Produces** `compile_tools(&[Tool], Choice) -> Result<ToolGrammar> and parse_call(&[TokenId], &[Tool]) -> Result<ToolCall>`

### Acceptance example

```rust
assert_eq!(parsed.arguments["zip"], "007");
```

### Work and verification

- [ ] Cover auto, required, none and named choices, leading zeros, escaped text, an unknown call ID, extra properties, conflicting response schemas and interrupted calls.
- [ ] Run `cargo test -p breeze-cli --features structured --test tools` and confirm the new assertion fails for the missing behavior.
- [ ] Encode native markers and typed branches. Validate names and arguments before serializing JSON-string arguments. Match results to the outstanding call and keep tool execution external.
- [ ] Run `cargo test -p breeze-cli --features structured --test tools` again. Require a passing suite with the new cases executed.
- [ ] Round-trip a read request and result through the next prompt with the exact expected token IDs. Prove a malformed or truncated call never yields a successful tool event.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Map constrained Qwen tool calls to typed agent turns`.

## B26

**[#27](https://github.com/hirokazumiyaji/breeze/issues/27) · Serve local chat over loopback HTTP and Unix sockets** · [Design](design/serving.md)

**Depends on** [B14](#b14), [B21](#b21), [B25](#b25)

**Files** `crates/breeze-cli/src/{serve,api,sse,worker}.rs`, `crates/breeze-cli/src/main.rs`

**Test** `crates/breeze-cli/tests/serve.rs`

**Consumes** Single inference worker and validated output events

**Produces** `breeze serve, GET /health, GET /v1/models and POST /v1/chat/completions`

### Acceptance example

```rust
assert_eq!(collect_sse(&reply)?.done_count, 1);
```

### Work and verification

- [ ] Run one transcript over both transports. Simulate a full queue, slow receiver, split UTF-8, pre-header and post-header errors, disconnect, shutdown and a preexisting socket path.
- [ ] Run `cargo test -p breeze-cli --features serve,structured --test serve` and confirm the new assertion fails for the missing behavior.
- [ ] Gate serving behind the serve feature. Use standard-library listeners and one reviewed framing parser. Reject ambiguous lengths and unsupported transfer encodings. Enforce body, queue, channel and loopback limits. Serialize consistent completion and SSE envelopes. Cancel on sink closure, drain fences and remove only the owned socket.
- [ ] Run `cargo test -p breeze-cli --features serve,structured --test serve` again. Require a passing suite with the new cases executed.
- [ ] Verify parity of terminal text, tool choices, usage and finish reasons. Assert 400/404/413/429/503/500 mappings, private socket permissions and no leaked leases after cancellation.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Serve local chat over loopback HTTP and Unix sockets`.

## B27

**[#28](https://github.com/hirokazumiyaji/breeze/issues/28) · Compare paired jobs against Ollama and llama.cpp** · [Design](design/evaluation.md)

**Depends on** [B15](#b15), [B16](#b16), [B26](#b26)

**Files** `tools/bench/{client,adapters,compare}.py`, `fixtures/bench/blocks.json`, `docs/results/comparison.md`

**Test** `tools/bench/test_compare.py`

**Consumes** Server endpoints, quality manifests, client timestamps and calibrated block traces

**Produces** `compare(blocks, manifest) -> Verdict per machine, competitor and workload`

### Acceptance example

```python
self.assertEqual(compare(missing_ollama, manifest).status, "blocked")
```

### Work and verification

- [ ] Test one missing opponent, changed weights, unequal work, duplicate keys, a tie, uncertainty larger than the saving, a warm-cache mismatch and a statistically clear win.
- [ ] Run `python3 -m unittest discover -s tools/bench -p test_compare.py` and confirm the new assertion fails for the missing behavior.
- [ ] Validate canonical weights and actual token IDs. Randomize paired block order, preserve raw failures, integrate meter readings once and implement the 10000-resample paired interval and p95 guard.
- [ ] Run `python3 -m unittest discover -s tools/bench -p test_compare.py` again. Require a passing suite with the new cases executed.
- [ ] Generate controlled and operational reports separately. Require both competitors, all workloads and both machines. Demonstrate a latency win with a quality or energy loss cannot pass.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Compare paired jobs against Ollama and llama.cpp`.

## B28

**[#29](https://github.com/hirokazumiyaji/breeze/issues/29) · Exercise a real coding agent and deterministic tool jobs** · [Design](design/evaluation.md)

**Depends on** [B25](#b25), [B26](#b26), [B27](#b27)

**Files** `tools/agent/replay.py`, `fixtures/agent/transcript.json`, `docs/results/agent.md`

**Test** `tools/agent/test_replay.py`

**Consumes** Local chat endpoint, validated tool calls and paired client

**Produces** `replay(endpoint, transcript) -> JobReport with call IDs, outputs, timings and energy`

### Acceptance example

```python
self.assertEqual(result.calls, ["read", "edit", "test"])
```

### Work and verification

- [ ] Create a temporary sample project with a failing test. Pin mock tool responses and delays. Inject invalid arguments, cancelled output and a tool result for the wrong call.
- [ ] Run `python3 -m unittest discover -s tools/agent -p test_replay.py` and confirm the new assertion fails for the missing behavior.
- [ ] Replay the fixed episode over TCP and UDS. Separately configure one pinned real coding agent supporting the advertised subset, restrict it to the disposable project and capture redacted event data.
- [ ] Run `python3 -m unittest discover -s tools/agent -p test_replay.py` again. Require a passing suite with the new cases executed.
- [ ] Require a passing project test, valid arguments, no duplicated calls and a clean subsequent session. Record agent version and invocation. Preserve failed attempts and report wall energy per completed job.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Exercise a real coding agent and deterministic tool jobs`.

## B29

**[#30](https://github.com/hirokazumiyaji/breeze/issues/30) · Decide release eligibility on both target Macs** · [Design](design/evaluation.md)

**Depends on** [B16](#b16), [B17](#b17), [B20](#b20), [B21](#b21), [B22](#b22), [B23](#b23), [B24](#b24), [B27](#b27), [B28](#b28)

**Files** `tools/bench/qualify.py`, `docs/results/qualification.md`, `README.md`

**Test** `tools/bench/test_qualify.py`

**Consumes** Quality reports, controlled comparisons, agent transcripts, memory and coexistence evidence

**Produces** `qualify(evidence) -> Verdict expressed as a JSON result and a Markdown matrix`

### Acceptance example

```python
self.assertFalse(qualify(mixed_configurations).passed)
```

### Work and verification

- [ ] Generate combinations of failed, missing, inconclusive and passing rows. Verify changing the configuration between quality and energy measurements invalidates the evidence.
- [ ] Run `python3 -m unittest discover -s tools/bench -p test_qualify.py` and confirm the new assertion fails for the missing behavior.
- [ ] Join all results by immutable identity. Require one qualifying configuration per machine with no metric tradeoffs. Publish commands, uncertainty, raw artifact hashes, limitations and the first failure in each row.
- [ ] Run `python3 -m unittest discover -s tools/bench -p test_qualify.py` again. Require a passing suite with the new cases executed.
- [ ] Run the full protocol. Report a pass only for complete simultaneous wins. A blocked or failed report must list the exact rerun needed and must not promote a default or claim a speedup.
- [ ] Record evidence, including any blocked hardware measurements, and commit the focused change as `Decide release eligibility on both target Macs`.
