# Reusable Metal scratch arena evidence

## Scope

- `breeze-core::lifetime` provides fixed-capacity `Interval`, `ArenaPlan`,
  `layout(&[Interval], Bytes)` and `disjoint_while_live`. Placement is stable
  first-fit ordered by `(first_use, id)`, uses checked byte arithmetic and
  alignment, and permits aliasing only when inclusive lifetimes do not overlap.
- `breeze-metal::arena::Arena` allocates one storage buffer for an admitted plan,
  rejects plans whose offsets do not meet the adapter's
  `min_storage_buffer_offset_alignment`, exposes crate-internal buffer access for
  dispatch bind-group construction along with validated slice ranges, gates
  rebinding on monotonic per-pass completed fences, requires `start_pass` to
  certify that the previous pass fenced every plan use before a new pass resets
  the fence position and binding order, rejects any bind whose `(first_use, id)`
  is not strictly after the last bind (including repeat/same-first-use binds, so
  a new pass must call `start_pass`), checks
  pairwise-disjoint writable ranges, and provides bounded read/write helpers. Persistent model states remain outside the scratch
  plan.
- `breeze-models::qwen4::forward` exposes top-level scratch intervals
  (`model_scratch_intervals`), `Qwen4Model::scratch_plan`/`precreate_scratch` and
  `ScratchStorage`, which reserves the complete arena once and reuses slices.
  Its plan excludes the persistent four-stream residual: the residual stays in
  the model's separate persistent storage. Attention/MLP output lifetimes end at
  their residual-merge consumer, and the final mixer output remains live through
  the logits producer so those two buffers never alias.

## Evidence

- `cargo test -p breeze-core --test layout` (7 tests): acceptance example,
  adjacent/overlapping and delayed lifetimes, unusual alignments, stable
  first-fit gap reuse, duplicate/limit/overflow/cap errors, and independent live
  pair checks. The new test failed before `lifetime` was implemented.
- `cargo test -p breeze-metal --lib arena` (1 test): on a real Metal device the
  test records `Device::buffer_allocations`, allocates one 768-byte arena buffer
  for a 256-byte-aligned plan, and repeats 32 prefill/decode bind/write/read
  rounds; each new pass must certify the previous pass's final use through
  `start_pass`, the device allocation counter increases exactly once, buffer size
  is unchanged, bytes outside aliased slices retain the `0xa5` sentinel,
  read/write slices match, an unfenced alias is rejected in every pass, a
  regressing completed fence is rejected, writable-range overlap is rejected,
  and a misaligned plan is rejected.
- `cargo test -p breeze-models --test arena` (2 tests): forward scratch intervals
  alias disjoint per-layer attention/MLP outputs, exclude the persistent stream,
  keep final output and logits disjoint, and reuse one precreated `ScratchStorage`
  for 32 rounds with unchanged length and bounded writes. Token/capacity errors
  are rejected.
- Existing `cargo test -p breeze-cli --test run` fixture parity tests still pass
  unchanged, but `forward_hidden` has not yet been wired to `ScratchStorage`; an
  allocation-counted full forward prefill/decode parity run is therefore
  **blocked** rather than claimed.

## Blocked hardware evidence

Full-model Metal prefill/decode allocation-counter runs with forward_hidden
wired through the arena, M2 Pro and power-meter measurements remain blocked by
the missing full Qwen4-35B-A3B checkpoint and second target Mac. No performance
or allocation-free forward claim is made from these bounded scratch-arena tests.
