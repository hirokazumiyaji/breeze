# MTP proposal verification evidence

## Verification state machine

`breeze-models::qwen4::mtp` provides `Candidate`, `MtpConfig`/`MtpDepth`/
`MtpError`, `VerifiedBatch`, the pure `verify_ids` commit rule and
`SpeculativeState<M: Model>` with `prefill`, `verify`, `cancel`, target/draft
cursor alignment (`committed`, `draft_cursor`) and checkpoint access.

- Candidate zero is compared with saved target logits; candidate i is compared
  with target output after candidate i-1. Only a consecutive matching prefix is
  accepted. Verification is serial: rejected candidates are never applied, so a
  mismatch simply consumes the target replacement without restore or replay
  (`replayed = 0`). State, logits, checkpoint and committed history are committed
  only after the whole batch succeeds; an API error restores target state from
  the saved checkpoint and leaves the previous logits/history untouched. If
  restore itself fails, speculation is poisoned (`finished = true`) and returns
  the restore error. `prefill` also refuses once finished and rolls back both
  advance and post-advance checkpoint failures. Rejected IDs never enter
  committed state or the draft cursor.
- EOS stops at the first legal termination position (matched or replacement EOS),
  reports `eos` and finishes speculation for later batches. Cancellation drains
  without publishing IDs or moving state. Prefill aligns the separate draft
  cursor (an aligned index, not a duplicate token list), including chunked
  prefill; verification across a 16-position cursor boundary commits correctly.
- `verify_ids(&[1, 1], &[1, 0]) == [1, 0]` is the acceptance example; it stops at
  the verified target length and never commits unverified proposal leftovers.
  Missing or incompatible draft weights and invalid depths are explicit
  configuration refusals; depth 0 (disabled) is the default and explicit MTP
  requires present, shape-matching draft weights.
- `fixtures/tiny/draft.json` records that the tiny fixture has no draft weights
  (inventoried separately from the text oracle). `breeze-cli::speculate`
  validates that fixture and rejects explicit depths 1/2 with a typed missing
  draft error, while depth 0 resolves disabled; CLI run-loop wiring is not added.

## Tests

`crates/breeze-models/tests/mtp.rs` (10 tests, failed first before `mtp` existed)
covers the acceptance `verify_ids` case (including truncation at verified
length), acceptance lengths zero through two with cold-replay checkpoint and
logit equality, serial mismatch commit, API error rollback preserving state and
logits, EOS replacement/matched/after positions plus finished-state refusal,
cancellation without state move, chunked prefill plus 16-position cursor
boundary mismatch, and depth/weight validation. The deterministic target model
records a rolling token-history hash in its checkpoint, so replaying wrong or
reordered tokens would fail checkpoint parity.
`crates/breeze-cli/src/speculate.rs` unit test validates the tiny draft fixture
(including the explicit shape-match flag).

## Blocked evidence and limits

- Actual Qwen4 MTP draft wiring (prior target stream normalization, separate
  next-committed embedding projection, shared hidden branches, draft layer/mixer
  scoring, separate draft KV/index cursor, aligned draft history during
  prefill) is **blocked and not implemented** because compatible Qwen4 draft
  weights are not present in the tiny fixture or available checkpoint. The
  verification state machine is exercised with a deterministic target model; it
  is not yet connected to `generate::Worker` or CLI `--mtp-depth`.
- Draft KV and scratch memory accounting before admission is **blocked** and not
  implemented; no admission reservation or cache-hit path against a real paged
  target is exercised. Exact Qwen4 serial output/state after each batch is
  blocked with the missing draft weights/target integration. The 16-position
  test is a cursor boundary on the deterministic model, not a paged-QSA test.
- Depth 0/1/2 comparison on M3 Max (draft acceptance, transfers, replay cost,
  peak memory, gross energy) and production latency/quality measurements are
  blocked by missing weights/hardware/power instrumentation. No performance,
  memory or energy claim is made; speculation stays disabled by default.
- Grammar-mask interaction and radix publishing of verified batches are future
  integration work and blocked in this baseline.

## Checks

- `cargo test -p breeze-models --test mtp` (10)
- `cargo test -p breeze-cli --lib speculate` (1)
- full workspace tests both modes, clippy, bare-metal, Linux metal check, policy
  and Python suites
