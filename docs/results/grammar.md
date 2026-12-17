# Structured JSON constraints and forced-span evidence

## Feature boundary and engine

- `breeze-cli` gains an opt-in `structured` Cargo feature (no new dependency).
  `src/grammar.rs` is compiled only with that feature; the default build excludes
  it. The engine is a strict first-subset JSON schema implementation:
  closed objects with required named properties, nested objects, bounded arrays
  (maxItems required), strings/enums, booleans, integers and numbers. Unknown
  keywords, `$ref`/unions, unbounded arrays, schemas over 64 KiB and nesting over
  16 are rejected up front.
- llguidance was evaluated in the design but **not adopted** in this change: no
  new third-party dependency was added under the Rust dependency policy, and the
  offline environment cannot validate its required feature set. A future
  replacement must preserve the `Constraint`/`forced_span` contract and exact
  raw token-byte mapping.
- `Constraint::{allowed, commit, checkpoint, restore}` maintains raw committed
  bytes, exposes a `TokenMask` over a `TokenTable` (including duplicate byte
  encodings), permits EOS only at an accepting state, serializes/restores state
  for grammar rollback, and independently validates a final UTF-8 JSON value via
  the JSON parser plus recursive schema validation.
- `forced_span(&Constraint, usize)` returns only singleton legal token IDs,
  capped at 32; it excludes EOS, stops on partial spans/branching/empty masks
  and refuses limits above 32. The caller consumes forced IDs through the target
  model in causal order and advances the grammar for every committed ID.
- `generate_constrained_greedy` (feature-gated) masks greedy logits, rejects
  empty masks and non-finite logits, counts forced versus evaluated IDs, consumes
  forced spans without logit evaluation, handles EOS/stop tokens and length
  limits, and never commits grammar state before consuming a selected token.
  `speculate::apply_verified_tokens` commits only verified target IDs, so a
  rejected draft proposal never enters grammar state; grammar checkpoints allow
  restore on rollback.
- `fixtures/quality/schema.json` is the nested strict schema fixture used by
  tests (escaped enum delimiter, bounded array of nested objects, integer,
  number, boolean, string enum).

## Evidence

`crates/breeze-cli/tests/schema.rs` (6 tests, run with
`--features structured`) covers:

- acceptance `assert_eq!(fast_forward(&case)?.tokens, serial_masked(&case)?.tokens)`
  for `{"ok":true}` using a byte/multi-byte token table, including finish reason,
  stop token, completion count, and forced (7) versus evaluated (2) counts versus
  serial (0 forced, 9 evaluated); shorter length-limit behavior; partial/forced
  spans;
- nested fixture decoding with escaped delimiter `a\"b`, partial EOS illegality,
  EOS acceptance only at completion, finished-state refusal, independent final
  validation, and missing-required/closed-object/invalid-enum rejection;
- duplicate byte encodings (both IDs permitted, no forced singleton), empty
  masks, illegal EOS and model EmptyMask refusal;
- partial spans and limit bounds (3-token partial, 6-token full, EOS-only stop,
  limit 33 rejection);
- unknown keyword, unbounded array, >16 nesting and >64 KiB schema rejection;
- a draft rejected midway through an object: only verified accepted IDs are
  committed to the grammar, rejected candidate 99 is rejected, a legal token is
  committed then checkpoint restore actually rolls the committed bytes back,
  and accepted replacement tokens commit while the MTP target model
  state/checkpoint advances independently;
- all four combinations of serial/verified (MTP) and forced-span off/32 against
  the deterministic target model: tokens, finish reason, stop token, completion
  count, forced counts and evaluated counts match;
- array `maxItems` and all-properties-seen dead-end commas are rejected; UTF-8
  lead/continuation validation rejects invalid bytes; `\u` partial hex and high
  surrogate low-prefix dead ends are rejected; integer enum prefixes are
  incomplete until exact; minus prefix is rejected for positive-only integer
  enums and allowed/constraint-checked for negative enums; huge integer syntax
  passes grammar and independent validation.

## Blocked evidence

- Default-build exclusion is verified by running the default workspace tests and
  checking the structured test target is cfg-gated; a separate dependency-tree
  binary-size audit for `structured` (llguidance comparison) is blocked because
  llguidance is not included in this offline change. The fail-first run for
  `schema.rs` was not separately observed (the engine was wired before the test
  file was added); the acceptance assertions are covered by the test suite.
- The mask engine re-parses the committed byte prefix per candidate token;
  commit now checks only the appended token and generation reuses the
  forced-span mask, but an incremental parser state machine for full-vocabulary
  production throughput remains future work and hardware performance is blocked.
- Full Qwen4 constrained serial decoding with MTP and forced spans toggled
  independently, end-to-end positive/negative/length behavior on a real model,
  and GPU/hardware/energy measurements are blocked by missing full checkpoint
  and target hardware. The engine tests use synthetic token tables and a
  deterministic target model; no quality or performance claim is made.
- Real tokenizer table construction via `TokenTable::from_qwen4()` exists behind
  the feature but is not exercised against a full model checkpoint here.

## Checks

- `cargo test -p breeze-cli --features structured --test schema` (11)
- default workspace tests/clippy/bare-metal, `--all-features` workspace tests,
  policy and Python suites
