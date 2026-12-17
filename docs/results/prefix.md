# Shared hybrid prefix checkpoint evidence

## Radix tree and checkpoint helpers

- `breeze-models::radix` provides `CacheKey` (model/tokenizer/weight hashes, KV
  encoding, numerical policy, positional settings and draft mode),
  `PrefixCheckpoint` (exact 512-boundary tokens, full model checkpoint, optional
  projected logits and page-chain accounting), `Lease`, `RadixError` and
  `RadixCache::{lookup, publish, release, evict_one, lease_checkpoint,
  lease_logits}`. Token edges are split on divergence, snapshots are stored at
  complete 512-token boundaries only, and the cache holds at most four full
  snapshots. Lookup walks actual token IDs (not just hashes), validates the full
  key identity and pins the longest complete matching checkpoint. Publishing
  evicts unpinned snapshots by least recent use and returns `AllPinned` when all
  snapshots are pinned; `AlreadyPinned` prevents replacing a pinned entry.
- `breeze-models::qwen4::checkpoint` adds `capture_prefix`, `restore_prefix` and
  `project_exact` over `Model::checkpoint`/`Model::restore`: capture requires a
  512-token boundary, restore borrows a complete checkpoint lease, and exact
  hits project stored logits without replaying the last token.
- `breeze-cli::worker::ReclaimWorker` now hosts a `RadixCache` with prefix
  publish/lookup/release/evict methods alongside idle reclamation; production
  `generate::Worker` / CLI run-loop wiring remains blocked and not claimed.

## Evidence

`crates/breeze-models/tests/prefix.rs` (9 tests) covers:

- fail-first: the test importing `radix` and `qwen4::checkpoint` failed before
  the modules existed;
- acceptance `warm(&prompt)?.tokens == cold(&prompt)?.tokens` with a cursor
  model, including restored cursor and exact projected logits without calling
  `advance` again;
- edges split around 511/512/513 tokens, shared prefix nodes/checkpoints,
  page-chain metadata accounting and rejection of empty/non-boundary publishes;
- identical keys with different token histories and mutated-token lookups
  compare actual token IDs and never return another entry; mismatched
  model/tokenizer/settings keys are rejected;
- same-key republish and a publish-order regression test: evicting A's
  1024-token snapshot before inserting the new 512-token parent must recreate
  the path, whereas the old insert-before-evict order would prune the new parent
  and orphan the snapshot; failed publish not growing nodes, and eviction
  dropping stored payload bytes;
- four-snapshot limit, LRU eviction of unpinned entries only, all-pinned
  rejection and release allowing eviction;
- rejected publishes leaving the checkpoint count unchanged, released then
  evicted snapshots no longer available, and evicting a 512 checkpoint merging
  its single-child 1024 chain back to one node;

`crates/breeze-cli/src/worker.rs` includes a unit test that the worker hosts the
radix cache and pins/releases exact prefix leases.

## Limits and blocked evidence

- The radix tree stores one full snapshot per boundary node and shares tree
  nodes/snapshot entries for the same prefix; the opaque Qwen4 checkpoint bytes
  still contain the complete hybrid state, so true page-level deduplication
  inside checkpoints is **not yet implemented and blocked rather than claimed**.
  The page-chain fields record metadata only.
- The cache holds tokens, checkpoints and optional projected logits; it contains
  no grammar, client or response state, so no grammar leakage path exists in
  this structure (a full serving integration test is blocked).
- Full Qwen4 real-model warm/cold full-state replay, TTFT, snapshot cost, joules
  for reused turns, and the Quint lease projection comparison are **blocked**
  in this environment (no full checkpoint/paired benchmark/Quint prefix tree
  projection available). No performance or energy claim is made from the cursor
  model tests.
- Full hardware and 30-minute workload measurements remain blocked as recorded
  in the other result documents.

## Checks

- `cargo test -p breeze-models --test prefix` (9)
- `cargo test -p breeze-cli --lib worker` (6)
- full workspace tests both modes, clippy, bare-metal, Linux metal check, policy
  and Python suites
