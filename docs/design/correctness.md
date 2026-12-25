# Functional domain design and verification

## Decisions and effects

The worker serializes commands. Each bounded context owns a small vocabulary and a pure decision function. Place the rules in the owning crate. Depend on immutable observations and value types across boundaries. Do not build a repository layer, event store or service per concept.

| Context | Values and decisions | Effects outside the decision |
| --- | --- | --- |
| Model import | `TensorSpec`, `ByteRange`, `Encoding`. Validate shape, packing and revision to create a `ValidatedIndex`. | Open files, hash, fill bounded windows and write converted rows. |
| Capacity | `Bytes`, `Profile`, `Reservation`. Checked arithmetic either grants the full plan or identifies the first deficit. | Read OS counters, allocate device buffers and release idle windows. |
| Prefix ownership | `PageId`, `Lease`, `Checkpoint`. Share complete immutable snapshots and retire only unpinned generations. | Copy state, wait for GPU fences and reclaim buffers. |
| Generation | `TokenId`, `Position`, `Candidate`, `CommittedToken`, `Session`. Only the target or a singleton allowed set authorizes output. | Run kernels, ask the grammar adapter for allowed IDs, publish committed bytes. |
| Evaluation | `RunIdentity`, `PairedBlock`, `Verdict`. Incomplete evidence cannot qualify. | Read traces, obtain meter readings, render a report. |

Make validated values with private fields and fallible constructors. Use distinct newtypes for bytes, positions and IDs. Use enums for mutually exclusive phases. Keep the active request generation and submission ID in completion events. A delayed event for another generation cannot mutate the new request. Return a typed domain error without effects on an invalid transition.

```rust
fn decide(state: &Session, command: Command) -> Result<Transition, DomainError>
struct Transition {
    next: Session,
    effects: [Option<Effect>; 4],
}
```

Session contains small control values and immutable handles. Return at most four ordered effects per decision. Reject excess effects before changing state. The shell installs the next state, executes effects in order and returns success, failure or cancellation as a new command. A reservation precedes a dispatch. Commands that depend on GPU data wait for its completion event. On failure drain pins and discard unpublished state. Keep physical buffers outside the pure state. The transport accepts only a committed value. Serializing a candidate should be a type error.

## Executable abstraction

[session.qnt](../specs/session.qnt) models one request at a time, one reusable prefix, two page units, one pending target check, a binary token domain and three expected target decisions. A cold start owns two units. A hit borrows one cached unit and owns one. A submit advances private model and grammar cursors. Completion either accepts the proposal or restores and consumes the correct replacement atomically. The independent `pending` variable witnesses outstanding device work. Cancellation leaves its resources live through the fence.

| Quint transition / observation | Production command or projection |
| --- | --- |
| `start(false)`, `start(true)` | Admit a cold request or restore a matching checkpoint. Project charged units and borrowing. |
| `submit(i)` | Stage a candidate. Record its ID and one outstanding verification batch. |
| `complete` | Resolve the target. Project `accept` or `replace` only after the corrected state exists. |
| `cancel`, `fence`, `release` | Stop publication, acknowledge the final device completion, release the lease in that order. A ready cancellation needs no fence. |
| `finish`, `evict` | Return to idle with a reusable prompt snapshot, or remove an unborrowed snapshot. |

`budget` bounds charged units. `holdsLease` ties borrowing and ownership to phase and the independent device witness. `committed` requires output to equal a prefix of the target, with at most one speculative cursor advance and aligned grammar state. `safe` conjoins all three. Simulate, then check the finite graph with TLC using [Quint](https://quint.sh/docs/getting-started), Node and JDK 21. Install the CLI in a temporary directory.

```bash
tools_dir=$(mktemp -d)
npm install --prefix "$tools_dir" --ignore-scripts @informalsystems/quint@0.35.0
export PATH="$tools_dir/node_modules/.bin:$PATH"
export QUINT_HOME="$tools_dir"
gh release download v0.62.4 --repo apalache-mc/apalache --pattern apalache.tgz --dir "$tools_dir"
echo "8ac8488422c30d552735bae11b92a2d014d8e02e8608702acc08f9a2d8a9abb2  $tools_dir/apalache.tgz" | shasum -a 256 -c -
mkdir -p "$tools_dir/apalache-dist-0.62.4"
tar -xzf "$tools_dir/apalache.tgz" -C "$tools_dir/apalache-dist-0.62.4"
cp docs/specs/session.qnt "$tools_dir/"
(
  cd "$tools_dir" || exit 1
  quint typecheck session.qnt
  quint test session.qnt --backend=typescript
  quint run session.qnt --backend=typescript --seed=17 --max-samples=1000 --max-steps=30 --invariant=safe --verbosity=1
  quint verify session.qnt --backend=tlc --invariant=safe --verbosity=3
)
```

The compiler starts a temporary Apalache service on port 8822. Use an isolated development or CI environment. On 2026-12-17 the three examples passed and TLC generated 96 states, found 57 distinct states at graph depth 17, emptied its queue and found no invariant violation. Four independent mutations were caught by simulation with the seed and bounds above. Remove the borrowing check on eviction, remove the outstanding-work guard on release, append an unverified draft, or ignore cached cost on admission to reproduce each failure separately.

This checks safety within the finite abstraction. It does not prove progress, floating-point accuracy, physical memory residency or equivalence of the future Rust and Metal implementation. Test progress under explicit assumptions that each submitted operation finishes or reports failure and that a disconnected sink is cancelled.

## Refinement and property tests

Export replay inputs with `quint run session.qnt --backend=typescript --seed=17 --max-samples=64 --max-steps=30 --n-traces=64 --invariant=safe --out-itf='session_{seq}.itf.json'`. Decode ITF integer and sequence representations in the test adapter. Use the next state's `last` and draft ID to drive commands. Supply target IDs from the fixed reference sequence independently. Compare phase, lease, cached flag, output IDs, both cursors and pending work after every step. Never assign the expected state to the system under test. Preserve one minimal trace per transition, including replacement and cancellation in flight. Assert coverage before accepting the replay suite.

Use deterministic generated inputs in the test harness. Add `proptest` as a dev dependency only when its strategies and shrinking justify the added dependencies. Run at least 256 cases per property on pull requests and 4096 on scheduled runs. Store minimized inputs, regression seeds, command line, feature flags and the first differing state. Shrink command sequences, dimensions, values and chunk boundaries. Generate valid histories by construction and inject one invalid action into separate histories. Compare to a simple independent reference, such as a vector of live pages or an uncompressed token log.

| Generator | Required property |
| --- | --- |
| Lengths near 0, row boundaries, page edges and u64 limits | Accepted byte spans stay inside the file and planned buffers never overlap during overlapping lifetimes. No overflow or panics. |
| Finite values, constant groups, partial rows, 2/3/4/6-bit codes | Packing codes round-trips exactly. Dequantization agrees with an independent stored-scale oracle including rounding and saturation. |
| Token sequences with EOS, different chunk splits and divergent prefixes | Chunked and cold execution agree. Cached replay restores every state component. Pinned pages survive eviction and stale generations are rejected. |
| Draft lengths, grammar masks, stop markers, disconnects, reordered completion IDs | No rejected token escapes. Committed IDs equal serial constrained decoding. Cancellation releases exactly once after completion. |
| Random requests of several clients, disconnects and a KV cache that is too small for all | Every reply equals that of a model that reads everything. No request changes the text of another one, and all of them end. |
| Meter gaps, duplicate blocks, unequal jobs and missing comparison rows | An invalid comparison never yields a passing verdict. Unit conversion and energy integration match analytic traces. |

Any new state transition changes the model, replay mapping and tests in the same change. A model counterexample or a shrunk Rust failure becomes a permanent named regression. Numerical comparisons and hardware runs remain independent gates.
