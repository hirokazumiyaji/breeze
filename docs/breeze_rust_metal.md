# Breeze design for Apple Silicon

Breeze is a local Rust and Metal inference engine for coding agents. The first release must use less energy per completed job, respond faster than both Ollama and llama.cpp, and preserve the reference model's output quality on the same workload. It must also leave enough unified memory for an IDE, a compiler, containers and an agent. **These are simultaneous targets. None has been measured yet.**

The default path preserves source weights and uses the full model to verify predictions. Reducing precision can change the result. Each lower-precision candidate needs independent quality and energy evidence.

## Start here

| Document | What to use it for |
| --- | --- |
| [Rust boundaries and ownership](design/rust.md) | Enforce portable crates, minimal dependencies and the bans on unsafe code and cloning. |
| [Domain rules and Quint model](design/correctness.md) | Check admission, token commitment and cancellation. Replay the same transitions in Rust and generate edge cases. |
| [Model and artifacts](design/model.md) | Pin the checkpoint, build the tokenizer, convert weights and implement a numerically checkable forward pass. |
| [Runtime and memory](design/runtime.md) | Plan residency, schedule Metal work, reclaim pages and reuse complete hybrid state. |
| [Generation and serving](design/serving.md) | Define token commitment, speculation, JSON constraints, CLI commands and the local API. |
| [Evaluation protocol](design/evaluation.md) | Freeze quality tests, measure wall energy and latency, and decide whether a configuration qualifies. |
| [Implementation plan](implementation-plan.md) | Find the first unblocked issue, its files, interfaces, tests and handoff. |

## Scope and budgets

| Target | Nominal bandwidth | Reserve for other work | Default / highest engine budget | Desired resident model | Scheduling profile |
| --- | ---: | ---: | ---: | ---: | --- |
| M2 Pro, 32 GiB | 200 GB/s | 12–14 GiB | 18 / 20 GiB | 14–16 GiB | `EcoStream` |
| M3 Max, 48 GiB, 40 GPU cores | 400 GB/s | 16–20 GiB | 28 / 32 GiB | 22–26 GiB | `BalancedFast` |

Use binary memory units throughout, including the CLI suffix `G`. Bandwidth is a hardware descriptor, never an estimate of achieved throughput. These are process budgets with admission checks and runtime monitoring. macOS controls physical residency. A sampled breach fails qualification even if the engine subsequently recovers.

The first model is the **text** path of [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8). Scope includes prompt ingestion, greedy generation, a single active sequence, multi-turn reuse, JSON Schema and function calls. Exclude image/video input, training, distributed execution and public network hosting. Other model families should supply a new model implementation and fixtures without changing the scheduler or CLI.

## Ownership and dependency direction

```text
breeze-cli ──┬──► breeze-models ──► breeze-core
             ├──► breeze-metal  ──► breeze-core
             ├──► breeze-msl
             └────────────────────► breeze-core
```

| Workspace member | Owns | Runtime environment |
| --- | --- | --- |
| `crates/breeze-core` | Shapes, checked byte ranges, packing, budget decisions, transitions and page IDs | `no_std`, no allocator or external crates |
| `crates/breeze-models` | Qwen4 graph, tensor roles, stream mixing, state, draft head and radix tree | `no_std` with bounded `alloc`, only `breeze-core` |
| `crates/breeze-metal` | Device and queue, pipeline cache, reusable scratch arena, buffer lifetimes and profiling | macOS with a safe GPU adapter |
| `crates/breeze-msl` | Metal source kernels that WGSL cannot express | macOS with the same GPU adapter |
| `crates/breeze-cli` | One `breeze` executable, file reads, conversion, tokenization, execution adapter, worker, optional serving and constraints | Host `std` |

Forbid unsafe code and cloning throughout first-party Rust, except for the one `unsafe` block in `breeze-msl`. Use borrowed spans and move-only leases. Require evidence for each third-party dependency. The [Rust policy](design/rust.md) defines the build and test boundaries.

Use Rust edition 2024 and commit the workspace lockfile. Put developer-only reference generation and measurement tools in `tools/`. A deployed binary embeds its shader sources, reads local model data and never invokes Python or fetches remote model code. Keep reference CPU math in tests. Access to macOS and Metal APIs stays behind platform boundaries so format, scheduler and transcript tests can run without a GPU.

Apply functional domain-driven design inside these boundaries. Pure functions decide what may happen, and the worker performs I/O and returns completion events. The [executable session specification](specs/session.qnt) defines safety properties. Trace replay and property-based tests check the implementation against them.

## Execution contract

1. Resolve a local directory, inspect metadata, verify the model revision and build a memory plan before touching bulk weights. Report the plan, selected optimizations and estimated peak to stderr.
2. Create one worker that owns the Metal device, model, active state and caches. The caller submits a bounded request. The worker encodes the transcript, checks capacity and restores an exact prefix if available.
3. Prefill the unmatched suffix in chunks. Advance every stateful layer for each committed input. Select the next token only from valid vocabulary entries. Emit only tokens the target model or a deterministic grammar has committed.
4. On termination, drain submitted work, release request-owned pages and keep only explicitly published cache entries. Wait for work or the idle deadline without polling.

No implicit downgrade in weight or cache precision, context truncation, layer skipping or approximate expert pruning is allowed to satisfy a memory or time limit. If the only qualifying execution cannot fit, return the offending component, requested bytes and cap. Record the configuration as blocked.

## Delivery order

| Phase | Original planning estimate | Evidence required to leave the phase |
| --- | --- | --- |
| 1. Reference and baseline | 2–3 weeks | Tiny and full-model traces, one-token and multi-token runs on both Macs, baseline energy, throughput and RSS records or an explicit blocker per missing run. |
| 2. Memory and kernels | 3–4 weeks | Bounded allocations and reclamation under a build workload, kernel parity and isolated quality/energy results for each precision candidate. |
| 3. Reuse and speculation | 2–3 weeks | Identical target decisions with cold or warm prefixes, accepted or rejected drafts, and measured cost per useful token. |
| 4. Agent integration | 2 weeks | Local HTTP and socket transcripts, schema and tool round trips, and the complete side-by-side qualification matrix. |

These estimates predate the stricter energy and quality checks. They set sequencing expectations only. A recorded blocker allows independent engineering work to continue. It never counts as a passing comparison.
