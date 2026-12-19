# Breeze

Breeze is a planned Rust inference engine for Apple Silicon Macs. Its first use case is running a coding agent locally while an editor, a compiler and containers share the same unified memory.

**Status** · The local inference stack and qualification tooling are implemented; full-model measurements on both target Macs remain blocked. See the [qualification evidence](docs/results/qualification.md).

## What qualifies a release

For each target Mac, one configuration must finish equivalent jobs **faster than both Ollama and llama.cpp**. It must also preserve the BF16 reference model's quality on the frozen evaluation suite and stay within its memory budget. Energy measurement is an optional diagnostic when a calibrated AC meter is available; it is not required for qualification.

| Target | Default engine budget | Maximum | Reserved for the rest of the system |
| --- | ---: | ---: | ---: |
| M2 Pro · 32 GiB | 18 GiB | 20 GiB | 12–14 GiB |
| M3 Max · 48 GiB | 28 GiB | 32 GiB | 16–20 GiB |

The evaluation target direction is **Muse Glimmer 1.5 30B** (Apache-2.0): Ollama and llama.cpp measurements use that model, and the planned model port replaces the earlier Qwen4-35B-A3B target. The current portable model implementation and tiny fixtures still implement the Qwen4 contract; porting Muse Glimmer 1.5 is required before Breeze itself can be measured against it. The [evaluation protocol](docs/design/evaluation.md) defines the quality tests, timing/memory measurements, comparison rules and optional energy diagnostics.

## Implementation rules

- Keep domain logic and model math in `no_std` crates. Isolate files, threads, networking and GPU access in host adapters.
- Start the portable crates with zero external runtime dependencies. Justify each host dependency and its transitive cost.
- Forbid `unsafe` and explicit cloning throughout first-party Rust. Borrow inputs, move ownership and reuse bounded storage.
- Check state transitions with Quint, replay traces against Rust and preserve minimized property-test failures.

See the [Rust policy](docs/design/rust.md) for the exact boundaries and enforcement checks.

## Start contributing

Follow the [roadmap](https://github.com/hirokazumiyaji/breeze/issues/1) or open the [first implementation task](https://github.com/hirokazumiyaji/breeze/issues/2). The [implementation plan](docs/implementation-plan.md) maps all 29 tasks to files, prerequisites, acceptance examples and verification commands.

| Read | For |
| --- | --- |
| [Architecture](docs/breeze_rust_metal.md) | Scope, budgets, crate ownership and delivery phases |
| [Model contract](docs/design/model.md) | Checkpoint identity, tokenization, packing and layer math |
| [Runtime](docs/design/runtime.md) | Memory admission, Metal work and hybrid prefix caching |
| [Serving](docs/design/serving.md) | Token commitment, structured output, CLI and local API |
| [Correctness](docs/design/correctness.md) | Functional domain design, executable invariants and property tests |

## Run the specification today

With Node.js and npm installed, run these commands from the repository root. They use a temporary directory and require neither a GPU nor model weights.

```sh
tools_dir=$(mktemp -d)
npm install --prefix "$tools_dir" --ignore-scripts @informalsystems/quint@0.35.0
quint="$tools_dir/node_modules/.bin/quint"
"$quint" typecheck docs/specs/session.qnt
"$quint" test docs/specs/session.qnt --backend=typescript
"$quint" run docs/specs/session.qnt --backend=typescript --seed=17 --max-samples=1000 --max-steps=30 --invariant=safe --verbosity=1
```

Expect three passing examples and no invariant violation in the simulation. The [full model-checking procedure](docs/design/correctness.md#executable-abstraction) explores the finite state graph with TLC. These checks cover the session model. Engine correctness and performance require separate evidence.

## Run the Rust checks

The workspace contains four members: `breeze-core`, `breeze-models`, `breeze-metal` and the `breeze` binary in `breeze-cli`. With the stable toolchain and the bare-metal target installed, run these commands from the repository root:

```sh
rustup target add thumbv7em-none-eabi
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features --locked --no-deps -- -D warnings
cargo test --workspace --locked
cargo check --locked --lib --no-default-features --target thumbv7em-none-eabi -p breeze-core -p breeze-models
tools/check-rust-policy.sh
tools/check-rust-policy.sh --self-test
```

CI runs the same checks on Linux and macOS. The Rust policy script rejects unsafe code, `Clone` declarations and calls, and forbidden dependencies in first-party Rust. Its self-test exercises deliberately invalid fixture snippets.

## Release qualification

Release eligibility is decided by `tools/bench/qualify.py` from joined evidence:
`python3 tools/bench/qualify.py --evidence evidence.json` prints JSON whose
`matrix` field holds the Markdown matrix (`| jq -r .matrix`); it exits 0 pass,
1 fail, 2 blocked/inconclusive. See
[qualification evidence](docs/results/qualification.md); no default promotion or
speedup is claimed until all target-machine rows pass simultaneously.

## License

[MIT](LICENSE)
