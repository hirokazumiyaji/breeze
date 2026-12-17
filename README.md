# Breeze

Breeze is a planned Rust inference engine for Apple Silicon Macs. Its first use case is running a coding agent locally while an editor, a compiler and containers share the same unified memory.

**Status** · Design and executable specification. The inference engine and CLI have yet to be implemented. The repository contains no benchmark results.

## What qualifies a release

For each target Mac, one configuration must finish equivalent jobs **faster and with fewer joules per job than both Ollama and llama.cpp**. It must also preserve the BF16 reference model's quality on the frozen evaluation suite and stay within its memory budget.

| Target | Default engine budget | Maximum | Reserved for the rest of the system |
| --- | ---: | ---: | ---: |
| M2 Pro · 32 GiB | 18 GiB | 20 GiB | 12–14 GiB |
| M3 Max · 48 GiB | 28 GiB | 32 GiB | 16–20 GiB |

The initial model is Qwen4-35B-A3B, text only. Its raw weights exceed both budgets. The design streams the required rows, reuses prompt state and verifies speculative tokens with the target model. Lower precision stays experimental. The [evaluation protocol](docs/design/evaluation.md) defines the quality tests, power measurement and comparison rules.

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

## License

[MIT](LICENSE)
