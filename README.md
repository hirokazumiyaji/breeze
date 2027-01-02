# Breeze

Breeze is a Rust inference engine for Apple Silicon Macs. Its first use case is running a coding agent locally while an editor, a compiler and containers share the same unified memory.

**Status** · The local inference stack and qualification tooling are implemented. Full release qualification across both target Macs remains open. See the [qualification evidence](docs/results/qualification.md).

## What qualifies a release

For each target Mac, one configuration must finish equivalent jobs **faster than both Ollama and llama.cpp**. It must also preserve the BF16 reference model's quality on the frozen evaluation suite and stay within its memory budget. Energy measurement is an optional diagnostic when a calibrated AC meter is available; it is not required for qualification.

| Target | Default engine budget | Maximum | Reserved for the rest of the system |
| --- | ---: | ---: | ---: |
| M2 Pro · 32 GiB | 18 GiB | 20 GiB | 12–14 GiB |
| M3 Max · 48 GiB | 28 GiB | 32 GiB | 16–20 GiB |

The evaluation target is **Muse Glimmer 1.5 30B** (Apache-2.0). Breeze supports text inference on Apple Silicon with [native Q4_K Metal projections and batched prefill](docs/results/muse_glimmer_model.md). Q4_K weights are uploaded as lane-ordered 64-row tiles so decode reads contiguous weight regions, and full prompt batches use 64-token workgroups so each unpacked weight row serves twice as many tokens. The [evaluation protocol](docs/design/evaluation.md) defines the quality tests, timing/memory measurements, comparison rules and optional energy diagnostics.

## Run Muse Glimmer on Apple Silicon

Put the Unsloth UD-Q4_K_XL GGUF, `config.json` and `tokenizer.json` in the same directory. The optimized path is enabled by default on supported Macs. Set `BREEZE_MUSE_BACKEND=metal` to make a GPU setup failure visible during benchmarking.

```sh
model="$HOME/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL"
cargo run --release --locked -p breeze-cli -- run "$model" -p "Write a Rust function to reverse a string."
BREEZE_MUSE_BACKEND=metal cargo run --release --locked -p breeze-cli -- bench "$model" \
  --prompt-len 32 --gen-len 16 --runs 5 --context 256 --json | tee bench.jsonl
python3 tools/bench/muse_roofline.py "$model/config.json" bench.jsonl
```

The [roofline calculator](docs/results/muse_glimmer_model.md#hardware-and-workload-ceilings) estimates the fraction of peak throughput for dense Q4_K inference. It defaults to the 40-core M3 Max. Supply `--bandwidth-gbs` and `--fp32-tflops` to compare against a different hardware configuration.

[Rust completion measurements](docs/results/muse_glimmer_model.md#rust-completion-without-prompt-lookup) compare first-token latency, generation rate and total time against llama.cpp and Ollama on the same GGUF.

### Long coding sessions

For follow-up questions about the same files, keep one Muse Metal process running. Use the interactive command or the local chat completions server.

Q4_K prompts run in tiles of 64 tokens that round weights and inputs to FP16 and accumulate in FP32. The KV cache holds FP16 values. Rounding can change predictions, although [864 compared positions](docs/results/muse_glimmer_model.md#larger-prompt-tiles-and-matrix-attention) agreed on every next token. Set `BREEZE_MUSE_F16_PREFILL=0` to keep FP32 in both at 63% of the prompt speed.

```sh
BREEZE_MUSE_BACKEND=metal cargo run --release --locked -p breeze-cli -- run "$model" --context 32768 --max-tokens 2048 --prefix-cache
```

Muse Metal [drafts ahead](docs/results/muse_glimmer_model.md#drafts-from-the-longest-match) in `run` and `serve`. It copies up to eight tokens that followed the longest match in the request or the earlier output, and the model checks them together. The benefit depends on how much text recurs. A [draft model](docs/results/muse_glimmer_model.md#dflash2-draft-model) also speeds up new text: put `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` from [the same repository](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) into the model directory. Ten test prompts then ran at 62 instead of 23 tok/s. The CLI prints complete UTF-8 text as it becomes available. The standard `bench` command measures serial generation without drafts.

```sh
cargo run --release --locked -p breeze-cli -- run "$model" --context 32768 --max-tokens 2048 --prefix-cache
cargo run --release --locked -p breeze-cli --features serve -- serve "$model" --context 32768 --prefix-cache
```

Muse reasons in private before it answers. `run` writes the reasoning to standard error and the answer to standard output. `serve` returns them as `reasoning_content` and `content`. Both count towards the token limit.

Choose how long Muse reasons with `--reasoning-effort low`, `medium`, `high` or `xhigh`, which is the default. A request to `serve` can set its own `reasoning_effort`. With `low`, the answer to [one coding request](docs/results/muse_glimmer_model.md#reasoning-effort) began after 45 instead of 585 tokens. The effort is part of the instructions at the start of the prompt, so `--prefix-cache` cannot reuse a prompt with another effort.

Put stable instructions and source files first, then the changing question. With `--prefix-cache`, the worker goes on where an earlier prompt or its reply ended, even if you stopped that reply. Prompts that only begin in the same way share blocks of 64 tokens. The cache stays in the memory of that worker, unless `serve` also keeps it [on disk](docs/results/muse_glimmer_model.md#conversations-on-disk). [Several conversations](docs/results/muse_glimmer_model.md#several-requests-at-once) share it, and keep a common beginning once. Together they have room for one context. Use it only for a trusted single-user session. At 32,768 positions, KV storage for this checkpoint grows from 0.50 to 1.63 GiB. Set `breeze_diagnostics` to `true` on a local chat request to see `cached_prompt_tokens`. The [long-context measurements](docs/results/muse_glimmer_model.md#long-coding-prompts) separate initial processing from reuse.

Clients of `serve` should send the `reasoning_content` of earlier replies back. A reply matches only with its reasoning, and [follow-up questions](docs/results/muse_glimmer_model.md#follow-up-questions) then started to answer after 0.2 to 0.5 instead of 1.5 to 7.4 seconds. A reused reply rounds differently from a fresh prompt, which can change predictions.

Coding agents can work with Muse through `serve`, which accepts their tools and returns the calls that Muse writes. Set their base URL to `http://127.0.0.1:8080/v1` and the model to the ID from `/v1/models`. Tell them the size of the context, and leave the temperature out. Muse then [chooses its words](docs/results/muse_glimmer_model.md#replies-that-repeat-themselves) by chance, as its publisher recommends. With a temperature of 0, it takes the most likely ones. [Three agents](docs/results/muse_glimmer_model.md#coding-agents) fixed a bug, wrote a small program and reviewed a change. Their instructions took 16 to 57 seconds to process at the start and later prompts 0.2 to 11 seconds. The instructions stay in the cache for the next session, which took 16 instead of 88 seconds with OpenCode in the same folder. OpenCode asks for a title first, which is faster with [a lower effort](docs/results/muse_glimmer_model.md#coding-agents).

Up to nine requests [run at the same time](docs/results/muse_glimmer_model.md#several-requests-at-once) with `--prefix-cache`, so two agents or an agent with subagents can share one server. Short requests start within seconds while others read long prompts, and common instructions are processed once. Replies that are written at the same time share the work. Two of them got 70 instead of 43 tokens/s together, and eight 132 instead of 40. Give the server room for all of them, but tell each agent its own limit. For example, `--context 65536` for two agents with 32,768 each takes 2.3 GiB more, or 0.4 GiB with a disk cache. If the room is not enough, some agents wait until others are done.

Add `--disk-cache 20G` to `serve --prefix-cache`, and conversations [survive a restart](docs/results/muse_glimmer_model.md#conversations-on-disk) of the server. The next answer in a conversation of 20,000 tokens then began after 4 instead of 40 seconds, and a new session of an agent took 9 instead of 68. The files are in `~/Library/Caches/breeze/conversations`, which only you can open. They cover all of a conversation: the instructions, your questions, the files that the agent reads and its replies. A thousand tokens take 74 MB. Above the limit, the server deletes what was not used for the longest time. You can delete the folder yourself, too. In return, the server needs [less memory](docs/results/muse_glimmer_model.md#less-memory): 5.5 GiB less with `--context 131072`. This works if the limit has room for the whole context, which takes 72 KiB per position.

A chat with `run` leaves the reasoning out. With `--prefix-cache`, it processes each answer right after printing it, while you read. The next reply then began after 0.2 instead of 1.7 to 11.8 seconds.

### Pictures

`serve` also reads pictures. Put `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` from [the same repository](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) into the model directory and start the server again. It then needs 2 to 3 GiB more memory. PNG and JPEG files with up to 8,000 pixels on a side can be part of a question or the result of a tool.

Muse answered [eight questions](docs/results/muse_glimmer_model.md#pictures) about screenshots, a chart, a list and a photo correctly. A large screenshot takes about 2,000 tokens, and the answer began after 12 seconds. Further questions in the same conversation begin as soon as without pictures. Text that is small on a large screen may be read wrongly, so send only the part that matters if every character counts.

### Claude Code

`serve` also answers the [Messages API](docs/design/serving.md#messages-api), so Claude Code can work with Muse. Its instructions have about 12,000 tokens and its tasks grow long. So stop a server that is still running, start one with a large context, and let it keep conversations on disk:

```sh
cargo run --release --locked -p breeze-cli --features serve -- serve "$model" \
  --context 131072 --prefix-cache --disk-cache 20G
```

The server takes about 21 GB of memory. Five minutes after the last request, other programs can use a part of it.

Save these settings as `~/breeze.json`, and start `claude --settings ~/breeze.json` in the folder of your project. Sessions without this option stay as they are.

```json
{
  "effortLevel": "medium",
  "permissions": { "disableAutoMode": "disable" },
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:8080",
    "ANTHROPIC_AUTH_TOKEN": "local",
    "ANTHROPIC_MODEL": "muse",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "muse",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "muse",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "muse",
    "ANTHROPIC_DEFAULT_FABLE_MODEL": "muse",
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "131072",
    "CLAUDE_STREAM_IDLE_TIMEOUT_MS": "1800000",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "CLAUDE_CODE_DISABLE_TERMINAL_TITLE": "1",
    "CLAUDE_CODE_DISABLE_AGENT_PROGRESS_SUMMARIES": "1"
  }
}
```

The settings turn off the auto mode for permissions, because it needs a safety check that Breeze does not offer. Your own rules for permissions still apply. They also turn off the title of the terminal and the short notes on what subagents are doing, because Muse would write them while you wait. The server accepts any token and any name for the model. But if Claude Code knows the name, it ignores the size of the context.

With the effort `medium`, Muse reasons less than with `high`, the default of Claude Code. [Our tasks](docs/results/muse_glimmer_model.md#claude-code) were ready at least a quarter sooner, and the results were nearly as good. Add `--effort low` to the command to be faster still, but expect more wrong details. If you change the effort during a conversation, Muse reads all of it again.

Several sessions can share the server. A reply may then pause for more than ten minutes, and Claude Code would give up. With the idle timeout in the settings, it waits for 30 minutes.

The very [first answer](docs/results/muse_glimmer_model.md#claude-code) began after about 50 seconds, because Muse has to read the instructions. Later sessions began to answer after 0.6 seconds in the same folder and after 5 in another one. When the server had been started again, both took 5 to 8 seconds, and `claude --continue` with 20,000 tokens 4 instead of 40. With 120 skills, 12 agents, three MCP servers and four hooks, the first answer began after 81 seconds and later ones after 6 to 15. A small change to a Python module with its tests took about two minutes.

At about 98,000 tokens, Claude Code asks for a summary of the conversation and goes on with it. This takes [two to four minutes](docs/results/muse_glimmer_model.md#claude-code).

[Pictures](#pictures) work if their file is in the model directory, but web search does not. Anthropic [does not support](https://code.claude.com/docs/en/llm-gateway) Claude Code with models of others, so an update may break this. It worked with version 2.1.358.

### Codex

`serve` also answers the [Responses API](docs/design/serving.md#responses-api), so Codex can work with Muse, too. Start the server in the same way as [for Claude Code](#claude-code). Save these settings as `~/.codex/breeze.config.toml`, and start `codex -p breeze` in the folder of your project. Sessions without this option stay as they are.

```toml
model = "muse"
model_provider = "breeze"
model_context_window = 120000
model_reasoning_effort = "medium"

[model_providers.breeze]
name = "Breeze"
base_url = "http://127.0.0.1:8080/v1"

[model_providers.breeze.capabilities]
remote_compaction = "v2"
```

Codex warns that it does not know the model. This does no harm. To see how Muse reasons, add `show_raw_agent_reasoning = true` at the top.

When 90% of `model_context_window` are full, Codex asks for a summary to go on with. With the last setting, Muse can write it without reading everything again. At 107,000 tokens, this took [42 instead of 598 seconds](docs/results/muse_glimmer_model.md#codex). If what the last commands printed leaves no room for the summary, the server leaves it out, and Muse may have to run them again. To make this rare, keep `model_context_window` about 11,000 tokens smaller than the context of the server.

If Codex stops because it ran out of room, enter `/compact` and ask again. You can open a session of `codex exec` for this with `codex -p breeze resume --include-non-interactive`.

The very first answer began after 43 seconds. Later sessions began to answer after 0.6 seconds in the same folder and after 2.5 in another one. When the server had been started again, they took 1.5 and 2.5 seconds, and `codex exec resume` with 19,000 tokens 4 instead of 51. With 120 skills, three MCP servers and long rules, the first answer began after 151 seconds and later ones after 0.5 to 2.6. A small change to a Python module with its tests took about 80 seconds.

[Pictures](#pictures) work if their file is in the model directory, but web search and answers with a JSON schema do not. It worked with version 0.179.0.

## Implementation rules

- Keep domain logic and model math in `no_std` crates. Isolate files, threads, networking and GPU access in host adapters.
- Start the portable crates with zero external runtime dependencies. Justify each host dependency and its transitive cost.
- Forbid `unsafe` and explicit cloning throughout first-party Rust, with [one exception](docs/design/rust.md#the-unsafe-exception) for Metal kernels. Borrow inputs, move ownership and reuse bounded storage.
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

The workspace contains five members: `breeze-core`, `breeze-models`, `breeze-metal`, `breeze-msl` and the `breeze` binary in `breeze-cli`. With the stable toolchain and the bare-metal target installed, run these commands from the repository root:

```sh
rustup target add thumbv7em-none-eabi
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features --locked --no-deps -- -D warnings
cargo test --workspace --locked
cargo check --locked --lib --no-default-features --target thumbv7em-none-eabi -p breeze-core -p breeze-models
tools/check-rust-policy.sh
tools/check-rust-policy.sh --self-test
```

CI runs the same checks on Linux and macOS. The Rust policy script rejects unsafe code outside that exception, `Clone` declarations and calls, and forbidden dependencies in first-party Rust. Its self-test exercises deliberately invalid fixture snippets.

## Release qualification

Release eligibility is decided by `tools/bench/qualify.py` from joined evidence:
`python3 tools/bench/qualify.py --evidence evidence.json` prints JSON whose
`matrix` field holds the Markdown matrix (`| jq -r .matrix`); it exits 0 pass,
1 fail, 2 blocked/inconclusive. See
[qualification evidence](docs/results/qualification.md); no default promotion or
speedup is claimed until all target-machine rows pass simultaneously.

## License

[MIT](LICENSE)
