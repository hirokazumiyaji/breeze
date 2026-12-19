# Measurement producers

This document describes the producer path from a running OpenAI-compatible
endpoint to qualification rows. Energy remains an optional diagnostic.

## Breeze serve diagnostics

`breeze serve` now streams decoded content increments as tokens are committed
(no buffering until generation completes) and measures phase timings inside the
generation loop:

- `prefill_ns`: prompt prefill duration
- `ttft_ns`: time to the first committed output token (null if no token)
- `decode_ns`: first-token to end-of-generation duration
- `total_ns`: prefill through end-of-generation

Set `"breeze_diagnostics": true` in `/v1/chat/completions`. Non-streaming
responses include `"breeze_diagnostics"` with `prompt_ids`, `output_ids` and
the phase timings; streaming responses emit one final `breeze_diagnostics` SSE
event before `[DONE]`. The flag must be boolean. `tools/bench/client.py` records
this object on `Timing.diagnostics`.

## Measuring an endpoint

```sh
python3 tools/bench/measure.py \
  --endpoint http://127.0.0.1:8080 \
  --engine breeze \
  --model <served-model-id> \
  --machine m3-max \
  --workload short \
  --prompt 'Reply with exactly: hello' \
  --max-tokens 128 \
  --repetitions 1 --warmups 1 \
  --pid <server-pid> \
  --out report.json
```

`--engine` selects `breeze` (`breeze_diagnostics`), `ollama`
(`reasoning_effort: "none"`) or `llama.cpp` (`enable_thinking: false`,
`cache_prompt: false`) request options while using the same external streaming
client. The report contains per-run send/first-visible/finished/elapsed/TTFT
timestamps, usage, finish reason, content, server timings, failures, Breeze
diagnostics and a process-tree memory summary. Warm-up runs are retained
separately and never counted as measured jobs.

## Process memory sampler

```sh
python3 tools/bench/memory.py --pid <server-pid> --duration 2 --interval 0.05
```

`tools/bench/memory.py` samples the target process tree with `ps` for RSS and
VSZ, reads system swap (`sysctl vm.swapusage` on macOS or `/proc/meminfo` on
Linux), and reports per-process page faults on Linux. macOS `ps` does not expose
page faults, so that field is `null` with a reason. No values are synthesized.
`measure.py --pid` samples the same metrics while requests run.

## Qualification row builder

```sh
python3 tools/bench/measure.py --qualification-out rows.json \
  --weights-hash <sha256:...> --manifest-hash <sha256:...> \
  --settings-json '{"profile":"..."}' ...
```

The row builder produces latency, throughput and memory rows for
`tools/bench/qualify.py`:

- each row carries the immutable configuration digest over weights, manifest and
  settings, uncertainty, a unique raw-report `sha256` artifact hash,
  limitations, first failure and rerun command;
- latency/throughput rows require matching prompt/output token IDs across
  repetitions (Breeze provides them via `breeze_diagnostics`);
- missing token IDs block the timed rows instead of being filled in; memory rows
  pass only when a process-tree RSS sample exists;
- failed runs become fail rows with their raw error and rerun command.

Rows are self-measurement evidence, not a paired competitor comparison. A paired
row builder for `tools/bench/compare.py` and engine token-ID capture for
Ollama/llama.cpp still need to be added before controlled comparison rows can
qualify. Breeze now implements Muse Glimmer 1.5 and can load both Meta's packed
INT4 safetensors and Unsloth's UD-Q4_K_XL GGUF; measurement rows remain
single-engine until the paired comparison path is completed.

## Setup performed on the M3 Max

- llama.cpp repository: `/Users/hirokazumiyaji/src/github.com/ggml-org/llama.cpp`
  (built with CMake/Metal; binaries in `build/bin/`)
- Muse Glimmer 1.5 GGUF:
  - Unsloth `UD-Q4_K_XL`: `/Users/hirokazumiyaji/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`
  - earlier ggml-org `Q4_K_M`: `/Users/hirokazumiyaji/models/Muse-Glimmer-1.5-30B-Q4_K_M.gguf`
- Meta packed INT4 safetensors (Breeze): `/Users/hirokazumiyaji/models/Muse-Glimmer-1.5-30B-INT4`
- Ollama upgraded to `0.40.25-rc0`; `muse-glimmer-1.5:latest` installed (19 GB,
  NVFP4)
