# Release evaluation protocol

## What a passing result means

Qualify one reproducible configuration per machine. Require simultaneous quality, latency, throughput, energy and memory results from that configuration. Publish the model revision, machine, workload and comparison scope with each claim. No measurements are available yet. These are proposed acceptance rules. Finite tests can detect regressions, but cannot guarantee identical output for every possible prompt.

## Quality comes first

Freeze a manifest of UTF-8 inputs, role data, allowed token rules, IDs, revisions, stop conditions, reference outputs and evaluation code hashes **before** tuning. Use an independent machine with enough RAM for the pinned unquantized BF16 checkpoint and the reference text implementation. Record hardware, software lock, dtype, deterministic settings, eager attention, actual tokenizer and cache settings. Disable stochastic decoding. Repeat the reference twice. Resolve non-reproducibility before evaluating candidates. Use a separate development set. Keep private prompts and large weights out of version control.

| Suite | Minimum first qualification set | Passing condition |
| --- | --- | --- |
| Operators | Tiny-model traces, odd dimensions, all encodings and layer types | Exact indices and codes. FP32 pointwise results within `1e-5 + 1e-4 * abs(reference)` and BF16 outputs within one representable step. Reject NaN and infinity. Record maximum errors and first failing coordinate. |
| Deterministic continuations | 128 held-out prompts, 32 each for code, ordinary multilingual text, long context and multi-turn chat, up to 256 generated IDs each | All prompt IDs, generated IDs, stop reasons and decoded bytes match BF16 for every case. No exceptions for near ties. |
| Likelihood | At least 100000 held-out predicted tokens, half code and half prose | Compute teacher-forced FP64 summed negative log likelihood over identical next-token positions. Require mean NLL no higher than reference in either slice. Report perplexity and the count. |
| Coding tasks | 100 deterministic tasks with pinned unit tests in isolated runners | Retain every reference pass and at least its total pass@1. Publish paired outcomes, failures and timeouts. |
| Structured output | 50 strict JSON and 50 tool-turn cases, including leading zeros, escapes, nested data, invalid input and cancellation | All positive cases validate and retain exact typed arguments. Negative cases produce expected rejections. Match a serial BF16 oracle with the same constraint and tie rules. |

Use exact greedy equivalence for cache, chunking, MTP and forced-token changes against serial decoding on the same artifact **and** independently gate the artifact against BF16. A quantized result matching its own serial implementation can still fail qualification. Keep failed candidates opt-in for research only. If the source path fails, fix it first. Do not relax the suite after seeing results.

## Comparable runs

Measure each Mac independently against both engines. Record commit/binary hashes, OS and power mode, GPU cores, installed RAM, available storage, compiler flags, model revision, actual decoded weight identity and quantization metadata, tokenizer hash, prompt IDs, context, generation allowance, stop rules, threads, GPU offload, cache state and scheduler options. Match model, weights, tokenization, precision, policies affecting output and batch size one. A container conversion must preserve decoded weights, checked by hashing canonical row bytes. Give each engine its supported performance tuning within the same resource budget. Freeze settings before collecting held-out results.

Use two clearly separated reports. The controlled comparison requires equivalent artifacts and identical jobs. A second operational comparison can use each engine's fastest configuration that independently passes the quality suite. Label precision differences. Require the controlled comparison for an engine-level claim. Missing model support, unverifiable prompt IDs, unequal output work, pressure-induced aborts or an unavailable meter must be visible. A missing comparison blocks the claim. Never replace Qwen4 with another model or count an unavailable opponent as slower.

Use one external loopback streaming client for all timed comparisons. Prefer the common chat API. Verify actual encoded prompt and generated IDs with instrumented traces outside timing. For diagnostics use llama.cpp server timings and [Ollama generation counters](https://docs.ollama.com/api/generate). Report a separate CLI microbenchmark for profiling. Do not mix CLI and server latencies.

| Workload | Controlled work per repetition | Primary observations |
| --- | --- | --- |
| Short turn | 128 prompt IDs, 64 output IDs | First visible token latency, elapsed time and joules |
| Repository prompt | 4096 prompt IDs, 256 output IDs | Prefill rate, decode rate, elapsed time and joules |
| Reused context | Three 4096-ID prompts sharing the first 3584 IDs, 128 outputs each | Full episode time and energy, first-token latency by turn, cache bytes |
| Agent job | A fixed three-turn read, edit and test transcript with a deterministic mock tool and the same results | Time and joules per successful job, validated calls and completion rate |

For fixed-length cases preselect prompts whose reference reaches the length. Keep normal stopping enabled. Compare exact completed work. For agent jobs include tool waits inside the energy window, pin tool delays and count one complete transcript as a job. Record cold model load and a separate 60-second idle window. For warmed tests keep the model loaded and clear request history between repetitions except within an intentional reuse episode.

## Measure energy and speed together

1. Connect a calibrated logging AC power meter to the Mac only. Keep battery charge stable with no charging or discharging drift, display and peripherals fixed, identical power mode, and unrelated jobs quiescent. Record device, accuracy, timestamps and sample rate. Collect at least 10 Hz and time-align the client clock. Extend each homogeneous block to at least 30 s and 100 sample intervals by repeating an identical job count across engines. Reject missing boundaries or gaps over two sample periods. If wall power is unavailable, report diagnostics only.
2. Integrate gross system power over the block with linearly interpolated boundaries and trapezoids, `J = sum((W[i]+W[i+1])/2 * delta_seconds)`. Divide by completed jobs and separately by committed output tokens. Do not count rejected drafts, padding, partial jobs or cache hits as generated tokens. Report mean watts, idle power and optional idle-adjusted figures separately. A 10 W trace for 30 s over three jobs costs 100 J/job. [Apple Power Profiler](https://developer.apple.com/videos/play/wwdc2025/226/) and CPU/GPU counters help attribute changes. Relative power scores are unsuitable for joule claims.
3. Take monotonic timestamps at request send, first nonempty content or tool delta, each committed token where observable, and the final response. TTFT is first visible delta minus send. Total latency includes queueing, tokenization and serialization. Decode rate is `(N-1)/(last_token-first_token)` for N ≥ 2 using actual token events. Prefill rate is newly evaluated prompt tokens divided by prefill seconds. Do not infer token times from coalesced SSE chunks. Report end-to-end useful output IDs per second for every fixed-length job.
4. Run two warm-ups then at least 20 paired blocks per workload and machine. Randomize the order of the three engines within blocks with recorded seed 17. Run one engine at a time. Restore the starting thermal state and log any exclusions before rerunning the full affected block. Retain raw failures. Report p50 and p95 latency, token rates, memory peaks, page faults, swap, acceptance and energy.
5. For each competitor and workload, divide paired Breeze values by baseline values. Bootstrap the median ratio by resampling whole paired blocks together 10000 times with seed 17. Report the 2.5th and 97.5th percentiles. Require the upper bound below 1 for elapsed time and gross J/job, with the energy improvement exceeding combined meter uncertainty. Require the lower bound above 1 for end-to-end output rate on fixed-length jobs, and p95 TTFT no worse on text turns. Report phase rates separately. Each row must pass. A tie, noisy interval or missing evidence cannot support a win.

## Evidence and stopping rules

Write versioned JSONL with one row per run keyed by `(machine, workload, block, engine, repetition)`. Include manifest hash, status, monotonic timestamps in ns, counts, memory in bytes, meter trace ID, power in watts and errors. Store meter samples separately by block, and integrate once per block. Reject duplicated keys and mixed manifests. Preserve every raw row beside a generated Markdown report. Use explicit `pass`, `fail`, `inconclusive` and `blocked` results. Only all-pass cells qualify. A performance improvement cannot compensate for a quality loss.

Separately run a 30-minute M2 Pro coexistence test with a fixed IDE project, repeated clean workspace builds, a pinned container workload and agent turns. Compare to the same build workload alone. Log RSS, footprint, system wired memory, compression, pressure, swap and build duration. Require no sampled cap breach, no critical pressure, no sustained swap growth above the control, and no more than 10% added median build time. Repeat on M3 Max for release. Retest idle eviction and resume. Publish misses and keep the responsible optimization disabled until corrected.
