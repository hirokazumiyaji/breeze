# Paired comparison evidence (B27)

> Note: under the current evaluation protocol, energy is an optional diagnostic
> and does not gate release qualification. `compare` still validates energy rows
> when they are supplied; speed, quality and memory are the required gates.

## Implementation

- `tools/bench/client.py`: single stdlib loopback streaming client for HTTP/TCP
  and `unix://` sockets using `http.client` (with a Unix-socket connection
  subclass), so chunked responses and SSE lines are decoded incrementally.
  Monotonic ns send/first-visible/finish timestamps are taken when the first
  nonempty content or tool delta arrives; visible content/tokens, tool calls,
  finish reason and usage are recorded; missing `[DONE]`, non-200 responses,
  malformed JSON/SSE and connection failures are returned in `Timing.error`
  without raising or losing raw failures.
- `tools/bench/adapters.py`: fixed target machines (`m2-pro`, `m3-max`), engines
  (`breeze`, `ollama`, `llama.cpp`) and workloads (`short`, `repository`,
  `reused`, `agent`) with legacy label aliases; strict
  `normalize_row`/`normalize_rows` never fill missing evidence, validate
  canonical weights/manifest hashes (weights strict for controlled, flexible
  for operational), require nonempty integer prompt/output IDs, typed
  quality/cache fields, finite positive metrics with sum(ttft_samples_ns) <=
  jobs*elapsed_ns (elapsed_ns is the block's mean time per job), a nonempty
  meter trace ID and explicit equal jobs; accepts events `completed` status and
  `energy_joules` alias (exactly one energy source), divides supplied joules
  and uncertainty by jobs, and integrates `meter_samples` once via
  `energy.integrate` divided by completed jobs after enforcing at least 101
  in-window samples and a 30-second block. `engine_schedule` produces a deterministic
  seed-17 randomized engine order for planned blocks; `build_engine_request`
  builds engine-specific requests from frozen messages (no placeholder IDs).
- `tools/bench/compare.py`: `compare(blocks, manifest) -> Verdict` uses the
  caller manifest as authoritative (rejects a differing embedded manifest),
  requires all declared target machines/competitors/workloads, separate
  controlled/operational report maps, manifest `workload_sizes` checks on
  prompt/output counts, exact declared target sets and manifest
  planned_blocks/planned_repetitions (any non-negative block IDs, repetitions
  0..count-1),
  one active
  attempt per rerun/excluded block, label canonicalization (legacy machine/workload
  aliases), global label/manifest/key-type/duplicate/trace-reuse checks (trace
  IDs unique per report/machine/workload/engine/block/repetition/attempt),
  superseded-attempt
  rejection unless explicitly excluded, and full-block rerun/exclusion
  consistency across all three engines and repetitions (pure missing engines
  remain per-cell blocked), with per-cell metric validation; equal repetition
  counts, excluded rows listed in
  reports, raw-failure preservation, quality/energy/TTFT guards (unqualified
  competitor blocks, Breeze quality loss fails; p95 guard skipped for agent),
  warm-cache equality per repetition, equal work/token IDs for controlled rows,
  equal jobs, at least 20 paired blocks, 10000-resample paired median bootstrap
  (seed 17, 2.5/97.5 bounds), upper elapsed/J bounds <1, lower output-rate
  bound >1, p95 TTFT no worse and energy saving above the combined per-job
  uncertainty across both engines and all blocks; null/invalid/nonfinite
  evidence maps to blocked/inconclusive/fail with exact rerun guidance, never
  pass; malformed labels/rows/blocks return verdicts instead of raising.
- `fixtures/bench/blocks.json` is an empty measured-row skeleton with the frozen
  manifest shape (target machines, competitors, workloads and hashes).

## Evidence

- Fail-first observed: the initial compare test run failed with
  `ModuleNotFoundError: No module named 'compare'`.
- `python3 -m unittest discover -s tools/bench -p test_compare.py` passes 90
  tests: missing opponent blocked, clear paired win across both machines/
  competitors/all workloads, changed weights, unequal work, duplicate keys, tie,
  uncertainty larger than saving, warm-cache mismatch, quality/energy losses,
  raw failure, missing fields block, NaN does not pass, minimum blocks,
  manifest authority/required competitors, repetition aggregation (including a
  slow earlier repetition), operational report separation, unknown labels/bad
  Breeze row preserving the competitor cell, competitor quality block, job and
  workload-size mismatches, meter_samples/energy_joules forms and alias,
  valid 10 Hz meter samples form, p95 TTFT guard, equal-length mismatched token
  IDs, cache-per-repetition, aliases, attempts/exclusions rerun, quality-zero
  loss/null joules, malformed inputs, adapter validation/schedule/request
  builder; loopback client tests cover delayed chunked SSE TTFT (delay after
  first visible chunk), Unix socket, truncation, IPv6 endpoint parsing and
  refused connections. CI runs `test_compare.py` with `test_energy.py`.
  Negative guard tests cover exclusion reasons/reruns, single-repetition
  reruns, attempt gaps, dense windows, integer metrics, sub-10Hz traces,
  duplicate energy sources, trace reuse including reruns per engine, superseded
  attempts, planned-block completeness, ttft_samples length, unequal
  repetitions/jobs, per-request p95 samples and agent p95 handling; real
  Ollama/llama.cpp runs remain blocked and
  Ollama requires an explicit context-length setting for the 4096-ID
  repository workload. Cross-row overlapping time windows are not rejected yet;
  the fixture has no measured rows and precomputed joules cannot prove sample
  rate without traces.
- Acceptance `compare(missing_ollama, manifest).status == "blocked"` is covered.

## Operational identity

- Each engine keeps one immutable `weights_hash` per machine and report in
  operational rows (controlled rows are tied to the manifest by strict
  normalization); excluded rows are ignored. The delayed SSE TTFT test places
  delays before and after the first visible chunk, so TTFT measures the first
  visible delta rather than completion.

## Limits and blocked evidence

- Per-turn TTFT is not modelled: each row carries one `ttft_samples_ns` sample
  per job, so a `reused` episode cannot record separate first-token latencies
  by turn; `reused`/`agent` fixture sizes are per-episode totals and the
  three-turn agent transcript is not represented explicitly. Ollama's prefix
  cache is uncontrolled (no request field disables it); only llama.cpp gets
  `cache_prompt` true on turn > 1 for reused/agent and false otherwise, so
  cache resets between jobs on Ollama are blocked evidence.

- No Ollama/llama.cpp installation, pinned full Qwen4 model, calibrated AC power
  meter, two target Macs or real 20-block runs are available here; fixture
  contains no fabricated rows. No real engine-level win, latency/energy
  measurement or quality-manifest claim is made.
- Actual engine-specific prompt/output token-ID capture requires instrumented
  traces outside timing and is not implemented here (rows must carry verified
  IDs and manifest workload_sizes); engine request builders are provided but
  no live engine runs are performed. Real Markdown/JSON report writers and
  meter trace files are not included; `compare` returns structured
  JSON-compatible verdicts with raw row counts and preserves input rows
  externally. `_validate_manifest` requires all four canonical workloads and
  workload_sizes even for operational reports; operational comparisons allow
  different weights/IDs for labelled engine configurations but still require
  equal prompt/output token counts and quality checks. Meter trace uniqueness
  rejects reuse across engines/blocks; precomputed joules still require block
  bounds >=30s but cannot verify actual sample rate/count without samples.
- Only protocol, client framing/timing, adapter validation and verdict logic are
  tested with synthetic rows/mock loopback servers; no real competitors,
  hardware, meter or 20-block runs are available.

## Checks

- `python3 -m unittest discover -s tools/bench -p test_compare.py` (90)
- existing `tools/bench` and `tools/quality` Python suites


## Guard rules (summary)

- Manifest must declare exactly the required target machines/engines/workloads,
  nonempty `planned_blocks` (any non-negative block IDs, not necessarily
  0..N-1), positive
  `planned_repetitions`, and `workload_sizes` for every workload; every planned
  block/repetition must be present.
- Meter samples use in-window timestamps only: at least 101 in-window samples,
  mean in-window period <=105ms (10Hz with 5% tolerance), nominal period passed
  to `energy.integrate` capped at 100ms, with boundary/gap validation delegated
  to `energy.integrate`. Dense blocks require jobs*elapsed within [90%, 100%]
  of the block window.
- Supplied `joules`/`energy_joules` and `meter_uncertainty_j` are per-block
  totals divided by jobs; `meter_samples` integrate once and divide by jobs.
- Trace IDs are unique per report/machine/workload/engine/block/repetition/
  attempt; excluded rows require a reason and a later active full-block rerun
  with contiguous attempts from 0 and one attempt across the whole block.
- `ttft_samples_ns` has one positive integer per job and the sum per row must
  not exceed jobs*elapsed_ns (individual tail samples may exceed elapsed_ns);
  p95 TTFT is computed over all individual samples and skipped for the agent
  workload.
- The bootstrap interval guard is tested with 20+ blocks and a noisy ratio
  (end_ns 31.5s, Breeze 1.02s on some blocks) returning inconclusive with a
  "tie or uncertainty" reason; point-estimate-only or nonfinite savings cannot
  pass. Cross-row overlapping time windows remain a documented gap.
