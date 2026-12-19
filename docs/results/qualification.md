# Release qualification evidence (B29)

## Implementation

- `tools/bench/qualify.py`: `qualify(evidence) -> Verdict` joins rows by target
  machine (`m2-pro`, `m3-max`), immutable configuration digest (sha256 over
  weights_hash, manifest_hash and canonical JSON settings) and required metrics
  (`quality`, `latency`, `throughput`, `memory`, `coexistence`, `agent`,
  `controlled_ollama`, `controlled_llama_cpp`). `energy` is an optional
  diagnostic metric: supplied energy rows are validated and shown in the matrix
  as diagnostic, but they never gate qualification or add required reruns; a
  calibrated AC power meter is not required. Every row must carry
  command, uncertainty, a `sha256:<64 hex>` artifact hash (not reused across machine/configuration), limitations,
  first_failure/rerun and status; missing/contradictory fields, bad digests,
  unknown machines/metrics, duplicate rows, missing required metrics, mixed
  configurations between measurements, and failed/inconclusive/blocked rows
  prevent a pass. Status precedence is fail > blocked > inconclusive > pass. A pass requires one
  configuration per machine and simultaneous `pass` rows for all required metrics. The
  result includes JSON-compatible fields, a Markdown matrix with commands/
  uncertainty/hashes/limitations/first failures, exact rerun guidance and
  explicit `promoted_default=false`/`speedup_claimed=false`; blocked/failed
  reports never promote a default or claim a speedup. The Markdown matrix is
  rebuilt after evaluation with an overall verdict line, all rows including
  synthesized blocked rows and duplicates, escaped cells and computed first
  failures; needed_rerun names exact commands/config IDs for supplied rows
  (with `command` fallback) and includes per-metric producer guidance for
  missing rows (also shown in the blocked table below). CLI `--evidence FILE` prints parseable JSON (including matrix) and
  exits 0 pass, 1 fail, 2 blocked/inconclusive/unreadable.
- `README.md` links this qualification evidence and states that no default
  promotion or speedup is claimed until all target-machine rows pass
  simultaneously.

## Evidence

- Fail-first: `test_qualify.py` initially failed because `qualify` did not
  exist (`ModuleNotFoundError`).
- `python3 -m unittest discover -s tools/bench -p test_qualify.py` passes 50
  tests: hard-coded target/required constants; complete simultaneous win passes
  and emits matrix/JSON; failed row first failure/rerun (command fallback);
  missing required row synthesized blocked row with exact rerun; all
  fail/inconclusive/blocked/missing combinations and fail>blocked precedence;
  settings-only/manifest-only digest changes and hard-coded digest; mixed
  configurations invalidate evidence preserving original failures;
  missing/malformed/bad hash/config digest/contradictory pass evidence; unknown
  machine/metric; duplicate rows fail and preserve all duplicates; declared
  machines exact; CLI parseable JSON, exit 0/1/2 and unreadable/invalid evidence
  blocked exit 2; missing energy rows do not block and supplied failing energy
  rows remain diagnostic without affecting the verdict.
- Acceptance `qualify(mixed_configurations).passed == False` is covered.

## Limits and blocked evidence

- No full protocol run is possible here: there is no full Qwen4 checkpoint,
  pinned real coding agent, two target Macs (M2 Pro/M3 Max), Ollama/llama.cpp
  comparison, 20 paired blocks or 30-minute coexistence run. A calibrated AC
  power meter is optional for energy diagnostics and is not required. No real
  qualification row is fabricated in the repository; tests use synthetic rows
  to verify the decision logic only.
- `qualify` consumes already-produced quality/comparison/agent/memory/
  coexistence evidence and does not itself execute benchmarks or verify raw
  artifact hash files/signatures; producer tools do not yet emit these
  qualification rows (manual transcription is required, and one
  controlled_<engine> row collapses the four protocol workloads). The full
  protocol and hardware measurements remain blocked. No release pass, default
  change, latency/energy win or speedup is claimed.

## Blocked rerun matrix (current)

No full evidence exists in this environment, so the current qualification is
blocked for both target Macs and all required metrics (energy is optional
diagnostic):

| Machine | Metric | Status | Exact rerun needed (collect command, uncertainty, sha256 artifact hash, limitations, matching config digest) |
| --- | --- | --- | --- |
| m2-pro, m3-max | quality | blocked | `python3 tools/quality/run.py --manifest <ready-manifest.json> --reference <ref> --candidate <candidate>` (blocked: no reference/candidate evidence producer; fixture manifest is blocked, freeze a ready one first) |
| m2-pro, m3-max | latency | blocked | `python3 tools/bench/measure.py --engine breeze --endpoint http://127.0.0.1:8080 --model <model> --prompt <prompt> --max-tokens <N> --pid <server-pid>` (incremental streaming and phase timing via `breeze_diagnostics`; blocked: Breeze currently implements Qwen4, not Muse Glimmer 1.5) |
| m2-pro, m3-max | throughput | blocked | `python3 tools/bench/measure.py --engine breeze ...` (usage-based output rate and server timings; blocked: Breeze currently implements Qwen4, not Muse Glimmer 1.5) |
| m2-pro, m3-max | memory | blocked | `python3 tools/bench/memory.py --pid <server-pid>` and `measure.py --pid <server-pid>` (process-tree RSS/VSZ/swap; page faults unavailable via `ps` on macOS; blocked: no full-model Breeze measurement until Muse Glimmer port) |
| m2-pro, m3-max | coexistence | blocked | `python3 tools/bench/coexist.py --scenario <scenario> --command <command> --duration-seconds 1800` (`<command>` must loop for the full 1800 s because duration is only a timeout; build-alone control missing; no per-build duration capture, looped wall_seconds only reflects the timeout, so median build time cannot be evaluated; blocked: `BREEZE_IDLE_RECLAIM` has no consumer and memory fields are unavailable, so even 30 minutes cannot show reclaim yet) |
| m2-pro, m3-max | agent | blocked | `python3 tools/agent/replay.py --transcript <fixture> --endpoint <url>` (blocked: endpoint mode cannot drive a real multi-turn tool-calling agent yet) |
| m2-pro, m3-max | controlled_ollama | blocked | `tools/bench/measure.py` + `compare(blocks, manifest)` in `tools/bench/compare.py` (blocked: paired compare row builder and Ollama token-ID capture missing; live Ollama Muse Glimmer 1.5 is installed; serve rejects `tools`, so the agent workload is blocked) |
| m2-pro, m3-max | controlled_llama_cpp | blocked | `tools/bench/measure.py` + `compare(blocks, manifest)` in `tools/bench/compare.py` (blocked: paired compare row builder and llama.cpp token-ID capture missing; live llama.cpp Muse Glimmer 1.5 runs; serve rejects `tools`, so the agent workload is blocked) |

Optional energy diagnostics are not qualification rows. If measured, energy rows
can use `events.load_power_csv` + `events.summarize_block` or `compare()` rows
with `meter_samples`; they are displayed as diagnostic and never gate a release.

`python3 tools/bench/qualify.py --evidence <evidence.json>` exits 2 while evidence is missing/blocked/inconclusive and 1 when any row fails, until those rows pass simultaneously on one immutable configuration per Mac.

## Checks

- `python3 -m unittest discover -s tools/bench -p test_qualify.py` (50)
- measurement producer tests: `test_measure.py` (4), `test_memory.py` (3)
- all tools/bench, tools/quality and tools/agent Python suites
