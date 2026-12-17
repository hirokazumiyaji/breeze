# Breeze baseline matrix

Generated from versioned B15 benchmark records and frozen quality manifests.
Performance claims remain closed until the end-to-end paired comparisons qualify.

## Reproducible commands

```sh
cargo build --release --locked
target/release/breeze bench ./Qwen4-35B-A3B --prompt-len 128 --gen-len 64 --json
target/release/breeze bench ./Qwen4-35B-A3B --prompt-len 4096 --gen-len 256 --json
target/release/breeze bench ./Qwen4-35B-A3B-q4 --allow-lossy --prompt-len 4096 --gen-len 256 --json
python3 tools/quality/run.py --manifest fixtures/quality/manifest.json --json
python3 tools/bench/baseline.py --out baseline.json --markdown docs/results/baseline.md
python3 -m unittest discover -s tools/quality -p test_score.py
python3 -m unittest discover -s tools/bench -p test_energy.py
```

## Quality manifest

- manifest: `fixtures/quality/manifest.json`
- format: `breeze-quality-corpus-v1`
- status: `blocked`
- manifest hash: `sha256:68442fd17ced8412101133f447ea5d7d3f15e96390df9860c416b6ed7342d3b0`
- repository: `Qwen/Qwen4-35B-A3B`
- revision: `c93e56b88723044caa5fb44d752795e41f7a0cc8`
- blocked reason: Private held-out and tuning prompts or tasks and the full BF16 reference outputs require the pinned Qwen4-35B-A3B checkpoint and a high-memory host. No private prompts, weights or synthetic quality data are committed.

## Baseline rows

| Machine | Precision | Workload | Status | First token ns | Prefill tok/s | Decode tok/s | End-to-end tok/s | Energy J | Memory peak B | Cap B | Cap deficit B | Quality | First mismatch | Reference engine | Reasons |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M2 Pro 32 GiB (EcoStream) | bf16 | short_turn | blocked | null | null | null | null | null | null | 19327352832 | null | blocked | null | available=false (reference engine comparison is not available in this baseline (B27)) | no completed full-model measurement for this machine, precision and workload; cap deficit requires a measured memory peak; quality evidence is not supplied for this machine and precision |
| M2 Pro 32 GiB (EcoStream) | bf16 | repository_prompt | blocked | null | null | null | null | null | null | 19327352832 | null | blocked | null | available=false (reference engine comparison is not available in this baseline (B27)) | no completed full-model measurement for this machine, precision and workload; cap deficit requires a measured memory peak; quality evidence is not supplied for this machine and precision |
| M2 Pro 32 GiB (EcoStream) | bf16 | reused_context | blocked | null | null | null | null | null | null | 19327352832 | null | blocked | null | available=false (reference engine comparison is not available in this baseline (B27)) | no completed full-model measurement for this machine, precision and workload; cap deficit requires a measured memory peak; quality evidence is not supplied for this machine and precision |
| M2 Pro 32 GiB (EcoStream) | bf16 | agent_job | blocked | null | null | null | null | null | null | 19327352832 | null | blocked | null | available=false (reference engine comparison is not available in this baseline (B27)) | no completed full-model measurement for this machine, precision and workload; cap deficit requires a measured memory peak; quality evidence is not supplied for this machine and precision |
| M2 Pro 32 GiB (EcoStream) | q4 | short_turn | blocked | null | null | null | null | null | null | 19327352832 | null | blocked | null | available=false (reference engine comparison is not available in this baseline (B27)) | no completed full-model measurement for this machine, precision and workload; cap deficit requires a measured memory peak; quality evidence is not supplied for this machine and precision |
| M2 Pro 32 GiB (EcoStream) | q4 | repository_prompt | blocked | null | null | null | null | null | null | 19327352832 | null | blocked | null | available=false (reference engine comparison is not available in this baseline (B27)) | no completed full-model measurement for this machine, precision and workload; cap deficit requires a measured memory peak; quality evidence is not supplied for this machine and precision |
| M2 Pro 32 GiB (EcoStream) | q4 | reused_context | blocked | null | null | null | null | null | null | 19327352832 | null | blocked | null | available=false (reference engine comparison is not available in this baseline (B27)) | no completed full-model measurement for this machine, precision and workload; cap deficit requires a measured memory peak; quality evidence is not supplied for this machine and precision |
| M2 Pro 32 GiB (EcoStream) | q4 | agent_job | blocked | null | null | null | null | null | null | 19327352832 | null | blocked | null | available=false (reference engine comparison is not available in this baseline (B27)) | no completed full-model measurement for this machine, precision and workload; cap deficit requires a measured memory peak; quality evidence is not supplied for this machine and precision |
| M3 Max 48 GiB (BalancedFast) | bf16 | short_turn | blocked | null | null | null | null | null | null | 30064771072 | null | blocked | null | available=false (reference engine comparison is not available in this baseline (B27)) | no completed full-model measurement for this machine, precision and workload; cap deficit requires a measured memory peak; quality evidence is not supplied for this machine and precision |
| M3 Max 48 GiB (BalancedFast) | bf16 | repository_prompt | blocked | null | null | null | null | null | null | 30064771072 | null | blocked | null | available=false (reference engine comparison is not available in this baseline (B27)) | no completed full-model measurement for this machine, precision and workload; cap deficit requires a measured memory peak; quality evidence is not supplied for this machine and precision |
| M3 Max 48 GiB (BalancedFast) | bf16 | reused_context | blocked | null | null | null | null | null | null | 30064771072 | null | blocked | null | available=false (reference engine comparison is not available in this baseline (B27)) | no completed full-model measurement for this machine, precision and workload; cap deficit requires a measured memory peak; quality evidence is not supplied for this machine and precision |
| M3 Max 48 GiB (BalancedFast) | bf16 | agent_job | blocked | null | null | null | null | null | null | 30064771072 | null | blocked | null | available=false (reference engine comparison is not available in this baseline (B27)) | no completed full-model measurement for this machine, precision and workload; cap deficit requires a measured memory peak; quality evidence is not supplied for this machine and precision |
| M3 Max 48 GiB (BalancedFast) | q4 | short_turn | blocked | null | null | null | null | null | null | 30064771072 | null | blocked | null | available=false (reference engine comparison is not available in this baseline (B27)) | no completed full-model measurement for this machine, precision and workload; cap deficit requires a measured memory peak; quality evidence is not supplied for this machine and precision |
| M3 Max 48 GiB (BalancedFast) | q4 | repository_prompt | blocked | null | null | null | null | null | null | 30064771072 | null | blocked | null | available=false (reference engine comparison is not available in this baseline (B27)) | no completed full-model measurement for this machine, precision and workload; cap deficit requires a measured memory peak; quality evidence is not supplied for this machine and precision |
| M3 Max 48 GiB (BalancedFast) | q4 | reused_context | blocked | null | null | null | null | null | null | 30064771072 | null | blocked | null | available=false (reference engine comparison is not available in this baseline (B27)) | no completed full-model measurement for this machine, precision and workload; cap deficit requires a measured memory peak; quality evidence is not supplied for this machine and precision |
| M3 Max 48 GiB (BalancedFast) | q4 | agent_job | blocked | null | null | null | null | null | null | 30064771072 | null | blocked | null | available=false (reference engine comparison is not available in this baseline (B27)) | no completed full-model measurement for this machine, precision and workload; cap deficit requires a measured memory peak; quality evidence is not supplied for this machine and precision |

## Notes

- Measurements are per-machine B15 JSONL events; missing rows remain blocked.
- Quality evidence rows report the first mismatch in quality_first_mismatch; blocked quality rows show no first mismatch because no full oracle was run.
- Cap deficit is computed only when a measured memory peak and an explicit cap are both available; otherwise it remains null with a reason.
- Measured rows report the median across completed repetitions for latency/rates/energy/committed tokens and carry p95/min/max in the JSON aggregates; energy is null with a reason unless every completed repetition measured it, memory peak and cap deficit use the maximum peak across all completed repetitions, and rows with nonzero draft counters are blocked because speculation must be off.
- Blocked hardware measurements: the pinned Qwen4-35B-A3B BF16 checkpoint, private held-out prompts/tasks, full BF16 reference outputs, a calibrated AC power meter, the M2 Pro target Mac, and verified Ollama/llama.cpp reference engines are unavailable in this workspace.
- Release benchmarks use the default speculation-off configuration (MTP depth 0); the local M3 Max build and B15 tiny-fixture bench tests are test-only smoke evidence and are not qualification measurements.
- Reference engine availability and paired performance comparisons are B27 scope.
- No full-model performance claim is made until the end-to-end comparisons qualify.
