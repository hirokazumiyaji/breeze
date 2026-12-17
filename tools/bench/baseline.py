#!/usr/bin/env python3
"""Build per-machine, precision and workload baseline rows from B15 events."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import events  # noqa: E402

FORMAT = "breeze-baseline-matrix-v1"
QUALITY_MANIFEST_FORMAT = "breeze-quality-corpus-v1"
M2_LABEL = events.M2_MACHINE_LABEL
M3_LABEL = events.M3_MACHINE_LABEL
DEFAULT_MANIFEST = Path(__file__).resolve().parents[2] / "fixtures" / "quality" / "manifest.json"
DEFAULT_COMMANDS = [
    "cargo build --release --locked",
    "target/release/breeze bench ./Qwen4-35B-A3B --prompt-len 128 --gen-len 64 --json",
    "target/release/breeze bench ./Qwen4-35B-A3B --prompt-len 4096 --gen-len 256 --json",
    "target/release/breeze bench ./Qwen4-35B-A3B-q4 --allow-lossy --prompt-len 4096 --gen-len 256 --json",
    "python3 tools/quality/run.py --manifest fixtures/quality/manifest.json --json",
    "python3 tools/bench/baseline.py --out baseline.json --markdown docs/results/baseline.md",
    "python3 -m unittest discover -s tools/quality -p test_score.py",
    "python3 -m unittest discover -s tools/bench -p test_energy.py",
]


def _valid_cap(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _default_specs() -> list[dict[str, Any]]:
    machines = [
        (M2_LABEL, 18 * 1024**3),
        (M3_LABEL, 28 * 1024**3),
    ]
    workloads = ["short_turn", "repository_prompt", "reused_context", "agent_job"]
    specs: list[dict[str, Any]] = []
    for machine, cap_bytes in machines:
        for precision in ("bf16", "q4"):
            for workload in workloads:
                specs.append(
                    {
                        "machine": machine,
                        "precision": precision,
                        "workload": workload,
                        "cap_bytes": cap_bytes,
                    }
                )
    return specs


def precision_of(record: dict[str, Any]) -> str:
    artifact = record.get("artifact") or {}
    recipe = artifact.get("recipe")
    if recipe == "source":
        return "bf16"
    if recipe == "q4":
        return "q4"
    if isinstance(recipe, str) and recipe:
        return recipe
    return "unknown"


canonical_machine_name = events.canonical_machine_name

canonical_machine_for_record = events.canonical_machine_for_record

def workload_name(record: dict[str, Any]) -> str:
    workload = record.get("workload", "")
    if isinstance(workload, str) and workload.startswith("cli-bench-"):
        remainder = workload.removeprefix("cli-bench-")
        parts = remainder.split("-")
        if len(parts) == 2 and all(part.isdigit() for part in parts):
            prompt_len, gen_len = int(parts[0]), int(parts[1])
            if (prompt_len, gen_len) == (128, 64):
                return "short_turn"
            if (prompt_len, gen_len) == (4096, 256):
                return "repository_prompt"
            if (prompt_len, gen_len) == (4096, 128):
                return "reused_context"
            return f"custom_{prompt_len}_{gen_len}"
    return str(workload)


def _canonical_manifest(manifest: dict[str, Any] | None, path: Path | None) -> dict[str, Any] | None:
    if manifest is None:
        return None
    canonical = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    display_path = None
    if path is not None:
        resolved = path.resolve()
        try:
            display_path = str(resolved.relative_to(Path(__file__).resolve().parents[2]))
        except ValueError:
            display_path = str(path)
    return {
        "path": display_path,
        "format": manifest.get("format"),
        "status": manifest.get("status"),
        "blocked_reason": manifest.get("blocked_reason"),
        "manifest_hash": "sha256:" + hashlib.sha256(canonical).hexdigest(),
        "repository": (manifest.get("model") or {}).get("repository"),
        "revision": (manifest.get("model") or {}).get("revision"),
    }


def _quality_reports(reports: Any) -> list[dict[str, Any]]:
    if reports is None:
        return []
    if isinstance(reports, dict) and isinstance(reports.get("reports"), list):
        return [report for report in reports["reports"] if isinstance(report, dict)]
    if isinstance(reports, list):
        return [report for report in reports if isinstance(report, dict)]
    if isinstance(reports, dict):
        return [reports]
    return []


def _quality_for(
    reports: list[dict[str, Any]],
    machine: str,
    precision: str,
    manifest: dict[str, Any] | None = None,
) -> tuple[str, str | None, str | None]:
    matching: list[dict[str, Any]] = []
    for report in reports:
        report_precision = report.get("precision")
        if report_precision is None:
            report_precision = (report.get("metrics") or {}).get("candidate_precision")
        if (
            canonical_machine_name(report.get("machine")) == machine
            and report_precision == precision
        ):
            matching.append(report)
    if not matching:
        return "blocked", None, "quality evidence is not supplied for this machine and precision"
    manifest_hash = (manifest or {}).get("manifest_hash")
    manifest_ready = (manifest or {}).get("status") == "ready" and isinstance(
        manifest_hash, str
    )
    normalized: list[tuple[str, dict[str, Any], Any]] = []
    for report in matching:
        raw_status = report.get("status")
        passed = report.get("passed")
        report_manifest = report.get("manifest_hash")
        if (
            not manifest_ready
            or report.get("format") != "breeze-quality-evidence-v1"
            or report.get("manifest_status") != "ready"
            or not isinstance(report_manifest, str)
            or report_manifest != manifest_hash
        ):
            normalized.append(("blocked", report, raw_status))
            continue
        if raw_status == "fail" or (raw_status == "pass" and passed is False):
            normalized.append(("fail", report, raw_status))
        elif raw_status == "pass" and (passed is True or passed is None):
            normalized.append(("pass", report, raw_status))
        else:
            normalized.append(("blocked", report, raw_status))
    if any(status == "fail" for status, _, _ in normalized):
        for status, report, _ in normalized:
            if status != "fail":
                continue
            first_mismatch = report.get("first_mismatch")
            reason = (
                report.get("reason")
                or first_mismatch
                or report.get("blocked_reason")
                or "quality evidence failed"
            )
            return "fail", first_mismatch, reason
    if any(status != "pass" for status, _, _ in normalized):
        for status, report, raw_status in normalized:
            if status == "pass":
                continue
            first_mismatch = report.get("first_mismatch")
            if not manifest_ready:
                reason = "quality manifest is not ready or has no canonical hash"
            elif report.get("format") != "breeze-quality-evidence-v1":
                reason = "quality evidence format is not breeze-quality-evidence-v1"
            elif report.get("manifest_status") != "ready":
                reason = (
                    f"quality evidence manifest_status is {report.get('manifest_status')!r}, not ready"
                )
            elif not isinstance(report.get("manifest_hash"), str) or report.get(
                "manifest_hash"
            ) != manifest_hash:
                reason = "quality evidence manifest_hash does not match the ready quality manifest"
            elif raw_status == "pass":
                reason = f"quality evidence has invalid passed value {report.get('passed')!r}"
            elif raw_status in ("pass", "fail", "blocked") or raw_status is None:
                reason = (
                    report.get("reason")
                    or first_mismatch
                    or report.get("blocked_reason")
                    or "quality evidence is blocked"
                )
                if raw_status is None:
                    reason = "quality evidence status is missing; " + reason
            else:
                reason = f"quality evidence has non-passing status {raw_status!r}"
            if first_mismatch and first_mismatch not in reason:
                reason = f"{reason}: {first_mismatch}"
            return "blocked", first_mismatch, reason
    return "pass", None, None


def _reference_engine_for(
    engines: dict[str, Any], machine: str
) -> dict[str, Any]:
    entry = engines.get(machine)
    if entry is None:
        for key, value in engines.items():
            if canonical_machine_name(key) == machine and isinstance(value, dict):
                entry = value
                break
    if isinstance(entry, dict):
        available = entry.get("available")
        reason = entry.get("reason")
        if reason is None and available is not True:
            reason = "reference engine availability is not verified"
        return {"available": available, "reason": reason}
    return {
        "available": False,
        "reason": "reference engine comparison is not available in this baseline (B27)",
    }


def _blocked_row(
    spec: dict[str, Any],
    reason: str,
    quality: tuple[str, str | None, str | None],
    engine: dict[str, Any],
    manifest_hash: str | None,
) -> dict[str, Any]:
    quality_status, first_mismatch, quality_reason = quality
    cap_bytes = spec.get("cap_bytes")
    reasons = {
        "first_token_ns": reason,
        "prefill_tokens_per_second": reason,
        "decode_tokens_per_second": reason,
        "end_to_end_tokens_per_second": reason,
        "energy_joules": reason,
        "joules_per_job": reason,
        "memory_peak_bytes": reason,
        "cap_deficit_bytes": "cap deficit requires a measured memory peak",
        "quality_status": quality_reason,
    }
    return {
        "machine": spec["machine"],
        "precision": spec.get("precision", "bf16"),
        "workload": spec["workload"],
        "status": "blocked",
        "reason": reason,
        "first_token_ns": None,
        "prefill_tokens_per_second": None,
        "decode_tokens_per_second": None,
        "end_to_end_tokens_per_second": None,
        "committed_tokens": None,
        "energy_joules": None,
        "joules_per_job": None,
        "memory_peak_bytes": None,
        "cap_bytes": cap_bytes,
        "cap_deficit_bytes": None,
        "quality_status": quality_status,
        "quality_first_mismatch": first_mismatch,
        "reference_engine": engine,
        "manifest_hash": manifest_hash,
        "reasons": reasons,
    }


def _measured_row(
    record: dict[str, Any],
    spec: dict[str, Any],
    quality: tuple[str, str | None, str | None],
    engine: dict[str, Any],
) -> dict[str, Any]:
    quality_status, first_mismatch, quality_reason = quality
    rates = record.get("rates") or {}
    counts = record.get("counts") or {}
    timestamps = record.get("timestamps_ns") or {}
    memory = record.get("memory") or {}
    reasons: dict[str, str] = {}
    first_token = rates.get("ttft_ns")
    if first_token is None:
        reasons["first_token_ns"] = "first token latency is unavailable for this run"
    prefill = rates.get("prefill_tokens_per_second")
    if prefill is None:
        reasons["prefill_tokens_per_second"] = "prefill rate is unavailable for this run"
    decode = rates.get("decode_tokens_per_second")
    if decode is None:
        reasons["decode_tokens_per_second"] = (
            rates.get("decode_rate_reason") or "decode rate is unavailable for this run"
        )
    start = timestamps.get("start")
    end = timestamps.get("end")
    committed = counts.get("committed_tokens")
    end_to_end = None
    if (
        isinstance(start, int)
        and isinstance(end, int)
        and end > start
        and isinstance(committed, int)
    ):
        end_to_end = committed / ((end - start) / 1_000_000_000.0)
    else:
        reasons["end_to_end_tokens_per_second"] = "run duration or committed token count is unavailable"
    energy = record.get("energy_joules")
    if energy is None:
        energy_reason = record.get("measurement_reason") or "wall energy is unavailable"
        reasons["energy_joules"] = energy_reason
        reasons["joules_per_job"] = energy_reason
        per_job = None
    else:
        per_job = energy if record.get("status") == "completed" else None
        if per_job is None:
            reasons["joules_per_job"] = "job did not complete"
    peak = memory.get("peak_bytes")
    if peak is None:
        reasons["memory_peak_bytes"] = memory.get("reason") or "memory peak is unavailable"
    cap_bytes = spec.get("cap_bytes")
    deficit = None
    if cap_bytes is None:
        reasons["cap_deficit_bytes"] = "cap is not configured for this row"
    elif not _valid_cap(cap_bytes):
        reasons["cap_deficit_bytes"] = "configured cap is invalid"
    elif peak is None:
        reasons["cap_deficit_bytes"] = "memory peak is unavailable"
    else:
        deficit = max(0, peak - cap_bytes)
    if quality_status != "pass" and quality_reason is not None:
        reasons["quality_status"] = quality_reason
    return {
        "machine": spec["machine"],
        "precision": spec.get("precision", "bf16"),
        "workload": spec["workload"],
        "status": "measured",
        "reason": None,
        "first_token_ns": first_token,
        "prefill_tokens_per_second": prefill,
        "decode_tokens_per_second": decode,
        "end_to_end_tokens_per_second": end_to_end,
        "committed_tokens": committed,
        "energy_joules": energy,
        "joules_per_job": per_job,
        "memory_peak_bytes": peak,
        "cap_bytes": cap_bytes,
        "cap_deficit_bytes": deficit,
        "quality_status": quality_status,
        "quality_first_mismatch": first_mismatch,
        "reference_engine": engine,
        "manifest_hash": record.get("manifest_hash"),
        "reasons": reasons,
    }


def build_matrix(
    records: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    specs: list[dict[str, Any]] | None = None,
    quality_reports: Any = None,
    reference_engines: dict[str, Any] | None = None,
    quality_manifest: dict[str, Any] | None = None,
    quality_manifest_path: Path | None = None,
    commands: list[str] | None = None,
) -> dict[str, Any]:
    """Build a per-machine baseline matrix from validated B15 run records."""

    record_list = list(records)
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    seen_runs: set[tuple[Any, ...]] = set()
    for record in record_list:
        events.validate_record(record)
        run_key = (
            canonical_machine_for_record(record),
            precision_of(record),
            workload_name(record),
            record.get("block", 0),
            record.get("engine"),
            record.get("repetition", 0),
        )
        if run_key in seen_runs:
            raise events.EventError("duplicate benchmark run key")
        seen_runs.add(run_key)
        key = (
            canonical_machine_for_record(record),
            precision_of(record),
            record.get("engine", "breeze"),
        )
        groups.setdefault(key, []).append(record)
    for group in groups.values():
        events.useful_work(group)
    reports = _quality_reports(quality_reports)
    engines = reference_engines if isinstance(reference_engines, dict) else {}
    by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for record in record_list:
        if record.get("engine") != "breeze":
            continue
        key = (
            canonical_machine_for_record(record),
            precision_of(record),
            workload_name(record),
        )
        by_key.setdefault(key, []).append(record)
    matrix_specs = list(specs) if specs is not None else _default_specs()
    if specs is None:
        existing_specs = {
            (
                canonical_machine_name(spec.get("machine")),
                spec.get("precision"),
                spec.get("workload"),
            )
            for spec in matrix_specs
        }
        for machine, precision, workload in by_key:
            key = (machine, precision, workload)
            if key not in existing_specs:
                matrix_specs.append(
                    {
                        "machine": machine,
                        "precision": precision,
                        "workload": workload,
                        "cap_bytes": None,
                    }
                )
                existing_specs.add(key)
    manifest = _canonical_manifest(quality_manifest, quality_manifest_path)
    rows: list[dict[str, Any]] = []
    for spec in matrix_specs:
        machine = canonical_machine_name(spec["machine"])
        precision = spec.get("precision", "bf16")
        workload = spec["workload"]
        quality = _quality_for(reports, machine, precision, manifest)
        engine = _reference_engine_for(engines, machine)
        group = by_key.get((machine, precision, workload), [])
        failed = [record for record in group if record.get("status") != "completed"]
        completed = [record for record in group if record.get("status") == "completed"]
        if failed:
            errors = []
            for record in failed:
                detail = "; ".join(record.get("errors") or [])
                errors.append(f"{record.get('status', 'unknown')}" + (f" ({detail})" if detail else ""))
            row = _blocked_row(
                spec,
                f"{len(failed)} of {len(group)} repetitions failed or were cancelled: "
                + "; ".join(errors),
                quality,
                engine,
                failed[0].get("manifest_hash"),
            )
            row["failed_repetitions"] = len(failed)
            row["repetitions"] = len(group)
            rows.append(row)
        elif not completed:
            rows.append(
                _blocked_row(
                    spec,
                    "no completed full-model measurement for this machine, precision and workload",
                    quality,
                    engine,
                    None,
                )
            )
        else:
            speculative = []
            for item in completed:
                draft = item.get("draft") or {}
                if any(
                    draft.get(name, 0) != 0
                    for name in ("proposed", "accepted", "rejected")
                ):
                    speculative.append(item)
            if speculative:
                row = _blocked_row(
                    spec,
                    f"{len(speculative)} of {len(completed)} completed repetitions have nonzero draft counters; speculation must be off",
                    quality,
                    engine,
                    speculative[0].get("manifest_hash"),
                )
                row["failed_repetitions"] = len(speculative)
                row["repetitions"] = len(group)
                rows.append(row)
                continue
            record = completed[0]
            highest = (record.get("block", 0), record.get("repetition", 0))
            for candidate in completed[1:]:
                order = (candidate.get("block", 0), candidate.get("repetition", 0))
                if order >= highest:
                    record = candidate
                    highest = order
            row = _measured_row(record, spec, quality, engine)
            row["failed_repetitions"] = 0
            row["repetitions"] = len(group)
            peaks: list[int] = []
            peak_reasons: list[str] = []
            for item in completed:
                memory = item.get("memory") or {}
                peak = memory.get("peak_bytes")
                if isinstance(peak, int) and peak >= 0:
                    peaks.append(peak)
                elif memory.get("reason"):
                    peak_reasons.append(str(memory["reason"]))
            peak = None
            if len(peaks) != len(completed):
                reason = (
                    peak_reasons[0]
                    if peak_reasons
                    else "memory peak is unavailable for at least one repetition"
                )
                row["memory_peak_bytes"] = None
                row["reasons"]["memory_peak_bytes"] = reason
                row["cap_deficit_bytes"] = None
                row["reasons"]["cap_deficit_bytes"] = reason
            else:
                peak = max(peaks)
                row["memory_peak_bytes"] = peak
                row["reasons"].pop("memory_peak_bytes", None)
                cap_bytes = spec.get("cap_bytes")
                if cap_bytes is None:
                    row["cap_deficit_bytes"] = None
                    row["reasons"]["cap_deficit_bytes"] = "cap is not configured for this row"
                elif not _valid_cap(cap_bytes):
                    row["cap_deficit_bytes"] = None
                    row["reasons"]["cap_deficit_bytes"] = "configured cap is invalid"
                elif peak is None:
                    row["cap_deficit_bytes"] = None
                    row["reasons"]["cap_deficit_bytes"] = "memory peak is unavailable"
                else:
                    row["cap_deficit_bytes"] = max(0, peak - cap_bytes)
                    row["reasons"].pop("cap_deficit_bytes", None)
            metric_values: dict[str, list[float]] = {
                "first_token_ns": [],
                "prefill_tokens_per_second": [],
                "decode_tokens_per_second": [],
                "end_to_end_tokens_per_second": [],
            }
            metric_valid: dict[str, bool] = {name: True for name in metric_values}
            for item in completed:
                rates = item.get("rates") or {}
                counts = item.get("counts") or {}
                timestamps = item.get("timestamps_ns") or {}
                values: dict[str, Any] = {
                    "first_token_ns": rates.get("ttft_ns"),
                    "prefill_tokens_per_second": rates.get(
                        "prefill_tokens_per_second"
                    ),
                    "decode_tokens_per_second": rates.get(
                        "decode_tokens_per_second"
                    ),
                }
                start = timestamps.get("start")
                end = timestamps.get("end")
                committed = counts.get("committed_tokens")
                if (
                    isinstance(start, int)
                    and isinstance(end, int)
                    and end > start
                    and isinstance(committed, int)
                ):
                    values["end_to_end_tokens_per_second"] = committed / (
                        (end - start) / 1_000_000_000.0
                    )
                else:
                    values["end_to_end_tokens_per_second"] = None
                for name, value in values.items():
                    if value is None:
                        metric_valid[name] = False
                    else:
                        metric_values[name].append(float(value))
            aggregates: dict[str, dict[str, Any] | None] = {}
            for name, values in metric_values.items():
                if not metric_valid[name] or not values:
                    row[name] = None
                    row["reasons"][name] = (
                        "value is unavailable for at least one completed repetition"
                    )
                    aggregates[name] = None
                    continue
                ordered = sorted(values)
                count = len(ordered)
                median = (
                    ordered[count // 2]
                    if count % 2 == 1
                    else (ordered[count // 2 - 1] + ordered[count // 2]) / 2.0
                )
                p95_index = min(count - 1, max(0, math.ceil(0.95 * count) - 1))
                row["reasons"].pop(name, None)
                row[name] = median
                aggregates[name] = {
                    "count": count,
                    "median": median,
                    "p95": ordered[p95_index],
                    "min": ordered[0],
                    "max": ordered[-1],
                }
            energy_values: list[float] = []
            energy_missing_reason: str | None = None
            committed_values: list[float] = []
            committed_missing = False
            for item in completed:
                energy = item.get("energy_joules")
                power = item.get("power_watts")
                meter = item.get("meter_trace_id")
                if (
                    energy is None
                    or power is None
                    or not isinstance(meter, str)
                    or not meter
                ):
                    energy_missing_reason = (
                        item.get("measurement_reason")
                        or "calibrated wall power meter trace is unavailable"
                    )
                else:
                    energy_values.append(float(energy))
                committed = (item.get("counts") or {}).get("committed_tokens")
                if isinstance(committed, int):
                    committed_values.append(float(committed))
                else:
                    committed_missing = True
            if energy_missing_reason is not None or len(energy_values) != len(completed):
                reason = (
                    energy_missing_reason
                    or "wall energy is unavailable for at least one repetition"
                )
                row["energy_joules"] = None
                row["joules_per_job"] = None
                row["reasons"]["energy_joules"] = reason
                row["reasons"]["joules_per_job"] = reason
                aggregates["energy_joules"] = None
                aggregates["joules_per_job"] = None
            else:
                ordered = sorted(energy_values)
                count = len(ordered)
                median = (
                    ordered[count // 2]
                    if count % 2 == 1
                    else (ordered[count // 2 - 1] + ordered[count // 2]) / 2.0
                )
                p95_index = min(count - 1, max(0, math.ceil(0.95 * count) - 1))
                row["energy_joules"] = median
                row["joules_per_job"] = median
                row["reasons"].pop("energy_joules", None)
                row["reasons"].pop("joules_per_job", None)
                stats = {
                    "count": count,
                    "median": median,
                    "p95": ordered[p95_index],
                    "min": ordered[0],
                    "max": ordered[-1],
                }
                aggregates["energy_joules"] = dict(stats)
                aggregates["joules_per_job"] = dict(stats)
            if committed_missing or not committed_values:
                row["committed_tokens"] = None
                row["reasons"]["committed_tokens"] = (
                    "committed token count is unavailable for at least one repetition"
                )
                aggregates["committed_tokens"] = None
            else:
                ordered = sorted(committed_values)
                count = len(ordered)
                median = (
                    ordered[count // 2]
                    if count % 2 == 1
                    else (ordered[count // 2 - 1] + ordered[count // 2]) / 2.0
                )
                row["committed_tokens"] = median
                row["reasons"].pop("committed_tokens", None)
                aggregates["committed_tokens"] = {
                    "count": count,
                    "median": median,
                    "p95": ordered[min(count - 1, max(0, math.ceil(0.95 * count) - 1))],
                    "min": ordered[0],
                    "max": ordered[-1],
                }
            row["aggregates"] = aggregates
            rows.append(row)
    return {
        "format": FORMAT,
        "quality_manifest": manifest,
        "rows": rows,
        "commands": list(commands) if commands is not None else list(DEFAULT_COMMANDS),
        "notes": [
            "Measurements are per-machine B15 JSONL events; missing rows remain blocked.",
            "Quality evidence rows report the first mismatch in quality_first_mismatch; blocked quality rows show no first mismatch because no full oracle was run.",
            "Cap deficit is computed only when a measured memory peak and an explicit cap are both available; otherwise it remains null with a reason.",
            "Measured rows report the median across completed repetitions for latency/rates/energy/committed tokens and carry p95/min/max in the JSON aggregates; energy is null with a reason unless every completed repetition measured it, memory peak and cap deficit use the maximum peak across all completed repetitions, and rows with nonzero draft counters are blocked because speculation must be off.",
            "Blocked hardware measurements: the pinned Qwen4-35B-A3B BF16 checkpoint, private held-out prompts/tasks, full BF16 reference outputs, a calibrated AC power meter, the M2 Pro target Mac, and verified Ollama/llama.cpp reference engines are unavailable in this workspace.",
            "Release benchmarks use the default speculation-off configuration (MTP depth 0); the local M3 Max build and B15 tiny-fixture bench tests are test-only smoke evidence and are not qualification measurements.",
            "Reference engine availability and paired performance comparisons are B27 scope.",
            "No full-model performance claim is made until the end-to-end comparisons qualify.",
        ],
    }


def _cell(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def render_markdown(matrix: dict[str, Any]) -> str:
    """Render a baseline matrix with reproducible commands and blocked reasons."""

    lines = [
        "# Breeze baseline matrix",
        "",
        "Generated from versioned B15 benchmark records and frozen quality manifests.",
        "Performance claims remain closed until the end-to-end paired comparisons qualify.",
        "",
        "## Reproducible commands",
        "",
        "```sh",
    ]
    lines.extend(matrix.get("commands", DEFAULT_COMMANDS))
    lines.extend(
        [
            "```",
            "",
            "## Quality manifest",
            "",
        ]
    )
    manifest = matrix.get("quality_manifest") or {}
    lines.extend(
        [
            f"- manifest: `{_cell(manifest.get('path'))}`",
            f"- format: `{_cell(manifest.get('format'))}`",
            f"- status: `{_cell(manifest.get('status'))}`",
            f"- manifest hash: `{_cell(manifest.get('manifest_hash'))}`",
            f"- repository: `{_cell(manifest.get('repository'))}`",
            f"- revision: `{_cell(manifest.get('revision'))}`",
            f"- blocked reason: {_cell(manifest.get('blocked_reason'))}",
            "",
            "## Baseline rows",
            "",
            "| Machine | Precision | Workload | Status | First token ns | Prefill tok/s | Decode tok/s | End-to-end tok/s | Energy J | Memory peak B | Cap B | Cap deficit B | Quality | First mismatch | Reference engine | Reasons |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in matrix.get("rows", []):
        reasons = row.get("reasons") or {}
        if row.get("status") == "blocked":
            unique = []
            for key in ("first_token_ns", "cap_deficit_bytes", "quality_status"):
                value = reasons.get(key)
                if value and value not in unique:
                    unique.append(value)
            reason_text = "; ".join(unique)
        else:
            reason_text = "; ".join(
                f"{key}: {value}" for key, value in sorted(reasons.items()) if value
            )
        engine = row.get("reference_engine") or {}
        engine_text = (
            f"available={_cell(engine.get('available'))}"
            + (
                f" ({engine.get('reason')})"
                if engine.get("reason")
                else ""
            )
        )
        lines.append(
            "| "
            + " | ".join(
                _cell(value)
                for value in [
                    row.get("machine"),
                    row.get("precision"),
                    row.get("workload"),
                    row.get("status"),
                    row.get("first_token_ns"),
                    row.get("prefill_tokens_per_second"),
                    row.get("decode_tokens_per_second"),
                    row.get("end_to_end_tokens_per_second"),
                    row.get("energy_joules"),
                    row.get("memory_peak_bytes"),
                    row.get("cap_bytes"),
                    row.get("cap_deficit_bytes"),
                    row.get("quality_status"),
                    row.get("quality_first_mismatch"),
                    engine_text,
                    reason_text,
                ]
            )
            + " |"
        )
    lines.extend(["", "## Notes", ""])
    lines.extend(f"- {note}" for note in matrix.get("notes", []))
    lines.append("")
    return "\n".join(lines)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", action="append", type=Path)
    parser.add_argument("--quality", action="append", type=Path)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--reference-engines", type=Path)
    parser.add_argument("--quality-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args(arguments)
    records: list[dict[str, Any]] = []
    for events_path in args.events or []:
        records.extend(events.parse_jsonl(events_path.read_text(encoding="utf-8")))
    quality_reports: list[dict[str, Any]] = []
    for quality_path in args.quality or []:
        loaded = json.loads(quality_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            quality_reports.extend(
                report for report in loaded if isinstance(report, dict)
            )
        elif isinstance(loaded, dict) and isinstance(loaded.get("reports"), list):
            quality_reports.extend(
                report for report in loaded["reports"] if isinstance(report, dict)
            )
        elif isinstance(loaded, dict):
            quality_reports.append(loaded)
        else:
            raise SystemExit("--quality must contain an object or list of objects")
    specs = None
    if args.spec is not None:
        specs = json.loads(args.spec.read_text(encoding="utf-8"))
        if not isinstance(specs, list):
            raise SystemExit("--spec must contain a JSON list")
    engines = None
    if args.reference_engines is not None:
        engines = json.loads(args.reference_engines.read_text(encoding="utf-8"))
        if not isinstance(engines, dict):
            raise SystemExit("--reference-engines must contain a JSON object")
    quality_manifest = None
    manifest_path = None
    if args.quality_manifest is not None and args.quality_manifest.exists():
        manifest_path = args.quality_manifest
        manifest = json.loads(args.quality_manifest.read_text(encoding="utf-8"))
        if isinstance(manifest, dict) and manifest.get("format") == QUALITY_MANIFEST_FORMAT:
            quality_manifest = manifest
    matrix = build_matrix(
        records,
        specs=specs,
        quality_reports=quality_reports,
        reference_engines=engines,
        quality_manifest=quality_manifest,
        quality_manifest_path=manifest_path,
    )
    text = json.dumps(matrix, sort_keys=True, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(matrix), encoding="utf-8")
    if args.out is None and args.markdown is None:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
