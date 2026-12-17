"""Versioned benchmark event validation and block energy summaries."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import energy


SCHEMA_VERSION = 1
STATUSES = {"completed", "cancelled", "failed"}
STOP_REASONS = {"length", "stop", "cancel", "error"}



M2_MACHINE_LABEL = "M2 Pro 32 GiB (EcoStream)"
M3_MACHINE_LABEL = "M3 Max 48 GiB (BalancedFast)"


def canonical_machine_name(value: object) -> str:
    """Normalize target-machine labels and B15 bench machine IDs."""

    if not isinstance(value, str) or not value:
        return str(value)
    if value in (M2_MACHINE_LABEL, M3_MACHINE_LABEL):
        return value
    lowered = value.lower()
    if ("m2pro" in lowered or "m2 pro" in lowered) and (
        "34359738368" in value or "32 gib" in lowered or "32gib" in lowered
    ):
        return M2_MACHINE_LABEL
    if ("m3max" in lowered or "m3 max" in lowered) and (
        "51539607552" in value or "48 gib" in lowered or "48gib" in lowered
    ):
        return M3_MACHINE_LABEL
    return value

def canonical_machine_for_record(record: dict) -> str:
    device = record.get("device") or {}
    if isinstance(device, dict):
        chip = device.get("chip")
        ram = device.get("physical_ram_bytes")
        if chip == "M2Pro" and ram == 34359738368:
            return M2_MACHINE_LABEL
        if chip == "M3Max" and ram == 51539607552:
            return M3_MACHINE_LABEL
    return canonical_machine_name(record.get("machine"))


class EventError(ValueError):
    """Raised when benchmark records or JSONL streams are invalid."""


def _is_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_dict(record: dict, key: str) -> dict:
    value = record.get(key)
    if not isinstance(value, dict):
        raise EventError(f"{key} must be an object")
    return value


def _require_nonnegative_int(fields: dict, name: str, context: str) -> int:
    value = fields.get(name)
    if not _is_integer(value) or value < 0:
        raise EventError(f"{context}.{name} must be a non-negative integer")
    return int(value)


def _optional_nonnegative_int(fields: dict, name: str, context: str) -> int | None:
    value = fields.get(name)
    if value is None:
        return None
    if not _is_integer(value) or value < 0:
        raise EventError(f"{context}.{name} must be null or a non-negative integer")
    return int(value)


def _optional_number(fields: dict, name: str, context: str, nonnegative: bool = False) -> float | None:
    value = fields.get(name)
    if value is None:
        return None
    if not _is_number(value):
        raise EventError(f"{context}.{name} must be null or a finite number")
    number = float(value)
    if not math.isfinite(number) or (nonnegative and number < 0.0):
        raise EventError(f"{context}.{name} must be a finite number")
    return number


def _optional_string(fields: dict, name: str, context: str) -> str | None:
    value = fields.get(name)
    if value is None:
        return None
    if not isinstance(value, str):
        raise EventError(f"{context}.{name} must be null or a string")
    return value


def _requires_reason(reason: object, context: str) -> None:
    if not isinstance(reason, str) or not reason:
        raise EventError(f"{context} requires a non-empty reason when unavailable")


def validate_record(record: object) -> None:
    """Validate one versioned run record."""

    if not isinstance(record, dict):
        raise EventError("run record must be a JSON object")
    if record.get("schema_version") != SCHEMA_VERSION or isinstance(
        record.get("schema_version"), bool
    ):
        raise EventError("unsupported benchmark schema_version")
    for key in ("machine", "workload", "engine", "manifest_hash"):
        value = record.get(key)
        if not isinstance(value, str) or not value:
            raise EventError(f"{key} must be a non-empty string")
    _require_nonnegative_int(record, "block", "record")
    _require_nonnegative_int(record, "repetition", "record")
    status = record.get("status")
    if status not in STATUSES:
        raise EventError("status must be completed, cancelled or failed")

    timestamps = _require_dict(record, "timestamps_ns")
    start = _require_nonnegative_int(timestamps, "start", "timestamps_ns")
    prefill_end = _require_nonnegative_int(timestamps, "prefill_end", "timestamps_ns")
    end = _require_nonnegative_int(timestamps, "end", "timestamps_ns")
    first_token = _optional_nonnegative_int(timestamps, "first_token", "timestamps_ns")
    tokens = timestamps.get("tokens")
    if not isinstance(tokens, list) or any(
        not _is_integer(value) or value < 0 for value in tokens
    ):
        raise EventError("timestamps_ns.tokens must be a list of non-negative integers")
    if not (start <= prefill_end <= end):
        raise EventError("timestamps must be monotonic: start <= prefill_end <= end")
    if first_token is not None and not (prefill_end <= first_token <= end):
        raise EventError("first_token must be between prefill_end and end")
    if any(tokens[index] > tokens[index + 1] for index in range(len(tokens) - 1)):
        raise EventError("token timestamps must be non-decreasing")
    if any(value < start or value > end for value in tokens):
        raise EventError("token timestamps must lie within [start, end]")

    counts = _require_dict(record, "counts")
    prompt_tokens = _require_nonnegative_int(counts, "prompt_tokens", "counts")
    prefill_tokens = _require_nonnegative_int(counts, "prefill_tokens", "counts")
    committed = _require_nonnegative_int(counts, "committed_tokens", "counts")
    decode_tokens = _require_nonnegative_int(counts, "decode_tokens", "counts")
    requested = _require_nonnegative_int(counts, "requested_tokens", "counts")
    stop_reason = counts.get("stop_reason")
    if stop_reason not in STOP_REASONS:
        raise EventError("counts.stop_reason is invalid")
    cancelled = counts.get("cancelled")
    if not isinstance(cancelled, bool):
        raise EventError("counts.cancelled must be a boolean")
    if prefill_tokens > prompt_tokens:
        raise EventError("prefill_tokens cannot exceed prompt_tokens")
    if committed > requested:
        raise EventError("committed_tokens cannot exceed requested_tokens")
    if decode_tokens != committed:
        raise EventError("decode_tokens must equal committed_tokens")
    if len(tokens) != committed:
        raise EventError("token timestamps must match committed_tokens")
    if committed == 0:
        if first_token is not None:
            raise EventError("first_token must be null when no token was committed")
    else:
        if first_token is None:
            raise EventError("first_token is required when tokens were committed")
        if tokens[0] != first_token:
            raise EventError("first token timestamp must equal first_token")
    status_errors = record.get("errors")
    if not isinstance(status_errors, list) or any(
        not isinstance(error, str) or not error for error in status_errors
    ):
        raise EventError("errors must be a list of non-empty strings")
    if status == "cancelled":
        if not cancelled or stop_reason != "cancel":
            raise EventError("cancelled status requires cancelled=true and stop_reason=cancel")
    elif status == "completed":
        if cancelled or stop_reason not in {"length", "stop"}:
            raise EventError("completed status requires a normal stop reason")
        if status_errors:
            raise EventError("completed status requires empty errors")
    else:
        if cancelled or stop_reason != "error":
            raise EventError("failed status requires cancelled=false and stop_reason=error")
        if not status_errors:
            raise EventError("failed status requires non-empty errors")

    rates = _require_dict(record, "rates")
    ttft = _optional_nonnegative_int(rates, "ttft_ns", "rates")
    prefill_rate = _optional_number(
        rates, "prefill_tokens_per_second", "rates", nonnegative=True
    )
    decode_rate = _optional_number(
        rates, "decode_tokens_per_second", "rates", nonnegative=True
    )
    decode_reason = _optional_string(rates, "decode_rate_reason", "rates")
    if first_token is None:
        if ttft is not None:
            raise EventError("ttft_ns must be null without a first token")
    elif ttft != first_token - start:
        raise EventError("ttft_ns must equal first_token - start")
    if prefill_end > start and prefill_tokens > 0:
        expected_prefill = prefill_tokens / ((prefill_end - start) / 1e9)
    else:
        expected_prefill = None
    if expected_prefill is None:
        if prefill_rate is not None:
            raise EventError("prefill rate requires positive prefill duration and tokens")
    elif prefill_rate is not None and not math.isclose(
        prefill_rate, expected_prefill, rel_tol=1e-9, abs_tol=1e-9
    ):
        raise EventError("prefill rate does not match prefill tokens and duration")
    expected_decode = None
    if committed >= 2:
        last = tokens[-1]
        if last > first_token:
            expected_decode = (committed - 1) / ((last - first_token) / 1e9)
    if expected_decode is None:
        if decode_rate is not None:
            raise EventError("decode rate requires at least two advancing tokens")
        _requires_reason(decode_reason, "rates.decode_rate_reason")
    else:
        if decode_rate is None:
            raise EventError("decode rate must be present for advancing tokens")
        if not math.isclose(decode_rate, expected_decode, rel_tol=1e-9, abs_tol=1e-9):
            raise EventError("decode rate does not match token timestamps")
        if decode_reason is not None:
            raise EventError("decode_rate_reason must be null when decode rate is present")

    memory = _require_dict(record, "memory")
    peak = _optional_nonnegative_int(memory, "peak_bytes", "memory")
    rss = _optional_nonnegative_int(memory, "rss_bytes", "memory")
    if not isinstance(memory.get("source"), str):
        raise EventError("memory.source must be a string")
    memory_reason = _optional_string(memory, "reason", "memory")
    if peak is None or rss is None:
        _requires_reason(memory_reason, "memory.reason")
    elif memory_reason is not None:
        raise EventError("memory.reason must be null when peak and rss are present")

    for group, names in (
        ("cache", ("hits", "hit_bytes", "misses")),
        ("draft", ("proposed", "accepted", "rejected")),
    ):
        fields = _require_dict(record, group)
        for name in names:
            _require_nonnegative_int(fields, name, group)

    device = _require_dict(record, "device")
    if not isinstance(device.get("chip"), str):
        raise EventError("device.chip must be a string")
    _require_nonnegative_int(device, "physical_ram_bytes", "device")
    _optional_nonnegative_int(device, "gpu_cores", "device")
    for name in ("unified_memory", "metal_device"):
        if not isinstance(device.get(name), bool):
            raise EventError(f"device.{name} must be a boolean")

    artifact = _require_dict(record, "artifact")
    for name in ("path", "kind", "recipe"):
        if not isinstance(artifact.get(name), str) or not artifact.get(name):
            raise EventError(f"artifact.{name} must be a non-empty string")
    if not isinstance(artifact.get("lossy"), bool):
        raise EventError("artifact.lossy must be a boolean")

    meter = _optional_string(record, "meter_trace_id", "record")
    if meter == "":
        raise EventError("record.meter_trace_id must be null or a non-empty string")
    power = _optional_number(record, "power_watts", "record", nonnegative=True)
    joules = _optional_number(record, "energy_joules", "record", nonnegative=True)
    reason = _optional_string(record, "measurement_reason", "record")
    if meter is None or power is None or joules is None:
        _requires_reason(reason, "measurement_reason")



def _record_key(record: dict) -> tuple:
    return (
        record["machine"],
        record["workload"],
        record["block"],
        record["engine"],
        record["repetition"],
    )


def _validate_set(records: Iterable[dict]) -> list[dict]:
    validated = list(records)
    seen: set[tuple] = set()
    manifest: str | None = None
    for record in validated:
        validate_record(record)
        key = _record_key(record)
        if key in seen:
            raise EventError("duplicate benchmark run key")
        seen.add(key)
        if manifest is None:
            manifest = record["manifest_hash"]
        elif record["manifest_hash"] != manifest:
            raise EventError("mixed manifest hashes in benchmark input")
    return validated


def parse_jsonl(text: str) -> list[dict]:
    """Parse and validate a JSONL stream of versioned run records."""

    records = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise EventError(f"invalid benchmark JSON: {error}") from error
        records.append(value)
    return _validate_set(records)


def useful_work(records: Sequence[dict]) -> tuple[int, int]:
    """Count completed jobs and committed useful tokens once."""

    validated = _validate_set(records)
    jobs = 0
    tokens = 0
    for record in validated:
        if record["status"] != "completed":
            continue
        jobs += 1
        tokens += record["counts"]["committed_tokens"]
    return jobs, tokens


def decode_rate(record: dict) -> float | None:
    """Return committed tokens per second, or None when fewer than two exist."""

    validate_record(record)
    committed = record["counts"]["committed_tokens"]
    if committed < 2:
        return None
    timestamps = record["timestamps_ns"]
    first = timestamps["first_token"]
    if first is None:
        return None
    last = timestamps["tokens"][-1]
    elapsed_ns = last - first
    if elapsed_ns <= 0:
        return None
    return (committed - 1) / (elapsed_ns / 1_000_000_000.0)


@dataclass(frozen=True)
class BlockSummary:
    block: int
    manifest_hash: str
    energy_joules: float
    jobs: int
    useful_tokens: int
    joules_per_job: float | None
    joules_per_token: float | None


def summarize_block(
    records: Sequence[dict],
    samples: Iterable[Sequence[object]],
    start_ns: int,
    end_ns: int,
) -> BlockSummary:
    """Integrate one block's wall energy once and divide by useful work."""

    validated = _validate_set(records)
    if not validated:
        raise EventError("at least one run record is required")
    first = validated[0]
    identity = (
        first["machine"],
        first["workload"],
        first["block"],
        first["engine"],
        first["manifest_hash"],
    )
    for record in validated[1:]:
        if (
            record["machine"],
            record["workload"],
            record["block"],
            record["engine"],
            record["manifest_hash"],
        ) != identity:
            raise EventError("block summary requires one machine/workload/block/engine/manifest")
    jobs = 0
    tokens = 0
    for record in validated:
        if record["status"] != "completed":
            continue
        jobs += 1
        tokens += record["counts"]["committed_tokens"]
    try:
        joules = energy.integrate(samples, start_ns, end_ns)
    except energy.EnergyError as error:
        raise EventError(str(error)) from error
    per_job = energy.joules_per_job(joules, jobs) if jobs > 0 else None
    per_token = energy.joules_per_token(joules, tokens) if tokens > 0 else None
    return BlockSummary(
        block=first["block"],
        manifest_hash=first["manifest_hash"],
        energy_joules=joules,
        jobs=jobs,
        useful_tokens=tokens,
        joules_per_job=per_job,
        joules_per_token=per_token,
    )


def load_power_csv(path: str | Path) -> list[tuple[int, float]]:
    """Load a meter CSV with header timestamp_ns,watts."""

    csv_path = Path(path)
    try:
        text = csv_path.read_text(encoding="utf-8")
    except OSError as error:
        raise EventError(f"cannot read power CSV: {error}") from error
    reader = csv.reader(text.splitlines())
    header = next(reader, None)
    if header != ["timestamp_ns", "watts"]:
        raise EventError("power CSV header must be timestamp_ns,watts")
    samples: list[tuple[int, float]] = []
    for row in reader:
        if not row or all(not cell.strip() for cell in row):
            continue
        if len(row) != 2:
            raise EventError("power CSV rows must have two fields")
        try:
            timestamp = int(row[0], 10)
            watts = float(row[1])
        except ValueError as error:
            raise EventError(f"invalid power CSV row: {row}") from error
        samples.append((timestamp, watts))
    return samples
