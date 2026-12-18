"""Engine scheduling, request builders and paired-row normalization (B27)."""
from __future__ import annotations

import math
import random

import energy as energy_module
from events import M2_MACHINE_LABEL, M3_MACHINE_LABEL


class EvidenceError(ValueError):
    pass

class EvidenceMissing(EvidenceError):
    pass

class RawFailure(EvidenceError):
    pass

class EvidenceInvalid(EvidenceError):
    pass

class InvalidMetric(EvidenceError):
    pass

ENGINES = ("breeze", "ollama", "llama.cpp")
MACHINE_ALIASES = {M2_MACHINE_LABEL: "m2-pro", M3_MACHINE_LABEL: "m3-max"}
WORKLOAD_ALIASES = {
    "short_turn": "short", "repository_prompt": "repository",
    "reused_context": "reused", "agent_job": "agent",
}
MACHINES = ("m2-pro", "m3-max")
WORKLOADS = ("short", "repository", "reused", "agent")


def _finite_positive(value, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _ids(value, name: str) -> list[int]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a nonempty list")
    if any(not isinstance(item, int) or isinstance(item, bool) or item < 0 for item in value):
        raise ValueError(f"{name} must contain non-negative integer token IDs")
    return list(value)


def normalize_row(row: dict, manifest: dict, report: str, strict: bool = True) -> dict:
    """Validate and canonicalize one row; never fill missing evidence."""
    if not isinstance(row, dict):
        raise EvidenceMissing("row must be an object")
    item = dict(row)
    energy_sources = [name for name in ("joules", "energy_joules", "meter_samples") if name in item]
    if len(energy_sources) > 1:
        raise EvidenceInvalid("row carries multiple energy sources")
    if "energy_joules" in item:
        item["joules"] = item["energy_joules"]
        item.pop("energy_joules", None)
    if item.get("status") is not None and item["status"] not in ("ok", "completed", "pass"):
        raise RawFailure(f"raw failure status {item['status']!r}")
    required_early = (
        "machine", "workload", "block", "engine", "repetition", "status",
        "weights_hash", "manifest_hash", "prompt_ids", "output_ids",
        "elapsed_ns", "ttft_samples_ns", "meter_uncertainty_j",
        "warm_cache", "cache_state", "quality_pass", "quality_score",
        "meter_trace_id", "jobs", "start_ns", "end_ns",
    )
    missing_early = [name for name in required_early if name not in item or item[name] is None]
    if missing_early:
        raise EvidenceMissing("missing fields: " + ", ".join(missing_early))
    if not energy_sources:
        raise EvidenceMissing("missing energy source (joules/energy_joules/meter_samples)")
    jobs = item["jobs"]
    if not isinstance(jobs, int) or isinstance(jobs, bool) or jobs <= 0:
        raise EvidenceInvalid("jobs must be a positive integer")
    if not isinstance(item["weights_hash"], str) or not item["weights_hash"]:
        raise EvidenceMissing("weights_hash must be a nonempty string")
    if not isinstance(item["elapsed_ns"], int) or isinstance(item["elapsed_ns"], bool) or item["elapsed_ns"] <= 0:
        raise InvalidMetric("elapsed_ns must be a positive integer")
    from_meter = "meter_samples" in item
    start_ns = item.get("start_ns")
    end_ns = item.get("end_ns")
    if not isinstance(start_ns, int) or isinstance(start_ns, bool) or start_ns < 0:
        raise EvidenceInvalid("start_ns must be a non-negative integer")
    if not isinstance(end_ns, int) or isinstance(end_ns, bool) or end_ns - start_ns < 30_000_000_000:
        raise EvidenceInvalid("block must span at least 30 seconds")
    elapsed_for_span = item.get("elapsed_ns")
    if jobs * elapsed_for_span > end_ns - start_ns:
        raise EvidenceInvalid("jobs * elapsed_ns exceeds the block window")
    if jobs * elapsed_for_span * 10 < (end_ns - start_ns) * 9:
        raise EvidenceInvalid("jobs * elapsed_ns covers too little of the block window")
    if from_meter:
        samples = item.pop("meter_samples")
        if not isinstance(samples, list):
            raise EvidenceMissing("meter_samples must be a list")
        inside = []
        timestamps = []
        for sample in samples:
            if not isinstance(sample, (list, tuple)) or len(sample) != 2:
                raise EvidenceInvalid("meter sample must be [ns, watts]")
            timestamp = sample[0]
            if not isinstance(timestamp, int) or isinstance(timestamp, bool):
                raise EvidenceInvalid("meter sample timestamp must be integer ns")
            try:
                watts = float(sample[1])
            except (TypeError, ValueError, OverflowError) as error:
                raise InvalidMetric("meter watts must be numeric") from error
            if not math.isfinite(watts):
                raise InvalidMetric("meter watts must be finite")
            if start_ns <= timestamp <= end_ns:
                inside.append(sample)
                timestamps.append(timestamp)
        if len(inside) < 101:
            raise EvidenceMissing("meter_samples requires at least 100 intervals inside the block")
        timestamps.sort()
        periods = [timestamps[index + 1] - timestamps[index] for index in range(len(timestamps) - 1)]
        mean_period = (timestamps[-1] - timestamps[0]) / (len(timestamps) - 1)
        if mean_period <= 0 or mean_period > 105_000_000:
            raise EvidenceInvalid("meter samples mean in-window period must be at least 10 Hz (5% tolerance)")
        nominal = min(int(sorted(periods)[len(periods) // 2]), 100_000_000)
        try:
            total = energy_module.integrate(samples, start_ns, end_ns, sample_period_ns=nominal)
        except (energy_module.EnergyError, OverflowError) as error:
            raise EvidenceInvalid(f"meter integration failed: {error}") from error
        try:
            item["joules"] = total / jobs
        except OverflowError as error:
            raise InvalidMetric("energy per job overflow") from error
    if item["engine"] not in ENGINES:
        raise EvidenceInvalid(f"unknown engine {item['engine']!r}")
    if not isinstance(item["machine"], str) or not isinstance(item["workload"], str):
        raise EvidenceInvalid("labels must be strings")
    item["machine"] = MACHINE_ALIASES.get(item["machine"], item["machine"])
    item["workload"] = WORKLOAD_ALIASES.get(item["workload"], item["workload"])
    if item["machine"] not in MACHINES or item["workload"] not in WORKLOADS:
        raise EvidenceInvalid("unknown machine or workload label")
    if not isinstance(item["quality_pass"], bool) or not isinstance(item["warm_cache"], bool) or not isinstance(item["cache_state"], str):
        raise EvidenceInvalid("quality/cache fields must be typed")
    if item.get("joules") is None:
        raise EvidenceMissing("meter/joules unavailable")
    try:
        if not isinstance(item["quality_score"], (int, float)) or isinstance(item["quality_score"], bool):
            raise InvalidMetric("quality_score must be a number")
        if not math.isfinite(item["quality_score"]) or not 0.0 <= item["quality_score"] <= 1.0:
            raise InvalidMetric("quality_score must be finite in [0,1]")
        if not isinstance(item["ttft_samples_ns"], list) or not item["ttft_samples_ns"]:
            raise InvalidMetric("ttft_samples_ns must be a nonempty list")
        for sample in item["ttft_samples_ns"]:
            if not isinstance(sample, int) or isinstance(sample, bool) or sample <= 0:
                raise InvalidMetric("ttft_samples_ns values must be positive integers")
        _finite_positive(item["joules"], "joules")
        _finite_positive(item["meter_uncertainty_j"], "meter_uncertainty_j")
    except (ValueError, OverflowError) as error:
        raise InvalidMetric(str(error)) from error
    if not isinstance(item["meter_trace_id"], str) or not item["meter_trace_id"]:
        raise EvidenceMissing("meter_trace_id must be a nonempty string")
    jobs = item["jobs"]
    if len(item["ttft_samples_ns"]) != jobs:
        raise EvidenceInvalid("ttft_samples_ns length must equal jobs")
    if sum(item["ttft_samples_ns"]) > jobs * item["elapsed_ns"]:
        raise InvalidMetric("sum of ttft samples exceeds jobs * elapsed_ns")
    if not from_meter:
        try:
            item["joules"] = float(item["joules"]) / jobs
            item["meter_uncertainty_j"] = float(item["meter_uncertainty_j"]) / jobs
        except OverflowError as error:
            raise InvalidMetric("per-job energy overflow") from error
    else:
        item["meter_uncertainty_j"] = float(item["meter_uncertainty_j"]) / jobs
    if not isinstance(item["block"], int) or isinstance(item["block"], bool) or item["block"] < 0:
        raise EvidenceInvalid("block must be a non-negative integer")
    if not isinstance(item["repetition"], int) or isinstance(item["repetition"], bool) or item["repetition"] < 0:
        raise EvidenceInvalid("repetition must be a non-negative integer")
    attempt = item.get("attempt", 0)
    if not isinstance(attempt, int) or isinstance(attempt, bool) or attempt < 0:
        raise EvidenceInvalid("attempt must be a non-negative integer")
    excluded = item.get("excluded", False)
    if not isinstance(excluded, bool):
        raise EvidenceInvalid("excluded must be a boolean")
    if excluded and (not isinstance(item.get("exclusion_reason"), str) or not item.get("exclusion_reason")):
        raise EvidenceMissing("excluded rows require an exclusion_reason")
    item["attempt"] = attempt
    item["excluded"] = excluded
    item["prompt_ids"] = _ids(item["prompt_ids"], "prompt_ids")
    item["output_ids"] = _ids(item["output_ids"], "output_ids")
    if item["manifest_hash"] != manifest.get("manifest_hash"):
        raise EvidenceInvalid("row manifest hash changed from manifest")
    if strict and item["weights_hash"] != manifest.get("weights_hash"):
        raise EvidenceInvalid("row weights hash changed from manifest")
    item["report"] = report
    return item


def normalize_rows(rows: list[dict], manifest: dict, report: str = "controlled",
                   strict: bool = True) -> list[dict]:
    return [normalize_row(row, manifest, report, strict) for row in rows]


def engine_schedule(blocks: list[int], engines=ENGINES, seed: int = 17) -> list[tuple[int, str]]:
    """Generate the randomized within-block engine order for planned blocks."""
    rng = random.Random(seed)
    schedule = []
    for block in sorted(blocks):
        order = list(engines)
        rng.shuffle(order)
        schedule.extend((block, engine) for engine in order)
    return schedule


def build_engine_request(engine: str, model: str, messages: list[dict],
                         max_tokens: int, stream: bool = True, workload: str = "short",
                         turn: int = 1) -> dict:
    """Build engine-specific chat requests for frozen messages (no placeholder IDs)."""
    if engine not in ENGINES:
        raise ValueError(f"unknown engine {engine!r}")
    if not isinstance(messages, list) or not messages:
        raise ValueError("frozen messages are required")
    payload = {"model": model, "messages": messages, "stream": stream,
               "max_tokens": max_tokens, "temperature": 0}
    if engine != "breeze":
        payload["stream_options"] = {"include_usage": True}
    if engine == "ollama":
        payload["reasoning_effort"] = "none"
    elif engine == "llama.cpp":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["cache_prompt"] = workload in ("reused", "agent") and turn > 1
    return payload
