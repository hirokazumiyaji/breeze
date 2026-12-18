"""Paired controlled/operational comparison verdicts (B27).

Every verdict is explicit: pass, fail, inconclusive or blocked.  Missing raw
evidence, changed canonical weights, unequal work, duplicate keys, raw failures,
cache mismatches, quality/energy losses and noisy/tied intervals never pass.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import json
import math
import random
import statistics

from adapters import (
    ENGINES, MACHINE_ALIASES, MACHINES, WORKLOAD_ALIASES, WORKLOADS, EvidenceMissing,
    InvalidMetric, RawFailure, normalize_row,
)


def _canonical_row(row: dict) -> dict:
    item = dict(row)
    machine = item.get("machine")
    workload = item.get("workload")
    if isinstance(machine, str):
        item["machine"] = MACHINE_ALIASES.get(machine, machine)
    if isinstance(workload, str):
        item["workload"] = WORKLOAD_ALIASES.get(workload, workload)
    return item

SEED = 17
RESAMPLES = 10000
MIN_BLOCKS = 20
COMPETITORS = ENGINES


@dataclass
class RowVerdict:
    machine: str
    competitor: str
    workload: str
    status: str
    reason: str = ""
    needed_rerun: str = ""
    elapsed_ratio: float | None = None
    joules_ratio: float | None = None
    rate_ratio: float | None = None
    elapsed_interval: tuple[float, float] | None = None
    joules_interval: tuple[float, float] | None = None
    rate_interval: tuple[float, float] | None = None
    p95_ttft: tuple[float, float] | None = None

    def as_dict(self) -> dict:
        return {
            "machine": self.machine, "competitor": self.competitor,
            "workload": self.workload, "status": self.status,
            "reason": self.reason, "needed_rerun": self.needed_rerun,
            "elapsed_ratio": self.elapsed_ratio,
            "joules_ratio": self.joules_ratio,
            "rate_ratio": self.rate_ratio,
            "elapsed_interval": self.elapsed_interval,
            "joules_interval": self.joules_interval,
            "rate_interval": self.rate_interval,
            "p95_ttft": self.p95_ttft,
        }


@dataclass
class Verdict:
    status: str
    reason: str = ""
    rows: dict[tuple[str, str, str], RowVerdict] = field(default_factory=dict)
    reports: dict[str, dict] = field(default_factory=dict)
    needed_rerun: str = ""

    def as_dict(self) -> dict:
        return {
            "status": self.status, "reason": self.reason,
            "needed_rerun": self.needed_rerun,
            "rows": [row.as_dict() for row in self.rows.values()],
            "reports": self.reports,
        }

    def to_json(self) -> str:
        return json.dumps(self.as_dict(), indent=2, sort_keys=True)


def _quantile(values: list[float], fraction: float) -> float:
    if not values:
        raise ValueError("empty values")
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


# Identical paired cells repeat the same deterministic 10000-resample bootstrap.
@lru_cache(maxsize=512)
def _bootstrap_cached(numerators: tuple, denominators: tuple,
                      resamples: int, seed: int) -> tuple[float, float, float]:
    ratios = [num / den for num, den in zip(numerators, denominators)]
    point = statistics.median(ratios)
    rng = random.Random(seed)
    count = len(ratios)
    samples = []
    for _ in range(resamples):
        sample = [ratios[rng.randrange(count)] for _ in range(count)]
        sample.sort()
        middle = count // 2
        if count % 2:
            samples.append(sample[middle])
        else:
            samples.append((sample[middle - 1] + sample[middle]) / 2.0)
    return point, _quantile(samples, 0.025), _quantile(samples, 0.975)


def bootstrap_ratio(numerators: list[float], denominators: list[float],
                    resamples: int = RESAMPLES, seed: int = SEED) -> tuple[float, float, float]:
    if not numerators or len(numerators) != len(denominators):
        raise ValueError("paired values required")
    if any(not math.isfinite(value) or value <= 0 for value in numerators + denominators):
        raise ValueError("positive finite values required")
    return _bootstrap_cached(tuple(numerators), tuple(denominators), resamples, seed)


def _validate_manifest(manifest: dict) -> str:
    if not isinstance(manifest, dict):
        return "manifest must be an object"
    if not manifest.get("weights_hash") or not manifest.get("manifest_hash"):
        return "manifest must include weights_hash and manifest_hash"
    for key, required in (("machines", MACHINES), ("competitors", COMPETITORS), ("workloads", WORKLOADS)):
        values = manifest.get(key)
        if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
            return f"manifest {key} entries must be strings"
        if set(values) != set(required):
            return f"manifest must declare exactly the required {key}"
    repetitions = manifest.get("planned_repetitions")
    if not isinstance(repetitions, int) or isinstance(repetitions, bool) or repetitions <= 0:
        return "manifest planned_repetitions must be a positive integer"
    planned = manifest.get("planned_blocks")
    if not isinstance(planned, list) or not planned or any(
        not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in planned
    ):
        return "manifest planned_blocks must be a nonempty list of non-negative integers"
    sizes = manifest.get("workload_sizes")
    if not isinstance(sizes, dict) or any(workload not in sizes for workload in WORKLOADS):
        return "manifest must declare workload_sizes for all workloads"
    for workload in WORKLOADS:
        value = sizes[workload]
        if (not isinstance(value, dict) or not isinstance(value.get("prompt_ids"), int)
                or not isinstance(value.get("output_ids"), int)
                or value["prompt_ids"] <= 0 or value["output_ids"] <= 0):
            return "manifest workload_sizes must contain positive prompt_ids/output_ids"
    return ""


def _aggregate_rows(rows: list[dict], manifest: dict, report: str, strict: bool,
                    machine: str, competitor: str, workload: str) -> tuple[list[dict], RowVerdict | None]:
    normalized = []
    for row in rows:
        try:
            normalized.append(normalize_row(row, manifest, report, strict=strict))
        except EvidenceMissing as error:
            return [], RowVerdict(machine, competitor, workload, "blocked", str(error),
                                  "provide complete typed evidence")
        except InvalidMetric as error:
            return [], RowVerdict(machine, competitor, workload, "inconclusive", str(error),
                                  "recollect finite valid metrics")
        except (RawFailure, ValueError) as error:
            return [], RowVerdict(machine, competitor, workload, "fail", str(error),
                                  "rerun with valid frozen evidence")
    return normalized, None


def _cell_verdict(machine: str, competitor: str, workload: str, rows: list[dict],
                  manifest: dict, report: str, strict: bool) -> RowVerdict:
    active = [row for row in rows if not (isinstance(row, dict) and row.get("excluded") is True)]
    normalized, error = _aggregate_rows(active, manifest, report, strict, machine, competitor, workload)
    if error is not None:
        return error
    sizes = manifest["workload_sizes"][workload]
    for row in normalized:
        if len(row["prompt_ids"]) != sizes["prompt_ids"] or len(row["output_ids"]) != sizes["output_ids"]:
            return RowVerdict(machine, competitor, workload, "fail",
                              "workload token sizes do not match manifest",
                              "use frozen prompt/output sizes and rerun")
    for row in normalized:
        if row["engine"] == "breeze" and (row["quality_pass"] is not True or row["quality_score"] < 1.0):
            return RowVerdict(machine, competitor, workload, "fail", "quality check failed",
                              "fix quality before comparing latency/energy")
        if row["engine"] == competitor and (row["quality_pass"] is not True or row["quality_score"] < 1.0):
            return RowVerdict(machine, competitor, workload, "blocked", "competitor is not qualified",
                              "qualify the competitor before comparing")
    grouped: dict[tuple, list[dict]] = {}
    for row in normalized:
        grouped.setdefault((row["block"], row["engine"]), []).append(row)
    blocks = sorted({row["block"] for row in normalized})
    planned = sorted(manifest["planned_blocks"])
    required_repetitions = set(range(manifest["planned_repetitions"]))
    for block in blocks:
        present = {row["repetition"] for row in normalized if row["block"] == block}
        if present != required_repetitions:
            return RowVerdict(machine, competitor, workload, "fail",
                              "block repetitions do not match manifest planned_repetitions",
                              "collect every planned repetition or record exclusions")
    if blocks != planned:
        return RowVerdict(machine, competitor, workload, "fail",
                          "block IDs do not match manifest planned_blocks",
                          "run every planned block or record explicit exclusions")
    breeze_rows = []
    base_rows = []
    for block in blocks:
        left = grouped.get((block, "breeze"), [])
        right = grouped.get((block, competitor), [])
        if not left or not right:
            return RowVerdict(machine, competitor, workload, "blocked",
                              f"missing paired engine in block {block}",
                              "run both engines in every paired block")
        if {row["repetition"] for row in left} != {row["repetition"] for row in right}:
            return RowVerdict(machine, competitor, workload, "fail",
                              "unequal repetition counts", "collect matching repetitions per block")
        breeze_blocks = {row["repetition"]: row for row in left}
        base_blocks = {row["repetition"]: row for row in right}
        for rep in sorted(breeze_blocks):
            a = breeze_blocks[rep]
            b = base_blocks[rep]
            if a["warm_cache"] != b["warm_cache"] or a["cache_state"] != b["cache_state"]:
                return RowVerdict(machine, competitor, workload, "fail",
                                  "warm-cache mismatch", "clear or align cache state and rerun")
            if a["jobs"] != b["jobs"]:
                return RowVerdict(machine, competitor, workload, "fail",
                                  "unequal job counts", "match completed jobs per block")
            if strict and (a["prompt_ids"] != b["prompt_ids"]
                           or a["output_ids"] != b["output_ids"]):
                return RowVerdict(machine, competitor, workload, "fail",
                                  "unequal work, changed weights or unverified token IDs",
                                  "verify identical prompt/output IDs and frozen weights")
        breeze_rows.append(left)
        base_rows.append(right)
    if len(blocks) < MIN_BLOCKS:
        return RowVerdict(machine, competitor, workload, "inconclusive",
                          f"need at least {MIN_BLOCKS} paired blocks (have {len(blocks)})",
                          "collect at least 20 paired blocks")

    def mean_metric(group: list[dict], name: str) -> list[float]:
        return [sum(float(row[name]) for row in rows_for_block) / len(rows_for_block) for rows_for_block in group]

    elapsed = bootstrap_ratio(mean_metric(breeze_rows, "elapsed_ns"), mean_metric(base_rows, "elapsed_ns"))
    joules = bootstrap_ratio(mean_metric(breeze_rows, "joules"), mean_metric(base_rows, "joules"))
    breeze_rate = [
        sum(len(row["output_ids"]) / float(row["elapsed_ns"]) for row in group) / len(group)
        for group in breeze_rows
    ]
    base_rate = [
        sum(len(row["output_ids"]) / float(row["elapsed_ns"]) for row in group) / len(group)
        for group in base_rows
    ]
    rate = bootstrap_ratio(breeze_rate, base_rate)
    breeze_ttft = sorted(float(sample) for group in breeze_rows for row in group for sample in row["ttft_samples_ns"])
    base_ttft = sorted(float(sample) for group in base_rows for row in group for sample in row["ttft_samples_ns"])
    breeze_p95 = _quantile(breeze_ttft, 0.95)
    base_p95 = _quantile(base_ttft, 0.95)
    point_e, low_e, high_e = elapsed
    point_j, low_j, high_j = joules
    point_r, low_r, high_r = rate
    uncertainty = sum(float(row["meter_uncertainty_j"]) for group in breeze_rows + base_rows for row in group)
    saving = sum(sum(float(row["joules"]) for row in group) for group in base_rows) - sum(
        sum(float(row["joules"]) for row in group) for group in breeze_rows)
    verdict = RowVerdict(
        machine, competitor, workload, "inconclusive",
        elapsed_ratio=point_e, joules_ratio=point_j, rate_ratio=point_r,
        elapsed_interval=(low_e, high_e), joules_interval=(low_j, high_j),
        rate_interval=(low_r, high_r), p95_ttft=(breeze_p95, base_p95),
    )
    if high_e >= 1.0 or high_j >= 1.0 or low_r <= 1.0:
        if point_e >= 1.0 or point_j >= 1.0 or point_r <= 1.0:
            verdict.status = "fail"
            verdict.reason = "no clear win or latency/energy loss"
            verdict.needed_rerun = "rerun the affected paired blocks after tuning"
        else:
            verdict.reason = "tie or uncertainty prevents a win"
            verdict.needed_rerun = "collect more paired blocks or reduce noise"
        return verdict
    if not (saving > uncertainty) or not math.isfinite(saving):
        verdict.reason = "energy saving does not exceed combined meter uncertainty"
        verdict.needed_rerun = "use a calibrated meter with smaller uncertainty"
        return verdict
    if workload != "agent" and breeze_p95 > base_p95:
        verdict.status = "fail"
        verdict.reason = "p95 TTFT regressed"
        verdict.needed_rerun = "diagnose TTFT regression and rerun"
        return verdict
    verdict.status = "pass"
    verdict.reason = "clear paired win; quality/energy/TTFT guards passed"
    return verdict


def compare(blocks, manifest: dict) -> Verdict:
    if isinstance(blocks, dict):
        raw_blocks = blocks.get("blocks", [])
        if not isinstance(raw_blocks, list):
            return Verdict("blocked", "blocks must be a list", needed_rerun="provide raw JSONL rows")
        rows = list(raw_blocks)
        embedded = blocks.get("manifest")
        if embedded is not None and embedded != manifest:
            return Verdict("fail", "embedded manifest differs from authoritative manifest",
                           needed_rerun="recompute with one frozen manifest")
    else:
        try:
            rows = list(blocks)
        except TypeError:
            return Verdict("blocked", "blocks must be a list of row objects",
                           needed_rerun="provide raw JSONL row objects")
    problem = _validate_manifest(manifest)
    if problem:
        return Verdict("blocked", problem, needed_rerun="provide a complete frozen manifest")
    if any(not isinstance(row, dict) for row in rows):
        return Verdict("blocked", "blocks must be a list of row objects",
                       needed_rerun="provide raw JSONL row objects")
    rows = [_canonical_row(row) for row in rows]
    if any(not isinstance(row.get("report", "controlled"), str) for row in rows):
        return Verdict("fail", "report names must be strings", needed_rerun="use controlled/operational")
    report_names = sorted({row.get("report", "controlled") for row in rows}) or ["controlled"]
    if "controlled" not in report_names:
        return Verdict("blocked", "controlled report is required and generated separately",
                       needed_rerun="collect and report controlled runs")
    allowed = {"controlled", "operational"}
    if not set(report_names) <= allowed:
        return Verdict("fail", "unknown report name", needed_rerun="use controlled/operational")
    # Global checks: canonical labels, manifest hashes, key types, duplicate keys, trace reuse.
    seen = set()
    traces: dict[str, set] = {}
    for row in rows:
        report = row.get("report", "controlled")
        machine = row.get("machine")
        workload = row.get("workload")
        engine = row.get("engine")
        if machine not in MACHINES or workload not in WORKLOADS or engine not in ENGINES:
            return Verdict("fail", "unknown machine/workload/engine label",
                           needed_rerun="use canonical labels and rerun")
        if row.get("manifest_hash") != manifest.get("manifest_hash"):
            return Verdict("fail", "mixed manifests or missing manifest hash",
                           needed_rerun="rerun with one frozen manifest hash")
        block = row.get("block")
        repetition = row.get("repetition")
        attempt = row.get("attempt", 0)
        if (not isinstance(block, int) or isinstance(block, bool)
                or not isinstance(repetition, int) or isinstance(repetition, bool)
                or not isinstance(attempt, int) or isinstance(attempt, bool)):
            return Verdict("blocked", "block/repetition/attempt must be integers",
                           needed_rerun="provide typed raw row keys")
        key = (report, machine, workload, block, engine, repetition, attempt)
        if key in seen:
            return Verdict("fail", "duplicate (report, machine, workload, block, engine, repetition, attempt) keys",
                           needed_rerun="deduplicate JSONL rows and rerun")
        seen.add(key)
        excluded = row.get("excluded", False)
        if not isinstance(excluded, bool):
            return Verdict("fail", "excluded must be a boolean", needed_rerun="fix excluded flags")
        if excluded and (not isinstance(row.get("exclusion_reason"), str) or not row.get("exclusion_reason")):
            return Verdict("fail", "excluded rows require a nonempty exclusion_reason",
                           needed_rerun="log every exclusion reason")
        trace = row.get("meter_trace_id")
        if isinstance(trace, str) and trace:
            traces.setdefault(trace, set()).add((report, machine, workload, engine, block, repetition, attempt))
    for trace, usage in traces.items():
        if len(usage) > 1:
            return Verdict("fail", f"meter trace {trace!r} is shared across engines/machines/workloads/blocks",
                           needed_rerun="use one meter trace per block, machine, workload and engine")
    active_weights: dict[tuple, set] = {}
    for row in rows:
        if row.get("report", "controlled") != "operational" or row.get("excluded") is True:
            continue
        weights = row.get("weights_hash")
        if not isinstance(weights, str) or not weights:
            continue
        active_weights.setdefault((row.get("machine"), row.get("engine")), set()).add(weights)
    for (machine, engine), hashes in active_weights.items():
        if len(hashes) > 1:
            return Verdict("fail", f"operational configuration weights change within {machine}/{engine}",
                           needed_rerun="recollect one immutable configuration per machine/engine")
    # Reject superseded attempts unless explicitly excluded, and require full-block reruns/exclusions.
    grouped_keys: dict[tuple, list[dict]] = {}
    for row in rows:
        grouped_keys.setdefault(
            (row.get("report", "controlled"), row.get("machine"), row.get("workload"),
             row.get("block")), []
        ).append(row)
    for (report, machine, workload, block), block_rows in grouped_keys.items():
        latest_pair: dict[tuple, int] = {}
        for row in block_rows:
            key = (row.get("engine"), row.get("repetition"))
            latest_pair[key] = max(latest_pair.get(key, -1), row.get("attempt", 0))
        for row in block_rows:
            key = (row.get("engine"), row.get("repetition"))
            if row.get("attempt", 0) < latest_pair[key] and not row.get("excluded"):
                return Verdict("fail", f"superseded attempt not excluded in {report}:{machine}/{workload}/{block}",
                               needed_rerun="exclude superseded attempts or rerun the full block")
        attempt_sets: dict[tuple, set] = {}
        for row in block_rows:
            attempt_sets.setdefault((row.get("engine"), row.get("repetition")), set()).add(row.get("attempt", 0))
        for (engine, repetition), attempts in attempt_sets.items():
            latest_attempt = max(attempts)
            if min(attempts) != 0 or len(attempts) != latest_attempt + 1:
                return Verdict("fail", f"attempts must be contiguous from 0 in {report}:{machine}/{workload}/{block} for {engine}/{repetition}",
                               needed_rerun="retain every attempt and raw failure")
        excluded_rows = [row for row in block_rows if row.get("excluded")]
        active = [row for row in block_rows if not row.get("excluded")]
        for excluded in excluded_rows:
            key = (excluded.get("engine"), excluded.get("repetition"))
            if not any(
                (row.get("engine"), row.get("repetition")) == key
                and row.get("attempt", 0) > excluded.get("attempt", 0)
                for row in active
            ):
                return Verdict("fail", f"excluded row has no later active attempt in {report}:{machine}/{workload}/{block}",
                               needed_rerun="rerun the excluded block for all engines")
        by_engine: dict[str, set] = {}
        for row in active:
            by_engine.setdefault(row.get("engine"), set()).add(
                (row.get("repetition"), row.get("attempt", 0))
            )
        active_attempts = {row.get("attempt", 0) for row in active}
        if had_rerun_or_exclusion := any(
            row.get("excluded") is True or row.get("attempt", 0) > 0 for row in block_rows
        ):
            if len(active_attempts) > 1:
                return Verdict("fail", f"rerun must use one attempt across the full block in {report}:{machine}/{workload}/{block}",
                               needed_rerun="rerun the whole block (all repetitions and engines) at one attempt")
        if set(by_engine) != set(ENGINES) or any(
            values != next(iter(by_engine.values())) for values in by_engine.values()
        ):
            if had_rerun_or_exclusion:
                return Verdict("fail", f"rerun/exclusion must cover all three engines and repetitions in {report}:{machine}/{workload}/{block}",
                               needed_rerun="rerun the full affected block for all engines")
            # Pure missing-engine blocks are left to the per-cell blocked verdicts.
    verdicts: dict[tuple[str, str, str], RowVerdict] = {}
    reports: dict[str, dict] = {}
    missing = []
    for report in report_names:
        report_rows = [row for row in rows if row.get("report", "controlled") == report]
        strict = report == "controlled"
        cell_rows = []
        statuses = []
        for machine in MACHINES:
            for competitor in ("ollama", "llama.cpp"):
                for workload in WORKLOADS:
                    selected = [
                        row for row in report_rows
                        if row.get("machine") == machine and row.get("workload") == workload
                        and row.get("engine") in ("breeze", competitor)
                    ]
                    if not selected:
                        item = RowVerdict(machine, competitor, workload, "blocked",
                                          f"missing {competitor} and breeze evidence",
                                          f"run {competitor} and breeze for {machine}/{workload}")
                        missing.append(f"{report}:{machine}/{competitor}/{workload}")
                    else:
                        try:
                            item = _cell_verdict(machine, competitor, workload, selected, manifest, report, strict)
                        except (OverflowError, ValueError, TypeError) as error:
                            item = RowVerdict(machine, competitor, workload, "inconclusive",
                                              f"invalid metric: {error}", "recollect valid finite metrics")
                        if item.status == "blocked":
                            missing.append(f"{report}:{machine}/{competitor}/{workload}")
                    cell_rows.append(item)
                    statuses.append(item.status)
                    if report == "controlled":
                        verdicts[(machine, competitor, workload)] = item
        reports[report] = {
            "status": _worst(statuses),
            "rows": [item.as_dict() for item in cell_rows],
            "raw_rows_preserved": len(report_rows),
            "excluded": [row for row in report_rows if row.get("excluded") is True],
        }
    if missing:
        return Verdict("blocked", "missing evidence: " + ", ".join(sorted(set(missing))),
                       rows=verdicts, reports=reports,
                       needed_rerun="run all missing machine/workload/competitor pairs")
    statuses = []
    for report in report_names:
        statuses.extend(row["status"] for row in reports[report]["rows"])
    status = _worst(statuses)
    reason = "all required rows passed" if status == "pass" else "one or more rows did not pass"
    return Verdict(status, reason, rows=verdicts, reports=reports,
                   needed_rerun="" if status == "pass" else "rerun non-pass rows and preserve raw failures")


def _worst(statuses) -> str:
    order = {"pass": 0, "inconclusive": 1, "fail": 2, "blocked": 3}
    return max(statuses, key=lambda status: order.get(status, 3))
