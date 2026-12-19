"""Release qualification verdict over joined evidence (B29).

Joins rows by machine and immutable configuration digest (weights, manifest and
settings).  A pass requires one configuration per target machine and
simultaneous passing rows for every required metric.  Missing, failed,
inconclusive, blocked, contradictory or duplicate evidence is preserved in the
matrix with exact rerun guidance; blocked/failed reports never promote a default
or claim a speedup.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
import re

MACHINES = ("m2-pro", "m3-max")
REQUIRED_METRICS = (
    "quality", "latency", "throughput", "memory", "coexistence",
    "agent", "controlled_ollama", "controlled_llama_cpp",
)
DIAGNOSTIC_METRICS = ("energy",)
METRICS = REQUIRED_METRICS + DIAGNOSTIC_METRICS
PASSING = "pass"
ARTIFACT_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")
HASH_PATTERN = re.compile(r"^(sha256:[0-9a-f]{64}|fnv1a64:[0-9a-f]{16})$")
STATUS_ORDER = {"pass": 0, "inconclusive": 1, "blocked": 2, "fail": 3}
PRODUCERS = {
    "quality": "python3 tools/quality/run.py --manifest <ready-manifest.json> --reference <ref> --candidate <candidate> (blocked: no reference/candidate evidence producer; fixture manifest is blocked, freeze a ready one first)",
    "latency": "python3 tools/bench/measure.py --engine breeze --endpoint http://127.0.0.1:8080 --model <model> --prompt <prompt> --max-tokens <N> --pid <server-pid> (incremental streaming and phase timing via breeze_diagnostics; blocked: Breeze currently implements Qwen4, not Muse Glimmer 1.5)",
    "throughput": "python3 tools/bench/measure.py --engine breeze --endpoint http://127.0.0.1:8080 --model <model> --prompt <prompt> --max-tokens <N> --pid <server-pid> (usage-based output rate and server timings; blocked: Breeze currently implements Qwen4, not Muse Glimmer 1.5)",
    "energy": "optional diagnostic only; events.summarize_block needs v1 run records (only diagnostic breeze bench --json emits them today); events.load_power_csv + summarize_block or compare() meter_samples in tools/bench/compare.py (no CLI yet; not required for qualification)",
    "memory": "python3 tools/bench/memory.py --pid <server-pid> and measure.py --pid <server-pid> (process-tree RSS/VSZ/swap; page faults unavailable via ps on macOS; blocked: no full-model Breeze measurement until Muse Glimmer port)",
    "coexistence": "python3 tools/bench/coexist.py --scenario <scenario> --command <command> --duration-seconds 1800 (<command> must loop for the full 1800 s because duration is only a timeout; build-alone control missing; no per-build duration capture, looped wall_seconds only reflects the timeout, so median build time cannot be evaluated; blocked: BREEZE_IDLE_RECLAIM has no consumer and memory fields are missing)",
    "agent": "python3 tools/agent/replay.py --transcript <fixture> --endpoint <url> (blocked: endpoint cannot drive a real multi-turn tool-calling agent yet)",
    "controlled_ollama": "tools/bench/measure.py + compare(blocks, manifest) in tools/bench/compare.py (blocked: paired compare row builder and Ollama token-ID capture missing; live Ollama Muse Glimmer 1.5 is installed; serve rejects tools, so the agent workload is blocked)",
    "controlled_llama_cpp": "tools/bench/measure.py + compare(blocks, manifest) in tools/bench/compare.py (blocked: paired compare row builder and llama.cpp token-ID capture missing; live llama.cpp Muse Glimmer 1.5 runs; serve rejects tools, so the agent workload is blocked)",
}


@dataclass
class Verdict:
    passed: bool
    status: str
    reason: str = ""
    rows: list[dict] = field(default_factory=list)
    matrix: str = ""
    first_failures: list[str] = field(default_factory=list)
    needed_rerun: list[str] = field(default_factory=list)
    promoted_default: bool = False
    speedup_claimed: bool = False

    def as_dict(self) -> dict:
        return {
            "passed": self.passed, "status": self.status, "reason": self.reason,
            "rows": self.rows, "first_failures": self.first_failures,
            "needed_rerun": self.needed_rerun,
            "promoted_default": self.promoted_default,
            "speedup_claimed": self.speedup_claimed,
            "matrix": self.matrix,
        }

    def to_json(self) -> str:
        return json.dumps(self.as_dict(), indent=2, sort_keys=True, allow_nan=False)


def config_digest(weights_hash: str, manifest_hash: str, settings: object) -> str:
    if not isinstance(weights_hash, str) or not isinstance(manifest_hash, str):
        raise ValueError("weights/manifest hashes must be strings")
    if not isinstance(settings, dict) or not settings:
        raise ValueError("settings must be a nonempty object")
    canonical = json.dumps([weights_hash, manifest_hash, settings], sort_keys=True, allow_nan=False)
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite number {text}")
    return value


def _cell(value: object) -> str:
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace("*", "\\*")
        .replace("_", "\\_")
        .replace("`", "\\`")
        .replace("[", "\\[")
        .replace("~", "\\~")
        .replace("\r", " ")
        .replace("\n", " ")
    )


def _matrix(rows: list[dict], overall: str) -> str:
    lines = [
        f"Overall verdict: {overall}",
        "",
        "| Machine | Configuration | Metric | Status | Uncertainty | Artifact hash | Command | Limitations | First failure |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in sorted(rows, key=lambda item: (str(item.get("machine")), str(item.get("metric")))):
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                _cell(row.get("machine", "")), _cell(row.get("configuration_id", "")),
                _cell(row.get("metric", "")),
                _cell(row.get("status", "")) + (" (diagnostic)" if row.get("diagnostic") else ""),
                _cell(row.get("uncertainty", "")), _cell(row.get("artifact_hash", "")),
                _cell(row.get("command", "")), _cell(row.get("limitations", "")),
                _cell(row.get("first_failure", "")),
            )
        )
    return "\n".join(lines)


def _worst(statuses: list[str]) -> str:
    return max(statuses, key=STATUS_ORDER.__getitem__)


def _sanitize(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize(item) for item in value]
    if isinstance(value, dict):
        return {key: _sanitize(item) for key, item in value.items()}
    return value


def _blocked_verdict(reason: str) -> Verdict:
    cells = []
    statuses = []
    reruns = []
    for machine in MACHINES:
        for metric in REQUIRED_METRICS:
            cells.append({
                "machine": machine, "configuration_id": "", "metric": metric,
                "status": "blocked", "uncertainty": "", "artifact_hash": "",
                "command": "", "limitations": "missing evidence",
                "first_failure": reason,
            })
            statuses.append("blocked")
            reruns.append(f"{machine}/{metric}: {reason}; provide typed evidence row; producer: {PRODUCERS[metric]}")
    status = _worst(statuses)
    return Verdict(False, status, reason, rows=cells, matrix=_matrix(cells, status),
                   first_failures=[reason], needed_rerun=reruns)


def _validate_row(row: dict) -> tuple[list[str], str, bool]:
    """Return (problems, severity, identity_valid)."""
    required = (
        "machine", "configuration_id", "weights_hash", "manifest_hash", "settings",
        "metric", "status", "command", "uncertainty", "artifact_hash",
        "limitations", "first_failure", "rerun",
    )
    severity = "fail" if row.get("status") == "fail" else "blocked"
    problems: list[str] = []
    identity_valid = True
    if (
        row.get("status") == "pass"
        and isinstance(row.get("first_failure"), str)
        and row["first_failure"].strip()
    ):
        problems.append(f"pass row has nonempty first_failure: {row['first_failure']}")
        severity = "fail"
    identity_problems: list[str] = []
    identity_present = {
        key: key in row
        for key in ("configuration_id", "weights_hash", "manifest_hash", "settings")
    }
    if identity_present["configuration_id"] and (
        not isinstance(row.get("configuration_id"), str) or not row["configuration_id"].strip()
    ):
        identity_problems.append("configuration_id must be a nonempty string")
    if identity_present["weights_hash"] and (
        not isinstance(row.get("weights_hash"), str) or not HASH_PATTERN.fullmatch(row["weights_hash"])
    ):
        identity_problems.append("weights_hash must be sha256:<64 hex> or fnv1a64:<16 hex>")
    if identity_present["manifest_hash"] and (
        not isinstance(row.get("manifest_hash"), str) or not HASH_PATTERN.fullmatch(row["manifest_hash"])
    ):
        identity_problems.append("manifest_hash must be sha256:<64 hex> or fnv1a64:<16 hex>")
    if all(identity_present.values()):
        try:
            expected = config_digest(row.get("weights_hash"), row.get("manifest_hash"), row.get("settings"))
        except (TypeError, ValueError) as error:
            identity_problems.append(f"invalid configuration identity: {error}")
        else:
            if row.get("configuration_id") != expected:
                identity_problems.append("configuration_id does not match weights/manifest/settings digest")
    if any(not present for present in identity_present.values()):
        identity_valid = False
    if identity_problems:
        identity_valid = False
        problems.extend(identity_problems)
    missing = [key for key in required if key not in row]
    if missing:
        problems.append(f"missing {', '.join(missing)}")
    for key in ("command", "uncertainty", "limitations"):
        if key in row and (not isinstance(row.get(key), str) or not row[key].strip()):
            problems.append(f"{key} must be a nonempty string")
    if "machine" in row and row.get("machine") not in MACHINES:
        problems.append(f"unknown machine {row.get('machine')!r}")
    if "metric" in row and row.get("metric") not in METRICS:
        problems.append(f"unknown metric {row.get('metric')!r}")
    if "status" in row and row.get("status") not in ("pass", "fail", "inconclusive", "blocked"):
        problems.append(f"invalid status {row.get('status')!r}")
    if "artifact_hash" in row and (
        not isinstance(row.get("artifact_hash"), str) or not ARTIFACT_PATTERN.fullmatch(row["artifact_hash"])
    ):
        problems.append("artifact_hash must match sha256:<64 hex>")
    if "first_failure" in row and not isinstance(row.get("first_failure"), str):
        problems.append(f"first_failure must be a string, got {row.get('first_failure')!r}")
    if "rerun" in row and not isinstance(row.get("rerun"), str):
        problems.append(f"rerun must be a string, got {row.get('rerun')!r}")
    if row.get("status") in ("fail", "inconclusive", "blocked") and isinstance(
        row.get("first_failure"), str
    ) and not row["first_failure"].strip():
        problems.append("non-pass row requires a nonempty first_failure")
    if problems and row.get("status") != "pass" and isinstance(
        row.get("first_failure"), str
    ) and row["first_failure"].strip():
        problems.append(f"original failure: {row['first_failure']}")
    return problems, severity, identity_valid


def qualify(evidence) -> Verdict:
    declaration_problem = ""
    if isinstance(evidence, dict):
        declared = evidence.get("machines")
        if "machines" in evidence:
            if not isinstance(declared, list) or any(not isinstance(item, str) for item in declared):
                declaration_problem = "evidence machines must be string machine IDs"
            elif sorted(declared) != sorted(MACHINES):
                declaration_problem = "evidence machines must be exactly the two target Macs"
        raw_rows = evidence.get("rows", [])
    else:
        return _blocked_verdict("evidence must be an object")
    if not isinstance(raw_rows, list):
        return _blocked_verdict("rows must be a list")
    invalid_ids: set[int] = set()
    identity_invalid_ids: set[int] = set()
    hash_rows: list[dict] = []
    global_cells: list[dict] = []
    global_statuses: list[str] = []
    global_reruns: list[str] = []
    failure_entries: list[tuple[str, str]] = []
    if declaration_problem:
        global_statuses.append("blocked")
        global_reruns.append("declare exactly m2-pro and m3-max")
        failure_entries.append(("blocked", declaration_problem))
        global_cells.append({
            "machine": "declaration", "configuration_id": "", "metric": "machines",
            "status": "blocked", "uncertainty": "", "artifact_hash": "", "command": "",
            "limitations": "invalid machines declaration", "first_failure": declaration_problem,
        })
    by_machine: dict[str, dict[str, list[dict]]] = {}
    for index, source in enumerate(raw_rows):
        if not isinstance(source, dict):
            global_statuses.append("blocked")
            global_reruns.append(f"row {index}: provide typed evidence row")
            failure_entries.append(("blocked", f"row {index}: malformed row"))
            global_cells.append({
                "machine": "unknown", "configuration_id": "", "metric": f"malformed-row-{index}",
                "status": "blocked", "uncertainty": "", "artifact_hash": "", "command": "",
                "limitations": "malformed row", "first_failure": f"row {index}: malformed row",
            })
            continue
        row = dict(source)
        problems, severity, identity_valid = _validate_row(row)
        machine = row.get("machine")
        metric = row.get("metric")
        if problems:
            status = severity
            failure = f"row {index}: " + "; ".join(problems)
            command = str(row.get("command") or "")
            configuration = str(row.get("configuration_id") or "")
            original_rerun = row.get("rerun") if isinstance(row.get("rerun"), str) and row["rerun"].strip() else ""
            base = f"fix evidence ({failure})"
            if original_rerun:
                base += f"; original rerun: {original_rerun}"
            suffix = ""
            if command:
                suffix += f" using command {command}"
            if identity_valid:
                suffix += f" on configuration {configuration}"
            rerun = f"{row.get('machine', '?')}/{row.get('metric', '?')}: {base}{suffix}"
            if machine in MACHINES and metric in METRICS:
                cell = dict(row)
                cell["status"] = status
                cell["first_failure"] = failure
                invalid_ids.add(id(cell))
                if not identity_valid:
                    identity_invalid_ids.add(id(cell))
                elif metric in REQUIRED_METRICS and isinstance(cell.get("artifact_hash"), str) and ARTIFACT_PATTERN.fullmatch(cell["artifact_hash"]):
                    hash_rows.append(cell)
                by_machine.setdefault(machine, {}).setdefault(metric, []).append(cell)
            else:
                global_statuses.append(status)
                global_reruns.append(rerun)
                failure_entries.append((status, failure))
                global_cells.append({
                    "machine": str(machine), "configuration_id": str(row.get("configuration_id", "")),
                    "metric": str(metric), "status": status,
                    "artifact_hash": str(row.get("artifact_hash", "")), "command": str(row.get("command", "")),
                    "uncertainty": str(row.get("uncertainty", "")),
                    "limitations": str(row.get("limitations", "")), "first_failure": failure,
                })
            continue
        if metric in REQUIRED_METRICS:
            hash_rows.append(row)
        by_machine.setdefault(machine, {}).setdefault(metric, []).append(row)
    hashes: dict[str, set] = {}
    for row in hash_rows:
        hashes.setdefault(row["artifact_hash"], set()).add((row["machine"], row["configuration_id"]))
    reused_hashes: set[str] = set()
    for artifact, owners in hashes.items():
        if len(owners) > 1:
            reused_hashes.add(artifact)
            global_statuses.append("blocked")
            global_reruns.append("provide distinct raw artifact hashes per machine/configuration")
            failure_entries.append(("blocked", f"artifact_hash {artifact} reused across machines/configurations"))
    cells: list[dict] = list(global_cells)
    statuses = list(global_statuses)
    reruns = list(global_reruns)
    for machine in MACHINES:
        metrics = by_machine.get(machine, {})
        configurations = {
            row["configuration_id"] for metric, metric_rows in metrics.items()
            if metric in REQUIRED_METRICS
            for row in metric_rows if id(row) not in identity_invalid_ids
        }
        for metric in REQUIRED_METRICS:
            metric_rows = metrics.get(metric, [])
            if not metric_rows:
                if len(configurations) == 1:
                    config = next(iter(configurations))
                    where = f"on configuration {config}"
                elif configurations:
                    config = "unknown-configuration"
                    where = "on one of " + ", ".join(sorted(configurations))
                else:
                    config = "unknown-configuration"
                    where = "on a frozen configuration"
                failure = f"{machine}/{metric}: missing row"
                rerun = (
                    f"{machine}/{metric}: collect row {where} with command, "
                    "uncertainty, sha256 artifact_hash and limitations; producer: "
                    + PRODUCERS[metric]
                )
                cells.append({
                    "machine": machine, "configuration_id": config, "metric": metric,
                    "status": "blocked", "uncertainty": "", "artifact_hash": "",
                    "command": "", "limitations": "missing evidence", "first_failure": failure,
                })
                statuses.append("blocked")
                failure_entries.append(("blocked", failure))
                reruns.append(rerun)
                continue
            for source in metric_rows:
                invalid = id(source) in invalid_ids
                identity_valid = id(source) not in identity_invalid_ids
                cell = dict(source)
                status = source["status"]
                failure = str(source.get("first_failure") or "")
                rerun = str(source.get("rerun") or "").strip()
                command = str(source.get("command") or "")
                config_id = source.get("configuration_id", "")
                advice: list[str] = []
                mixed = len(configurations) > 1
                artifact = source.get("artifact_hash")
                if isinstance(artifact, str) and artifact in reused_hashes:
                    status = _worst([status, "blocked"])
                    hash_failure = "artifact_hash reused across machines/configurations"
                    failure = f"{failure}; {hash_failure}" if failure else hash_failure
                    advice.append("provide distinct raw artifact hash")
                if mixed:
                    status = _worst([status, "fail"])
                    config_failure = (
                        f"configuration changed between measurements "
                        f"({', '.join(sorted(configurations))})"
                    )
                    failure = f"{failure}; {config_failure}" if failure else config_failure
                    advice.append("recollect all metrics on one immutable configuration; choose one of "
                                  + ", ".join(sorted(configurations)))
                if len(metric_rows) > 1:
                    status = _worst([status, "fail"])
                    duplicate_failure = f"duplicate rows ({len(metric_rows)})"
                    failure = f"{failure}; {duplicate_failure}" if failure else duplicate_failure
                    advice.append("duplicate rows; deduplicate evidence")
                if invalid:
                    base = f"fix evidence ({failure})"
                    if rerun:
                        base = f"{base}; original rerun: {rerun}"
                    parts = [f"{machine}/{metric}: {base}"]
                    if command:
                        parts.append(f"command {command}")
                    if identity_valid:
                        parts.append(f"configuration {config_id}")
                    parts.extend(advice)
                    prefix = "; ".join(parts)
                    cell["status"] = status
                    cell["first_failure"] = failure
                    cell["rerun"] = prefix
                    cells.append(cell)
                    statuses.append(status)
                    failure_entries.append((status, failure))
                    reruns.append(prefix)
                    continue
                if status != PASSING:
                    base = rerun or command
                    if mixed:
                        base = f"{rerun}; original command: {command}" if rerun else f"original command: {command}"
                    advice.insert(0, base)
                    if mixed:
                        rerun = f"{machine}/{metric}: " + "; ".join(advice)
                    else:
                        rerun = f"{machine}/{metric}: " + "; ".join(advice) + f" on {config_id}"
                cell["status"] = status
                cell["first_failure"] = failure if status != PASSING else ""
                cell["rerun"] = rerun
                cells.append(cell)
                statuses.append(status)
                if status != PASSING:
                    failure_entries.append((status, cell["first_failure"]))
                    reruns.append(rerun)

        for metric in DIAGNOSTIC_METRICS:
            metric_rows = metrics.get(metric, [])
            for source in metric_rows:
                cell = dict(source)
                cell["diagnostic"] = True
                status_value = source["status"]
                failure = str(source.get("first_failure") or "")
                if len(metric_rows) > 1:
                    duplicate_failure = f"duplicate rows ({len(metric_rows)})"
                    failure = f"{failure}; {duplicate_failure}" if failure else duplicate_failure
                    status_value = "fail"
                cell["status"] = status_value
                cell["first_failure"] = failure if status_value != PASSING else ""
                cells.append(cell)

    status = _worst(statuses)
    passed = status == PASSING
    reason = (
        "all machines/metrics passed simultaneously"
        if passed else "blocked or failed evidence; no metric tradeoffs or default promotion"
    )
    cells = _sanitize(cells)
    matrix = _matrix(cells, status)
    selected_failure = next(
        (failure for entry_status, failure in failure_entries if entry_status == status), ""
    )
    return Verdict(
        passed=passed,
        status=status,
        reason=reason,
        rows=cells,
        matrix=matrix,
        first_failures=[selected_failure] if not passed else [],
        needed_rerun=reruns,
        promoted_default=False,
        speedup_claimed=False,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Decide release eligibility from joined evidence")
    parser.add_argument("--evidence", required=True)
    arguments = parser.parse_args(argv)
    try:
        with open(arguments.evidence, encoding="utf-8") as handle:
            evidence = json.load(
                handle,
                parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"invalid constant {value}")),
                parse_float=lambda value: _finite_float(value),
                object_pairs_hook=_reject_duplicate_keys,
            )
    except (OSError, ValueError, RecursionError) as error:
        verdict = _blocked_verdict(f"cannot read evidence: {error}")
        print(verdict.to_json())
        return 2
    try:
        verdict = qualify(evidence)
        output = verdict.to_json()
    except (RecursionError, ValueError, OverflowError) as error:
        verdict = _blocked_verdict(f"evidence cannot be qualified or serialized: {error}")
        output = verdict.to_json()
        print(output)
        return 2
    print(output)
    if verdict.passed:
        return 0
    return 1 if verdict.status == "fail" else 2


if __name__ == "__main__":
    raise SystemExit(main())
