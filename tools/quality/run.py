#!/usr/bin/env python3
"""Run quality scoring without substituting synthetic full-model evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

QUALITY_DIR = Path(__file__).resolve().parent
BENCH_DIR = QUALITY_DIR.parent / "bench"
for extra_path in (QUALITY_DIR, BENCH_DIR):
    if str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))

import events as bench_events  # noqa: E402
from score import EVIDENCE_FORMAT, OPTIONAL_SUITES, REQUIRED_SUITES, score  # noqa: E402

DEFAULT_MANIFEST = Path(__file__).resolve().parents[2] / "fixtures" / "quality" / "manifest.json"
QUALITY_MANIFEST_FORMAT = "breeze-quality-corpus-v1"
KNOWN_SUITES = set(REQUIRED_SUITES) | set(OPTIONAL_SUITES)
REPRODUCIBLE_COMMANDS = [
    "cargo build --release --locked",
    "target/release/breeze bench ./Qwen4-35B-A3B --prompt-len 128 --gen-len 64 --json",
    "target/release/breeze bench ./Qwen4-35B-A3B --prompt-len 4096 --gen-len 256 --json",
    "target/release/breeze bench ./Qwen4-35B-A3B-q4 --allow-lossy --prompt-len 4096 --gen-len 256 --json",
    "python3 tools/quality/run.py --manifest fixtures/quality/manifest.json --reference REFERENCE.json --candidate CANDIDATE.json --json",
    "python3 -m unittest discover -s tools/quality -p test_score.py",
    "python3 -m unittest discover -s tools/bench -p test_energy.py",
]


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )


def canonical_manifest_hash(manifest: dict[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(canonical_json_bytes(manifest)).hexdigest()


def load_json_object(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        return None, f"cannot read {path}: {error}"
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        return None, f"{path} is not valid JSON: {error}"
    if not isinstance(value, dict):
        return None, f"{path} must contain a JSON object"
    return value, None


def _blocked_report(
    manifest: dict[str, Any] | None,
    manifest_hash: str | None,
    missing: list[str],
    blocked_reason: str,
    inputs: dict[str, Any] | None = None,
    machine: str | None = None,
    precision: str | None = None,
) -> dict[str, Any]:
    return {
        "format": EVIDENCE_FORMAT,
        "status": "blocked",
        "passed": False,
        "failures": [],
        "missing": missing,
        "first_mismatch": missing[0] if missing else blocked_reason,
        "failed_suites": [],
        "missing_suites": [],
        "suites": {},
        "metrics": {},
        "manifest_hash": manifest_hash,
        "manifest_status": (manifest or {}).get("status"),
        "blocked_reason": blocked_reason,
        "repository": ((manifest or {}).get("model") or {}).get("repository"),
        "revision": ((manifest or {}).get("model") or {}).get("revision"),
        "commands": list(REPRODUCIBLE_COMMANDS),
        "inputs": inputs or {},
        "machine": machine,
        "precision": precision,
    }


def _input_metadata(
    events_path: Path | str | None,
    prompts_path: Path | str | None,
    checkpoint_path: Path | str | None,
) -> dict[str, Any]:
    inputs: dict[str, Any] = {
        "events": None,
        "paired_prompts": None,
        "checkpoint": None,
    }
    if events_path is not None:
        path = Path(events_path)
        try:
            records = bench_events.parse_jsonl(path.read_text(encoding="utf-8"))
            if not records:
                inputs["events"] = {
                    "path": str(path),
                    "available": False,
                    "reason": "events file contains no run records",
                }
            else:
                inputs["events"] = {
                    "path": str(path),
                    "available": True,
                    "runs": len(records),
                    "manifest_hashes": sorted(
                        {record["manifest_hash"] for record in records}
                    ),
                    "machines": sorted(
                        {
                            bench_events.canonical_machine_for_record(record)
                            for record in records
                        }
                    ),
                }
        except (OSError, UnicodeDecodeError, bench_events.EventError) as error:
            inputs["events"] = {
                "path": str(path),
                "available": False,
                "reason": str(error),
            }
    if prompts_path is not None:
        path = Path(prompts_path)
        try:
            text = path.read_text(encoding="utf-8")
            prompts = json.loads(text)
            inputs["paired_prompts"] = {
                "path": str(path),
                "available": True,
                "sha256": "sha256:" + hashlib.sha256(
                    canonical_json_bytes(prompts)
                ).hexdigest(),
            }
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            inputs["paired_prompts"] = {
                "path": str(path),
                "available": False,
                "reason": str(error),
            }
    if checkpoint_path is not None:
        path = Path(checkpoint_path)
        inputs["checkpoint"] = {
            "path": str(path),
            "available": path.is_dir(),
            "reason": None if path.is_dir() else "full checkpoint directory is unavailable",
        }
    return inputs


def _validate_coverage(
    manifest: dict[str, Any],
    reference: dict[str, Any],
    candidate: dict[str, Any],
    split_name: str = "held_out",
) -> tuple[list[str], set[str], bool]:
    missing: list[str] = []
    blocked_suites: set[str] = set()
    block_all = False
    splits = manifest.get("splits")
    if not isinstance(splits, dict) or not isinstance(splits.get(split_name), dict):
        return [f"quality manifest split {split_name} is missing"], blocked_suites, True
    split = splits[split_name]
    split_ready = split.get("status") == "ready"
    suite_specs = split.get("suites")
    if not isinstance(suite_specs, list) or not suite_specs:
        return missing + [f"quality manifest split {split_name} has no suites"], blocked_suites, True
    by_name: dict[str, dict[str, Any]] = {}
    for suite in suite_specs:
        if (
            not isinstance(suite, dict)
            or not isinstance(suite.get("name"), str)
            or not suite.get("name")
        ):
            missing.append(
                f"quality manifest split {split_name} has a malformed suite specification"
            )
            continue
        suite_name = suite["name"]
        if suite_name in by_name:
            missing.append(
                f"quality manifest split {split_name} has a duplicate suite {suite_name}"
            )
            blocked_suites.add(suite_name)
            continue
        by_name[suite_name] = suite
    if not by_name:
        return missing + [f"quality manifest split {split_name} has no valid suites"], blocked_suites, True
    if not split_ready:
        missing.append(f"quality manifest split {split_name} is not ready")
        blocked_suites.update(by_name)
    for suite_name, spec in by_name.items():
        if suite_name not in KNOWN_SUITES:
            missing.append(f"quality manifest suite {suite_name} has no scorer")
            blocked_suites.add(suite_name)
        if spec.get("reference_status") != "ready":
            missing.append(
                f"quality manifest suite {suite_name} reference_status is {spec.get('reference_status')!r}; expected ready"
            )
            blocked_suites.add(suite_name)
    provenance = split.get("provenance") or {}
    for label, evidence in (("reference", reference), ("candidate", candidate)):
        suites = evidence.get("suites")
        if not isinstance(suites, dict):
            missing.append(f"{label} evidence suites are missing")
            blocked_suites.update(by_name)
            continue
        for suite_name in by_name:
            suite = suites.get(suite_name)
            if not isinstance(suite, dict):
                missing.append(f"{label} evidence suite {suite_name} is missing")
                blocked_suites.add(suite_name)
                continue
            spec = by_name[suite_name]
            minimum_cases = spec.get("cases")
            if isinstance(minimum_cases, int) and minimum_cases > 0:
                cases = suite.get("cases")
                count = len(cases) if isinstance(cases, list) else 0
                if count < minimum_cases:
                    missing.append(
                        f"{label} {suite_name} has {count} cases; manifest requires {minimum_cases}"
                    )
                    blocked_suites.add(suite_name)
            if suite_name == "likelihood":
                required_tokens = spec.get("predicted_tokens")
                predicted = suite.get("predicted_tokens")
                if isinstance(required_tokens, int) and required_tokens > 0:
                    if not isinstance(predicted, int) or predicted < required_tokens:
                        missing.append(
                            f"{label} likelihood predicted_tokens must be at least {required_tokens}"
                        )
                        blocked_suites.add(suite_name)
                slices = suite.get("slices")
                if not isinstance(slices, dict) or not {"code", "prose"}.issubset(slices):
                    missing.append(f"{label} likelihood requires code and prose slices")
                    blocked_suites.add(suite_name)
                else:
                    code = slices.get("code")
                    prose = slices.get("prose")
                    if not isinstance(code, dict) or not isinstance(prose, dict):
                        missing.append(f"{label} likelihood slices must be objects")
                        blocked_suites.add(suite_name)
                    else:
                        code_tokens = code.get("predicted_tokens")
                        prose_tokens = prose.get("predicted_tokens")
                        if (
                            not isinstance(code_tokens, int)
                            or not isinstance(prose_tokens, int)
                            or code_tokens != prose_tokens
                        ):
                            missing.append(
                                f"{label} likelihood code/prose slices must be balanced"
                            )
                            blocked_suites.add(suite_name)
                        if (
                            isinstance(required_tokens, int)
                            and isinstance(code_tokens, int)
                            and isinstance(prose_tokens, int)
                            and code_tokens + prose_tokens < required_tokens
                        ):
                            missing.append(
                                f"{label} likelihood slices cover fewer than {required_tokens} tokens"
                            )
                            blocked_suites.add(suite_name)
            if suite_name == "deterministic_continuations":
                cases = suite.get("cases")
                if isinstance(cases, list):
                    for case in cases:
                        if not isinstance(case, dict):
                            continue
                        case_id = case.get("id", "?")
                        if not isinstance(case.get("prompt_ids"), list):
                            missing.append(
                                f"{label} continuation {case_id} requires prompt_ids"
                            )
                            blocked_suites.add(suite_name)
                        decoded = case.get("decoded_sha256")
                        if not isinstance(decoded, str) or not decoded:
                            missing.append(
                                f"{label} continuation {case_id} requires decoded_sha256"
                            )
                            blocked_suites.add(suite_name)
        for provenance_key in (
            "prompt_manifest_sha256",
            "reference_outputs_sha256",
        ):
            expected_hash = provenance.get(provenance_key)
            if isinstance(expected_hash, str) and expected_hash:
                actual = evidence.get(provenance_key)
                if actual != expected_hash:
                    missing.append(
                        f"{label} {provenance_key} does not match the quality manifest"
                    )
                    blocked_suites.update(by_name)
    return missing, blocked_suites, block_all


def run(
    manifest_path: Path | str = DEFAULT_MANIFEST,
    reference_path: Path | str | None = None,
    candidate_path: Path | str | None = None,
    events_path: Path | str | None = None,
    prompts_path: Path | str | None = None,
    checkpoint_path: Path | str | None = None,
    machine: str | None = None,
    precision: str | None = None,
) -> dict[str, Any]:
    """Score supplied evidence or return an explicit blocked report."""

    inputs = _input_metadata(events_path, prompts_path, checkpoint_path)
    input_missing: list[str] = []
    for input_name in ("events", "paired_prompts", "checkpoint"):
        entry = inputs.get(input_name)
        if entry is not None and entry.get("available") is False:
            input_missing.append(
                f"{input_name} input is unavailable: {entry.get('reason')}"
            )
    machine_value = machine
    precision_value = precision
    event_machine = None
    events_entry = inputs.get("events")
    if isinstance(events_entry, dict):
        event_machines = events_entry.get("machines", [])
        if len(event_machines) == 1:
            event_machine = event_machines[0]
        elif len(event_machines) > 1:
            input_missing.append(
                "events input covers multiple machines: " + ", ".join(event_machines)
            )
    preflight_machine_sources: list[str] = []
    for value in (machine, event_machine):
        if isinstance(value, str) and value:
            normalized_machine = bench_events.canonical_machine_name(value)
            if normalized_machine not in preflight_machine_sources:
                preflight_machine_sources.append(normalized_machine)
    if len(preflight_machine_sources) > 1:
        machine_value = None
        input_missing.append(
            "machine inputs disagree on machine: " + ", ".join(preflight_machine_sources)
        )
    elif len(preflight_machine_sources) == 1:
        machine_value = preflight_machine_sources[0]
    manifest_file = Path(manifest_path)
    manifest, manifest_error = load_json_object(manifest_file)
    if manifest_error or manifest is None:
        missing = [manifest_error or "quality manifest is missing"] + list(input_missing)
        if reference_path is None:
            missing.append("reference evidence is missing")
        if candidate_path is None:
            missing.append("candidate evidence is missing")
        return _blocked_report(
            None,
            None,
            missing,
            "quality manifest is unavailable; no synthetic evidence was generated",
            inputs,
            machine_value,
            precision_value,
        )
    if manifest.get("format") != QUALITY_MANIFEST_FORMAT:
        missing = [f"quality manifest format must be {QUALITY_MANIFEST_FORMAT}"] + list(
            input_missing
        )
        if reference_path is None:
            missing.append("reference evidence is missing")
        if candidate_path is None:
            missing.append("candidate evidence is missing")
        return _blocked_report(
            manifest,
            canonical_manifest_hash(manifest),
            missing,
            "quality manifest is invalid; no synthetic evidence was generated",
            inputs,
            machine_value,
            precision_value,
        )
    manifest_hash = canonical_manifest_hash(manifest)
    blocked_reason = manifest.get("blocked_reason") or ""
    missing: list[str] = list(input_missing)
    if manifest.get("status") != "ready":
        missing.append(
            f"quality manifest status is {manifest.get('status')}; only ready manifests can qualify"
        )
        if blocked_reason:
            missing.append("quality manifest is blocked: " + blocked_reason)
    if reference_path is None:
        missing.append("reference evidence is missing")
    if candidate_path is None:
        missing.append("candidate evidence is missing")
    if missing:
        return _blocked_report(
            manifest,
            manifest_hash,
            missing,
            blocked_reason,
            inputs,
            machine_value,
            precision_value,
        )
    reference_evidence, error = load_json_object(Path(reference_path))
    if error or reference_evidence is None:
        missing.append(error or "reference evidence is unavailable")
    candidate_evidence, error = load_json_object(Path(candidate_path))
    if error or candidate_evidence is None:
        missing.append(error or "candidate evidence is unavailable")
    if candidate_evidence is not None:
        candidate_machine = candidate_evidence.get("machine")
        candidate_precision = candidate_evidence.get("precision")
        machine_sources = []
        for value in (machine, event_machine, candidate_machine):
            if isinstance(value, str) and value:
                normalized_machine = bench_events.canonical_machine_name(value)
                if normalized_machine not in machine_sources:
                    machine_sources.append(normalized_machine)
        if len(machine_sources) > 1:
            machine_value = None
            message = (
                "candidate identity inputs disagree on machine: "
                + ", ".join(machine_sources)
            )
            if message not in missing:
                missing.append(message)
        elif len(machine_sources) == 1:
            machine_value = machine_sources[0]
        precision_sources = []
        for value in (precision, candidate_precision):
            if isinstance(value, str) and value and value not in precision_sources:
                precision_sources.append(value)
        if len(precision_sources) > 1:
            precision_value = None
            missing.append(
                "candidate identity inputs disagree on precision: "
                + ", ".join(precision_sources)
            )
        elif len(precision_sources) == 1:
            precision_value = precision_sources[0]
    else:
        precision_value = precision
    if missing:
        return _blocked_report(
            manifest,
            manifest_hash,
            missing,
            blocked_reason,
            inputs,
            machine_value,
            precision_value,
        )
    assert reference_evidence is not None and candidate_evidence is not None
    if reference_evidence.get("precision") != "bf16":
        missing.append("reference evidence precision must be bf16 for the frozen BF16 oracle")
    if not isinstance(candidate_evidence.get("precision"), str) or not candidate_evidence.get(
        "precision"
    ):
        missing.append("candidate evidence precision must be a non-empty string")
    if reference_evidence.get("manifest_hash") != manifest_hash:
        missing.append(
            "reference evidence manifest_hash does not match the quality manifest"
        )
    if candidate_evidence.get("manifest_hash") != manifest_hash:
        missing.append(
            "candidate evidence manifest_hash does not match the quality manifest"
        )
    if missing:
        return _blocked_report(
            manifest,
            manifest_hash,
            missing,
            blocked_reason,
            inputs,
            machine_value,
            precision_value,
        )
    coverage_missing, coverage_blocked_suites, coverage_block_all = _validate_coverage(
        manifest, reference_evidence, candidate_evidence
    )
    report = score(reference_evidence, candidate_evidence)
    result = report.to_dict()
    if coverage_block_all:
        for suite_name in list(result["suites"]):
            if result["suites"][suite_name] != "fail":
                result["suites"][suite_name] = "blocked"
    else:
        for suite_name in coverage_blocked_suites:
            if result["suites"].get(suite_name) != "fail":
                result["suites"][suite_name] = "blocked"
    result["missing_suites"] = sorted(
        name for name, state in result["suites"].items() if state == "blocked"
    )
    merged_missing = list(report.missing) + list(coverage_missing)
    if report.failures:
        result["status"] = "fail"
        result["passed"] = False
    elif merged_missing:
        result["status"] = "blocked"
        result["passed"] = False
    else:
        result["status"] = "pass"
        result["passed"] = True
    result["missing"] = merged_missing
    result["first_mismatch"] = (
        report.failures[0]
        if report.failures
        else (merged_missing[0] if merged_missing else None)
    )
    result.update(
        {
            "manifest_hash": manifest_hash,
            "manifest_status": manifest.get("status"),
            "blocked_reason": blocked_reason,
            "repository": (manifest.get("model") or {}).get("repository"),
            "revision": (manifest.get("model") or {}).get("revision"),
            "commands": list(REPRODUCIBLE_COMMANDS),
            "inputs": inputs,
            "machine": machine_value,
            "precision": precision_value,
        }
    )
    return result


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--machine")
    parser.add_argument("--precision")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(arguments)
    report = run(
        args.manifest,
        args.reference,
        args.candidate,
        events_path=args.events,
        prompts_path=args.prompts,
        checkpoint_path=args.checkpoint,
        machine=args.machine,
        precision=args.precision,
    )
    text = json.dumps(report, sort_keys=True, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    if args.as_json or args.output is None:
        print(text)
    else:
        print(f"status={report['status']} passed={str(report['passed']).lower()}")
    if report["status"] == "pass":
        return 0
    if report["status"] == "fail":
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
