#!/usr/bin/env python3
"""Score frozen quality evidence against reference BF16 evidence."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EVIDENCE_FORMAT = "breeze-quality-evidence-v1"
REQUIRED_SUITES = (
    "deterministic_continuations",
    "likelihood",
    "coding_tasks",
)
OPTIONAL_SUITES = ("structured_output_json", "structured_output_tools")


@dataclass(frozen=True)
class QualityReport:
    status: str
    passed: bool
    failures: tuple[str, ...]
    missing: tuple[str, ...]
    first_mismatch: str | None
    suites: dict[str, str]
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": EVIDENCE_FORMAT,
            "status": self.status,
            "passed": self.passed,
            "failures": list(self.failures),
            "missing": list(self.missing),
            "first_mismatch": self.first_mismatch,
            "failed_suites": sorted(
                name for name, state in self.suites.items() if state == "fail"
            ),
            "missing_suites": sorted(
                name for name, state in self.suites.items() if state == "blocked"
            ),
            "suites": dict(self.suites),
            "metrics": dict(self.metrics),
        }


def _load_evidence(value: Any, label: str) -> tuple[dict[str, Any] | None, str | None]:
    if value is None:
        return None, f"{label} oracle or candidate evidence is missing"
    if isinstance(value, (str, Path)):
        path = Path(value)
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as error:
            return None, f"{label} evidence file is unavailable: {error}"
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError as error:
            return None, f"{label} evidence is not valid JSON: {error}"
        if not isinstance(loaded, dict):
            return None, f"{label} evidence must be a JSON object"
        return loaded, None
    if isinstance(value, dict):
        return value, None
    return None, f"{label} evidence must be a JSON object or path"


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _strict_json_equal(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        if set(left.keys()) != set(right.keys()):
            return False
        return all(_strict_json_equal(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _strict_json_equal(a, b) for a, b in zip(left, right)
        )
    return left == right


def _cases(suite: dict[str, Any], name: str) -> tuple[dict[str, dict[str, Any]], str | None]:
    cases = suite.get("cases")
    if not isinstance(cases, list) or not cases:
        return {}, f"{name}.cases must be a non-empty list"
    indexed: dict[str, dict[str, Any]] = {}
    for case in cases:
        if not isinstance(case, dict):
            return {}, f"{name}.cases entries must be objects"
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id:
            return {}, f"{name}.cases entries require a non-empty string id"
        if case_id in indexed:
            return {}, f"{name} has a duplicate case id: {case_id}"
        indexed[case_id] = case
    return indexed, None


def _first_difference(
    reference: list[Any], candidate: list[Any], label: str
) -> str | None:
    if len(reference) != len(candidate):
        return f"{label}: length mismatch expected {len(reference)} got {len(candidate)}"
    for index, (left, right) in enumerate(zip(reference, candidate)):
        if left != right:
            return f"{label}: index {index} expected {left} got {right}"
    return None


def _score_continuations(
    reference: dict[str, Any],
    candidate: dict[str, Any],
    failures: list[str],
    missing: list[str],
    suites: dict[str, str],
    metrics: dict[str, Any],
) -> None:
    name = "deterministic_continuations"
    if name not in reference:
        missing.append(f"reference suite {name} is missing")
        suites[name] = "blocked"
        return
    if name not in candidate:
        missing.append(f"candidate suite {name} is missing")
        suites[name] = "blocked"
        return
    ref_suite = reference[name]
    cand_suite = candidate[name]
    if not isinstance(ref_suite, dict) or not isinstance(cand_suite, dict):
        missing.append(f"{name} suite must be an object")
        suites[name] = "blocked"
        return
    ref_cases, error = _cases(ref_suite, name)
    if error:
        missing.append(error)
        suites[name] = "blocked"
        return
    cand_cases, error = _cases(cand_suite, name)
    if error:
        missing.append(error)
        suites[name] = "blocked"
        return
    suite_missing = False
    suite_failed = False
    for case_id, ref_case in ref_cases.items():
        cand_case = cand_cases.get(case_id)
        if cand_case is None:
            missing.append(f"{name}/{case_id} is missing from candidate evidence")
            suite_missing = True
            continue
        generated = ref_case.get("generated_ids")
        candidate_generated = cand_case.get("generated_ids")
        if not isinstance(generated, list) or not all(
            _is_integer(value) for value in generated
        ):
            missing.append(f"{name}/{case_id}.generated_ids is invalid in reference")
            suite_missing = True
            continue
        if candidate_generated is None:
            missing.append(f"{name}/{case_id}.generated_ids is missing from candidate")
            suite_missing = True
            continue
        if not isinstance(candidate_generated, list) or not all(
            _is_integer(value) for value in candidate_generated
        ):
            failures.append(f"{name}/{case_id}.generated_ids is invalid in candidate")
            suite_failed = True
            continue
        difference = _first_difference(
            generated, candidate_generated, f"{name}/{case_id} generated_ids"
        )
        if difference:
            failures.append(difference)
            suite_failed = True
        finish_reason = ref_case.get("finish_reason")
        candidate_finish = cand_case.get("finish_reason")
        if not isinstance(finish_reason, str) or not finish_reason:
            missing.append(f"{name}/{case_id}.finish_reason is invalid in reference")
            suite_missing = True
        elif candidate_finish is None:
            missing.append(f"{name}/{case_id}.finish_reason is missing from candidate")
            suite_missing = True
        elif candidate_finish != finish_reason:
            failures.append(
                f"{name}/{case_id} finish_reason expected {finish_reason} got {candidate_finish}"
            )
            suite_failed = True
        if "prompt_ids" in ref_case:
            prompt_ids = ref_case["prompt_ids"]
            candidate_prompt = cand_case.get("prompt_ids")
            if not isinstance(prompt_ids, list) or not all(
                _is_integer(value) for value in prompt_ids
            ):
                missing.append(f"{name}/{case_id}.prompt_ids is invalid in reference")
                suite_missing = True
            elif candidate_prompt is None:
                missing.append(f"{name}/{case_id}.prompt_ids is missing from candidate")
                suite_missing = True
            elif not isinstance(candidate_prompt, list) or not all(
                _is_integer(value) for value in candidate_prompt
            ):
                failures.append(f"{name}/{case_id}.prompt_ids is invalid in candidate")
                suite_failed = True
            else:
                difference = _first_difference(
                    prompt_ids, candidate_prompt, f"{name}/{case_id} prompt_ids"
                )
                if difference:
                    failures.append(difference)
                    suite_failed = True
        if "decoded_sha256" in ref_case:
            decoded = ref_case["decoded_sha256"]
            candidate_decoded = cand_case.get("decoded_sha256")
            if not isinstance(decoded, str) or not decoded:
                missing.append(f"{name}/{case_id}.decoded_sha256 is invalid in reference")
                suite_missing = True
            elif candidate_decoded is None:
                missing.append(f"{name}/{case_id}.decoded_sha256 is missing from candidate")
                suite_missing = True
            elif candidate_decoded != decoded:
                failures.append(
                    f"{name}/{case_id} decoded_sha256 expected {decoded} got {candidate_decoded}"
                )
                suite_failed = True
    suites[name] = "fail" if suite_failed else ("blocked" if suite_missing else "pass")
    metrics["continuation_cases"] = len(ref_cases)


def _validate_likelihood_metrics(
    suite: Any,
    label: str,
    name: str,
    missing: list[str],
    candidate_missing: list[str],
    candidate_invalid: list[str],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]] | None:
    if not isinstance(suite, dict):
        missing.append(f"{name} suite must be an object")
        return None
    structural_ok = True
    tokens = suite.get("predicted_tokens")
    positions = suite.get("positions_sha256")
    if not _is_integer(tokens) or tokens <= 0:
        missing.append(f"{label} {name}.predicted_tokens must be a positive integer")
        structural_ok = False
    if not isinstance(positions, str) or not positions:
        missing.append(f"{label} {name}.positions_sha256 must be a non-empty string")
        structural_ok = False
    sum_nll = suite.get("sum_nll")
    if not _is_number(sum_nll) or not math.isfinite(float(sum_nll)) or float(sum_nll) < 0.0:
        message = f"{label} {name}.sum_nll must be a finite non-negative number"
        if label == "candidate":
            if sum_nll is None:
                candidate_missing.append(message)
            else:
                candidate_invalid.append(message)
        else:
            missing.append(message)
    slices_value = suite.get("slices")
    slices: dict[str, dict[str, Any]] = {}
    if not isinstance(slices_value, dict) or not slices_value:
        missing.append(f"{label} {name}.slices must be a non-empty object")
        return None
    for slice_name in ("code", "prose"):
        if slice_name not in slices_value:
            missing.append(f"{label} {name}.slices.{slice_name} is missing")
            structural_ok = False
    for slice_name, slice_suite in slices_value.items():
        if not isinstance(slice_suite, dict):
            missing.append(f"{label} {name}.slices.{slice_name} must be an object")
            structural_ok = False
            continue
        slice_tokens = slice_suite.get("predicted_tokens")
        slice_positions = slice_suite.get("positions_sha256")
        slice_nll = slice_suite.get("sum_nll")
        if not _is_integer(slice_tokens) or slice_tokens <= 0:
            missing.append(
                f"{label} {name}.slices.{slice_name}.predicted_tokens must be a positive integer"
            )
            structural_ok = False
        if not isinstance(slice_positions, str) or not slice_positions:
            missing.append(
                f"{label} {name}.slices.{slice_name}.positions_sha256 must be a non-empty string"
            )
            structural_ok = False
        if (
            not _is_number(slice_nll)
            or not math.isfinite(float(slice_nll))
            or float(slice_nll) < 0.0
        ):
            message = (
                f"{label} {name}.slices.{slice_name}.sum_nll must be a finite non-negative number"
            )
            if label == "candidate":
                if slice_nll is None:
                    candidate_missing.append(message)
                else:
                    candidate_invalid.append(message)
            else:
                missing.append(message)
        slices[slice_name] = slice_suite
    if not structural_ok or len(slices) != len(slices_value):
        return None
    return suite, slices


def _valid_nll(value: Any) -> bool:
    return _is_number(value) and math.isfinite(float(value)) and float(value) >= 0.0


def _score_likelihood(
    reference: dict[str, Any],
    candidate: dict[str, Any],
    failures: list[str],
    missing: list[str],
    suites: dict[str, str],
    metrics: dict[str, Any],
) -> None:
    name = "likelihood"
    if name not in reference:
        missing.append(f"reference suite {name} is missing")
        suites[name] = "blocked"
        return
    if name not in candidate:
        missing.append(f"candidate suite {name} is missing")
        suites[name] = "blocked"
        return
    suite_missing: list[str] = []
    candidate_missing: list[str] = []
    candidate_invalid: list[str] = []
    ref_valid = _validate_likelihood_metrics(
        reference[name],
        "reference",
        name,
        suite_missing,
        candidate_missing,
        candidate_invalid,
    )
    cand_valid = _validate_likelihood_metrics(
        candidate[name],
        "candidate",
        name,
        suite_missing,
        candidate_missing,
        candidate_invalid,
    )
    if suite_missing or ref_valid is None or cand_valid is None:
        missing.extend(suite_missing)
        suites[name] = "blocked"
        return
    ref_suite, ref_slices = ref_valid
    cand_suite, cand_slices = cand_valid
    if set(ref_slices) != set(cand_slices):
        missing.append(f"{name} slice sets differ between reference and candidate")
        suites[name] = "blocked"
        return
    if ref_suite["predicted_tokens"] != cand_suite["predicted_tokens"]:
        missing.append(
            f"{name} predicted_tokens differ; teacher-forced positions are not comparable"
        )
        suites[name] = "blocked"
        return
    if ref_suite["positions_sha256"] != cand_suite["positions_sha256"]:
        missing.append(
            f"{name} positions_sha256 differ; teacher-forced positions are not comparable"
        )
        suites[name] = "blocked"
        return
    slice_mismatch = False
    for slice_name in sorted(ref_slices):
        ref_slice = ref_slices[slice_name]
        cand_slice = cand_slices[slice_name]
        if ref_slice["predicted_tokens"] != cand_slice["predicted_tokens"]:
            missing.append(
                f"{name}.slices.{slice_name} predicted_tokens differ; positions are not comparable"
            )
            slice_mismatch = True
            continue
        if ref_slice["positions_sha256"] != cand_slice["positions_sha256"]:
            missing.append(
                f"{name}.slices.{slice_name} positions_sha256 differ; positions are not comparable"
            )
            slice_mismatch = True
            continue
    if slice_mismatch:
        suites[name] = "blocked"
        return
    missing.extend(candidate_missing)
    failures.extend(candidate_invalid)
    suite_failed = bool(candidate_invalid)
    reference_mean = float(ref_suite["sum_nll"]) / ref_suite["predicted_tokens"]
    metrics["predicted_tokens"] = ref_suite["predicted_tokens"]
    metrics["reference_mean_nll"] = reference_mean
    metrics["reference_perplexity"] = (
        math.exp(reference_mean) if reference_mean <= 700.0 else None
    )
    if _valid_nll(cand_suite.get("sum_nll")):
        candidate_mean = float(cand_suite["sum_nll"]) / cand_suite["predicted_tokens"]
        metrics["candidate_mean_nll"] = candidate_mean
        metrics["candidate_perplexity"] = (
            math.exp(candidate_mean) if candidate_mean <= 700.0 else None
        )
        if candidate_mean > reference_mean:
            failures.append(
                f"{name} mean_nll expected <= {reference_mean} got {candidate_mean}"
            )
            suite_failed = True
    slice_metrics: dict[str, Any] = {}
    for slice_name in sorted(ref_slices):
        ref_slice = ref_slices[slice_name]
        cand_slice = cand_slices[slice_name]
        ref_mean = float(ref_slice["sum_nll"]) / ref_slice["predicted_tokens"]
        if not _valid_nll(cand_slice.get("sum_nll")):
            slice_metrics[slice_name] = {
                "reference_mean_nll": ref_mean,
                "candidate_mean_nll": None,
                "predicted_tokens": ref_slice["predicted_tokens"],
            }
            continue
        cand_mean = float(cand_slice["sum_nll"]) / cand_slice["predicted_tokens"]
        slice_metrics[slice_name] = {
            "reference_mean_nll": ref_mean,
            "candidate_mean_nll": cand_mean,
            "predicted_tokens": ref_slice["predicted_tokens"],
        }
        if cand_mean > ref_mean:
            failures.append(
                f"{name}.slices.{slice_name} mean_nll expected <= {ref_mean} got {cand_mean}"
            )
            suite_failed = True
    metrics["likelihood_slices"] = slice_metrics
    if suite_failed:
        suites[name] = "fail"
    elif candidate_missing:
        suites[name] = "blocked"
    else:
        suites[name] = "pass"


def _score_coding(
    reference: dict[str, Any],
    candidate: dict[str, Any],
    failures: list[str],
    missing: list[str],
    suites: dict[str, str],
    metrics: dict[str, Any],
) -> None:
    name = "coding_tasks"
    if name not in reference:
        missing.append(f"reference suite {name} is missing")
        suites[name] = "blocked"
        return
    if name not in candidate:
        missing.append(f"candidate suite {name} is missing")
        suites[name] = "blocked"
        return
    ref_suite = reference[name]
    cand_suite = candidate[name]
    if not isinstance(ref_suite, dict) or not isinstance(cand_suite, dict):
        missing.append(f"{name} suite must be an object")
        suites[name] = "blocked"
        return
    ref_cases, error = _cases(ref_suite, name)
    if error:
        missing.append(error)
        suites[name] = "blocked"
        return
    cand_cases, error = _cases(cand_suite, name)
    if error:
        missing.append(error)
        suites[name] = "blocked"
        return
    suite_missing = False
    suite_failed = False
    reference_passes = 0
    candidate_passes = 0
    for case_id, ref_case in ref_cases.items():
        if not isinstance(ref_case.get("passed"), bool):
            missing.append(f"{name}/{case_id}.passed is invalid in reference")
            suite_missing = True
            continue
        if ref_case["passed"]:
            reference_passes += 1
        candidate_case = cand_cases.get(case_id)
        if candidate_case is None:
            missing.append(f"{name}/{case_id} is missing from candidate evidence")
            suite_missing = True
            continue
        if not isinstance(candidate_case.get("passed"), bool):
            missing.append(f"{name}/{case_id}.passed is missing from candidate")
            suite_missing = True
            continue
        if candidate_case["passed"]:
            candidate_passes += 1
        if ref_case["passed"] and not candidate_case["passed"]:
            failures.append(
                f"{name}/{case_id} lost reference unit-test pass (expected passed=True got False)"
            )
            suite_failed = True
    if not suite_missing and candidate_passes < reference_passes:
        failures.append(
            f"{name} pass@1 count expected >= {reference_passes} got {candidate_passes}"
        )
        suite_failed = True
    metrics["coding_reference_passes"] = reference_passes
    metrics["coding_candidate_passes"] = candidate_passes
    metrics["coding_cases"] = len(ref_cases)
    suites[name] = "fail" if suite_failed else ("blocked" if suite_missing else "pass")


def _score_structured(
    name: str,
    reference: dict[str, Any],
    candidate: dict[str, Any],
    failures: list[str],
    missing: list[str],
    suites: dict[str, str],
) -> None:
    if name not in reference:
        return
    if name not in candidate:
        missing.append(f"candidate suite {name} is missing")
        suites[name] = "blocked"
        return
    ref_suite = reference[name]
    cand_suite = candidate[name]
    if not isinstance(ref_suite, dict) or not isinstance(cand_suite, dict):
        missing.append(f"{name} suite must be an object")
        suites[name] = "blocked"
        return
    ref_cases, error = _cases(ref_suite, name)
    if error:
        missing.append(error)
        suites[name] = "blocked"
        return
    cand_cases, error = _cases(cand_suite, name)
    if error:
        missing.append(error)
        suites[name] = "blocked"
        return
    suite_missing = False
    suite_failed = False
    for case_id, ref_case in ref_cases.items():
        candidate_case = cand_cases.get(case_id)
        if candidate_case is None:
            missing.append(f"{name}/{case_id} is missing from candidate evidence")
            suite_missing = True
            continue
        if not isinstance(ref_case.get("passed"), bool):
            missing.append(f"{name}/{case_id}.passed is invalid in reference")
            suite_missing = True
            continue
        if not isinstance(candidate_case.get("passed"), bool):
            missing.append(f"{name}/{case_id}.passed is missing from candidate")
            suite_missing = True
            continue
        if candidate_case["passed"] != ref_case["passed"]:
            failures.append(
                f"{name}/{case_id} passed expected {ref_case['passed']} got {candidate_case['passed']}"
            )
            suite_failed = True
            continue
        for field in ("output", "arguments", "error"):
            if field not in ref_case:
                continue
            if field not in candidate_case:
                missing.append(f"{name}/{case_id}.{field} is missing from candidate")
                suite_missing = True
            elif not _strict_json_equal(candidate_case[field], ref_case[field]):
                failures.append(
                    f"{name}/{case_id} {field} expected {ref_case[field]} got {candidate_case[field]}"
                )
                suite_failed = True
    suites[name] = "fail" if suite_failed else ("blocked" if suite_missing else "pass")


def score(reference: Any, candidate: Any) -> QualityReport:
    """Compare candidate quality evidence with the frozen BF16 reference."""

    failures: list[str] = []
    missing: list[str] = []
    suites: dict[str, str] = {}
    metrics: dict[str, Any] = {}

    ref_data, ref_error = _load_evidence(reference, "reference")
    if ref_error:
        missing.append(ref_error)
        return QualityReport(
            status="blocked",
            passed=False,
            failures=(),
            missing=tuple(missing),
            first_mismatch=missing[0],
            suites=suites,
            metrics=metrics,
        )
    candidate_data, cand_error = _load_evidence(candidate, "candidate")
    if cand_error:
        missing.append(cand_error)
        return QualityReport(
            status="blocked",
            passed=False,
            failures=(),
            missing=tuple(missing),
            first_mismatch=missing[0],
            suites=suites,
            metrics=metrics,
        )
    assert ref_data is not None and candidate_data is not None

    if ref_data.get("status") == "blocked":
        reason = ref_data.get("blocked_reason") or "reference oracle is blocked"
        missing.append(f"reference oracle is blocked: {reason}")
        return QualityReport(
            status="blocked",
            passed=False,
            failures=(),
            missing=tuple(missing),
            first_mismatch=missing[0],
            suites=suites,
            metrics=metrics,
        )
    for label, evidence in (("reference", ref_data), ("candidate", candidate_data)):
        if evidence.get("format") != EVIDENCE_FORMAT:
            missing.append(f"{label} evidence format must be {EVIDENCE_FORMAT}")
    if missing:
        return QualityReport(
            status="blocked",
            passed=False,
            failures=(),
            missing=tuple(missing),
            first_mismatch=missing[0],
            suites=suites,
            metrics=metrics,
        )
    for label, evidence in (("reference", ref_data), ("candidate", candidate_data)):
        manifest = evidence.get("manifest_hash")
        if not isinstance(manifest, str) or not manifest:
            missing.append(f"{label} evidence requires a non-empty manifest_hash")
        precision = evidence.get("precision")
        if label == "reference":
            if precision != "bf16":
                missing.append(
                    "reference evidence precision must be bf16 for the frozen BF16 oracle"
                )
        elif not isinstance(precision, str) or not precision:
            missing.append("candidate evidence precision must be a non-empty string")
    if missing:
        return QualityReport(
            status="blocked",
            passed=False,
            failures=(),
            missing=tuple(missing),
            first_mismatch=missing[0],
            suites=suites,
            metrics=metrics,
        )
    if ref_data["manifest_hash"] != candidate_data["manifest_hash"]:
        missing.append(
            "manifest_hash mismatch between reference and candidate; evidence is not comparable"
        )
        return QualityReport(
            status="blocked",
            passed=False,
            failures=(),
            missing=tuple(missing),
            first_mismatch=missing[0],
            suites=suites,
            metrics=metrics,
        )

    metrics["reference_precision"] = ref_data.get("precision")
    metrics["candidate_precision"] = candidate_data.get("precision")
    ref_suites = ref_data.get("suites")
    cand_suites = candidate_data.get("suites")
    if not isinstance(ref_suites, dict) or not isinstance(cand_suites, dict):
        missing.append("suites must be objects in reference and candidate evidence")
        return QualityReport(
            status="blocked",
            passed=False,
            failures=(),
            missing=tuple(missing),
            first_mismatch=missing[0],
            suites=suites,
            metrics=metrics,
        )
    for required in REQUIRED_SUITES:
        if required not in ref_suites or required not in cand_suites:
            if required not in ref_suites:
                missing.append(f"reference oracle suite {required} is missing")
            if required not in cand_suites:
                missing.append(f"candidate evidence suite {required} is missing")
            suites[required] = "blocked"
    if all(required in ref_suites and required in cand_suites for required in REQUIRED_SUITES):
        _score_continuations(ref_suites, cand_suites, failures, missing, suites, metrics)
        _score_likelihood(ref_suites, cand_suites, failures, missing, suites, metrics)
        _score_coding(ref_suites, cand_suites, failures, missing, suites, metrics)
    else:
        for required in REQUIRED_SUITES:
            if required in ref_suites and required in cand_suites:
                if required == "deterministic_continuations":
                    _score_continuations(
                        ref_suites, cand_suites, failures, missing, suites, metrics
                    )
                elif required == "likelihood":
                    _score_likelihood(
                        ref_suites, cand_suites, failures, missing, suites, metrics
                    )
                elif required == "coding_tasks":
                    _score_coding(ref_suites, cand_suites, failures, missing, suites, metrics)
    for name in OPTIONAL_SUITES:
        _score_structured(name, ref_suites, cand_suites, failures, missing, suites)

    if failures:
        status = "fail"
    elif missing:
        status = "blocked"
    else:
        status = "pass"
    first_mismatch = failures[0] if failures else (missing[0] if missing else None)
    return QualityReport(
        status=status,
        passed=status == "pass",
        failures=tuple(failures),
        missing=tuple(missing),
        first_mismatch=first_mismatch,
        suites=suites,
        metrics=metrics,
    )


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(arguments)
    report = score(args.reference, args.candidate)
    if args.as_json:
        print(json.dumps(report.to_dict(), sort_keys=True, indent=2))
    else:
        print(f"status={report.status} passed={str(report.passed).lower()}")
        for failure in report.failures:
            print(f"failure: {failure}")
        for missing in report.missing:
            print(f"missing: {missing}")
    if report.status == "pass":
        return 0
    if report.status == "fail":
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
