import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools" / "quality"))
sys.path.insert(0, str(REPO_ROOT / "tools" / "bench"))

import baseline  # noqa: E402
import events  # noqa: E402
import run as quality_run  # noqa: E402
from score import score  # noqa: E402


def reference():
    return {
        "format": "breeze-quality-evidence-v1",
        "manifest_hash": "sha256:quality-manifest",
        "precision": "bf16",
        "suites": {
            "deterministic_continuations": {
                "cases": [
                    {
                        "id": "code-1",
                        "prompt_ids": [1, 2, 3],
                        "generated_ids": [4, 5, 6],
                        "finish_reason": "length",
                        "decoded_sha256": "aaa",
                    },
                    {
                        "id": "chat-1",
                        "prompt_ids": [7, 8],
                        "generated_ids": [9],
                        "finish_reason": "stop",
                        "decoded_sha256": "ccc",
                    },
                ]
            },
            "likelihood": {
                "predicted_tokens": 100000,
                "positions_sha256": "bbb",
                "sum_nll": 1000.0,
                "slices": {
                    "code": {
                        "predicted_tokens": 50000,
                        "positions_sha256": "bbb-code",
                        "sum_nll": 500.0,
                    },
                    "prose": {
                        "predicted_tokens": 50000,
                        "positions_sha256": "bbb-prose",
                        "sum_nll": 500.0,
                    },
                },
            },
            "coding_tasks": {
                "cases": [
                    {"id": "task-1", "passed": True},
                    {"id": "task-2", "passed": True},
                ]
            },
            "structured_output_json": {
                "cases": [
                    {"id": "json-1", "passed": True, "output": {"a": 1}},
                    {"id": "json-2", "passed": False, "error": "invalid"},
                ]
            },
            "structured_output_tools": {
                "cases": [
                    {
                        "id": "tool-1",
                        "passed": True,
                        "arguments": {"tool": "read", "arguments": {"path": "a"}},
                    }
                ]
            },
        },
    }


def bench_record(machine="M2Pro-ram34359738368-gpu16", recipe="source", lossy=False, peak=1200):
    return {
        "schema_version": 1,
        "machine": machine,
        "workload": "cli-bench-4096-256",
        "block": 0,
        "engine": "breeze",
        "repetition": 0,
        "manifest_hash": "fnv1a64:0123456789abcdef",
        "status": "completed",
        "timestamps_ns": {
            "start": 100,
            "prefill_end": 1000,
            "first_token": 1100,
            "end": 5100,
            "tokens": [1100, 2100, 3100, 4100],
        },
        "counts": {
            "prompt_tokens": 4096,
            "prefill_tokens": 4096,
            "committed_tokens": 4,
            "decode_tokens": 4,
            "requested_tokens": 4,
            "stop_reason": "length",
            "cancelled": False,
        },
        "rates": {
            "ttft_ns": 1000,
            "prefill_tokens_per_second": 4096.0 / (900 / 1e9),
            "decode_tokens_per_second": 3.0 / ((4100 - 1100) / 1e9),
            "decode_rate_reason": None,
        },
        "memory": {
            "peak_bytes": peak,
            "rss_bytes": peak,
            "source": "test",
            "reason": None,
        },
        "cache": {"hits": 0, "hit_bytes": 0, "misses": 0},
        "draft": {"proposed": 0, "accepted": 0, "rejected": 0},
        "device": {
            "chip": "M2Pro",
            "physical_ram_bytes": 34359738368,
            "gpu_cores": 16,
            "unified_memory": True,
            "metal_device": True,
        },
        "artifact": {
            "path": "/models/tiny",
            "kind": "converted" if recipe == "q4" else "source",
            "recipe": recipe,
            "lossy": lossy,
        },
        "meter_trace_id": None,
        "power_watts": None,
        "energy_joules": None,
        "measurement_reason": "no power meter configured",
        "errors": [],
    }


def ready_manifest_value():
    value = json.loads((REPO_ROOT / "fixtures" / "quality" / "manifest.json").read_text())
    value["status"] = "ready"
    value.pop("blocked_reason", None)
    split = value["splits"]["held_out"]
    split["status"] = "ready"
    split.pop("blocked_reason", None)
    requirements = {
        "deterministic_continuations": {"cases": 2},
        "likelihood": {"predicted_tokens": 100000},
        "coding_tasks": {"cases": 2},
        "structured_output_json": {"cases": 2},
        "structured_output_tools": {"cases": 1},
    }
    for suite in split["suites"]:
        suite["reference_status"] = "ready"
        suite.update(requirements.get(suite["name"], {}))
    return value


def quality_report(machine, precision, status="pass", passed=True, first_mismatch=None, manifest=None, **extra):
    manifest = manifest if manifest is not None else ready_manifest_value()
    report = {
        "format": "breeze-quality-evidence-v1",
        "machine": machine,
        "precision": precision,
        "status": status,
        "passed": passed,
        "first_mismatch": first_mismatch,
        "manifest_hash": quality_run.canonical_manifest_hash(manifest),
        "manifest_status": "ready",
        "metrics": {},
    }
    report.update(extra)
    return report


class ScoreTest(unittest.TestCase):
    def test_exact_evidence_passes(self):
        report = score(reference(), reference())
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertIsNone(report.first_mismatch)
        self.assertEqual(report.failures, ())
        self.assertEqual(report.missing, ())
        self.assertAlmostEqual(
            report.metrics["reference_perplexity"],
            math.exp(1000.0 / 100000.0),
        )
        self.assertAlmostEqual(
            report.metrics["candidate_perplexity"],
            math.exp(1000.0 / 100000.0),
        )
        json.dumps(report.to_dict())

    def test_wrong_generated_id_fails_with_first_mismatch(self):
        changed_id = copy.deepcopy(reference())
        changed_id["suites"]["deterministic_continuations"]["cases"][0]["generated_ids"][1] = 99
        report = score(reference(), changed_id)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertEqual(report.missing, ())
        self.assertIn("code-1", report.first_mismatch)
        self.assertIn("generated_ids", report.first_mismatch)
        self.assertIn("expected 5", report.first_mismatch)
        self.assertIn("got 99", report.first_mismatch)

    def test_changed_finish_reason_and_prompt_fail(self):
        changed_finish = copy.deepcopy(reference())
        changed_finish["suites"]["deterministic_continuations"]["cases"][1]["finish_reason"] = "length"
        report = score(reference(), changed_finish)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertIn("finish_reason", report.first_mismatch)

        changed_prompt = copy.deepcopy(reference())
        changed_prompt["suites"]["deterministic_continuations"]["cases"][0]["prompt_ids"][0] = 42
        report = score(reference(), changed_prompt)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertIn("prompt_ids", report.first_mismatch)

    def test_changed_decoded_hash_and_structured_output_fail(self):
        changed_hash = copy.deepcopy(reference())
        changed_hash["suites"]["deterministic_continuations"]["cases"][0]["decoded_sha256"] = "zzz"
        report = score(reference(), changed_hash)
        self.assertFalse(report.passed)
        self.assertIn("decoded_sha256", report.first_mismatch)

        changed_output = copy.deepcopy(reference())
        changed_output["suites"]["structured_output_json"]["cases"][0]["output"] = {"a": 2}
        report = score(reference(), changed_output)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertIn("structured_output_json/json-1", report.first_mismatch)

    def test_higher_nll_fails_and_equal_or_lower_passes(self):
        reference_evidence = reference()
        higher = copy.deepcopy(reference_evidence)
        higher["suites"]["likelihood"]["sum_nll"] = 1001.0
        higher["suites"]["likelihood"]["slices"]["code"]["sum_nll"] = 501.0
        higher["suites"]["likelihood"]["slices"]["prose"]["sum_nll"] = 500.0
        report = score(reference_evidence, higher)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertIn("likelihood", report.first_mismatch)
        self.assertIn("mean_nll", report.first_mismatch)

        lower = copy.deepcopy(reference_evidence)
        lower["suites"]["likelihood"]["sum_nll"] = 990.0
        lower["suites"]["likelihood"]["slices"]["code"]["sum_nll"] = 495.0
        lower["suites"]["likelihood"]["slices"]["prose"]["sum_nll"] = 495.0
        self.assertTrue(score(reference_evidence, lower).passed)

        slice_regression = copy.deepcopy(reference_evidence)
        slice_regression["suites"]["likelihood"]["sum_nll"] = 1000.0
        slice_regression["suites"]["likelihood"]["slices"]["code"]["sum_nll"] = 600.0
        slice_regression["suites"]["likelihood"]["slices"]["prose"]["sum_nll"] = 400.0
        report = score(reference_evidence, slice_regression)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertIn("slices.code", report.first_mismatch)

    def test_reference_must_be_bf16_and_candidate_precision_required(self):
        q4_reference = reference()
        q4_reference["precision"] = "q4"
        candidate = copy.deepcopy(q4_reference)
        report = score(q4_reference, candidate)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "blocked")
        self.assertIn("bf16", " ".join(report.missing))

        missing_precision = reference()
        missing_precision.pop("precision")
        candidate = copy.deepcopy(missing_precision)
        report = score(missing_precision, candidate)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "blocked")

        q4_candidate = copy.deepcopy(reference())
        q4_candidate["precision"] = "q4"
        report = score(reference(), q4_candidate)
        self.assertTrue(report.passed)
        self.assertEqual(report.metrics["candidate_precision"], "q4")

    def test_invalid_candidate_sum_nll_fails_while_missing_is_blocked(self):
        candidate = copy.deepcopy(reference())
        candidate["suites"]["likelihood"]["sum_nll"] = float("nan")
        report = score(reference(), candidate)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertTrue(report.failures)
        self.assertIn("likelihood", report.first_mismatch)

        negative = copy.deepcopy(reference())
        negative["suites"]["likelihood"]["slices"]["code"]["sum_nll"] = -1.0
        report = score(reference(), negative)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertTrue(report.failures)

        missing = copy.deepcopy(reference())
        missing["suites"]["likelihood"]["sum_nll"] = None
        report = score(reference(), missing)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "blocked")
        self.assertEqual(report.failures, ())
        self.assertTrue(report.missing)

        masked = copy.deepcopy(reference())
        masked["suites"]["likelihood"]["sum_nll"] = float("nan")
        masked["suites"]["likelihood"]["slices"]["prose"]["sum_nll"] = None
        report = score(reference(), masked)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertTrue(report.failures)
        self.assertTrue(report.missing)
        self.assertEqual(report.suites["likelihood"], "fail")

        slice_high_with_missing = copy.deepcopy(reference())
        slice_high_with_missing["suites"]["likelihood"]["slices"]["prose"]["sum_nll"] = None
        slice_high_with_missing["suites"]["likelihood"]["slices"]["code"]["sum_nll"] = 600.0
        report = score(reference(), slice_high_with_missing)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertTrue(report.failures)
        self.assertTrue(report.missing)

        missing_only = copy.deepcopy(reference())
        missing_only["suites"]["likelihood"]["slices"]["prose"]["sum_nll"] = None
        missing_only["suites"]["likelihood"]["sum_nll"] = 900.0
        report = score(reference(), missing_only)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "blocked")
        self.assertEqual(report.failures, ())
        self.assertTrue(report.missing)

    def test_lost_unit_test_pass_fails(self):
        lost = copy.deepcopy(reference())
        lost["suites"]["coding_tasks"]["cases"][1]["passed"] = False
        report = score(reference(), lost)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertIn("task-2", report.first_mismatch)

    def test_missing_oracle_and_missing_candidate_evidence_are_blocked(self):
        report = score(None, reference())
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "blocked")
        self.assertEqual(report.failures, ())
        self.assertTrue(report.missing)

        report = score({}, reference())
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "blocked")
        self.assertTrue(report.missing)

        missing_suite = copy.deepcopy(reference())
        del missing_suite["suites"]["likelihood"]
        report = score(reference(), missing_suite)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "blocked")
        self.assertEqual(report.failures, ())
        self.assertIn("likelihood", " ".join(report.missing))

    def test_typed_structured_output_and_missing_coding_case_rules(self):
        typed = copy.deepcopy(reference())
        typed["suites"]["structured_output_json"]["cases"][0]["output"] = {"a": True}
        report = score(reference(), typed)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertIn("structured_output_json/json-1", report.first_mismatch)

        failed_positive = copy.deepcopy(reference())
        failed_positive["suites"]["structured_output_json"]["cases"][0] = {
            "id": "json-1",
            "passed": False,
            "error": "parse error",
        }
        report = score(reference(), failed_positive)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertEqual(report.missing, ())
        self.assertIn("structured_output_json/json-1", report.first_mismatch)

        missing_case = copy.deepcopy(reference())
        missing_case["suites"]["coding_tasks"]["cases"] = [
            {"id": "task-1", "passed": True}
        ]
        report = score(reference(), missing_case)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "blocked")
        self.assertEqual(report.failures, ())
        self.assertIn("task-2", report.first_mismatch)

        missing_suite_with_bad_optional = copy.deepcopy(reference())
        del missing_suite_with_bad_optional["suites"]["likelihood"]
        missing_suite_with_bad_optional["suites"]["structured_output_json"]["cases"][0][
            "output"
        ] = {"a": 999}
        report = score(reference(), missing_suite_with_bad_optional)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertIn("structured_output_json/json-1", report.first_mismatch)
        self.assertIn("likelihood", " ".join(report.missing))
        self.assertIn("structured_output_json", report.to_dict()["failed_suites"])

        failure_and_missing = copy.deepcopy(reference())
        failure_and_missing["suites"]["deterministic_continuations"]["cases"][0][
            "generated_ids"
        ][0] = 77
        failure_and_missing["suites"]["coding_tasks"]["cases"] = [
            {"id": "task-1", "passed": True}
        ]
        report = score(reference(), failure_and_missing)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertIn("code-1", report.first_mismatch)
        self.assertIn("task-2", " ".join(report.missing))

    def test_manifest_and_position_mismatch_are_blocked_not_quality_failures(self):
        wrong_manifest = copy.deepcopy(reference())
        wrong_manifest["manifest_hash"] = "sha256:other"
        report = score(reference(), wrong_manifest)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "blocked")
        self.assertEqual(report.failures, ())

        wrong_positions = copy.deepcopy(reference())
        wrong_positions["suites"]["likelihood"]["positions_sha256"] = "ccc"
        report = score(reference(), wrong_positions)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "blocked")
        self.assertEqual(report.failures, ())

    def test_missing_reference_or_candidate_file_blocks(self):
        with tempfile.TemporaryDirectory() as directory:
            candidate = Path(directory) / "candidate.json"
            candidate.write_text(json.dumps(reference()))
            report = score(Path(directory) / "missing.json", candidate)
            self.assertFalse(report.passed)
            self.assertEqual(report.status, "blocked")
            self.assertTrue(report.missing)
            report = score(reference(), candidate)
            self.assertTrue(report.passed)

            bad_utf8 = Path(directory) / "bad.json"
            bad_utf8.write_bytes(b"\xff\xfe")
            report = score(bad_utf8, candidate)
            self.assertFalse(report.passed)
            self.assertEqual(report.status, "blocked")
            self.assertTrue(report.missing)


class RunScriptTest(unittest.TestCase):
    def test_run_refuses_blocked_manifest_without_synthetic_evidence(self):
        manifest = REPO_ROOT / "fixtures" / "quality" / "manifest.json"
        report = quality_run.run(manifest)
        self.assertFalse(report["passed"])
        self.assertEqual(report["status"], "blocked")
        self.assertIn("blocked", " ".join(report["missing"]).lower())
        self.assertEqual(report["suites"], {})
        self.assertTrue(report["manifest_hash"].startswith("sha256:"))
        self.assertIn("commands", report)
        self.assertTrue(report["blocked_reason"])

    def test_run_scores_supplied_reference_and_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            ready_manifest = Path(directory) / "manifest.json"
            manifest_value = ready_manifest_value()
            ready_manifest.write_text(json.dumps(manifest_value))
            ready_value = reference()
            ready_value["manifest_hash"] = quality_run.canonical_manifest_hash(
                manifest_value
            )
            reference_path = Path(directory) / "reference.json"
            candidate_path = Path(directory) / "candidate.json"
            reference_path.write_text(json.dumps(ready_value))
            candidate_path.write_text(json.dumps(ready_value))
            report = quality_run.run(ready_manifest, reference_path, candidate_path)
            self.assertTrue(report["passed"])
            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["failed_suites"], [])

            mismatched = copy.deepcopy(ready_value)
            mismatched["manifest_hash"] = "sha256:wrong"
            candidate_path.write_text(json.dumps(mismatched))
            report = quality_run.run(ready_manifest, reference_path, candidate_path)
            self.assertFalse(report["passed"])
            self.assertEqual(report["status"], "blocked")
            self.assertIn("manifest_hash", " ".join(report["missing"]))


    def test_run_rejects_bad_inputs_and_reports_identity(self):
        manifest = REPO_ROOT / "fixtures" / "quality" / "manifest.json"
        record = bench_record()
        ready_value = reference()
        ready_value["machine"] = record["machine"]
        ready_value["precision"] = "bf16"
        with tempfile.TemporaryDirectory() as directory:
            manifest_value = ready_manifest_value()
            ready_manifest = Path(directory) / "manifest.json"
            ready_manifest.write_text(json.dumps(manifest_value))
            ready_value["manifest_hash"] = quality_run.canonical_manifest_hash(
                manifest_value
            )
            reference_path = Path(directory) / "reference.json"
            candidate_path = Path(directory) / "candidate.json"
            reference_path.write_text(json.dumps(ready_value))
            candidate_path.write_text(json.dumps(ready_value))
            report = quality_run.run(ready_manifest, reference_path, candidate_path)
            self.assertTrue(report["passed"])
            self.assertEqual(report["machine"], baseline.M2_LABEL)
            self.assertEqual(report["precision"], "bf16")
            matrix = baseline.build_matrix(
                [record],
                specs=None,
                quality_reports=[report],
                quality_manifest=manifest_value,
            )
            rows = {
                (row["machine"], row["precision"], row["workload"]): row
                for row in matrix["rows"]
            }
            self.assertEqual(
                rows[(baseline.M2_LABEL, "bf16", "repository_prompt")][
                    "quality_status"
                ],
                "pass",
            )
            missing = quality_run.run(
                ready_manifest,
                reference_path,
                candidate_path,
                events_path=Path(directory) / "missing.jsonl",
                prompts_path=Path(directory) / "prompts.json",
                checkpoint_path=Path(directory) / "missing-checkpoint",
            )
            self.assertFalse(missing["passed"])
            self.assertEqual(missing["status"], "blocked")
            self.assertIn("events input", " ".join(missing["missing"]))
            self.assertIn("paired_prompts input", " ".join(missing["missing"]))
            self.assertIn("checkpoint input", " ".join(missing["missing"]))

            bad_utf8 = Path(directory) / "bad.json"
            bad_utf8.write_bytes(b"\xff\xfe")
            blocked = quality_run.run(
                ready_manifest,
                reference_path,
                candidate_path,
                prompts_path=bad_utf8,
            )
            self.assertEqual(blocked["status"], "blocked")
            self.assertIn("paired_prompts input", " ".join(blocked["missing"]))

            identity_missing = reference()
            identity_missing["manifest_hash"] = ready_value["manifest_hash"]
            identity_missing.pop("machine", None)
            identity_missing.pop("precision", None)
            identity_missing["machine"] = "M3Max-ram51539607552-gpu40"
            identity_missing["precision"] = "bf16"
            reference_only = Path(directory) / "reference-only.json"
            candidate_no_identity = Path(directory) / "candidate-no-identity.json"
            reference_only.write_text(json.dumps(identity_missing))
            no_identity = copy.deepcopy(identity_missing)
            no_identity.pop("machine")
            no_identity.pop("precision")
            candidate_no_identity.write_text(json.dumps(no_identity))
            report = quality_run.run(
                ready_manifest, reference_only, candidate_no_identity
            )
            self.assertIsNone(report["machine"])
            self.assertIsNone(report["precision"])

            q4_candidate = copy.deepcopy(no_identity)
            q4_candidate["machine"] = record["machine"]
            q4_candidate["precision"] = "q4"
            candidate_q4 = Path(directory) / "candidate-q4.json"
            candidate_q4.write_text(json.dumps(q4_candidate))
            mismatched_precision = quality_run.run(
                ready_manifest,
                reference_only,
                candidate_q4,
                precision="bf16",
            )
            self.assertEqual(mismatched_precision["status"], "blocked")
            self.assertIn("disagree on precision", " ".join(mismatched_precision["missing"]))
            self.assertEqual(mismatched_precision["machine"], baseline.M2_LABEL)
            self.assertIsNone(mismatched_precision["precision"])

            events_path = Path(directory) / "events.jsonl"
            events_path.write_text(json.dumps(bench_record()) + "\n")
            m3_candidate = copy.deepcopy(q4_candidate)
            m3_candidate["machine"] = "M3Max-ram51539607552-gpu40"
            m3_path = Path(directory) / "candidate-m3.json"
            m3_path.write_text(json.dumps(m3_candidate))
            conflicted_machine = quality_run.run(
                ready_manifest, reference_path, m3_path, events_path=events_path
            )
            self.assertEqual(conflicted_machine["status"], "blocked")
            self.assertIsNone(conflicted_machine["machine"])
            self.assertIn(
                "disagree on machine", " ".join(conflicted_machine["missing"])
            )
            non_bf16_reference = copy.deepcopy(ready_value)
            non_bf16_reference["precision"] = "q4"
            non_bf16_path = Path(directory) / "reference-q4.json"
            non_bf16_path.write_text(json.dumps(non_bf16_reference))
            blocked_precision = quality_run.run(
                ready_manifest, non_bf16_path, candidate_path
            )
            self.assertEqual(blocked_precision["status"], "blocked")
            self.assertIn("bf16", " ".join(blocked_precision["missing"]))

            no_candidate = quality_run.run(
                ready_manifest,
                reference_path,
                None,
                events_path=events_path,
                machine="M3Max-ram51539607552-gpu40",
            )
            self.assertEqual(no_candidate["status"], "blocked")
            self.assertIsNone(no_candidate["machine"])
            self.assertIn("disagree on machine", " ".join(no_candidate["missing"]))

            wrong_hash = copy.deepcopy(q4_candidate)
            wrong_hash["manifest_hash"] = "sha256:wrong"
            candidate_wrong = Path(directory) / "candidate-wrong.json"
            candidate_wrong.write_text(json.dumps(wrong_hash))
            blocked_identity = quality_run.run(
                ready_manifest, reference_only, candidate_wrong
            )
            self.assertEqual(blocked_identity["status"], "blocked")
            self.assertEqual(blocked_identity["machine"], baseline.M2_LABEL)
            self.assertEqual(blocked_identity["precision"], "q4")


    def test_run_normalizes_machine_labels_with_events(self):
        manifest = ready_manifest_value()
        record = bench_record()
        evidence = reference()
        evidence["manifest_hash"] = quality_run.canonical_manifest_hash(manifest)
        evidence["machine"] = record["machine"]
        evidence["precision"] = "bf16"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / "manifest.json"
            reference_path = root / "reference.json"
            candidate_path = root / "candidate.json"
            events_path = root / "events.jsonl"
            manifest_path.write_text(json.dumps(manifest))
            reference_path.write_text(json.dumps(evidence))
            candidate_path.write_text(json.dumps(evidence))
            events_path.write_text(json.dumps(record) + "\n")
            report = quality_run.run(
                manifest_path,
                reference_path,
                candidate_path,
                events_path=events_path,
                machine=baseline.M2_LABEL,
            )
            self.assertTrue(report["passed"])
            self.assertEqual(report["machine"], baseline.M2_LABEL)
            self.assertEqual(report["precision"], "bf16")


    def test_run_blocks_tiny_evidence_against_full_manifest_and_multiple_machines(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            full = json.loads(
                (REPO_ROOT / "fixtures" / "quality" / "manifest.json").read_text()
            )
            full["status"] = "ready"
            full.pop("blocked_reason", None)
            split = full["splits"]["held_out"]
            split["status"] = "ready"
            split.pop("blocked_reason", None)
            manifest_path = root / "full-manifest.json"
            manifest_path.write_text(json.dumps(full))
            evidence = reference()
            evidence["manifest_hash"] = quality_run.canonical_manifest_hash(full)
            evidence["precision"] = "bf16"
            reference_path = root / "reference.json"
            candidate_path = root / "candidate.json"
            reference_path.write_text(json.dumps(evidence))
            candidate_path.write_text(json.dumps(evidence))
            report = quality_run.run(manifest_path, reference_path, candidate_path)
            self.assertEqual(report["status"], "blocked")
            self.assertIn("manifest requires", " ".join(report["missing"]))

            ready = ready_manifest_value()
            record = bench_record()
            second_machine = bench_record(machine="M3Max-ram51539607552-gpu40")
            second_machine["device"] = {
                "chip": "M3Max",
                "physical_ram_bytes": 51539607552,
                "gpu_cores": 40,
                "unified_memory": True,
                "metal_device": True,
            }
            events_path = root / "multi-events.jsonl"
            events_path.write_text(
                json.dumps(record) + "\n" + json.dumps(second_machine) + "\n"
            )
            ready_path = root / "ready.json"
            ready_path.write_text(json.dumps(ready))
            evidence = reference()
            evidence["manifest_hash"] = quality_run.canonical_manifest_hash(ready)
            evidence["precision"] = "bf16"
            reference_path.write_text(json.dumps(evidence))
            candidate_path.write_text(json.dumps(evidence))
            report = quality_run.run(
                ready_path, reference_path, candidate_path, events_path=events_path
            )
            self.assertEqual(report["status"], "blocked")
            self.assertIn("multiple machines", " ".join(report["missing"]))


    def test_run_failure_beats_coverage_gap_and_coverage_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = ready_manifest_value()
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            evidence = reference()
            evidence["manifest_hash"] = quality_run.canonical_manifest_hash(manifest)
            evidence["precision"] = "bf16"
            reference_path = root / "reference.json"
            reference_path.write_text(json.dumps(evidence))
            candidate = copy.deepcopy(evidence)
            candidate["suites"]["deterministic_continuations"]["cases"][0][
                "generated_ids"
            ][0] = 999
            candidate["suites"]["coding_tasks"]["cases"] = [
                {"id": "task-1", "passed": True}
            ]
            candidate_path = root / "candidate.json"
            candidate_path.write_text(json.dumps(candidate))
            report = quality_run.run(manifest_path, reference_path, candidate_path)
            self.assertEqual(report["status"], "fail")
            self.assertFalse(report["passed"])
            self.assertTrue(report["failures"])
            self.assertTrue(report["missing"])
            self.assertIn("code-1", report["first_mismatch"])

            blocked_manifest = ready_manifest_value()
            for suite in blocked_manifest["splits"]["held_out"]["suites"]:
                if suite["name"] == "structured_output_tools":
                    suite["reference_status"] = "blocked"
            blocked_manifest_path = root / "blocked-suite.json"
            blocked_manifest_path.write_text(json.dumps(blocked_manifest))
            evidence = reference()
            evidence["manifest_hash"] = quality_run.canonical_manifest_hash(
                blocked_manifest
            )
            evidence["precision"] = "bf16"
            reference_path.write_text(json.dumps(evidence))
            candidate_path.write_text(json.dumps(evidence))
            report = quality_run.run(
                blocked_manifest_path, reference_path, candidate_path
            )
            self.assertEqual(report["status"], "blocked")
            self.assertIn("reference_status", " ".join(report["missing"]))
            self.assertEqual(report["suites"]["structured_output_tools"], "blocked")
            self.assertIn("structured_output_tools", report["missing_suites"])
            reference_status_message = (
                "quality manifest suite structured_output_tools reference_status is 'blocked'; expected ready"
            )
            self.assertEqual(report["missing"].count(reference_status_message), 1)

            missing_optional_manifest = ready_manifest_value()
            missing_optional_path = root / "missing-optional.json"
            missing_optional_path.write_text(json.dumps(missing_optional_manifest))
            without_tools = reference()
            without_tools["manifest_hash"] = quality_run.canonical_manifest_hash(
                missing_optional_manifest
            )
            without_tools["precision"] = "bf16"
            without_tools["suites"].pop("structured_output_tools")
            reference_path.write_text(json.dumps(without_tools))
            candidate_path.write_text(json.dumps(without_tools))
            report = quality_run.run(
                missing_optional_path, reference_path, candidate_path
            )
            self.assertEqual(report["status"], "blocked")
            self.assertEqual(report["suites"]["structured_output_tools"], "blocked")
            self.assertIn("structured_output_tools", report["missing_suites"])

            empty_events = root / "empty.jsonl"
            empty_events.write_text("\n")
            ready_manifest = ready_manifest_value()
            ready_path = root / "ready.json"
            ready_path.write_text(json.dumps(ready_manifest))
            evidence = reference()
            evidence["manifest_hash"] = quality_run.canonical_manifest_hash(ready_manifest)
            evidence["precision"] = "bf16"
            reference_path.write_text(json.dumps(evidence))
            candidate_path.write_text(json.dumps(evidence))
            report = quality_run.run(
                ready_path, reference_path, candidate_path, events_path=empty_events
            )
            self.assertEqual(report["status"], "blocked")
            self.assertIn("no run records", " ".join(report["missing"]))

            device_record = bench_record()
            device_record["machine"] = "custom-m2-host"
            device_events = root / "device-events.jsonl"
            device_events.write_text(json.dumps(device_record) + "\n")
            evidence["machine"] = "M2 Pro 32 GiB (EcoStream)"
            reference_path.write_text(json.dumps(evidence))
            candidate_path.write_text(json.dumps(evidence))
            report = quality_run.run(
                ready_path, reference_path, candidate_path, events_path=device_events
            )
            self.assertTrue(report["passed"])
            self.assertEqual(report["machine"], baseline.M2_LABEL)


    def test_run_coverage_rejects_duplicate_empty_suites_and_blocked_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evidence = reference()
            reference_path = root / "reference.json"
            candidate_path = root / "candidate.json"
            manifest_path = root / "manifest.json"

            duplicate_manifest = ready_manifest_value()
            duplicate_manifest["splits"]["held_out"]["suites"].append(
                {"name": "likelihood", "reference_status": "ready", "predicted_tokens": 1}
            )
            manifest_path.write_text(json.dumps(duplicate_manifest))
            evidence["manifest_hash"] = quality_run.canonical_manifest_hash(
                duplicate_manifest
            )
            evidence["precision"] = "bf16"
            reference_path.write_text(json.dumps(evidence))
            candidate_path.write_text(json.dumps(evidence))
            report = quality_run.run(manifest_path, reference_path, candidate_path)
            self.assertEqual(report["status"], "blocked")
            self.assertIn("duplicate suite likelihood", " ".join(report["missing"]))
            self.assertEqual(report["suites"]["likelihood"], "blocked")
            self.assertIn("likelihood", report["missing_suites"])

            empty_name_manifest = ready_manifest_value()
            empty_name_manifest["splits"]["held_out"]["suites"].append(
                {"name": "", "reference_status": "ready"}
            )
            manifest_path.write_text(json.dumps(empty_name_manifest))
            evidence["manifest_hash"] = quality_run.canonical_manifest_hash(
                empty_name_manifest
            )
            reference_path.write_text(json.dumps(evidence))
            candidate_path.write_text(json.dumps(evidence))
            report = quality_run.run(manifest_path, reference_path, candidate_path)
            self.assertEqual(report["status"], "blocked")
            self.assertIn("malformed suite specification", " ".join(report["missing"]))
            self.assertNotIn("", report["suites"])

            split_blocked = ready_manifest_value()
            split_blocked["splits"]["held_out"]["status"] = "blocked"
            manifest_path.write_text(json.dumps(split_blocked))
            evidence["manifest_hash"] = quality_run.canonical_manifest_hash(split_blocked)
            reference_path.write_text(json.dumps(evidence))
            candidate_path.write_text(json.dumps(evidence))
            report = quality_run.run(manifest_path, reference_path, candidate_path)
            self.assertEqual(report["status"], "blocked")
            self.assertIn("split held_out is not ready", " ".join(report["missing"]))
            self.assertTrue(report["missing_suites"])
            self.assertTrue(all(state == "blocked" for state in report["suites"].values()))


    def test_run_coverage_blocks_all_suites_for_split_errors_and_unknown_suite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evidence = reference()
            reference_path = root / "reference.json"
            candidate_path = root / "candidate.json"
            manifest_path = root / "manifest.json"

            missing_split = ready_manifest_value()
            missing_split["splits"].pop("held_out")
            manifest_path.write_text(json.dumps(missing_split))
            evidence["manifest_hash"] = quality_run.canonical_manifest_hash(
                missing_split
            )
            evidence["precision"] = "bf16"
            reference_path.write_text(json.dumps(evidence))
            candidate_path.write_text(json.dumps(evidence))
            report = quality_run.run(manifest_path, reference_path, candidate_path)
            self.assertEqual(report["status"], "blocked")
            self.assertTrue(report["missing_suites"])
            self.assertTrue(all(state == "blocked" for state in report["suites"].values()))

            no_valid_suites = ready_manifest_value()
            no_valid_suites["splits"]["held_out"]["suites"] = [{"name": ""}]
            manifest_path.write_text(json.dumps(no_valid_suites))
            evidence["manifest_hash"] = quality_run.canonical_manifest_hash(
                no_valid_suites
            )
            reference_path.write_text(json.dumps(evidence))
            candidate_path.write_text(json.dumps(evidence))
            report = quality_run.run(manifest_path, reference_path, candidate_path)
            self.assertEqual(report["status"], "blocked")
            self.assertTrue(report["missing_suites"])
            self.assertTrue(all(state == "blocked" for state in report["suites"].values()))

            extra_suite = ready_manifest_value()
            extra_suite["splits"]["held_out"]["suites"].append(
                {"name": "extra_suite", "reference_status": "ready"}
            )
            manifest_path.write_text(json.dumps(extra_suite))
            evidence["manifest_hash"] = quality_run.canonical_manifest_hash(extra_suite)
            evidence["suites"]["extra_suite"] = {"cases": []}
            reference_path.write_text(json.dumps(evidence))
            candidate_path.write_text(json.dumps(evidence))
            report = quality_run.run(manifest_path, reference_path, candidate_path)
            self.assertEqual(report["status"], "blocked")
            self.assertIn("extra_suite has no scorer", " ".join(report["missing"]))
            self.assertEqual(report["suites"]["extra_suite"], "blocked")
            self.assertIn("extra_suite", report["missing_suites"])


class BaselineTest(unittest.TestCase):
    def test_measured_row_reports_first_token_cap_deficit_and_reference_engine(self):
        record = bench_record()
        spec = {
            "machine": record["machine"],
            "precision": "bf16",
            "workload": "repository_prompt",
            "cap_bytes": 1000,
        }
        manifest = ready_manifest_value()
        matrix = baseline.build_matrix(
            [record],
            specs=[spec],
            quality_reports=[quality_report(record["machine"], "bf16", manifest=manifest)],
            quality_manifest=manifest,
            reference_engines={
                record["machine"]: {
                    "available": False,
                    "reason": "reference engine not installed in this environment",
                }
            },
        )
        self.assertEqual(matrix["format"], "breeze-baseline-matrix-v1")
        self.assertEqual(len(matrix["rows"]), 1)
        row = matrix["rows"][0]
        self.assertEqual(row["status"], "measured")
        self.assertEqual(row["precision"], "bf16")
        self.assertEqual(row["first_token_ns"], 1000)
        self.assertEqual(row["workload"], "repository_prompt")
        self.assertEqual(row["cap_bytes"], 1000)
        self.assertEqual(row["cap_deficit_bytes"], 200)
        self.assertEqual(row["quality_status"], "pass")
        self.assertFalse(row["reference_engine"]["available"])
        self.assertIn("not installed", row["reference_engine"]["reason"])
        self.assertIsNone(row["energy_joules"])
        self.assertTrue(row["reasons"]["energy_joules"])

    def test_q4_precision_detection_and_blocked_default_matrix(self):
        q4 = bench_record(recipe="q4", lossy=True)
        self.assertEqual(baseline.precision_of(q4), "q4")
        self.assertEqual(baseline.precision_of(bench_record()), "bf16")
        matrix = baseline.build_matrix([], specs=None)
        self.assertEqual(matrix["format"], "breeze-baseline-matrix-v1")
        self.assertGreaterEqual(len(matrix["rows"]), 16)
        machines = {row["machine"] for row in matrix["rows"]}
        self.assertEqual(len(machines), 2)
        precisions = {row["precision"] for row in matrix["rows"]}
        self.assertEqual(precisions, {"bf16", "q4"})
        workloads = {row["workload"] for row in matrix["rows"]}
        self.assertTrue({"short_turn", "repository_prompt"}.issubset(workloads))
        for row in matrix["rows"]:
            self.assertEqual(row["status"], "blocked")
            self.assertIsNone(row["first_token_ns"])
            self.assertIsNone(row["decode_tokens_per_second"])
            self.assertTrue(row["reasons"]["first_token_ns"])
            self.assertEqual(row["quality_status"], "blocked")
            self.assertTrue(row["reasons"]["quality_status"])
            self.assertFalse(row["reference_engine"]["available"])
            self.assertTrue(row["reference_engine"]["reason"])


    def test_default_matrix_populates_known_bench_machine_and_caps(self):
        bf16 = bench_record()
        q4 = bench_record(recipe="q4", lossy=True)
        q4["manifest_hash"] = "fnv1a64:q4q4q4q4q4q4q4q4"
        matrix = baseline.build_matrix([bf16, q4], specs=None)
        self.assertEqual(len(matrix["rows"]), 16)
        rows = {
            (row["machine"], row["precision"], row["workload"]): row
            for row in matrix["rows"]
        }
        bf16_row = rows[(baseline.M2_LABEL, "bf16", "repository_prompt")]
        self.assertEqual(bf16_row["status"], "measured")
        self.assertEqual(bf16_row["cap_bytes"], 18 * 1024**3)
        self.assertEqual(bf16_row["cap_deficit_bytes"], 0)
        self.assertEqual(bf16_row["first_token_ns"], 1000)
        self.assertEqual(bf16_row["repetitions"], 1)
        q4_row = rows[(baseline.M2_LABEL, "q4", "repository_prompt")]
        self.assertEqual(q4_row["status"], "measured")
        self.assertEqual(q4_row["precision"], "q4")
        self.assertEqual(q4_row["cap_bytes"], 18 * 1024**3)

    def test_failed_or_cancelled_repetition_blocks_cell(self):
        failed = bench_record()
        failed["repetition"] = 1
        failed["status"] = "failed"
        failed["errors"] = ["decode failed"]
        failed["counts"] = {
            **failed["counts"],
            "stop_reason": "error",
            "cancelled": False,
        }
        matrix = baseline.build_matrix([bench_record(), failed], specs=None)
        rows = {
            (row["machine"], row["precision"], row["workload"]): row
            for row in matrix["rows"]
        }
        row = rows[(baseline.M2_LABEL, "bf16", "repository_prompt")]
        self.assertEqual(row["status"], "blocked")
        self.assertEqual(row["failed_repetitions"], 1)
        self.assertEqual(row["repetitions"], 2)
        self.assertIn("1 of 2", row["reason"])
        self.assertIn("decode failed", row["reason"])

    def test_non_breeze_engine_is_ignored_and_peak_is_max_across_repetitions(self):
        breeze = bench_record(peak=1000)
        ollama = bench_record(peak=9999)
        ollama["engine"] = "ollama"
        ollama["manifest_hash"] = "fnv1a64:ollamaollama"
        matrix = baseline.build_matrix([breeze, ollama], specs=None)
        rows = {
            (row["machine"], row["precision"], row["workload"]): row
            for row in matrix["rows"]
        }
        row = rows[(baseline.M2_LABEL, "bf16", "repository_prompt")]
        self.assertEqual(row["status"], "measured")
        self.assertEqual(row["memory_peak_bytes"], 1000)
        self.assertEqual(row["repetitions"], 1)

        high = bench_record(peak=20 * 1024**3)
        low = bench_record(peak=10 * 1024**3)
        low["repetition"] = 1
        shifted = bench_record(peak=10 * 1024**3)
        shifted["block"] = 1
        shifted["repetition"] = 1
        shifted["timestamps_ns"] = {
            "start": 1100,
            "prefill_end": 2000,
            "first_token": 2500,
            "end": 6500,
            "tokens": [2500, 3500, 4500, 5500],
        }
        shifted["rates"] = {
            **shifted["rates"],
            "ttft_ns": 1400,
        }
        matrix = baseline.build_matrix(
            [high, low, shifted],
            specs=[
                {
                    "machine": baseline.M2_LABEL,
                    "precision": "bf16",
                    "workload": "repository_prompt",
                    "cap_bytes": 18 * 1024**3,
                }
            ],
        )
        row = matrix["rows"][0]
        self.assertEqual(row["status"], "measured")
        self.assertEqual(row["memory_peak_bytes"], 20 * 1024**3)
        self.assertEqual(row["cap_deficit_bytes"], 2 * 1024**3)
        self.assertEqual(row["repetitions"], 3)
        self.assertEqual(row["first_token_ns"], 1000.0)
        self.assertEqual(row["aggregates"]["first_token_ns"]["median"], 1000.0)
        self.assertEqual(row["aggregates"]["first_token_ns"]["p95"], 1400.0)
        self.assertEqual(row["aggregates"]["first_token_ns"]["min"], 1000.0)
        self.assertEqual(row["aggregates"]["first_token_ns"]["max"], 1400.0)

    def test_partial_memory_peak_and_conflicting_quality_reports(self):
        first = bench_record(peak=10 * 1024**3)
        second = bench_record(peak=None)
        second["repetition"] = 1
        second["memory"] = {
            "peak_bytes": None,
            "rss_bytes": 10 * 1024**3,
            "source": "test",
            "reason": "rusage unavailable",
        }
        matrix = baseline.build_matrix(
            [first, second],
            specs=[
                {
                    "machine": baseline.M2_LABEL,
                    "precision": "bf16",
                    "workload": "repository_prompt",
                    "cap_bytes": 18 * 1024**3,
                }
            ],
        )
        row = matrix["rows"][0]
        self.assertIsNone(row["memory_peak_bytes"])
        self.assertIsNone(row["cap_deficit_bytes"])
        self.assertIn("rusage unavailable", row["reasons"]["memory_peak_bytes"])
        self.assertIn("rusage unavailable", row["reasons"]["cap_deficit_bytes"])

        manifest = ready_manifest_value()
        reports = [
            quality_report(baseline.M2_LABEL, "bf16", manifest=manifest),
            quality_report(
                baseline.M2_LABEL,
                "bf16",
                status="fail",
                passed=False,
                first_mismatch="bad id",
                manifest=manifest,
            ),
        ]
        matrix = baseline.build_matrix(
            [bench_record()],
            specs=[
                {
                    "machine": baseline.M2_LABEL,
                    "precision": "bf16",
                    "workload": "repository_prompt",
                    "cap_bytes": 18 * 1024**3,
                }
            ],
            quality_reports=reports,
            quality_manifest=manifest,
        )
        row = matrix["rows"][0]
        self.assertEqual(row["quality_status"], "fail")
        self.assertEqual(row["quality_first_mismatch"], "bad id")

    def test_malformed_record_raises_event_error_not_attribute_error(self):
        with self.assertRaises(events.EventError):
            baseline.build_matrix([{"device": "bad"}], specs=None)

    def test_quality_status_normalization_and_bool_cap(self):
        machine = baseline.M2_LABEL
        manifest = ready_manifest_value()
        canonical = baseline._canonical_manifest(manifest, None)
        for overrides in [
            {"status": "blocked"},
            {"status": None},
            {"status": "inconclusive"},
            {"status": "error"},
            {"status": "blocked", "passed": False},
            {"status": "inconclusive", "passed": False},
        ]:
            status, _, reason = baseline._quality_for(
                [quality_report(machine, "bf16", manifest=manifest, **overrides)],
                machine,
                "bf16",
                canonical,
            )
            self.assertEqual(status, "blocked")
            self.assertTrue(reason)
        status, _, reason = baseline._quality_for(
            [quality_report(machine, "bf16", status="pass", passed=False, manifest=manifest)],
            machine,
            "bf16",
            canonical,
        )
        self.assertEqual(status, "fail")
        self.assertTrue(reason)
        status, _, reason = baseline._quality_for(
            [quality_report(machine, "bf16", status="pass", passed=0, manifest=manifest)],
            machine,
            "bf16",
            canonical,
        )
        self.assertEqual(status, "blocked")
        self.assertTrue(reason)
        status, _, reason = baseline._quality_for(
            [quality_report(machine, "bf16", status="pass", manifest=manifest)],
            machine,
            "bf16",
            canonical,
        )
        self.assertEqual(status, "pass")
        self.assertIsNone(reason)
        stale = quality_report(machine, "bf16", manifest=manifest)
        stale["manifest_hash"] = "sha256:stale"
        status, _, reason = baseline._quality_for([stale], machine, "bf16", canonical)
        self.assertEqual(status, "blocked")
        self.assertIn("manifest_hash", reason)
        wrong_format = quality_report(machine, "bf16", manifest=manifest)
        wrong_format["format"] = "whatever"
        status, _, reason = baseline._quality_for(
            [wrong_format], machine, "bf16", canonical
        )
        self.assertEqual(status, "blocked")
        not_ready = quality_report(machine, "bf16", status="pass", manifest=manifest)
        not_ready["manifest_status"] = "blocked"
        status, _, reason = baseline._quality_for(
            [not_ready], machine, "bf16", canonical
        )
        self.assertEqual(status, "blocked")
        blocked_report = quality_run.run(
            REPO_ROOT / "fixtures" / "quality" / "manifest.json",
            machine=machine,
            precision="bf16",
        )
        self.assertEqual(blocked_report["status"], "blocked")
        self.assertFalse(blocked_report["passed"])
        status, _, reason = baseline._quality_for([blocked_report], machine, "bf16", None)
        self.assertEqual(status, "blocked")
        self.assertTrue(reason)
        matrix = baseline.build_matrix(
            [bench_record()],
            specs=[
                {
                    "machine": baseline.M2_LABEL,
                    "precision": "bf16",
                    "workload": "repository_prompt",
                    "cap_bytes": 18 * 1024**3,
                }
            ],
            quality_reports=[blocked_report],
        )
        self.assertEqual(matrix["rows"][0]["quality_status"], "blocked")
        matrix = baseline.build_matrix(
            [bench_record()],
            specs=[
                {
                    "machine": baseline.M2_LABEL,
                    "precision": "bf16",
                    "workload": "repository_prompt",
                    "cap_bytes": True,
                }
            ],
        )
        row = matrix["rows"][0]
        self.assertIsNone(row["cap_deficit_bytes"])
        self.assertIn("invalid", row["reasons"]["cap_deficit_bytes"])

    def test_precision_mapping_speculation_block_and_repetition_aggregates(self):
        mixed = bench_record(recipe="mixed", lossy=True)
        self.assertEqual(baseline.precision_of(mixed), "mixed")
        unknown = bench_record(recipe="unknown", lossy=True)
        self.assertEqual(baseline.precision_of(unknown), "unknown")

        draft = bench_record()
        draft["draft"] = {"proposed": 5, "accepted": 1, "rejected": 0}
        matrix = baseline.build_matrix(
            [draft],
            specs=[
                {
                    "machine": baseline.M2_LABEL,
                    "precision": "bf16",
                    "workload": "repository_prompt",
                    "cap_bytes": 18 * 1024**3,
                }
            ],
        )
        row = matrix["rows"][0]
        self.assertEqual(row["status"], "blocked")
        self.assertIn("speculation", row["reason"])
        self.assertEqual(row["failed_repetitions"], 1)

        second = bench_record(peak=1000)
        second["repetition"] = 1
        second["timestamps_ns"] = {
            "start": 100,
            "prefill_end": 1000,
            "first_token": 3100,
            "end": 7100,
            "tokens": [3100, 4100, 5100, 6100],
        }
        second["rates"] = {
            **second["rates"],
            "ttft_ns": 3000,
        }
        matrix = baseline.build_matrix(
            [bench_record(peak=1000), second],
            specs=[
                {
                    "machine": baseline.M2_LABEL,
                    "precision": "bf16",
                    "workload": "repository_prompt",
                    "cap_bytes": 18 * 1024**3,
                }
            ],
        )
        row = matrix["rows"][0]
        self.assertEqual(row["first_token_ns"], 2000.0)
        self.assertEqual(row["aggregates"]["first_token_ns"]["median"], 2000.0)
        self.assertEqual(row["aggregates"]["first_token_ns"]["p95"], 3000.0)
        self.assertEqual(row["aggregates"]["first_token_ns"]["min"], 1000.0)
        self.assertEqual(row["aggregates"]["first_token_ns"]["max"], 3000.0)
        self.assertEqual(row["aggregates"]["first_token_ns"]["count"], 2)

    def test_energy_requires_all_repetitions_and_aggregates_median(self):
        partial_first = bench_record()
        partial_second = bench_record()
        partial_second["repetition"] = 1
        partial_second["energy_joules"] = 100.0
        partial_second["power_watts"] = 10.0
        partial_second["meter_trace_id"] = "meter-1"
        partial_second["measurement_reason"] = None
        matrix = baseline.build_matrix(
            [partial_first, partial_second],
            specs=[
                {
                    "machine": baseline.M2_LABEL,
                    "precision": "bf16",
                    "workload": "repository_prompt",
                    "cap_bytes": 18 * 1024**3,
                }
            ],
        )
        row = matrix["rows"][0]
        self.assertEqual(row["status"], "measured")
        self.assertIsNone(row["energy_joules"])
        self.assertIsNone(row["joules_per_job"])
        self.assertTrue(row["reasons"]["energy_joules"])
        self.assertTrue(row["reasons"]["joules_per_job"])
        self.assertIsNone(row["aggregates"]["energy_joules"])

        first = bench_record()
        first["energy_joules"] = 100.0
        first["power_watts"] = 10.0
        first["meter_trace_id"] = "meter-1"
        first["measurement_reason"] = None
        second = bench_record()
        second["repetition"] = 1
        second["energy_joules"] = 500.0
        second["power_watts"] = 10.0
        second["meter_trace_id"] = "meter-1"
        second["measurement_reason"] = None
        matrix = baseline.build_matrix(
            [first, second],
            specs=[
                {
                    "machine": baseline.M2_LABEL,
                    "precision": "bf16",
                    "workload": "repository_prompt",
                    "cap_bytes": 18 * 1024**3,
                }
            ],
        )
        row = matrix["rows"][0]
        self.assertEqual(row["energy_joules"], 300.0)
        self.assertEqual(row["joules_per_job"], 300.0)
        self.assertEqual(row["aggregates"]["energy_joules"]["median"], 300.0)
        self.assertEqual(row["aggregates"]["energy_joules"]["p95"], 500.0)
        self.assertEqual(row["aggregates"]["energy_joules"]["min"], 100.0)
        self.assertEqual(row["aggregates"]["energy_joules"]["max"], 500.0)
        self.assertEqual(row["committed_tokens"], 4.0)

        uncalibrated = bench_record()
        uncalibrated["energy_joules"] = 42.0
        uncalibrated["power_watts"] = None
        uncalibrated["meter_trace_id"] = None
        uncalibrated["measurement_reason"] = "uncalibrated software estimate"
        matrix = baseline.build_matrix(
            [uncalibrated],
            specs=[
                {
                    "machine": baseline.M2_LABEL,
                    "precision": "bf16",
                    "workload": "repository_prompt",
                    "cap_bytes": 18 * 1024**3,
                }
            ],
        )
        row = matrix["rows"][0]
        self.assertIsNone(row["energy_joules"])
        self.assertIsNone(row["joules_per_job"])
        self.assertIn("uncalibrated software estimate", row["reasons"]["energy_joules"])

    def test_duplicate_canonical_run_alias_is_rejected(self):
        first = bench_record()
        alias = bench_record()
        alias["machine"] = baseline.M2_LABEL
        alias["workload"] = "repository_prompt"
        with self.assertRaises(events.EventError):
            baseline.build_matrix([first, alias], specs=None)

    def test_blocked_quality_reason_does_not_duplicate_first_mismatch(self):
        manifest = ready_manifest_value()
        canonical = baseline._canonical_manifest(manifest, None)
        report = quality_report(
            baseline.M2_LABEL,
            "bf16",
            status="blocked",
            passed=False,
            first_mismatch="candidate evidence suite likelihood is missing",
            manifest=manifest,
        )
        status, first_mismatch, reason = baseline._quality_for(
            [report], baseline.M2_LABEL, "bf16", canonical
        )
        self.assertEqual(status, "blocked")
        self.assertEqual(first_mismatch, "candidate evidence suite likelihood is missing")
        self.assertEqual(reason, "candidate evidence suite likelihood is missing")

    def test_markdown_contains_commands_and_blocked_rows(self):
        matrix = baseline.build_matrix([], specs=None)
        text = baseline.render_markdown(matrix)
        self.assertIn("breeze bench", text)
        self.assertIn("./Qwen4-35B-A3B-q4", text)
        self.assertIn("python3 -m unittest discover -s tools/quality -p test_score.py", text)
        self.assertIn("repository_prompt", text)
        self.assertIn("short_turn", text)
        self.assertIn("blocked", text.lower())
        self.assertIn("M2 Pro", text)
        self.assertIn("M3 Max", text)


if __name__ == "__main__":
    unittest.main()
