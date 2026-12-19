import copy
import hashlib
import itertools
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from qualify import (
    MACHINES, METRICS, REQUIRED_METRICS, config_digest, qualify,
)


def digest(label):
    return "sha256:" + hashlib.sha256(label.encode()).hexdigest()


def make_config(weights="weights", manifest="manifest", settings=None):
    settings = {"profile": "balanced"} if settings is None else settings
    weights_hash = digest(weights)
    manifest_hash = digest(manifest)
    return weights_hash, manifest_hash, settings, config_digest(weights_hash, manifest_hash, settings)


def row(machine="m2-pro", metric="quality", status="pass", config=None, **overrides):
    weights, manifest, settings, config_id = config or make_config()
    data = {
        "machine": machine,
        "configuration_id": config_id,
        "weights_hash": weights,
        "manifest_hash": manifest,
        "settings": settings,
        "metric": metric,
        "status": status,
        "command": f"run-{metric} --config {config_id[:18]}",
        "uncertainty": "±0.01",
        "artifact_hash": "sha256:" + hashlib.sha256(
            f"{machine}-{metric}-{config_id}-{status}".encode()
        ).hexdigest(),
        "limitations": "none beyond protocol scope",
        "first_failure": "" if status == "pass" else f"{metric} failed",
        "rerun": "" if status == "pass" else f"rerun {machine}/{metric}",
    }
    data.update(overrides)
    return data


def complete(config=None):
    config = config or make_config()
    rows = []
    for machine in MACHINES:
        for metric in REQUIRED_METRICS:
            rows.append(row(machine, metric, "pass", config))
    return {"machines": list(MACHINES), "rows": rows}


class QualifyTests(unittest.TestCase):
    def test_hardcoded_protocol_constants(self):
        self.assertEqual(set(MACHINES), {"m2-pro", "m3-max"})
        self.assertEqual(set(METRICS), {
            "quality", "latency", "throughput", "energy", "memory",
            "coexistence", "agent", "controlled_ollama", "controlled_llama_cpp",
        })
        self.assertEqual(set(REQUIRED_METRICS), {
            "quality", "latency", "throughput", "memory",
            "coexistence", "agent", "controlled_ollama", "controlled_llama_cpp",
        })

    def test_complete_simultaneous_win_passes_with_matrix_and_json(self):
        result = qualify(complete())
        self.assertTrue(result.passed, result.reason)
        self.assertEqual(result.status, "pass")
        self.assertIn("Overall verdict: pass", result.matrix)
        self.assertIn("Limitations", result.matrix)
        self.assertIn("none beyond protocol scope", result.matrix)
        self.assertIn("run-quality", result.matrix)
        self.assertEqual(len(result.rows), len(MACHINES) * len(REQUIRED_METRICS))
        self.assertFalse(result.promoted_default)
        self.assertFalse(result.speedup_claimed)
        payload = json.loads(result.to_json())
        self.assertTrue(payload["passed"])
        self.assertIn("matrix", payload)
        self.assertEqual(payload["status"], "pass")
        self.assertEqual(result.needed_rerun, [])

    def test_failed_row_lists_first_failure_and_exact_rerun(self):
        rows = complete()["rows"]
        rows[0]["status"] = "fail"
        rows[0]["first_failure"] = "quality regression"
        rows[0]["rerun"] = "rerun quality on m2-pro"
        result = qualify({"rows": rows})
        self.assertFalse(result.passed)
        self.assertEqual(result.status, "fail")
        self.assertIn("Overall verdict: fail", result.matrix)
        self.assertIn("quality regression", result.first_failures[0])
        self.assertTrue(any("rerun quality on m2-pro" in item for item in result.needed_rerun))
        self.assertFalse(result.promoted_default)
        self.assertFalse(result.speedup_claimed)
        initial = complete()["rows"][0]
        self.assertIn(
            "| m2-pro | {} | quality | fail | ±0.01 | {} | {} | none beyond protocol scope | quality regression |".format(
                initial["configuration_id"], initial["artifact_hash"], initial["command"]
            ),
            result.matrix,
        )

    def test_failed_row_without_rerun_falls_back_to_command(self):
        rows = complete()["rows"]
        rows[0]["status"] = "fail"
        rows[0]["first_failure"] = "quality regression"
        rows[0]["rerun"] = ""
        result = qualify({"rows": rows})
        self.assertEqual(result.status, "fail")
        self.assertTrue(any("run-quality" in item for item in result.needed_rerun))

    def test_missing_row_is_blocked_with_synthesized_matrix_row(self):
        data = complete()
        removed = data["rows"].pop(3)
        result = qualify(data)
        self.assertFalse(result.passed)
        self.assertEqual(result.status, "blocked")
        self.assertIn("Overall verdict: blocked", result.matrix)
        self.assertEqual(len(result.rows), len(MACHINES) * len(REQUIRED_METRICS))
        self.assertTrue(any("missing row" in row["first_failure"] for row in result.rows))
        cell = next(row for row in result.rows if row["machine"] == removed["machine"]
                    and row["metric"] == removed["metric"])
        self.assertEqual(cell["status"], "blocked")
        config_id = data["rows"][0]["configuration_id"]
        self.assertTrue(any(
            f"{removed['machine']}/{removed['metric']}: collect row on configuration {config_id} "
            "with command, uncertainty, sha256 artifact_hash and limitations; producer:" in item
            for item in result.needed_rerun
        ))
        self.assertIn("missing row", result.first_failures[0])

    def test_status_combinations_and_precedence(self):
        statuses = ["pass", "fail", "inconclusive", "blocked", "missing"]
        for combo in itertools.product(statuses, repeat=2):
            rows = complete()["rows"]
            for index, value in enumerate(combo):
                if value == "missing":
                    rows.pop(index)
                else:
                    rows[index]["status"] = value
                    if value != "pass":
                        rows[index]["first_failure"] = f"{value} first"
                        rows[index]["rerun"] = "rerun"
            result = qualify({"rows": rows})
            expected = "pass"
            for status in combo:
                rank = {"pass": 0, "inconclusive": 1, "blocked": 2, "missing": 2, "fail": 3}[status]
                if rank > {"pass": 0, "inconclusive": 1, "blocked": 2, "fail": 3}[expected]:
                    expected = "fail" if status == "fail" else ("inconclusive" if status == "inconclusive" and expected == "pass" else "blocked")
            self.assertEqual(result.status, expected, combo)
            self.assertEqual(result.passed, expected == "pass")

    def test_mixed_configurations_invalidate_evidence(self):
        rows = complete()["rows"]
        target = next(item for item in rows if item["machine"] == "m2-pro" and item["metric"] == "memory")
        weights, manifest, settings, config_id = make_config(weights="weights-b", settings={"profile": "eco"})
        target.update({
            "weights_hash": weights, "manifest_hash": manifest,
            "settings": settings, "configuration_id": config_id,
            "artifact_hash": "sha256:" + hashlib.sha256(b"changed-energy").hexdigest(),
        })
        result = qualify({"rows": rows})
        self.assertFalse(result.passed)
        self.assertEqual(result.status, "fail")
        self.assertTrue(any("recollect all metrics on one immutable configuration" in item
                            for item in result.needed_rerun))
        self.assertTrue(any("configuration changed" in row["first_failure"] for row in result.rows))
        self.assertIn("Overall verdict: fail", result.matrix)

    def test_missing_or_bad_fields_block(self):
        for bad in (None, [], complete()["rows"], {"rows": None}, {"rows": 5}, {"rows": [None]},
                    {"machines": [[]], "rows": complete()["rows"]},
                    {"machines": {"m2-pro": 1, "m3-max": 1}, "rows": complete()["rows"]},
                    {"machines": 5, "rows": complete()["rows"]},
                    {"machines": None, "rows": complete()["rows"]},
                    {"machines": ["m2-pro", 1], "rows": complete()["rows"]}):
            result = qualify(bad)
            self.assertFalse(result.passed, bad)
            self.assertEqual(result.status, "blocked", bad)
        rows = complete()["rows"]
        del rows[0]["artifact_hash"]
        self.assertEqual(qualify({"rows": rows}).status, "blocked")
        rows = complete()["rows"]
        rows[0]["artifact_hash"] = "TODO"
        self.assertEqual(qualify({"rows": rows}).status, "blocked")
        for bad_hash in ("sha256:abc", "sha256:" + "g" * 64):
            rows = complete()["rows"]
            rows[0]["artifact_hash"] = bad_hash
            self.assertEqual(qualify({"rows": rows}).status, "blocked", bad_hash)
        rows = complete()["rows"]
        for item in rows:
            item["artifact_hash"] = "sha256:" + hashlib.sha256(b"same").hexdigest()
        self.assertEqual(qualify({"rows": rows}).status, "blocked")

    def test_pass_row_with_first_failure_and_bad_config_digest_block(self):
        rows = complete()["rows"]
        rows[0]["first_failure"] = "contradiction"
        self.assertEqual(qualify({"rows": rows}).status, "fail")
        rows = complete()["rows"]
        rows[0]["configuration_id"] = "sha256:" + "f" * 64
        self.assertEqual(qualify({"rows": rows}).status, "blocked")

    def test_unknown_machine_metric_digest_mismatch(self):
        rows = complete()["rows"]
        rows[0]["machine"] = "other"
        self.assertEqual(qualify({"rows": rows}).status, "blocked")
        rows = complete()["rows"]
        rows[0]["metric"] = "other"
        self.assertEqual(qualify({"rows": rows}).status, "blocked")
        rows = complete()["rows"]
        rows.append(row("m2-pro", "swap_growth", "fail"))
        result = qualify({"rows": rows})
        self.assertEqual(result.status, "fail")
        self.assertTrue(any("unknown metric" in row["first_failure"] for row in result.rows))
        rows = complete()["rows"]
        rows[0]["weights_hash"] = "changed"
        self.assertEqual(qualify({"rows": rows}).status, "blocked")

    def test_duplicate_rows_fail_and_keep_evidence(self):
        records = complete()["rows"]
        duplicate = copy.deepcopy(records[0])
        duplicate["artifact_hash"] = "sha256:" + hashlib.sha256(b"duplicate").hexdigest()
        records.append(duplicate)
        result = qualify({"rows": records})
        self.assertFalse(result.passed)
        self.assertEqual(result.status, "fail")
        self.assertTrue(any("duplicate rows" in item for item in result.needed_rerun))
        self.assertTrue(any("duplicate" in row["first_failure"] for row in result.rows))
        self.assertEqual(len(result.rows), len(MACHINES) * len(REQUIRED_METRICS) + 1)

    def test_extra_or_duplicate_declared_machines_block(self):
        data = complete()
        data["machines"] = ["m2-pro"]
        self.assertEqual(qualify(data).status, "blocked")
        data = complete()
        data["machines"] = ["m2-pro", "m3-max", "extra"]
        self.assertEqual(qualify(data).status, "blocked")
        data = complete()
        data["machines"] = ["m2-pro", "m2-pro"]
        self.assertEqual(qualify(data).status, "blocked")
        data = complete()
        data["machines"] = ["m2-pro", "m2-pro", "m3-max"]
        self.assertEqual(qualify(data).status, "blocked")

    def test_cli_exit_codes_json_and_markdown(self):
        root = Path(__file__).resolve().parents[2]
        script = root / "tools" / "bench" / "qualify.py"
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            json.dump(complete(), handle)
            pass_path = handle.name
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            json.dump({"rows": []}, handle)
            blocked_path = handle.name
        try:
            passed = subprocess.run([sys.executable, str(script), "--evidence", pass_path],
                                    capture_output=True, text=True)
            self.assertEqual(passed.returncode, 0, passed.stderr)
            payload = json.loads(passed.stdout)
            self.assertTrue(payload["passed"])
            self.assertIn("Overall verdict: pass", payload["matrix"])
            blocked = subprocess.run([sys.executable, str(script), "--evidence", blocked_path],
                                     capture_output=True, text=True)
            self.assertEqual(blocked.returncode, 2)
            blocked_payload = json.loads(blocked.stdout)
            self.assertFalse(blocked_payload["passed"])
            self.assertIn("Overall verdict: blocked", blocked_payload["matrix"])
        finally:
            Path(pass_path).unlink(missing_ok=True)
            Path(blocked_path).unlink(missing_ok=True)


class MoreQualifyTests(unittest.TestCase):
    def test_config_digest_covers_settings_and_manifest_separately(self):
        weights, manifest, settings, expected = make_config()
        self.assertEqual(len(expected), 7 + 64)
        self.assertEqual(expected, "sha256:" + hashlib.sha256(
            json.dumps([weights, manifest, settings], sort_keys=True, allow_nan=False).encode()
        ).hexdigest())
        for change in (
            (weights, manifest, {"profile": "eco"}),
            (weights, digest("manifest-2"), settings),
        ):
            rows = complete()["rows"]
            target = next(item for item in rows if item["machine"] == "m2-pro" and item["metric"] == "memory")
            new_config = config_digest(*change)
            target.update({
                "weights_hash": change[0], "manifest_hash": change[1], "settings": change[2],
                "configuration_id": new_config,
                "artifact_hash": "sha256:" + hashlib.sha256(repr(change).encode()).hexdigest(),
            })
            result = qualify({"rows": rows})
            self.assertEqual(result.status, "fail")
            self.assertTrue(any("configuration changed between measurements" in row["first_failure"]
                                for row in result.rows))

    def test_contradictory_pass_failure_text_preserved_with_real_failure(self):
        rows = complete()["rows"]
        rows[0]["status"] = "fail"
        rows[0]["first_failure"] = "quality regression"
        rows[0]["rerun"] = "rerun quality"
        rows[1]["status"] = "pass"
        rows[1]["first_failure"] = "contradiction"
        result = qualify({"rows": rows})
        self.assertEqual(result.status, "fail")
        self.assertTrue(any("quality regression" in row["first_failure"] for row in result.rows))
        self.assertTrue(any("contradiction" in row["first_failure"] for row in result.rows))
        self.assertIn("Overall verdict: fail", result.matrix)

    def test_cli_unreadable_and_invalid_json_return_blocked(self):
        root = Path(__file__).resolve().parents[2]
        script = root / "tools" / "bench" / "qualify.py"
        missing = subprocess.run([sys.executable, str(script), "--evidence", "/nonexistent/evidence.json"],
                                 capture_output=True, text=True)
        self.assertEqual(missing.returncode, 2)
        missing_payload = json.loads(missing.stdout)
        self.assertFalse(missing_payload["passed"])
        self.assertEqual(len(missing_payload["rows"]), 16)
        self.assertEqual(len(missing_payload["needed_rerun"]), 16)
        self.assertTrue(all(row["status"] == "blocked" for row in missing_payload["rows"]))
        self.assertFalse(missing_payload["promoted_default"])
        self.assertFalse(missing_payload["speedup_claimed"])
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            handle.write("{bad")
            bad_path = handle.name
        try:
            bad = subprocess.run([sys.executable, str(script), "--evidence", bad_path],
                                 capture_output=True, text=True)
            self.assertEqual(bad.returncode, 2)
            bad_payload = json.loads(bad.stdout)
            self.assertFalse(bad_payload["passed"])
            self.assertEqual(len(bad_payload["rows"]), 16)
            self.assertEqual(len(bad_payload["needed_rerun"]), 16)
            self.assertTrue(all(row["status"] == "blocked" for row in bad_payload["rows"]))
            self.assertFalse(bad_payload["promoted_default"])
            self.assertFalse(bad_payload["speedup_claimed"])
        finally:
            Path(bad_path).unlink(missing_ok=True)


class RoundThreeQualifyTests(unittest.TestCase):
    def _failed(self):
        rows = complete()["rows"]
        rows[0]["status"] = "fail"
        rows[0]["first_failure"] = "quality regression 12%"
        rows[0]["rerun"] = "rerun quality"
        return rows

    def test_validation_problem_preserves_failed_row(self):
        for mutation in ("uncertainty", "artifact_hash", "rerun_key"):
            rows = self._failed()
            if mutation == "uncertainty":
                rows[0]["uncertainty"] = ""
            elif mutation == "artifact_hash":
                rows[0]["artifact_hash"] = "bad"
            else:
                rows[0].pop("rerun")
            result = qualify({"rows": rows})
            self.assertEqual(result.status, "fail", mutation)
            self.assertTrue(any("quality regression 12%" in row["first_failure"] for row in result.rows))

    def test_malformed_unknown_and_reused_hash_cells_in_matrix(self):
        rows = complete()["rows"]
        rows[0]["artifact_hash"] = "sha256:" + hashlib.sha256(b"same").hexdigest()
        for item in rows[1:]:
            if item["machine"] == "m3-max" and item["metric"] == "memory":
                item["artifact_hash"] = rows[0]["artifact_hash"]
        result = qualify({"rows": rows})
        self.assertEqual(result.status, "blocked")
        self.assertTrue(any(row["status"] == "blocked" and "artifact_hash" in row["first_failure"]
                            for row in result.rows))
        rows = complete()["rows"]
        rows.append(None)
        rows.append({**complete()["rows"][0], "machine": "m4", "metric": "quality"})
        result = qualify({"rows": rows})
        self.assertEqual(result.status, "blocked")
        malformed = next(row for row in result.rows if row["metric"].startswith("malformed-row"))
        self.assertEqual(malformed["status"], "blocked")
        self.assertIn("row 16: provide typed evidence row", result.needed_rerun)
        unknown = next(row for row in result.rows if row["machine"] == "m4")
        self.assertEqual(unknown["status"], "blocked")
        rows = complete()["rows"]
        rows.append(None)
        result = qualify({"rows": rows})
        self.assertEqual(result.status, "blocked")
        self.assertIn("Overall verdict: blocked", result.matrix)

    def test_rerun_whitespace_falls_back_and_duplicate_rerun_names_cell(self):
        rows = complete()["rows"]
        rows[0]["status"] = "fail"
        rows[0]["first_failure"] = "bad"
        rows[0]["rerun"] = "   "
        result = qualify({"rows": rows})
        self.assertEqual(result.status, "fail")
        self.assertTrue(any("run-quality" in item and "sha256:" in item for item in result.needed_rerun))
        records = complete()["rows"]
        duplicate = copy.deepcopy(records[0])
        duplicate["artifact_hash"] = "sha256:" + hashlib.sha256(b"dup2").hexdigest()
        records.append(duplicate)
        result = qualify({"rows": records})
        self.assertTrue(any("m2-pro/quality" in item and "duplicate rows" in item
                            for item in result.needed_rerun))

    def test_shared_hash_within_machine_config_allowed_and_bad_identity(self):
        rows = complete()["rows"]
        shared = "sha256:" + hashlib.sha256(b"shared").hexdigest()
        for item in rows:
            if item["machine"] == "m2-pro" and item["metric"] in ("latency", "throughput"):
                item["artifact_hash"] = shared
        self.assertTrue(qualify({"rows": rows}).passed)
        for change in (
            {"settings": {}},
            {"settings": {"x": float("nan")}},
            {"weights_hash": "TODO"},
            {"manifest_hash": "mh"},
        ):
            rows = complete()["rows"]
            rows[0].update(change)
            self.assertEqual(qualify({"rows": rows}).status, "blocked", change)

    def test_cli_fail_exit_and_nan_json_blocked(self):
        rows = self._failed()
        nan_rows = copy.deepcopy(rows)
        nan_rows[0]["uncertainty"] = float("nan")
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            json.dump({"rows": nan_rows}, handle)
            fail_path = handle.name
        try:
            root = Path(__file__).resolve().parents[2]
            script = root / "tools" / "bench" / "qualify.py"
            nan = subprocess.run([sys.executable, str(script), "--evidence", fail_path],
                                 capture_output=True, text=True)
            self.assertEqual(nan.returncode, 2)
            json.loads(nan.stdout)
            with open(fail_path, "w", encoding="utf-8") as handle:
                json.dump({"rows": rows}, handle)
            failed = subprocess.run([sys.executable, str(script), "--evidence", fail_path],
                                    capture_output=True, text=True)
            self.assertEqual(failed.returncode, 1)
            payload = json.loads(failed.stdout)
            self.assertEqual(payload["status"], "fail")
        finally:
            Path(fail_path).unlink(missing_ok=True)

    def test_matrix_escaping(self):
        rows = complete()["rows"]
        rows[0]["uncertainty"] = "a|b\nc"
        result = qualify({"rows": rows})
        self.assertIn("a\\|b c", result.matrix)
        rows[0]["uncertainty"] = "x\\y & <z>"
        result = qualify({"rows": rows})
        self.assertIn("x\\\\y &amp; &lt;z>", result.matrix)
        rows[0]["uncertainty"] = "a\rb"
        result = qualify({"rows": rows})
        self.assertIn("a b", result.matrix)
        rows[0]["command"] = 'rg -g "*.rs" -g "*.toml" __init__'
        result = qualify({"rows": rows})
        self.assertIn('rg -g "\\*.rs" -g "\\*.toml" \\_\\_init\\_\\_', result.matrix)
        rows[0]["command"] = "echo `date` [a](b) ~/x"
        result = qualify({"rows": rows})
        self.assertIn("echo \\`date\\` \\[a](b) \\~/x", result.matrix)


class RoundFourQualifyTests(unittest.TestCase):
    def _failed_with_reused_hash(self):
        rows = complete()["rows"]
        rows[0]["status"] = "fail"
        rows[0]["first_failure"] = "quality regression 12%"
        rows[0]["rerun"] = "rerun quality"
        memory_row = next(item for item in rows if item["machine"] == "m3-max" and item["metric"] == "memory")
        shared = "sha256:" + hashlib.sha256(b"shared-across-machines").hexdigest()
        rows[0]["artifact_hash"] = shared
        memory_row["artifact_hash"] = shared
        return rows

    def test_reused_hash_preserves_fail_and_nonstring_artifact(self):
        result = qualify({"rows": self._failed_with_reused_hash()})
        self.assertEqual(result.status, "fail")
        cell = next(row for row in result.rows if row["machine"] == "m2-pro" and row["metric"] == "quality")
        self.assertEqual(cell["status"], "fail")
        self.assertIn("quality regression 12%", cell["first_failure"])
        self.assertIn("artifact_hash reused", cell["first_failure"])
        self.assertTrue(any("rerun quality" in item and "provide distinct raw artifact hash" in item
                            for item in result.needed_rerun))
        self.assertTrue(any("provide distinct raw artifact hashes per machine/configuration" in item
                            for item in result.needed_rerun))
        for bad in ([], {}):
            rows = complete()["rows"]
            rows[0]["artifact_hash"] = bad
            result = qualify({"rows": rows})
            self.assertEqual(result.status, "blocked")
            self.assertTrue(any("artifact_hash" in row["first_failure"] for row in result.rows))

    def test_bad_machines_declaration_keeps_row_failures(self):
        rows = self._failed_with_reused_hash()
        rows[0]["artifact_hash"] = "sha256:" + hashlib.sha256(b"unique-fail").hexdigest()
        # break the other shared hash owner back to unique
        for item in rows:
            if item["machine"] == "m3-max" and item["metric"] == "memory":
                item["artifact_hash"] = "sha256:" + hashlib.sha256(b"unique-memory").hexdigest()
        result = qualify({"machines": ["m2-pro"], "rows": rows})
        self.assertEqual(result.status, "fail")
        cell = next(row for row in result.rows if row["machine"] == "m2-pro" and row["metric"] == "quality")
        self.assertIn("quality regression 12%", cell["first_failure"])
        self.assertTrue(any("m2-pro" in item for item in result.needed_rerun))
        rows = complete()["rows"]
        rows[0]["status"] = "fail"
        rows[0]["first_failure"] = "later fail"
        rows[0]["rerun"] = "rerun"
        rows.append(None)
        result = qualify({"rows": rows})
        self.assertEqual(result.status, "fail")
        self.assertIn("later fail", result.first_failures[0])

    def test_rerun_exact_no_doubling_and_mixed_keeps_original(self):
        rows = complete()["rows"]
        rows[0]["status"] = "fail"
        rows[0]["first_failure"] = "original fail"
        rows[0]["rerun"] = "retry"
        result = qualify({"rows": rows})
        text = result.needed_rerun[0]
        self.assertTrue(text.startswith("m2-pro/quality: retry on sha256:"), text)
        self.assertEqual(text.count("m2-pro/quality:"), 1)
        self.assertEqual(text.count(" on sha256:"), 1)
        rows = complete()["rows"]
        rows[0]["status"] = "fail"
        rows[0]["first_failure"] = "original fail"
        rows[0]["rerun"] = "retry"
        duplicate = copy.deepcopy(rows[0])
        duplicate["artifact_hash"] = "sha256:" + hashlib.sha256(b"dup-fail").hexdigest()
        rows.append(duplicate)
        result = qualify({"rows": rows})
        self.assertTrue(any("original fail" in row["first_failure"] for row in result.rows))
        self.assertTrue(any("duplicate rows" in row["first_failure"] for row in result.rows))

    def test_cli_overflow_and_deep_json_blocked(self):
        root = Path(__file__).resolve().parents[2]
        script = root / "tools" / "bench" / "qualify.py"
        complete_json = json.dumps(complete())
        overflow_text = complete_json[:-1] + ', "extra": 1e999}'
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            handle.write(overflow_text)
            overflow_path = handle.name
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            handle.write("[" * 1500 + "]" * 1500)
            deep_path = handle.name
        try:
            for path in (overflow_path, deep_path):
                result = subprocess.run([sys.executable, str(script), "--evidence", path],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 2, result.stderr)
                payload = json.loads(result.stdout)
                self.assertFalse(payload["passed"])
                if path == overflow_path:
                    self.assertTrue(any("non-finite number" in item
                                        for item in payload["first_failures"] + payload["needed_rerun"]))
        finally:
            Path(overflow_path).unlink(missing_ok=True)
            Path(deep_path).unlink(missing_ok=True)


class RoundFiveQualifyTests(unittest.TestCase):
    def test_inconclusive_unknown_and_declaration_evidence_preserved(self):
        rows = complete()["rows"]
        rows[0]["status"] = "inconclusive"
        rows[0]["first_failure"] = "CI overlaps zero: needs 20 blocks"
        rows[0]["rerun"] = "run 20 blocks"
        rows[0]["uncertainty"] = ""
        result = qualify({"rows": rows})
        cell = next(row for row in result.rows if row["machine"] == "m2-pro" and row["metric"] == "quality")
        self.assertIn("CI overlaps zero: needs 20 blocks", cell["first_failure"])
        self.assertTrue(any("run 20 blocks" in item for item in result.needed_rerun))
        rows = complete()["rows"]
        bad = {**rows[0], "machine": "m4", "metric": "quality", "status": "fail",
               "first_failure": "unknown machine failure", "rerun": "rerun m4"}
        rows.append(bad)
        result = qualify({"rows": rows})
        self.assertEqual(result.status, "fail")
        self.assertTrue(any(row["machine"] == "m4" and "unknown machine failure" in row["first_failure"]
                            for row in result.rows))
        result = qualify({"machines": ["m2-pro"], "rows": complete()["rows"]})
        self.assertEqual(result.status, "blocked")
        declaration = next(row for row in result.rows if row["machine"] == "declaration"
                           and row["metric"] == "machines")
        self.assertEqual(declaration["status"], "blocked")
        self.assertTrue(any("declare exactly m2-pro and m3-max" in item for item in result.needed_rerun))

    def test_mixed_failed_row_preserves_both_and_cli_overflow(self):
        rows = complete()["rows"]
        target = next(item for item in rows if item["machine"] == "m2-pro" and item["metric"] == "memory")
        target["status"] = "fail"
        target["first_failure"] = "REAL FAIL"
        target["rerun"] = "replay meter trace 7 with 20 blocks"
        weights, manifest, settings, config_id = make_config(weights="weights-c", settings={"profile": "eco"})
        target.update({
            "weights_hash": weights, "manifest_hash": manifest, "settings": settings,
            "configuration_id": config_id,
            "artifact_hash": "sha256:" + hashlib.sha256(b"mixed-fail").hexdigest(),
        })
        result = qualify({"rows": rows})
        cell = next(row for row in result.rows if row["machine"] == "m2-pro" and row["metric"] == "memory")
        self.assertIn("REAL FAIL", cell["first_failure"])
        self.assertIn(config_id, cell["first_failure"])
        original_config = complete()["rows"][0]["configuration_id"]
        self.assertIn(original_config, cell["first_failure"])
        self.assertTrue(any("choose one of" in item and result.rows[0]["configuration_id"] in item
                            for item in result.needed_rerun))
        self.assertTrue(any("original command:" in item for item in result.needed_rerun))
        self.assertTrue(any("replay meter trace 7 with 20 blocks" in item for item in result.needed_rerun))
        mixed_rerun = next(row["rerun"] for row in result.rows
                           if row["machine"] == "m2-pro" and row["metric"] == "memory")
        self.assertNotIn(" on sha256:", mixed_rerun)
        self.assertIn(original_config, mixed_rerun)
        self.assertIn(config_id, mixed_rerun)
        rows = complete()["rows"]
        rows[0]["settings"] = {"x": float("nan")}
        result = qualify({"rows": rows})
        self.assertEqual(result.status, "blocked")
        json.loads(result.to_json())
        root = Path(__file__).resolve().parents[2]
        script = root / "tools" / "bench" / "qualify.py"
        deep_text = json.dumps(complete())
        nested = "[" * 1300 + "0" + "]" * 1300
        deep_text = deep_text.replace(
            '"settings": {"profile": "balanced"}',
            '"settings": {"x": ' + nested + "}", 1,
        )
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            handle.write(deep_text)
            deep_path = handle.name
        try:
            deep = subprocess.run([sys.executable, str(script), "--evidence", deep_path],
                                  capture_output=True, text=True)
            self.assertEqual(deep.returncode, 2, deep.stderr)
            payload = json.loads(deep.stdout)
            self.assertFalse(payload["passed"])
            self.assertTrue(any(
                "cannot be qualified" in item or "cannot read evidence" in item
                for item in payload["needed_rerun"] + payload["first_failures"]
            ))
        finally:
            Path(deep_path).unlink(missing_ok=True)


class RoundSixQualifyTests(unittest.TestCase):
    def test_duplicate_json_keys_blocked(self):
        root = Path(__file__).resolve().parents[2]
        script = root / "tools" / "bench" / "qualify.py"
        rows = complete()["rows"]
        row0 = json.dumps(rows[0])
        duplicated_row = row0[:-1] + ', "status": "pass"}'
        full_duplicate = "[" + duplicated_row + "," + ",".join(json.dumps(row) for row in rows[1:]) + "]"
        for text in (
            '{"rows": [' + duplicated_row + '], "rows": ' + json.dumps(rows) + '}',
            '{"rows": ' + full_duplicate + "}",
        ):
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
                handle.write(text)
                path = handle.name
            try:
                result = subprocess.run([sys.executable, str(script), "--evidence", path],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 2, result.stderr)
                payload = json.loads(result.stdout)
                self.assertFalse(payload["passed"])
                self.assertTrue(any("duplicate JSON key" in item
                                    for item in payload["first_failures"] + payload["needed_rerun"]))
            finally:
                Path(path).unlink(missing_ok=True)

    def test_invalid_field_problem_rerun_and_internal_flag(self):
        rows = complete()["rows"]
        rows[0]["status"] = "inconclusive"
        rows[0]["first_failure"] = "CI overlaps zero"
        rows[0]["rerun"] = "run 20 blocks"
        rows[0]["artifact_hash"] = "TODO"
        result = qualify({"rows": rows})
        text = next(item for item in result.needed_rerun if "m2-pro/quality" in item)
        self.assertIn("fix evidence", text)
        self.assertIn("artifact_hash", text)
        self.assertIn("original rerun: run 20 blocks", text)
        self.assertIn("command run-quality", text)
        rows = complete()["rows"]
        rows[0]["configuration_id"] = "sha256:" + "f" * 64
        result = qualify({"rows": rows})
        text = next(item for item in result.needed_rerun if "m2-pro/quality" in item)
        self.assertNotIn("configuration sha256:", text)
        rows = complete()["rows"]
        rows[0]["_invalid"] = True
        self.assertTrue(qualify({"rows": rows}).passed)


class RoundSevenQualifyTests(unittest.TestCase):
    def test_mixed_configuration_invalid_row_still_reports_mixed(self):
        rows = complete()["rows"]
        target = next(item for item in rows if item["machine"] == "m2-pro" and item["metric"] == "memory")
        weights, manifest, settings, config_id = make_config(weights="weights-d", settings={"profile": "eco"})
        target.update({
            "weights_hash": weights, "manifest_hash": manifest, "settings": settings,
            "configuration_id": config_id,
            "artifact_hash": "sha256:" + hashlib.sha256(b"mixed-invalid").hexdigest(),
            "uncertainty": "",
        })
        result = qualify({"rows": rows})
        cell = next(row for row in result.rows if row["machine"] == "m2-pro" and row["metric"] == "memory")
        self.assertIn("configuration changed between measurements", cell["first_failure"])
        self.assertIn("choose one of", cell["rerun"])

    def test_identity_suffix_and_single_original_rerun(self):
        rows = complete()["rows"]
        rows[0]["first_failure"] = "configuration drift in meter"
        rows[0]["artifact_hash"] = "bad"
        rows[0]["status"] = "fail"
        result = qualify({"rows": rows})
        text = next(item for item in result.needed_rerun if "m2-pro/quality" in item)
        self.assertIn("configuration sha256:", text)
        self.assertEqual(text.count("original rerun"), 0)
        rows = complete()["rows"]
        rows[0]["status"] = "inconclusive"
        rows[0]["first_failure"] = "later"
        rows[0]["rerun"] = "run 20 blocks"
        rows[0]["artifact_hash"] = "TODO"
        result = qualify({"rows": rows})
        text = next(item for item in result.needed_rerun if "m2-pro/quality" in item)
        self.assertEqual(text.count("original rerun: run 20 blocks"), 1)

    def test_main_recursion_guard_in_process(self):
        import io
        import contextlib
        import unittest.mock as mock
        import qualify as qualify_module
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            json.dump(complete(), handle)
            path = handle.name
        try:
            output = io.StringIO()
            with mock.patch.object(qualify_module, "qualify", side_effect=RecursionError("deep")):
                with contextlib.redirect_stdout(output):
                    code = qualify_module.main(["--evidence", path])
            self.assertEqual(code, 2)
            payload = json.loads(output.getvalue())
            self.assertFalse(payload["passed"])
            self.assertTrue(any("cannot be qualified" in item for item in payload["first_failures"]))
        finally:
            Path(path).unlink(missing_ok=True)


class RoundEightQualifyTests(unittest.TestCase):
    def test_missing_key_bad_identity_does_not_fail_other_rows(self):
        rows = complete()["rows"]
        del rows[0]["uncertainty"]
        rows[0]["configuration_id"] = "typo"
        result = qualify({"rows": rows})
        self.assertEqual(result.status, "blocked")
        cell = next(row for row in result.rows if row["machine"] == "m2-pro" and row["metric"] == "quality")
        self.assertEqual(cell["status"], "blocked")
        other = next(row for row in result.rows if row["machine"] == "m2-pro" and row["metric"] == "latency")
        self.assertEqual(other["status"], "pass")

    def test_pass_failure_missing_rerun_is_fail_and_single_rerun(self):
        rows = complete()["rows"]
        rows[0]["first_failure"] = "contradiction"
        rows[0].pop("rerun")
        result = qualify({"rows": rows})
        self.assertEqual(result.status, "fail")
        rows = complete()["rows"]
        rows[0]["status"] = "fail"
        rows[0]["first_failure"] = "bad"
        rows[0]["rerun"] = "run 20 blocks"
        rows[0].pop("uncertainty")
        result = qualify({"rows": rows})
        text = next(item for item in result.needed_rerun if "m2-pro/quality" in item)
        self.assertEqual(text.count("original rerun: run 20 blocks"), 1)
        self.assertIn("command run-quality", text)

    def test_duplicate_invalid_rows_reported_and_hash_format(self):
        rows = complete()["rows"]
        duplicate = copy.deepcopy(rows[0])
        duplicate["artifact_hash"] = "sha256:" + hashlib.sha256(b"dup-invalid").hexdigest()
        rows[0]["uncertainty"] = ""
        duplicate["uncertainty"] = ""
        rows.append(duplicate)
        result = qualify({"rows": rows})
        self.assertEqual(result.status, "fail")
        duplicate_cells = [row for row in result.rows if row["machine"] == "m2-pro" and row["metric"] == "quality"]
        self.assertEqual(len(duplicate_cells), 2)
        self.assertTrue(all(row["status"] == "fail" for row in duplicate_cells))
        self.assertTrue(all("duplicate rows" in row["first_failure"] for row in duplicate_cells))
        rows = complete()["rows"]
        rows[0]["status"] = "fail"
        rows[0]["first_failure"] = ["NLL regressed"]
        result = qualify({"rows": rows})
        self.assertEqual(result.status, "fail")
        self.assertTrue(any("first_failure must be a string" in row["first_failure"]
                            for row in result.rows))
        rows = complete()["rows"]
        rows[0]["rerun"] = {"bad": 1}
        self.assertEqual(qualify({"rows": rows}).status, "blocked")
        rows = complete()["rows"]
        rows[0]["uncertainty"] = "  "
        self.assertEqual(qualify({"rows": rows}).status, "blocked")
        rows = complete()["rows"]
        rows[0]["first_failure"] = "   "
        self.assertEqual(qualify({"rows": rows}).status, "pass")
        for key in ("weights_hash", "manifest_hash"):
            rows = complete()["rows"]
            rows[0][key] = "bad"
            rows[0]["configuration_id"] = config_digest(
                rows[0]["weights_hash"] if key != "weights_hash" else "sha256:" + "a" * 64,
                rows[0]["manifest_hash"] if key != "manifest_hash" else "sha256:" + "b" * 64,
                rows[0]["settings"],
            )
            result = qualify({"rows": rows})
            self.assertEqual(result.status, "blocked")
            self.assertTrue(any("must be sha256" in row["first_failure"] for row in result.rows))

    def test_reused_hash_with_invalid_identity_valid_row_and_unknown_uncertainty(self):
        rows = complete()["rows"]
        shared = "sha256:" + hashlib.sha256(b"reused-with-invalid").hexdigest()
        rows[0]["artifact_hash"] = shared
        memory_row = next(item for item in rows if item["machine"] == "m3-max" and item["metric"] == "memory")
        memory_row["artifact_hash"] = shared
        memory_row["uncertainty"] = ""
        result = qualify({"rows": rows})
        self.assertEqual(result.status, "blocked")
        self.assertTrue(any("artifact_hash reused" in row["first_failure"] for row in result.rows))
        rows = complete()["rows"]
        rows[0]["machine"] = "m4"
        rows[0]["uncertainty"] = "±0.01"
        rows[0]["command"] = "run m4 quality"
        rows[0]["rerun"] = "rerun m4 quality"
        result = qualify({"rows": rows})
        cell = next(row for row in result.rows if row["machine"] == "m4")
        self.assertEqual(cell["uncertainty"], "±0.01")
        self.assertTrue(any("using command run m4 quality" in item and "m4/quality" in item
                            for item in result.needed_rerun))
        self.assertTrue(any("original rerun: rerun m4 quality" in item
                            for item in result.needed_rerun))
        for missing_key in ("weights_hash", "manifest_hash", "settings"):
            rows = complete()["rows"]
            del rows[0][missing_key]
            result = qualify({"rows": rows})
            text = " ".join(row["first_failure"] for row in result.rows)
            self.assertEqual(text.count(f"missing {missing_key}"), 1)

    def test_required_field_rules(self):
        for key in ("command", "limitations", "first_failure", "rerun"):
            rows = complete()["rows"]
            del rows[0][key]
            result = qualify({"rows": rows})
            self.assertEqual(result.status, "blocked", key)
            self.assertIn(f"missing {key}", result.first_failures[0])
        for key in ("command", "limitations"):
            rows = complete()["rows"]
            rows[0][key] = ""
            self.assertEqual(qualify({"rows": rows}).status, "blocked")
        rows = complete()["rows"]
        rows[0]["status"] = "mystery"
        rows[0]["first_failure"] = "not a real status"
        result = qualify({"rows": rows})
        self.assertEqual(result.status, "blocked")
        self.assertTrue(any("invalid status" in row["first_failure"] for row in result.rows))
        for status_name in ("fail", "blocked", "inconclusive"):
            rows = complete()["rows"]
            rows[0]["status"] = status_name
            rows[0]["first_failure"] = ""
            result = qualify({"rows": rows})
            expected = "fail" if status_name == "fail" else "blocked"
            self.assertEqual(result.status, expected, status_name)
            self.assertIn("requires a nonempty first_failure", result.first_failures[0])

    def test_nan_settings_and_key_order_digest(self):
        rows = complete()["rows"]
        base = rows[0]
        settings = {"x": float("nan")}
        digest_input = json.dumps(
            [base["weights_hash"], base["manifest_hash"], settings], sort_keys=True,
        )
        config_id = "sha256:" + hashlib.sha256(digest_input.encode()).hexdigest()
        for item in rows:
            item["settings"] = settings
            item["configuration_id"] = config_id
        self.assertEqual(qualify({"rows": rows}).status, "blocked")
        weights, manifest, _, _ = make_config()
        settings_a = {"a": 1, "b": 2}
        settings_b = {"b": 2, "a": 1}
        config_id = config_digest(weights, manifest, settings_a)
        rows = complete((weights, manifest, settings_a, config_id))["rows"]
        for item in rows:
            item["settings"] = settings_b
        self.assertTrue(qualify({"rows": rows}).passed)

    def test_empty_or_nonobject_settings_block_with_matching_digest(self):
        for settings in ({}, [], ["balanced"], "balanced"):
            rows = complete()["rows"]
            base = rows[0]
            digest_input = json.dumps(
                [base["weights_hash"], base["manifest_hash"], settings],
                sort_keys=True, allow_nan=False,
            )
            config_id = "sha256:" + hashlib.sha256(digest_input.encode()).hexdigest()
            for item in rows:
                item["settings"] = settings
                item["configuration_id"] = config_id
            self.assertEqual(qualify({"rows": rows}).status, "blocked", settings)


class RoundTenQualifyTests(unittest.TestCase):
    def test_null_identity_fields_block(self):
        for key in ("configuration_id", "weights_hash", "manifest_hash", "settings"):
            rows = complete()["rows"]
            rows[0][key] = None
            result = qualify({"rows": rows})
            self.assertEqual(result.status, "blocked", key)
            self.assertFalse(result.passed, key)
        rows = complete()["rows"]
        for item in rows:
            item["configuration_id"] = None
            item["weights_hash"] = None
            item["manifest_hash"] = None
            item["settings"] = None
        result = qualify({"rows": rows})
        self.assertFalse(result.passed)
        rows = complete()["rows"]
        target = next(item for item in rows if item["machine"] == "m2-pro" and item["metric"] == "memory")
        weights, manifest, settings, _ = make_config(weights="weights-null", settings={"profile": "eco"})
        target.update({
            "configuration_id": None, "weights_hash": weights, "manifest_hash": manifest,
            "settings": settings, "artifact_hash": "sha256:" + hashlib.sha256(b"null-energy").hexdigest(),
        })
        result = qualify({"rows": rows})
        self.assertFalse(result.passed)

    def test_original_failure_for_bad_or_missing_status(self):
        for status in ("failed", "FAIL", None, "missing"):
            rows = complete()["rows"]
            if status == "missing":
                rows[0].pop("status")
            else:
                rows[0]["status"] = status
            rows[0]["first_failure"] = "NLL regressed 12%"
            result = qualify({"rows": rows})
            self.assertFalse(result.passed)
            self.assertTrue(any("NLL regressed 12%" in row["first_failure"] for row in result.rows), status)

    def test_exact_messages_and_unknown_cell_fields(self):
        rows = complete()["rows"]
        rows[0]["status"] = "fail"
        rows[0]["first_failure"] = ["NLL regressed 2%"]
        result = qualify({"rows": rows})
        self.assertTrue(any("got ['NLL regressed 2%']" in row["first_failure"] for row in result.rows))
        rows = complete()["rows"]
        rows[0]["machine"] = "m4"
        rows[0]["uncertainty"] = "±0.01"
        rows[0]["command"] = "run m4 quality"
        rows[0]["artifact_hash"] = "sha256:" + hashlib.sha256(b"m4").hexdigest()
        rows[0]["limitations"] = "m4 limitations"
        result = qualify({"rows": rows})
        cell = next(row for row in result.rows if row["machine"] == "m4")
        self.assertEqual(cell["uncertainty"], "±0.01")
        self.assertEqual(cell["artifact_hash"], "sha256:" + hashlib.sha256(b"m4").hexdigest())
        self.assertEqual(cell["command"], "run m4 quality")
        self.assertEqual(cell["limitations"], "m4 limitations")
        rerun = next(item for item in result.needed_rerun if "m4/quality" in item)
        self.assertIn("on configuration sha256:", rerun)
        rows = complete()["rows"]
        rows[0]["machine"] = "m4"
        rows[0]["configuration_id"] = "sha256:" + "a" * 64
        result = qualify({"rows": rows})
        rerun = next(item for item in result.needed_rerun if "m4/quality" in item)
        self.assertNotIn("on configuration", rerun)
        rows = complete()["rows"]
        del rows[0]["settings"]
        rows[0]["configuration_id"] = "sha256:" + "a" * 64
        result = qualify({"rows": rows})
        self.assertEqual(result.status, "blocked")
        cell = next(row for row in result.rows if row["machine"] == "m2-pro" and row["metric"] == "quality")
        self.assertEqual(cell["status"], "blocked")
        self.assertIn("command run-quality", cell["rerun"])
        self.assertNotIn("configuration sha256:", cell["rerun"])


class RoundTwelveQualifyTests(unittest.TestCase):
    def test_missing_row_lists_mixed_candidate_configurations(self):
        rows = complete()["rows"]
        target = next(item for item in rows if item["machine"] == "m2-pro" and item["metric"] == "latency")
        weights, manifest, settings, config_id = make_config(weights="weights-e", settings={"profile": "eco"})
        target.update({
            "weights_hash": weights, "manifest_hash": manifest, "settings": settings,
            "configuration_id": config_id,
            "artifact_hash": "sha256:" + hashlib.sha256(b"mixed-missing").hexdigest(),
        })
        original_config = complete()["rows"][0]["configuration_id"]
        rows = [item for item in rows if not (item["machine"] == "m2-pro" and item["metric"] == "memory")]
        result = qualify({"rows": rows})
        self.assertFalse(result.passed)
        rerun = next(item for item in result.needed_rerun if "m2-pro/memory" in item)
        self.assertIn("on one of", rerun)
        self.assertIn(original_config, rerun)
        self.assertIn(config_id, rerun)



class BlockedFirstFailureTests(unittest.TestCase):
    def test_bad_machines_declaration_has_first_failure(self):
        result = qualify({"machines": ["m2-pro"], "rows": complete()["rows"]})
        self.assertEqual(result.status, "blocked")
        self.assertEqual(result.first_failures[0], "evidence machines must be exactly the two target Macs")

    def test_malformed_and_unknown_rows_have_first_failures(self):
        rows = complete()["rows"]
        rows.append(None)
        result = qualify({"rows": rows})
        self.assertEqual(result.status, "blocked")
        self.assertEqual(result.first_failures[0], "row 16: malformed row")
        rows = complete()["rows"]
        rows.append({**complete()["rows"][0], "machine": "m4", "metric": "quality"})
        result = qualify({"rows": rows})
        self.assertEqual(result.status, "blocked")
        self.assertIn("unknown machine 'm4'", result.first_failures[0])



class ProducerGuidanceTests(unittest.TestCase):
    FRAGMENTS = {
        "quality": ("tools/quality/run.py --manifest <ready-manifest.json> --reference <ref> --candidate <candidate>", "no reference/candidate evidence producer", "fixture manifest is blocked"),
        "latency": ("tools/bench/measure.py", "incremental streaming", "phase timing", "Breeze currently implements Qwen4"),
        "throughput": ("tools/bench/measure.py", "usage-based output rate", "server timings", "Breeze currently implements Qwen4"),
        "memory": ("tools/bench/memory.py", "process-tree RSS/VSZ/swap", "page faults unavailable via ps on macOS"),
        "coexistence": ("BREEZE_IDLE_RECLAIM", "full 1800 s", "build-alone control missing", "no per-build duration capture", "median build time cannot be evaluated", "tools/bench/coexist.py --scenario <scenario> --command <command> --duration-seconds 1800"),
        "agent": ("tools/agent/replay.py --transcript <fixture> --endpoint <url>", "cannot drive a real multi-turn tool-calling agent"),
        "controlled_ollama": ("tools/bench/measure.py", "paired compare row builder", "Ollama token-ID capture missing", "live Ollama Muse Glimmer 1.5 is installed", "serve rejects tools"),
        "controlled_llama_cpp": ("tools/bench/measure.py", "paired compare row builder", "llama.cpp token-ID capture missing", "live llama.cpp Muse Glimmer 1.5 runs", "serve rejects tools"),
    }

    def test_missing_rows_include_metric_producer_fragments(self):
        result = qualify({"rows": []})
        for metric, fragment in self.FRAGMENTS.items():
            matching = [item for item in result.needed_rerun if f"/{metric}:" in item]
            self.assertEqual(len(matching), 2, metric)
            for fragment in self.FRAGMENTS[metric]:
                self.assertTrue(all(fragment in item for item in matching), (metric, fragment))

    def test_cli_blocked_verdict_producer_fragments(self):
        root = Path(__file__).resolve().parents[2]
        script = root / "tools" / "bench" / "qualify.py"
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            handle.write("{bad")
            path = handle.name
        try:
            result = subprocess.run([sys.executable, str(script), "--evidence", path],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            payload = json.loads(result.stdout)
            for metric, fragment in self.FRAGMENTS.items():
                matching = [item for item in payload["needed_rerun"] if f"/{metric}:" in item]
                self.assertEqual(len(matching), 2, metric)
                for fragment in self.FRAGMENTS[metric]:
                    self.assertTrue(all(fragment in item for item in matching), (metric, fragment))
        finally:
            Path(path).unlink(missing_ok=True)



class EnergyDiagnosticTests(unittest.TestCase):
    def test_missing_energy_rows_do_not_block(self):
        result = qualify({"rows": complete()["rows"]})
        self.assertTrue(result.passed, result.reason)
        self.assertEqual(result.status, "pass")
        self.assertEqual(len(result.rows), len(MACHINES) * len(REQUIRED_METRICS))
        self.assertFalse(any(row["metric"] == "energy" for row in result.rows))

    def test_supplied_energy_rows_are_diagnostic_and_never_gate(self):
        rows = complete()["rows"]
        energy = row("m2-pro", "energy", "fail")
        energy["first_failure"] = "energy diagnostic failure"
        energy["rerun"] = "rerun energy"
        rows.append(energy)
        result = qualify({"rows": rows})
        self.assertTrue(result.passed, result.reason)
        self.assertEqual(result.status, "pass")
        cell = next(item for item in result.rows if item["metric"] == "energy")
        self.assertTrue(cell["diagnostic"])
        self.assertEqual(cell["status"], "fail")
        self.assertIn("(diagnostic)", result.matrix)
        self.assertTrue(any("(diagnostic)" in line for line in result.matrix.splitlines() if "| energy |" in line))
        self.assertEqual(result.needed_rerun, [])
        self.assertEqual(result.first_failures, [])


if __name__ == "__main__":
    unittest.main()
