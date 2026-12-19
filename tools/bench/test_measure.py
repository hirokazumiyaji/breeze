import hashlib
import json
import os
import socket
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import measure
import qualify


def digest(label: str) -> str:
    return "sha256:" + hashlib.sha256(label.encode()).hexdigest()


class Handler(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        payload = json.loads(body)
        Handler.seen.append(payload)
        diagnostics = payload.get("breeze_diagnostics")
        lines = [
            'data: {"choices":[{"index":0,"delta":{"content":"hel"},"finish_reason":null}]}',
            'data: {"choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":null}]}',
            'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":2,"total_tokens":4}}',
        ]
        if diagnostics:
            lines.append('data: {"breeze_diagnostics":{"prompt_ids":[1,2],"output_ids":[3,4],"prefill_ns":110,"ttft_ns":220,"decode_ns":330,"total_ns":550}}')
        lines.append("data: [DONE]")
        body = ("\n\n".join(lines) + "\n\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


class MeasureTests(unittest.TestCase):
    def setUp(self):
        Handler.seen = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.endpoint = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def config(self):
        settings = {"profile": "BalancedFast", "model": "Muse-Glimmer-1.5-30B"}
        weights = digest("weights")
        manifest = digest("manifest")
        return weights, manifest, settings

    def test_measure_breeze_and_build_rows(self):
        report = measure.measure(
            self.endpoint, "breeze", "muse", [{"role": "user", "content": "hi"}],
            8, repetitions=2, warmups=1, timeout=5, pid=os.getpid(),
            memory_interval=0.05, machine="m3-max", workload="short",
        )
        self.assertEqual(report["format"], "breeze-measure-v1")
        self.assertEqual(report["summary"]["completed"], 2)
        self.assertEqual(report["summary"]["failed"], 0)
        self.assertTrue(report["summary"]["token_ids_available"])
        self.assertEqual(report["summary"]["prompt_ids"], [1, 2])
        self.assertEqual(report["summary"]["output_ids"], [3, 4])
        self.assertIsNotNone(report["summary"]["ttft_p50_ns"])
        self.assertIsNotNone(report["summary"]["phase_median_ns"]["prefill_ns"])
        self.assertGreater(report["memory"]["peak_rss_bytes"], 0)
        self.assertTrue(all(item.get("breeze_diagnostics") for item in Handler.seen))
        weights, manifest, settings = self.config()
        rows = measure.build_qualification_rows(
            report, weights, manifest, settings,
            "python3 tools/bench/measure.py --endpoint test",
        )
        self.assertEqual([row["metric"] for row in rows], ["latency", "throughput", "memory"])
        self.assertTrue(all(row["status"] == "pass" for row in rows))
        self.assertEqual(len({row["configuration_id"] for row in rows}), 1)
        for row in rows:
            problems, _severity, identity_valid = qualify._validate_row(row)
            self.assertEqual(problems, [])
            self.assertTrue(identity_valid)
            self.assertEqual(row["configuration_id"], qualify.config_digest(weights, manifest, settings))

    def test_failed_measurement_rows_are_fail_with_rerun(self):
        report = measure.measure(
            "http://127.0.0.1:1", "breeze", "muse",
            [{"role": "user", "content": "hi"}], 8, repetitions=1, timeout=0.5,
            machine="m3-max", workload="short",
        )
        self.assertEqual(report["summary"]["completed"], 0)
        weights, manifest, settings = self.config()
        rows = measure.build_qualification_rows(
            report, weights, manifest, settings, "run measurement",
        )
        for row in rows:
            problems, _severity, _identity = qualify._validate_row(row)
            self.assertEqual(problems, [])
        latency = next(row for row in rows if row["metric"] == "latency")
        throughput = next(row for row in rows if row["metric"] == "throughput")
        memory = next(row for row in rows if row["metric"] == "memory")
        self.assertEqual(latency["status"], "fail")
        self.assertIn("measurement runs failed", latency["first_failure"])
        self.assertEqual(latency["rerun"], "run measurement")
        self.assertEqual(throughput["status"], "fail")
        self.assertEqual(memory["status"], "blocked")
        self.assertIn("RSS", memory["first_failure"])

    def test_missing_token_ids_block_timed_rows_but_not_memory(self):
        report = measure.measure(
            self.endpoint, "ollama", "muse", [{"role": "user", "content": "hi"}],
            8, repetitions=1, timeout=5, pid=os.getpid(), memory_interval=0.05,
        )
        self.assertFalse(report["summary"]["token_ids_available"])
        weights, manifest, settings = self.config()
        rows = measure.build_qualification_rows(report, weights, manifest, settings, "run")
        latency = next(row for row in rows if row["metric"] == "latency")
        throughput = next(row for row in rows if row["metric"] == "throughput")
        memory = next(row for row in rows if row["metric"] == "memory")
        self.assertEqual(latency["status"], "blocked")
        self.assertIn("token IDs unavailable", latency["first_failure"])
        self.assertEqual(throughput["status"], "blocked")
        self.assertEqual(memory["status"], "pass")
        self.assertTrue(all(payload["stream_options"] == {"include_usage": True}
                            for payload in Handler.seen))

    def test_percentile_and_bad_artifact(self):
        self.assertEqual(measure.percentile([], 0.95), None)
        self.assertEqual(measure.percentile([10], 0.5), 10)
        self.assertEqual(measure.percentile([0, 10], 0.5), 5)
        report = measure.measure(self.endpoint, "breeze", "muse",
                                 [{"role": "user", "content": "hi"}], 8, repetitions=1,
                                 timeout=5, machine="m3-max", workload="short")
        weights, manifest, settings = self.config()
        with self.assertRaises(ValueError):
            measure.build_qualification_rows(report, weights, manifest, settings, "run",
                                             artifact_hash="bad")
        with self.assertRaises(ValueError):
            measure.build_qualification_rows(report, weights, manifest, {}, "run")


if __name__ == "__main__":
    unittest.main()
