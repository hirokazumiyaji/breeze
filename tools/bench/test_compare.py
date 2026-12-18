import copy
import json
import socket
import socketserver
import threading
import time
import unittest

from adapters import (
    ENGINES, MACHINES, WORKLOADS, build_engine_request, engine_schedule, normalize_rows,
)
from client import parse_endpoint, stream_chat
from compare import COMPETITORS, _aggregate_rows, compare


MANIFEST = {
    "manifest_hash": "mh",
    "weights_hash": "wh",
    "machines": list(MACHINES),
    "competitors": list(COMPETITORS),
    "workloads": list(WORKLOADS),
    "planned_blocks": list(range(20)),
    "planned_repetitions": 1,
    "workload_sizes": {
        "short": {"prompt_ids": 3, "output_ids": 4},
        "repository": {"prompt_ids": 3, "output_ids": 4},
        "reused": {"prompt_ids": 3, "output_ids": 4},
        "agent": {"prompt_ids": 3, "output_ids": 4},
    },
}


def row(engine, machine="m2-pro", workload="short", block=0, **overrides):
    data = {
        "machine": machine,
        "workload": workload,
        "block": block,
        "engine": engine,
        "repetition": 0,
        "report": "controlled",
        "status": "ok",
        "manifest_hash": "mh",
        "weights_hash": "wh",
        "prompt_ids": [1, 2, 3],
        "output_ids": [4, 5, 6, 7],
        "elapsed_ns": 1_000_000_000 if engine != "breeze" else 950_000_000,
        "ttft_samples_ns": ([10_000_000] if engine != "breeze" else [5_000_000]) * 30,
        "joules": 20.0 if engine != "breeze" else 10.0,
        "meter_uncertainty_j": 0.5,
        "warm_cache": False,
        "cache_state": "cold",
        "quality_pass": True,
        "quality_score": 1.0,
        "meter_trace_id": f"{engine}-{machine}-{workload}-{block}-{overrides.get('report', 'controlled')}",
        "jobs": 30,
        "start_ns": 0,
        "end_ns": 30_000_000_000,
    }
    data.update(overrides)
    return data


def full_rows(blocks=20):
    rows = []
    for machine in MACHINES:
        for workload in WORKLOADS:
            for block in range(blocks):
                rows.append(row("breeze", machine, workload, block))
                for competitor in ("ollama", "llama.cpp"):
                    rows.append(row(competitor, machine, workload, block))
    return rows


class CompareTests(unittest.TestCase):
    def test_missing_opponent_is_blocked(self):
        missing = {"manifest": MANIFEST, "blocks": [row("breeze")]}
        result = compare(missing, MANIFEST)
        self.assertEqual(result.status, "blocked")
        self.assertIn("missing", result.reason)

    def test_statistically_clear_win_passes_all_rows(self):
        result = compare(full_rows(), MANIFEST)
        self.assertEqual(result.status, "pass", result.reason)
        self.assertEqual(len(result.rows), 16)
        self.assertTrue(all(item.status == "pass" for item in result.rows.values()))
        self.assertEqual(result.reports["controlled"]["status"], "pass")
        self.assertEqual(result.reports["controlled"]["raw_rows_preserved"], 480)

    def test_changed_weights_fail(self):
        rows = full_rows()
        rows[0]["weights_hash"] = "other"
        self.assertEqual(compare(rows, MANIFEST).status, "fail")

    def test_unequal_work_fails(self):
        rows = full_rows()
        rows[0]["prompt_ids"] = [1, 2]
        self.assertEqual(compare(rows, MANIFEST).status, "fail")

    def test_duplicate_keys_fail(self):
        rows = full_rows()
        rows.append(copy.deepcopy(rows[0]))
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")
        self.assertIn("duplicate", result.reason)

    def test_tie_is_not_a_pass(self):
        rows = full_rows()
        for item in rows:
            item["elapsed_ns"] = 1_000_000_000
            item["joules"] = 20.0
            item["ttft_samples_ns"] = [10_000_000] * 30
        result = compare(rows, MANIFEST)
        self.assertNotEqual(result.status, "pass")
        self.assertTrue(all(item.status != "pass" for item in result.rows.values()))

    def test_uncertainty_larger_than_saving_is_inconclusive(self):
        rows = full_rows()
        for item in rows:
            item["meter_uncertainty_j"] = 30000.0
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "inconclusive")
        self.assertTrue(any("uncertainty" in item.reason for item in result.rows.values()))

    def test_warm_cache_mismatch_fails(self):
        rows = full_rows()
        rows[0]["warm_cache"] = True
        self.assertEqual(compare(rows, MANIFEST).status, "fail")

    def test_latency_win_with_quality_loss_cannot_pass(self):
        rows = full_rows()
        rows[0]["quality_score"] = 0.5
        self.assertEqual(compare(rows, MANIFEST).status, "fail")

    def test_latency_win_with_energy_loss_cannot_pass(self):
        rows = full_rows()
        for item in rows:
            if item["engine"] == "breeze":
                item["joules"] = 30.0
        self.assertEqual(compare(rows, MANIFEST).status, "fail")

    def test_raw_failure_is_preserved_and_fails(self):
        rows = full_rows()
        rows[1]["status"] = "oom"
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")
        self.assertTrue(any("raw failure" in item.reason for item in result.rows.values()))

    def test_missing_fields_block_instead_of_passing(self):
        rows = full_rows()
        for item in rows:
            del item["joules"]
        self.assertEqual(compare(rows, MANIFEST).status, "blocked")

    def test_nan_and_missing_metrics_do_not_pass(self):
        rows = full_rows()
        rows[0]["joules"] = float("nan")
        result = compare(rows, MANIFEST)
        self.assertNotEqual(result.status, "pass")

    def test_minimum_blocks_required(self):
        manifest = dict(MANIFEST)
        manifest["planned_blocks"] = [0, 1, 2]
        result = compare(full_rows(blocks=3), manifest)
        self.assertEqual(result.status, "inconclusive")

    def test_required_manifests_and_authority(self):
        weak = dict(MANIFEST)
        weak["competitors"] = ["breeze", "ollama"]
        self.assertEqual(compare(full_rows(), weak).status, "blocked")
        rows = full_rows()
        embedded = dict(MANIFEST)
        embedded["weights_hash"] = "other"
        result = compare({"manifest": embedded, "blocks": rows}, MANIFEST)
        self.assertEqual(result.status, "fail")

    def test_repetitions_are_all_aggregated(self):
        manifest = dict(MANIFEST); manifest["planned_repetitions"] = 2
        rows = full_rows(blocks=20)
        extra = []
        for item in rows:
            slow = copy.deepcopy(item)
            slow["repetition"] = 1
            if slow["engine"] == "breeze":
                slow["elapsed_ns"] = 1_000_000_000
                slow["ttft_samples_ns"] = [10_000_000] * 30
                slow["joules"] = 100000.0
            slow["meter_trace_id"] = f"rep1-{item['engine']}-{item['machine']}-{item['workload']}-{item['block']}"
            extra.append(slow)
        result = compare(rows + extra, manifest)
        self.assertEqual(result.status, "fail", result.reason)

    def test_operational_report_is_separate(self):
        rows = full_rows()
        for item in rows:
            item["report"] = "operational"
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "blocked")
        self.assertIn("controlled", result.reason)
        operational = []
        for item in full_rows():
            copy_item = {**item, "report": "operational"}
            copy_item["meter_trace_id"] = f"op-{item['engine']}-{item['machine']}-{item['workload']}-{item['block']}"
            if item["engine"] == "breeze":
                copy_item["weights_hash"] = "operational-weights"
                copy_item["output_ids"] = [9, 8, 7, 6]
            operational.append(copy_item)
        combined = full_rows() + operational
        result = compare(combined, MANIFEST)
        self.assertEqual(result.status, "pass", result.reason)
        self.assertIn("operational", result.reports)

    def test_adapter_normalization_and_schedule(self):
        rows = normalize_rows(full_rows(), MANIFEST)
        changed = full_rows()
        changed[0]["weights_hash"] = "bad"
        with self.assertRaises(ValueError):
            normalize_rows(changed, MANIFEST)
        bad_ids = full_rows()
        bad_ids[0]["output_ids"] = [-1]
        with self.assertRaises(ValueError):
            normalize_rows(bad_ids, MANIFEST)
        schedule = engine_schedule(list(range(20)), seed=17)
        self.assertEqual(schedule, engine_schedule(list(range(20)), seed=17))
        orders = {}
        for block, engine in schedule:
            orders.setdefault(block, []).append(engine)
        self.assertEqual(len(orders), 20)
        self.assertTrue(all(sorted(order) == sorted(ENGINES) for order in orders.values()))
        distinct = {tuple(order) for order in orders.values()}
        self.assertGreater(len(distinct), 1)
        messages = [{"role": "user", "content": "frozen"}]
        request = build_engine_request("ollama", "m", messages, 4)
        self.assertEqual(request["stream"], True)
        self.assertEqual(request["messages"], messages)
        self.assertEqual(request["max_tokens"], 4)
        self.assertEqual(request["temperature"], 0)
        self.assertEqual(request["stream_options"], {"include_usage": True})
        self.assertEqual(request["reasoning_effort"], "none")
        llama = build_engine_request("llama.cpp", "m", messages, 4, workload="agent", turn=2)
        self.assertEqual(llama["stream_options"], {"include_usage": True})
        self.assertEqual(llama["chat_template_kwargs"], {"enable_thinking": False})
        self.assertTrue(llama["cache_prompt"])
        reuse = build_engine_request("llama.cpp", "m", messages, 4, workload="short")
        self.assertFalse(reuse["cache_prompt"])
        breeze = build_engine_request("breeze", "m", messages, 4)
        self.assertNotIn("stream_options", breeze)
        self.assertNotIn("reasoning_effort", breeze)
        self.assertNotIn("cache_prompt", breeze)
        for engine in ("breeze", "ollama", "llama.cpp"):
            for workload in WORKLOADS:
                for turn in (1, 2):
                    payload = build_engine_request(engine, "m", messages, 4, workload=workload, turn=turn)
                    if engine == "breeze":
                        self.assertNotIn("cache_prompt", payload)
                        self.assertNotIn("reasoning_effort", payload)
                        self.assertNotIn("chat_template_kwargs", payload)
                    elif engine == "ollama":
                        self.assertEqual(payload["reasoning_effort"], "none")
                        self.assertNotIn("cache_prompt", payload)
                    else:
                        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
                        self.assertEqual(payload["cache_prompt"], workload in ("reused", "agent") and turn > 1)
        with self.assertRaises(ValueError):
            build_engine_request("other", "m", messages, 4)


class ClientTests(unittest.TestCase):
    def test_delayed_chunked_sse_and_uds(self):
        import tempfile
        import os

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                self.rfile.readline()
                length = 0
                while True:
                    line = self.rfile.readline()
                    if line in (b"\r\n", b""):
                        break
                    if line.lower().startswith(b"content-length:"):
                        length = int(line.split(b":", 1)[1])
                self.rfile.read(length)
                self.wfile.write(
                    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n"
                    b"Content-Type: text/event-stream\r\n\r\n"
                )
                self.wfile.flush()
                chunks = [
                    b'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}\n\n',
                    b'data: {"choices":[{"index":0,"delta":{"content":"h"},"finish_reason":null}]}\n\n',
                    b'data: {"choices":[{"index":0,"delta":{"content":"i"},"finish_reason":null}]}\n\n',
                    b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}\n\n',
                    b"data: [DONE]\n\n",
                ]
                for index, chunk in enumerate(chunks):
                    if index in (1, 2):
                        time.sleep(0.2)
                    self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")

        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            timing = stream_chat(
                f"http://127.0.0.1:{server.server_address[1]}",
                {"stream": True, "model": "m", "messages": []},
            )
            self.assertIsNone(timing.error)
            self.assertTrue(timing.done)
            self.assertEqual(timing.content, "hi")
            self.assertEqual(timing.finish_reason, "stop")
            self.assertEqual(timing.usage["total_tokens"], 3)
            self.assertEqual(timing.content, "hi")
            self.assertIsNotNone(timing.ttft_ns)
            self.assertGreaterEqual(timing.ttft_ns, 150_000_000)
            self.assertGreaterEqual(timing.elapsed_ns - timing.ttft_ns, 150_000_000)
        finally:
            server.shutdown()
            server.server_close()

        path = os.path.join(tempfile.gettempdir(), f"bz-client-{os.getpid()}.sock")
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass

        class UnixServer(socketserver.UnixStreamServer):
            pass

        unix_server = UnixServer(path, Handler)
        unix_server.daemon_threads = True
        thread = threading.Thread(target=unix_server.serve_forever, daemon=True)
        thread.start()
        try:
            timing = stream_chat(f"unix://{path}", {"stream": True, "model": "m", "messages": []})
            self.assertIsNone(timing.error)
            self.assertTrue(timing.done)
            self.assertEqual(timing.content, "hi")
        finally:
            unix_server.shutdown()
            unix_server.server_close()
            os.unlink(path)

    def test_truncation_and_refused_connection_are_errors(self):
        timing = stream_chat("http://127.0.0.1:1", {"stream": True, "model": "m", "messages": []})
        self.assertIsNotNone(timing.error)
        self.assertFalse(timing.done)

        class Truncated(socketserver.StreamRequestHandler):
            def handle(self):
                self.rfile.readline()
                length = 0
                while True:
                    line = self.rfile.readline()
                    if line in (b"\r\n", b""):
                        break
                    if line.lower().startswith(b"content-length:"):
                        length = int(line.split(b":", 1)[1])
                self.rfile.read(length)
                self.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Length: 55\r\n\r\n")
                self.wfile.write(b'data: {"choices":[{"index":0,"delta":{"content":"x"}}]}\n\n')

        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Truncated)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            timing = stream_chat(
                f"http://127.0.0.1:{server.server_address[1]}",
                {"stream": True, "model": "m", "messages": []},
            )
            self.assertIsNotNone(timing.error)
            self.assertFalse(timing.done)
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(parse_endpoint("unix:///tmp/x"), ("unix", "/tmp/x"))
        self.assertEqual(parse_endpoint("http://[::1]:8080"), ("tcp", "[::1]:8080"))




class AdditionalCompareTests(unittest.TestCase):
    def test_unknown_label_and_bad_breeze_row_fail(self):
        rows = full_rows()
        rows[0]["machine"] = "m2"
        self.assertEqual(compare(rows, MANIFEST).status, "fail")
        rows = full_rows()
        rows[0]["status"] = "oom"
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")
        self.assertEqual(len([row for row in result.reports["controlled"]["rows"]
                              if row["competitor"] == "ollama"
                              and row["workload"] == "short"
                              and row["machine"] == "m2-pro"]), 1)

    def test_missing_fields_status_quality_blocks_or_fails(self):
        rows = full_rows()
        rows[0]["status"] = "failed"
        self.assertEqual(compare(rows, MANIFEST).status, "fail")
        rows = full_rows()
        for item in rows:
            if item["engine"] == "ollama" and item["machine"] == "m2-pro" and item["workload"] == "short":
                item["quality_score"] = 0.9
        self.assertEqual(compare(rows, MANIFEST).status, "blocked")

    def test_workload_size_and_jobs_mismatch_fail(self):
        rows = full_rows()
        rows[0]["prompt_ids"] = [1, 2]
        self.assertEqual(compare(rows, MANIFEST).status, "fail")
        rows = full_rows()
        rows[0]["jobs"] = 31
        rows[0]["ttft_samples_ns"] = [5_000_000] * 31
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")
        self.assertTrue(any("unequal job counts" in row["reason"]
                            for row in result.reports["controlled"]["rows"]))

    def test_meter_samples_and_energy_alias(self):
        manifest = dict(MANIFEST)
        rows = full_rows()
        rows[0]["energy_joules"] = rows[0].pop("joules")
        rows[1]["energy_joules"] = rows[1].pop("joules")
        self.assertEqual(compare(rows, manifest).status, "pass")
        rows = full_rows()
        samples = [(index * 100_000_000, 10.0) for index in range(120)]
        start = 0
        end = 11_900_000_000
        for index, item in enumerate(rows[:2]):
            item.pop("joules")
            item["meter_samples"] = samples
            item["start_ns"] = start
            item["end_ns"] = end
            item["jobs"] = 1
        # short of the 30s minimum -> fails
        result = compare(rows, manifest)
        self.assertEqual(result.status, "fail")
        long_samples = [(index * 300_000_000, 10.0) for index in range(120)]
        start = 0
        end = 35_700_000_000
        for item in rows[:2]:
            item["meter_samples"] = long_samples
            item["start_ns"] = start
            item["end_ns"] = end
        rows = [item for item in rows if item["machine"] == "m2-pro" and item["workload"] == "short"]
        # only a partial cell; comparison must still not pass
        self.assertNotEqual(compare(rows, manifest).status, "pass")

    def test_nan_and_bad_ttft_and_empty_rows(self):
        rows = full_rows()
        rows[0]["ttft_samples_ns"] = [rows[0]["elapsed_ns"]] * 30
        rows[0]["ttft_samples_ns"][0] += 1
        self.assertNotEqual(compare(rows, MANIFEST).status, "pass")
        self.assertEqual(compare([None], MANIFEST).status, "blocked")
        self.assertEqual(compare({"blocks": None}, MANIFEST).status, "blocked")


class FinalCompareTests(unittest.TestCase):
    def test_cache_per_repetition_and_aliases(self):
        manifest = dict(MANIFEST); manifest["planned_repetitions"] = 2
        rows = full_rows()
        extra = []
        for item in rows:
            warm = copy.deepcopy(item)
            warm["repetition"] = 1
            warm["warm_cache"] = True
            warm["cache_state"] = "warm"
            warm["meter_trace_id"] = f"warm-{item['engine']}-{item['machine']}-{item['workload']}-{item['block']}"
            extra.append(warm)
        self.assertEqual(compare(rows + extra, manifest).status, "pass")
        aliased = full_rows()
        for item in aliased:
            if item["machine"] == "m2-pro":
                item["machine"] = "M2 Pro 32 GiB (EcoStream)"
            if item["workload"] == "short":
                item["workload"] = "short_turn"
        self.assertEqual(compare(aliased, MANIFEST).status, "pass")

    def test_p95_ttft_guard_and_equal_length_ids(self):
        rows = full_rows()
        for item in rows:
            if item["engine"] == "breeze" and item["block"] >= 18:
                item["elapsed_ns"] = 1_000_000_000
                item["ttft_samples_ns"] = [80_000_000] * 30
        self.assertEqual(compare(rows, MANIFEST).status, "fail")
        rows = full_rows()
        rows[0]["prompt_ids"] = [9, 8, 7]
        self.assertEqual(compare(rows, MANIFEST).status, "fail")

    def test_valid_meter_samples_can_pass(self):
        manifest = dict(MANIFEST)
        rows = full_rows()
        for item in rows[:2]:
            samples = []
            start = 0
            for index in range(301):
                samples.append((start + index * 100_000_000, 10.0))
            item["start_ns"] = start
            item["end_ns"] = start + 30_000_000_000
            item["meter_samples"] = samples
            item.pop("joules")
        # full cell required for pass; just assert this valid row form is accepted
        normalized, error = _aggregate_rows(rows[:2], manifest, "controlled", True,
                                            "m2-pro", "ollama", "short")
        self.assertIsNone(error)
        self.assertEqual(len(normalized), 2)

    def test_attempts_exclusions_and_failed_row(self):
        rows = full_rows()
        failed = rows[1]
        failed["status"] = "oom"
        for row_item in rows[:3]:
            row_item["excluded"] = True
            row_item["exclusion_reason"] = "oom under test in block 0"
        for index, engine in enumerate(("breeze", "ollama", "llama.cpp"), start=1):
            rerun = dict(rows[0])
            rerun.pop("exclusion_reason")
            rerun["status"] = "ok"
            rerun.pop("excluded")
            rerun["engine"] = engine
            rerun["attempt"] = 1
            rerun["meter_trace_id"] = f"rerun-{engine}-{index}"
            rows.append(rerun)
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "pass", result.reason)
        self.assertEqual(len(result.reports["controlled"]["excluded"]), 3)

    def test_quality_zero_loss_and_null_joules(self):
        rows = full_rows()
        for item in rows:
            if item["engine"] == "breeze" and item["machine"] == "m2-pro" and item["workload"] == "short":
                item["quality_score"] = 0.0
                item["quality_pass"] = False
        self.assertEqual(compare(rows, MANIFEST).status, "fail")
        rows = full_rows()
        rows[0]["joules"] = None
        self.assertEqual(compare(rows, MANIFEST).status, "blocked")

    def test_malformed_inputs_return_verdicts(self):
        self.assertEqual(compare(None, MANIFEST).status, "blocked")
        self.assertEqual(compare([{"report": []}], MANIFEST).status, "fail")



class GuardTests(unittest.TestCase):
    def test_exclusion_reason_and_rerun_required(self):
        rows = full_rows()
        rows[1]["excluded"] = True
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")
        self.assertIn("exclusion", result.reason)
        rows = full_rows()
        rows[0:3] = [{**item, "excluded": True, "exclusion_reason": "oom"} for item in rows[0:3]]
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")

    def test_dense_window_and_int_metrics(self):
        rows = full_rows()
        rows[0]["end_ns"] = 60_000_000_000
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")
        rows = full_rows()
        rows[0]["elapsed_ns"] = 1e15
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "inconclusive")

    def test_sub_10hz_in_window_rejected(self):
        rows = full_rows()
        rows[0]["meter_samples"] = [(i * 150_000_000, 10.0) for i in range(201)]
        rows[0].pop("joules")
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")

    def test_trace_reuse_and_duplicate_energy(self):
        rows = full_rows()
        rows[1]["meter_trace_id"] = rows[0]["meter_trace_id"]
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")
        rows = full_rows()
        rows[0]["meter_samples"] = [(i * 100_000_000, 10.0) for i in range(301)]
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")

    def test_superseded_attempt_not_excluded_fails(self):
        rows = full_rows()
        rerun = dict(rows[1])
        rerun["attempt"] = 1
        rerun["meter_trace_id"] = "superseded-rerun"
        rows.append(rerun)
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")
        self.assertIn("superseded", result.reason)

    def test_rerun_reusing_meter_trace_fails(self):
        rows = full_rows()
        for index, row_item in enumerate(rows[:3]):
            row_item["excluded"] = True
            row_item["exclusion_reason"] = "retry"
        originals = {row_item["engine"]: row_item for row_item in rows[:3]}
        for engine in ("breeze", "ollama", "llama.cpp"):
            rerun = dict(originals[engine])
            rerun.pop("exclusion_reason")
            rerun.pop("excluded")
            rerun["attempt"] = 1
            rows.append(rerun)
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")
        self.assertIn("trace", result.reason)

    def test_p95_guard_skipped_for_agent(self):
        rows = full_rows()
        for item in rows:
            if item["engine"] == "breeze" and item["workload"] == "agent" and item["block"] >= 18:
                item["ttft_samples_ns"] = [90_000_000] * 30
        self.assertEqual(compare(rows, MANIFEST).status, "pass")


class PlannedBlockTests(unittest.TestCase):
    def test_planned_block_missing_or_changed_fails(self):
        rows = full_rows()
        rows = [item for item in rows if not (item["machine"] == "m2-pro" and item["workload"] == "short" and item["block"] == 5)]
        self.assertEqual(compare(rows, MANIFEST).status, "fail")
        manifest = dict(MANIFEST)
        manifest["planned_blocks"] = [0, 1]
        self.assertEqual(compare(full_rows(blocks=20), manifest).status, "fail")


class MoreGuardTests(unittest.TestCase):
    def test_single_repetition_rerun_rejected(self):
        manifest = dict(MANIFEST); manifest["planned_repetitions"] = 2
        rows = full_rows()
        extra = []
        for item in rows:
            warm = copy.deepcopy(item)
            warm["repetition"] = 1
            warm["meter_trace_id"] = f"rep1-{item['engine']}-{item['machine']}-{item['workload']}-{item['block']}"
            extra.append(warm)
        rows += extra
        # exclude repetition 0 only for block 0 all engines and rerun only rep0
        for row_item in rows:
            if row_item["block"] == 0 and row_item["repetition"] == 0 and row_item["machine"] == "m2-pro" and row_item["workload"] == "short":
                row_item["excluded"] = True
                row_item["exclusion_reason"] = "noise"
        for engine in ("breeze", "ollama", "llama.cpp"):
            source = next(item for item in rows if item["block"] == 0 and item["repetition"] == 0 and item["engine"] == engine and item["machine"] == "m2-pro" and item["workload"] == "short")
            rerun = dict(source)
            rerun.pop("excluded"); rerun.pop("exclusion_reason")
            rerun["attempt"] = 1
            rerun["meter_trace_id"] = f"rep0-rerun-{engine}"
            rows.append(rerun)
        result = compare(rows, manifest)
        self.assertEqual(result.status, "fail")

    def test_ttft_length_and_planned_blocks_required(self):
        rows = full_rows()
        rows[0]["ttft_samples_ns"] = rows[0]["ttft_samples_ns"][:-1]
        self.assertEqual(compare(rows, MANIFEST).status, "fail")
        manifest = dict(MANIFEST); manifest.pop("planned_blocks")
        self.assertEqual(compare(full_rows(), manifest).status, "blocked")

    def test_excluded_needs_later_attempt_and_full_engine_set(self):
        rows = full_rows()
        for row_item in rows[:3]:
            row_item["excluded"] = True
            row_item["exclusion_reason"] = "retry"
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")
        self.assertIn("no later active attempt", result.reason)
        rows = full_rows()
        rows[0]["excluded"] = True
        rows[0]["exclusion_reason"] = "retry"
        rerun = dict(rows[0]); rerun.pop("excluded"); rerun.pop("exclusion_reason")
        rerun["attempt"] = 1; rerun["meter_trace_id"] = "single-rerun"
        rows.append(rerun)
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")
        self.assertIn("one attempt across the full block", result.reason)

    def test_unequal_repetition_counts_fail(self):
        manifest = dict(MANIFEST); manifest["planned_repetitions"] = 2
        rows = full_rows()
        extra = []
        for item in rows:
            if item["engine"] != "ollama":
                second = copy.deepcopy(item)
                second["repetition"] = 1
                second["meter_trace_id"] = f"rep1-{item['engine']}-{item['machine']}-{item['workload']}-{item['block']}"
                extra.append(second)
        result = compare(rows + extra, manifest)
        self.assertEqual(result.status, "fail")
        self.assertTrue(any("repetition" in row["reason"].lower()
                            for row in result.reports["controlled"]["rows"]))

    def test_p95_uses_individual_request_samples(self):
        rows = full_rows()
        for item in rows:
            if item["engine"] == "breeze" and item["machine"] == "m2-pro" and item["workload"] == "short" and item["block"] == 0:
                item["ttft_samples_ns"] = [5_000_000] * 28 + [40_000_000] * 2
        # one row's individual p95 is still below baseline p95 in this mixture; add across all blocks for one cell
        for item in rows:
            if item["engine"] == "breeze" and item["machine"] == "m2-pro" and item["workload"] == "short":
                item["ttft_samples_ns"] = [5_000_000] * 28 + [40_000_000] * 2
        self.assertEqual(compare(rows, MANIFEST).status, "fail")



class FinalGuardTests(unittest.TestCase):
    def test_attempt_gap_and_missing_attempt_zero(self):
        rows = full_rows()
        for row_item in rows[:3]:
            row_item["attempt"] = 1
            row_item["meter_trace_id"] = f"gap-{row_item['engine']}"
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")
        self.assertIn("contiguous", result.reason)

    def test_overflow_and_manifest_string_types(self):
        rows = full_rows()
        rows[0]["joules"] = 1.7e308
        rows[1]["joules"] = 1.7e308
        self.assertNotEqual(compare(rows, MANIFEST).status, "pass")
        manifest = dict(MANIFEST)
        manifest["machines"] = [["m2-pro"], "m3-max"]
        self.assertEqual(compare(full_rows(), manifest).status, "blocked")

    def test_rerun_trace_reuse_per_engine_fails(self):
        rows = full_rows()
        originals = {row_item["engine"]: row_item for row_item in rows[:3]}
        for row_item in rows[:3]:
            row_item["excluded"] = True
            row_item["exclusion_reason"] = "retry"
        for engine in ("breeze", "ollama", "llama.cpp"):
            rerun = dict(originals[engine])
            rerun.pop("exclusion_reason")
            rerun.pop("excluded")
            rerun["attempt"] = 1
            rows.append(rerun)
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")
        self.assertIn("trace", result.reason)



class RoundNineGuardTests(unittest.TestCase):
    def test_missing_repetition_and_trace_repetition_reuse(self):
        manifest = dict(MANIFEST); manifest["planned_repetitions"] = 2
        result = compare(full_rows(), manifest)
        self.assertEqual(result.status, "fail")
        manifest = dict(MANIFEST)
        rows = full_rows()
        rows[1]["meter_trace_id"] = rows[0]["meter_trace_id"]
        self.assertEqual(compare(rows, manifest).status, "fail")

    def test_block_minimum_and_workload_size_and_energy_jobs(self):
        manifest = dict(MANIFEST); manifest["planned_blocks"] = [0]
        rows = full_rows(blocks=1)
        rows[0]["start_ns"] = 0; rows[0]["end_ns"] = 10_000_000_000
        self.assertNotEqual(compare(rows, manifest).status, "pass")
        rows = full_rows()
        for row in rows:
            row["prompt_ids"] = [1, 2]
        self.assertNotEqual(compare(rows, MANIFEST).status, "pass")
        rows = full_rows()
        for row in rows:
            if row["engine"] == "breeze":
                row["meter_samples"] = [(i * 100_000_000, 10.0) for i in range(301)]
                row.pop("joules")
        # mixed manifests
        rows[0]["manifest_hash"] = "other"
        self.assertEqual(compare(rows, MANIFEST).status, "fail")



class RoundTenTests(unittest.TestCase):
    def test_fixture_manifest_is_valid_and_empty_blocks_blocked(self):
        import json
        with open("fixtures/bench/blocks.json", encoding="utf-8") as handle:
            data = json.load(handle)
        result = compare(data, data["manifest"])
        self.assertEqual(result.status, "blocked")
        self.assertNotIn("manifest", result.reason)

    def test_declared_extra_target_rejected(self):
        manifest = dict(MANIFEST)
        manifest["machines"] = list(MACHINES) + ["m4-max"]
        manifest["competitors"] = list(COMPETITORS) + ["mlx"]
        manifest["workloads"] = list(WORKLOADS) + ["extra"]
        self.assertEqual(compare(full_rows(), manifest).status, "blocked")

    def test_raw_failure_before_missing_fields(self):
        rows = full_rows()
        rows[0]["status"] = "oom"
        rows[0]["output_ids"] = None
        rows[0]["elapsed_ns"] = None
        rows[0]["ttft_samples_ns"] = None
        rows[0]["joules"] = None
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")
        self.assertTrue(any("oom" in row["reason"] for row in result.reports["controlled"]["rows"]))

    def test_trace_repetition_reuse_and_attempt_gap(self):
        manifest = dict(MANIFEST); manifest["planned_repetitions"] = 2
        rows = full_rows()
        extra = []
        for item in rows:
            second = copy.deepcopy(item)
            second["repetition"] = 1
            second["meter_trace_id"] = f"r1-{item['engine']}-{item['machine']}-{item['workload']}-{item['block']}"
            extra.append(second)
        rows += extra
        # same engine/block different repetition reuses trace
        for item in rows:
            if item["engine"] == "breeze" and item["machine"] == "m2-pro" and item["workload"] == "short" and item["block"] == 0 and item["repetition"] == 1:
                item["meter_trace_id"] = next(x["meter_trace_id"] for x in rows if x["engine"] == "breeze" and x["machine"] == "m2-pro" and x["workload"] == "short" and x["block"] == 0 and x["repetition"] == 0)
        result = compare(rows, manifest)
        self.assertEqual(result.status, "fail")
        self.assertIn("trace", result.reason)
        rows = full_rows()
        for item in rows[:3]:
            item["excluded"] = True; item["exclusion_reason"] = "retry"
        for engine in ("breeze", "ollama", "llama.cpp"):
            source = next(item for item in rows[:3] if item["engine"] == engine)
            rerun = dict(source); rerun.pop("excluded"); rerun.pop("exclusion_reason")
            rerun["attempt"] = 2; rerun["meter_trace_id"] = f"gap-{engine}"
            rows.append(rerun)
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")
        self.assertIn("contiguous", result.reason)

    def test_meter_joules_divided_by_jobs_and_short_span(self):
        from adapters import normalize_row
        row = full_rows()[0]
        row["meter_samples"] = [(i * 100_000_000, 10.0) for i in range(301)]
        row.pop("joules")
        normalized = normalize_row(row, MANIFEST, "controlled", True)
        self.assertAlmostEqual(normalized["joules"], 10.0, places=6)
        self.assertAlmostEqual(normalized["meter_uncertainty_j"], 0.5 / 30, places=6)
        rows = full_rows()
        for item in rows:
            if item["machine"] == "m2-pro" and item["workload"] == "short" and item["block"] == 0:
                item["end_ns"] = 10_000_000_000
                item["jobs"] = 10
                item["ttft_samples_ns"] = item["ttft_samples_ns"][:10]
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")
        self.assertTrue(any("30 seconds" in row["reason"] for row in result.reports["controlled"]["rows"]))

    def test_noisy_interval_inconclusive(self):
        rows = full_rows()
        for item in rows:
            item["end_ns"] = 31_500_000_000
            if item["engine"] == "breeze" and item["block"] % 5 >= 3:
                item["elapsed_ns"] = 1_020_000_000
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "inconclusive", result.reason)
        self.assertTrue(any("tie or uncertainty" in row["reason"]
                            for row in result.reports["controlled"]["rows"]))



class RoundElevenTests(unittest.TestCase):
    def test_supplied_joules_uncertainty_divided_by_jobs(self):
        from adapters import normalize_row
        row = full_rows()[0]
        row["jobs"] = 30
        row["joules"] = 19.0
        row["meter_uncertainty_j"] = 6.0
        row["ttft_samples_ns"] = [5_000_000] * 30
        normalized = normalize_row(row, MANIFEST, "controlled", True)
        self.assertAlmostEqual(normalized["joules"], 19.0 / 30, places=6)
        self.assertAlmostEqual(normalized["meter_uncertainty_j"], 6.0 / 30, places=6)

    def test_trace_across_blocks_rejected(self):
        rows = full_rows()
        first = next(item for item in rows if item["engine"] == "breeze" and item["machine"] == "m2-pro" and item["workload"] == "short" and item["block"] == 0)
        second = next(item for item in rows if item["engine"] == "breeze" and item["machine"] == "m2-pro" and item["workload"] == "short" and item["block"] == 1)
        second["meter_trace_id"] = first["meter_trace_id"]
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")
        self.assertIn("trace", result.reason)

    def test_window_exceeded_ids_cache_and_report_guards(self):
        rows = full_rows()
        for item in rows:
            if item["engine"] == "ollama" and item["machine"] == "m2-pro" and item["workload"] == "short" and item["block"] == 0:
                item["elapsed_ns"] = 1_500_000_000
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")
        self.assertTrue(any("window" in row["reason"] for row in result.reports["controlled"]["rows"]))
        rows = full_rows(); rows[0]["output_ids"] = [9, 8, 7, 6]
        self.assertEqual(compare(rows, MANIFEST).status, "fail")
        rows = full_rows(); rows[1]["cache_state"] = "warm"
        self.assertEqual(compare(rows, MANIFEST).status, "fail")
        rows = full_rows(); rows[0]["meter_trace_id"] = ""
        self.assertEqual(compare(rows, MANIFEST).status, "blocked")
        rows = full_rows(); rows[0]["report"] = "typo"
        self.assertEqual(compare(rows, MANIFEST).status, "fail")

    def test_nonfinite_saving_guard(self):
        rows = full_rows()
        for item in rows:
            item["jobs"] = 1
            item["elapsed_ns"] = 29_000_000_000 if item["engine"] == "breeze" else 30_000_000_000
            item["ttft_samples_ns"] = [1_000_000]
            item["meter_uncertainty_j"] = 1.0
            item["joules"] = 1.7e308 if item["engine"] != "breeze" else 1.0e300
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "inconclusive")
        self.assertTrue(any("uncertainty" in row["reason"] for row in result.reports["controlled"]["rows"]))



class RoundTwelveTests(unittest.TestCase):
    def test_null_status_is_missing(self):
        rows = full_rows()
        rows[0]["status"] = None
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "blocked")
        self.assertTrue(any("status" in row["reason"] for row in result.reports["controlled"]["rows"]))

    def test_reused_context_and_agent_job_aliases(self):
        rows = full_rows()
        for item in rows:
            if item["workload"] == "reused":
                item["workload"] = "reused_context"
            if item["workload"] == "agent":
                item["workload"] = "agent_job"
        self.assertEqual(compare(rows, MANIFEST).status, "pass")

    def test_ipv6_connection_parses_real_path(self):
        from client import _connection
        connection = _connection("http://[::1]:8080", None)
        self.assertEqual(connection.host, "::1")
        self.assertEqual(connection.port, 8080)



class RoundThirteenTests(unittest.TestCase):
    def test_tail_ttft_above_elapsed_is_accepted_when_sum_fits(self):
        rows = full_rows()
        rows[0]["ttft_samples_ns"] = [5_000_000] * 29 + [1_200_000_000]
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "pass", result.reason)

    def test_ttft_sum_guard_rejects_on_agent_row(self):
        rows = full_rows()
        target = next(item for item in rows if item["engine"] == "breeze" and item["workload"] == "agent" and item["machine"] == "m2-pro" and item["block"] == 0)
        elapsed = target["elapsed_ns"]
        target["ttft_samples_ns"] = [elapsed] * 29 + [elapsed + 1]
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "inconclusive")
        self.assertTrue(any("sum of ttft samples" in row["reason"]
                            for row in result.reports["controlled"]["rows"]))



class RoundFourteenTests(unittest.TestCase):
    def test_energy_interval_noise_returns_inconclusive(self):
        rows = full_rows()
        for item in rows:
            if item["engine"] == "breeze" and item["block"] % 5 >= 3:
                item["joules"] = 21.0
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "inconclusive")
        self.assertTrue(any("tie or uncertainty" in row["reason"]
                            for row in result.reports["controlled"]["rows"]))

    def test_quality_pass_false_alone(self):
        rows = full_rows()
        for item in rows:
            if item["machine"] == "m2-pro" and item["workload"] == "short" and item["engine"] == "breeze":
                item["quality_pass"] = False
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")
        rows = full_rows()
        for item in rows:
            if item["machine"] == "m2-pro" and item["workload"] == "short" and item["engine"] == "ollama":
                item["quality_pass"] = False
        self.assertEqual(compare(rows, MANIFEST).status, "blocked")

    def test_constants_and_minimum_blocks(self):
        import compare as compare_module
        self.assertEqual(compare_module.MIN_BLOCKS, 20)
        self.assertEqual(compare_module.RESAMPLES, 10000)
        self.assertEqual(compare_module.SEED, 17)
        manifest = dict(MANIFEST); manifest["planned_blocks"] = list(range(19))
        self.assertEqual(compare(full_rows(blocks=19), manifest).status, "inconclusive")

    def test_meter_gap_and_empty_trace(self):
        from adapters import normalize_row
        rows = full_rows()
        row = rows[0]
        samples = [(i * 100_000_000, 10.0) for i in range(301)]
        del samples[150:152]
        row["meter_samples"] = samples
        row.pop("joules")
        with self.assertRaises(ValueError) as context:
            normalize_row(row, MANIFEST, "controlled", True)
        self.assertIn("gap exceeds", str(context.exception))
        self.assertEqual(compare(rows, MANIFEST).status, "fail")
        clean = full_rows()[0]
        clean["meter_samples"] = [(i * 100_000_000, 10.0) for i in range(301)]
        clean.pop("joules")
        clean["meter_trace_id"] = ""
        with self.assertRaises(ValueError):
            normalize_row(clean, MANIFEST, "controlled", True)



class ClientExtraTests(unittest.TestCase):
    def _serve(self, body: bytes, content_type="application/json", chunked=False):
        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                self.rfile.readline()
                length = 0
                while True:
                    line = self.rfile.readline()
                    if line in (b"\r\n", b""):
                        break
                    if line.lower().startswith(b"content-length:"):
                        length = int(line.split(b":", 1)[1])
                self.rfile.read(length)
                if chunked:
                    self.wfile.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: text/event-stream\r\n\r\n")
                    self.wfile.write(f"{len(body):x}\r\n".encode() + body + b"\r\n0\r\n\r\n")
                else:
                    self.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Type: " + content_type.encode() + b"\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
                self.wfile.flush()

        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server

    def test_nonstream_error_and_sse_tool_only(self):
        server = self._serve(b'{"error":{"message":"oom"}}')
        try:
            timing = stream_chat(f"http://127.0.0.1:{server.server_address[1]}", {"stream": False})
            self.assertIsNotNone(timing.error)
            self.assertIn("oom", timing.error)
            self.assertFalse(timing.done)
        finally:
            server.shutdown(); server.server_close()
        event = b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"read","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}\n\ndata: [DONE]\n\n'
        server = self._serve(event, chunked=True)
        try:
            timing = stream_chat(f"http://127.0.0.1:{server.server_address[1]}", {"stream": True})
            self.assertIsNone(timing.error)
            self.assertTrue(timing.done)
            self.assertEqual(len(timing.tool_calls), 1)
            self.assertIsNotNone(timing.ttft_ns)
        finally:
            server.shutdown(); server.server_close()
        malformed = b'data: {"error":{"message":"oom"}}\n\ndata: {bad\n\ndata: [DONE]\n\n'
        server = self._serve(malformed, chunked=True)
        try:
            timing = stream_chat(f"http://127.0.0.1:{server.server_address[1]}", {"stream": True})
            self.assertIn("oom", timing.error or "")
            self.assertTrue(timing.done)
        finally:
            server.shutdown(); server.server_close()
        class FailHandler(socketserver.StreamRequestHandler):
            def handle(self):
                self.rfile.readline()
                length = 0
                while True:
                    line = self.rfile.readline()
                    if line in (b"\r\n", b""):
                        break
                    if line.lower().startswith(b"content-length:"):
                        length = int(line.split(b":", 1)[1])
                self.rfile.read(length)
                self.wfile.write(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 8\r\n\r\npressure")
                self.wfile.flush()
        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), FailHandler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            timing = stream_chat(f"http://127.0.0.1:{server.server_address[1]}", {"stream": True})
            self.assertIn("503", timing.error or "")
            self.assertIn("pressure", timing.error or "")
        finally:
            server.shutdown(); server.server_close()
        class AbortHandler(socketserver.StreamRequestHandler):
            def handle(self):
                self.rfile.readline()
                length = 0
                while True:
                    line = self.rfile.readline()
                    if line in (b"\r\n", b""):
                        break
                    if line.lower().startswith(b"content-length:"):
                        length = int(line.split(b":", 1)[1])
                self.rfile.read(length)
                payload = b'data: {"error":{"message":"oom"}}\n\n'
                self.wfile.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: text/event-stream\r\n\r\n")
                self.wfile.write(f"{len(payload):x}\r\n".encode() + payload + b"\r\n5\r\ndata:")
                self.wfile.flush()
                self.connection.close()
        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), AbortHandler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            timing = stream_chat(f"http://127.0.0.1:{server.server_address[1]}", {"stream": True})
            self.assertIn("oom", timing.error or "")
        finally:
            server.shutdown(); server.server_close()



class RoundSixteenTests(unittest.TestCase):
    def test_operational_status_and_output_size_and_negative_uncertainty(self):
        controlled = full_rows()
        operational = []
        for item in full_rows():
            copy_item = {**item, "report": "operational"}
            copy_item["meter_trace_id"] = f"op2-{item['engine']}-{item['machine']}-{item['workload']}-{item['block']}"
            if item["engine"] == "breeze":
                copy_item["joules"] = 30.0
            operational.append(copy_item)
        result = compare(controlled + operational, MANIFEST)
        self.assertEqual(result.status, "fail")
        rows = full_rows()
        for item in rows:
            item["output_ids"] = [7, 8, 7]
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")
        self.assertTrue(any("workload token sizes" in row["reason"]
                            for row in result.reports["controlled"]["rows"]))
        rows = full_rows()
        rows[0]["meter_uncertainty_j"] = -1.0
        self.assertEqual(compare(rows, MANIFEST).status, "inconclusive")

    def test_second_sse_error_and_malformed_alone(self):
        from client import stream_chat
        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                self.rfile.readline()
                length = 0
                while True:
                    line = self.rfile.readline()
                    if line in (b"\r\n", b""):
                        break
                    if line.lower().startswith(b"content-length:"):
                        length = int(line.split(b":", 1)[1])
                self.rfile.read(length)
                payload = b'data: {"error":{"message":"first"}}\n\ndata: {"error":{"message":"second"}}\n\ndata: [DONE]\n\n'
                self.wfile.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: text/event-stream\r\n\r\n")
                self.wfile.write(f"{len(payload):x}\r\n".encode() + payload + b"\r\n0\r\n\r\n")
                self.wfile.flush()
        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            timing = stream_chat(f"http://127.0.0.1:{server.server_address[1]}", {"stream": True})
            self.assertIn("first", timing.error or "")
            self.assertNotIn("second", timing.error or "")
        finally:
            server.shutdown(); server.server_close()
        class BadHandler(socketserver.StreamRequestHandler):
            def handle(self):
                self.rfile.readline()
                length = 0
                while True:
                    line = self.rfile.readline()
                    if line in (b"\r\n", b""):
                        break
                    if line.lower().startswith(b"content-length:"):
                        length = int(line.split(b":", 1)[1])
                self.rfile.read(length)
                payload = b"data: {bad\n\ndata: [DONE]\n\n"
                self.wfile.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: text/event-stream\r\n\r\n")
                self.wfile.write(f"{len(payload):x}\r\n".encode() + payload + b"\r\n0\r\n\r\n")
                self.wfile.flush()
        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), BadHandler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            timing = stream_chat(f"http://127.0.0.1:{server.server_address[1]}", {"stream": True})
            self.assertIn("invalid SSE JSON", timing.error or "")
        finally:
            server.shutdown(); server.server_close()



class RoundSeventeenTests(unittest.TestCase):
    def test_acceptance_missing_ollama_full_rows_blocked(self):
        rows = [item for item in full_rows() if item["engine"] != "ollama"]
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "blocked")
        for (machine, competitor, workload), row in result.rows.items():
            if competitor == "ollama":
                self.assertEqual(row.status, "blocked")
                self.assertIn("missing paired engine", row.reason)
            else:
                self.assertEqual(row.status, "pass", (machine, competitor, workload, row.reason))

    def test_competitor_uncertainty_counts(self):
        rows = full_rows()
        for item in rows:
            if item["engine"] != "breeze":
                item["meter_uncertainty_j"] = 30000.0
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "inconclusive")

    def test_successful_nonstream_response(self):
        from client import stream_chat
        body = b'{"choices":[{"index":0,"message":{"role":"assistant","content":"hello","tool_calls":[{"id":"c1","type":"function","function":{"name":"read","arguments":"{}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}'
        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                self.rfile.readline()
                length = 0
                while True:
                    line = self.rfile.readline()
                    if line in (b"\r\n", b""):
                        break
                    if line.lower().startswith(b"content-length:"):
                        length = int(line.split(b":", 1)[1])
                self.rfile.read(length)
                self.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
                self.wfile.flush()
        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            timing = stream_chat(f"http://127.0.0.1:{server.server_address[1]}", {"stream": False})
            self.assertIsNone(timing.error)
            self.assertTrue(timing.done)
            self.assertEqual(timing.content, "hello")
            self.assertEqual(len(timing.tool_calls), 1)
            self.assertEqual(timing.finish_reason, "tool_calls")
            self.assertEqual(timing.usage["total_tokens"], 3)
        finally:
            server.shutdown(); server.server_close()

    def test_truncated_non_200_preserves_status(self):
        from client import stream_chat
        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                self.rfile.readline()
                length = 0
                while True:
                    line = self.rfile.readline()
                    if line in (b"\r\n", b""):
                        break
                    if line.lower().startswith(b"content-length:"):
                        length = int(line.split(b":", 1)[1])
                self.rfile.read(length)
                self.wfile.write(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 100\r\n\r\npressure")
                self.wfile.flush()
        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            timing = stream_chat(f"http://127.0.0.1:{server.server_address[1]}", {"stream": False})
            self.assertIn("503", timing.error or "")
        finally:
            server.shutdown(); server.server_close()



class RoundEighteenTests(unittest.TestCase):
    def test_fragmented_tool_call_merges_by_index(self):
        from client import stream_chat
        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                self.rfile.readline()
                length = 0
                while True:
                    line = self.rfile.readline()
                    if line in (b"\r\n", b""):
                        break
                    if line.lower().startswith(b"content-length:"):
                        length = int(line.split(b":", 1)[1])
                self.rfile.read(length)
                import json as json_module
                first = json_module.dumps({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"a"'}}]}, "finish_reason": None}]})
                second = json_module.dumps({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": ":1}"}}]}, "finish_reason": "tool_calls"}]})
                payload = (f"data: {first}\n\ndata: {second}\n\ndata: [DONE]\n\n").encode()
                self.wfile.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: text/event-stream\r\n\r\n")
                self.wfile.write(f"{len(payload):x}\r\n".encode() + payload + b"\r\n0\r\n\r\n")
                self.wfile.flush()
        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            timing = stream_chat(f"http://127.0.0.1:{server.server_address[1]}", {"stream": True})
            self.assertIsNone(timing.error)
            self.assertEqual(len(timing.tool_calls), 1)
            self.assertEqual(timing.tool_calls[0]["function"]["name"], "read")
            self.assertEqual(timing.tool_calls[0]["function"]["arguments"], '{"a":1}')
        finally:
            server.shutdown(); server.server_close()

    def test_breeze_uncertainty_and_fail_outranks_inconclusive(self):
        rows = full_rows()
        for item in rows:
            if item["engine"] == "breeze":
                item["meter_uncertainty_j"] = 30000.0
        self.assertEqual(compare(rows, MANIFEST).status, "inconclusive")
        rows = full_rows()
        for item in rows:
            if item["machine"] == "m2-pro" and item["workload"] == "repository":
                item["meter_uncertainty_j"] = 30000.0
            if item["engine"] == "breeze" and item["machine"] == "m2-pro" and item["workload"] == "short":
                item["quality_score"] = 0.0
                item["quality_pass"] = False
        self.assertEqual(compare(rows, MANIFEST).status, "fail")



class RoundNineteenTests(unittest.TestCase):
    def test_operational_weights_change_between_blocks_fails(self):
        rows = full_rows()
        for item in rows:
            item["report"] = "operational"
            item["meter_trace_id"] = f"op3-{item['engine']}-{item['machine']}-{item['workload']}-{item['block']}"
            if item["engine"] == "breeze" and item["block"] >= 10:
                item["weights_hash"] = "weights-b"
        controlled = full_rows()
        result = compare(controlled + rows, MANIFEST)
        self.assertEqual(result.status, "fail")
        self.assertIn("weights", result.reason)

    def test_two_tool_ids_same_index_stay_separate(self):
        from client import stream_chat
        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                self.rfile.readline()
                length = 0
                while True:
                    line = self.rfile.readline()
                    if line in (b"\r\n", b""):
                        break
                    if line.lower().startswith(b"content-length:"):
                        length = int(line.split(b":", 1)[1])
                self.rfile.read(length)
                import json as json_module
                event = json_module.dumps({"choices": [{"index": 0, "delta": {"tool_calls": [
                    {"index": 0, "id": "a", "type": "function", "function": {"name": "read", "arguments": "{}"}},
                    {"index": 0, "id": "b", "type": "function", "function": {"name": "edit", "arguments": "{}"}}
                ]}, "finish_reason": "tool_calls"}]})
                payload = f"data: {event}\n\ndata: [DONE]\n\n".encode()
                self.wfile.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: text/event-stream\r\n\r\n")
                self.wfile.write(f"{len(payload):x}\r\n".encode() + payload + b"\r\n0\r\n\r\n")
                self.wfile.flush()
        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            timing = stream_chat(f"http://127.0.0.1:{server.server_address[1]}", {"stream": True})
            self.assertEqual(len(timing.tool_calls), 2)
            self.assertEqual([call["id"] for call in timing.tool_calls], ["a", "b"])
        finally:
            server.shutdown(); server.server_close()

    def test_quality_score_and_negative_ttft_guards(self):
        rows = full_rows()
        rows[0]["quality_score"] = float("nan")
        self.assertEqual(compare(rows, MANIFEST).status, "inconclusive")
        rows = full_rows()
        rows[0]["quality_score"] = 95.0
        self.assertEqual(compare(rows, MANIFEST).status, "inconclusive")
        rows = full_rows()
        rows[0]["ttft_samples_ns"] = [-1] * 30
        self.assertEqual(compare(rows, MANIFEST).status, "inconclusive")

    def test_rerun_must_cover_all_engines(self):
        rows = [item for item in full_rows()
                if not (item["machine"] == "m2-pro" and item["workload"] == "short"
                        and item["block"] == 0 and item["engine"] == "ollama")]
        for item in rows:
            if item["machine"] == "m2-pro" and item["workload"] == "short" and item["block"] == 0:
                item["excluded"] = True
                item["exclusion_reason"] = "retry"
        for engine in ("breeze", "llama.cpp"):
            source = next(item for item in rows if item["machine"] == "m2-pro" and item["workload"] == "short"
                          and item["block"] == 0 and item["engine"] == engine)
            rerun = dict(source)
            rerun.pop("excluded"); rerun.pop("exclusion_reason")
            rerun["attempt"] = 1
            rerun["meter_trace_id"] = f"rerun-missing-ollama-{engine}"
            rows.append(rerun)
        result = compare(rows, MANIFEST)
        self.assertEqual(result.status, "fail")
        self.assertIn("all three engines", result.reason)



class RoundTwentyTests(unittest.TestCase):
    def test_jobs_type_and_weights_hash_type(self):
        from adapters import normalize_row
        for value in (30.0, True):
            row = full_rows()[0]
            row["jobs"] = value
            with self.assertRaises(ValueError):
                normalize_row(row, MANIFEST, "controlled", True)
        rows = full_rows()
        rows[0]["jobs"] = 30.0
        self.assertNotEqual(compare(rows, MANIFEST).status, "pass")
        rows = full_rows()
        rows[0]["weights_hash"] = ["wh"]
        self.assertNotEqual(compare(rows, MANIFEST).status, "pass")

    def test_controlled_wrong_weights_and_operational_per_machine_hashes(self):
        rows = full_rows()
        for item in rows:
            if item["engine"] == "breeze":
                item["weights_hash"] = "wrong"
        self.assertEqual(compare(rows, MANIFEST).status, "fail")
        controlled = full_rows()
        operational = []
        for item in controlled:
            copy_item = {**item, "report": "operational"}
            copy_item["meter_trace_id"] = f"op5-{item['engine']}-{item['machine']}-{item['workload']}-{item['block']}"
            if item["engine"] == "breeze":
                copy_item["weights_hash"] = "m2-op" if item["machine"] == "m2-pro" else "m3-op"
            operational.append(copy_item)
        self.assertEqual(compare(controlled + operational, MANIFEST).status, "pass")

    def test_fragmented_tool_ids_null_args_and_late_id(self):
        from client import stream_chat
        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                self.rfile.readline()
                length = 0
                while True:
                    line = self.rfile.readline()
                    if line in (b"\r\n", b""):
                        break
                    if line.lower().startswith(b"content-length:"):
                        length = int(line.split(b":", 1)[1])
                self.rfile.read(length)
                import json as json_module
                events = [
                    {"choices": [{"index": 0, "delta": {"tool_calls": [
                        {"index": 0, "id": "a", "type": "function", "function": {"name": "read", "arguments": "{}"}},
                        {"index": 0, "id": "b", "type": "function", "function": {"name": "edit", "arguments": '{"p"'}},
                    ]}, "finish_reason": None}]},
                    {"choices": [{"index": 0, "delta": {"tool_calls": [
                        {"index": 0, "id": "b", "function": {"arguments": ":2}"}},
                        {"index": 0, "id": "b", "function": {"arguments": None}},
                    ]}, "finish_reason": "tool_calls"}]},
                ]
                payload = b"".join(f"data: {json_module.dumps(event)}\n\n".encode() for event in events) + b"data: [DONE]\n\n"
                self.wfile.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: text/event-stream\r\n\r\n")
                self.wfile.write(f"{len(payload):x}\r\n".encode() + payload + b"\r\n0\r\n\r\n")
                self.wfile.flush()
        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            timing = stream_chat(f"http://127.0.0.1:{server.server_address[1]}", {"stream": True})
            self.assertIsNone(timing.error)
            self.assertEqual(len(timing.tool_calls), 2)
            self.assertEqual(timing.tool_calls[0]["function"]["arguments"], "{}")
            self.assertEqual(timing.tool_calls[1]["function"]["arguments"], '{"p":2}')
        finally:
            server.shutdown(); server.server_close()



class RoundTwentyTwoTests(unittest.TestCase):
    def test_operational_bad_weights_hash_types_block(self):
        for bad in (["wh"], ""):
            rows = full_rows()
            operational = []
            for item in rows:
                copy_item = {**item, "report": "operational"}
                copy_item["meter_trace_id"] = f"op6-{item['engine']}-{item['machine']}-{item['workload']}-{item['block']}"
                if item["engine"] == "breeze":
                    copy_item["weights_hash"] = bad
                operational.append(copy_item)
            result = compare(rows + operational, MANIFEST)
            self.assertEqual(result.status, "blocked")

    def test_late_id_tool_call_merges(self):
        from client import stream_chat
        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                self.rfile.readline()
                length = 0
                while True:
                    line = self.rfile.readline()
                    if line in (b"\r\n", b""):
                        break
                    if line.lower().startswith(b"content-length:"):
                        length = int(line.split(b":", 1)[1])
                self.rfile.read(length)
                import json as json_module
                events = [
                    {"choices": [{"index": 0, "delta": {"tool_calls": [
                        {"index": 0, "function": {"name": "read", "arguments": '{"a"'}},
                    ]}, "finish_reason": None}]},
                    {"choices": [{"index": 0, "delta": {"tool_calls": [
                        {"index": 0, "id": "c1", "function": {"arguments": ":1}"}},
                    ]}, "finish_reason": "tool_calls"}]},
                ]
                payload = b"".join(f"data: {json_module.dumps(event)}\n\n".encode() for event in events) + b"data: [DONE]\n\n"
                self.wfile.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: text/event-stream\r\n\r\n")
                self.wfile.write(f"{len(payload):x}\r\n".encode() + payload + b"\r\n0\r\n\r\n")
                self.wfile.flush()
        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            timing = stream_chat(f"http://127.0.0.1:{server.server_address[1]}", {"stream": True})
            self.assertEqual(len(timing.tool_calls), 1)
            self.assertEqual(timing.tool_calls[0]["id"], "c1")
            self.assertEqual(timing.tool_calls[0]["function"]["arguments"], '{"a":1}')
        finally:
            server.shutdown(); server.server_close()

    def test_jobs_true_rejected_with_message(self):
        from adapters import normalize_row
        row = full_rows()[0]
        row["jobs"] = True
        row["elapsed_ns"] = 30_000_000_000
        row["ttft_samples_ns"] = [1]
        with self.assertRaises(ValueError) as context:
            normalize_row(row, MANIFEST, "controlled", True)
        self.assertIn("jobs must be a positive integer", str(context.exception))

    def test_excluded_old_operational_hash_ignored_after_rerun(self):
        controlled = full_rows()
        operational = []
        for item in controlled:
            copy_item = {**item, "report": "operational"}
            copy_item["meter_trace_id"] = f"op7-{item['engine']}-{item['machine']}-{item['workload']}-{item['block']}"
            operational.append(copy_item)
        old_block = [item for item in operational if item["block"] == 0 and item["machine"] == "m2-pro" and item["workload"] == "short"]
        for item in old_block:
            item["excluded"] = True
            item["exclusion_reason"] = "old hash"
            if item["engine"] == "breeze":
                item["weights_hash"] = "old-hash"
        for engine in ("breeze", "ollama", "llama.cpp"):
            source = next(item for item in old_block if item["engine"] == engine)
            rerun = dict(source)
            rerun.pop("excluded"); rerun.pop("exclusion_reason")
            rerun["weights_hash"] = "wh"
            rerun["attempt"] = 1
            rerun["meter_trace_id"] = f"op7-rerun-{engine}"
            operational.append(rerun)
        result = compare(controlled + operational, MANIFEST)
        self.assertEqual(result.status, "pass", result.reason)



class ChoiceTests(unittest.TestCase):
    def test_streaming_choices_max_with_usage_only_chunk(self):
        from client import stream_chat
        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                self.rfile.readline()
                length = 0
                while True:
                    line = self.rfile.readline()
                    if line in (b"\r\n", b""):
                        break
                    if line.lower().startswith(b"content-length:"):
                        length = int(line.split(b":", 1)[1])
                self.rfile.read(length)
                import json as json_module
                payload = (
                    b'data: {"choices":[{"index":0,"delta":{"content":"a"},"finish_reason":null}]}\n\n'
                    b'data: {"choices":[{"index":1,"delta":{"content":"b"},"finish_reason":null}]}\n\n'
                    b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                    b'data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}\n\n'
                    b"data: [DONE]\n\n"
                )
                self.wfile.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: text/event-stream\r\n\r\n")
                self.wfile.write(f"{len(payload):x}\r\n".encode() + payload + b"\r\n0\r\n\r\n")
                self.wfile.flush()
        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            timing = stream_chat(f"http://127.0.0.1:{server.server_address[1]}", {"stream": True})
            self.assertEqual(timing.choices, 2)
        finally:
            server.shutdown(); server.server_close()

    def test_nonstream_tool_calls_across_two_choices(self):
        from client import stream_chat
        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                self.rfile.readline()
                length = 0
                while True:
                    line = self.rfile.readline()
                    if line in (b"\r\n", b""):
                        break
                    if line.lower().startswith(b"content-length:"):
                        length = int(line.split(b":", 1)[1])
                self.rfile.read(length)
                import json as json_module
                payload = json_module.dumps({"choices": [
                    {"index": 0, "message": {"role": "assistant", "content": None, "tool_calls": [{"id": "a", "type": "function", "function": {"name": "read", "arguments": "{}"}}]}, "finish_reason": "tool_calls"},
                    {"index": 1, "message": {"role": "assistant", "content": None, "tool_calls": [{"id": "b", "type": "function", "function": {"name": "edit", "arguments": "{}"}}]}, "finish_reason": "tool_calls"},
                ], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
                self.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + str(len(payload)).encode() + b"\r\n\r\n" + payload)
                self.wfile.flush()
        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            timing = stream_chat(f"http://127.0.0.1:{server.server_address[1]}", {"stream": False})
            self.assertEqual(len(timing.tool_calls), 2)
            self.assertEqual(timing.choices, 2)
        finally:
            server.shutdown(); server.server_close()


if __name__ == "__main__":
    unittest.main()
