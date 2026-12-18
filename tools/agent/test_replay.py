import copy
import json
import os
from pathlib import Path
import socket
import socketserver
import tempfile
import threading
import time
import unittest

from replay import replay


FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "agent" / "transcript.json"


def transcript():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


class ToolHandler(socketserver.StreamRequestHandler):
    def handle(self):
        self.rfile.readline()
        length = 0
        while True:
            line = self.rfile.readline()
            if line in (b"\r\n", b""):
                break
            if line.lower().startswith(b"content-length:"):
                length = int(line.split(b":", 1)[1])
        body = json.loads(self.rfile.read(length))
        prompt = body["messages"][-1]["content"]
        tool = prompt.split(" ", 1)[0].split("=", 1)[1]
        call_id = prompt.split("call_id=", 1)[1].split(" ", 1)[0]
        arguments = "{}"
        if "arguments=" in prompt:
            arguments = prompt.split("arguments=", 1)[1]
        payload = {
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": call_id,
                        "type": "function",
                        "function": {"name": tool, "arguments": arguments},
                    }],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        encoded = json.dumps(payload).encode()
        self.wfile.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(encoded)}\r\n\r\n".encode()
            + encoded
        )


class ReplayTests(unittest.TestCase):
    def test_fixed_episode_calls_and_clean_session(self):
        data = transcript()
        result = replay(None, data)
        self.assertEqual(result.calls, ["read", "edit", "test"])
        self.assertEqual(result.call_ids, ["call-1", "call-2", "call-3"])
        self.assertTrue(result.completed, result.failures)
        self.assertTrue(result.project_test_passed)
        self.assertTrue(result.initial_test_failed)
        self.assertEqual(result.failures, [])
        self.assertEqual(result.agent, "breeze-replay")
        self.assertEqual(result.version, "1.0")
        self.assertIn("replay.py", result.invocation)
        self.assertEqual(len(result.timings), 3)
        self.assertTrue(all(timing >= 0.0 for timing in result.timings))
        self.assertIsNone(result.energy_joules)
        again = replay(None, data)
        self.assertTrue(again.completed)
        self.assertEqual(again.calls, ["read", "edit", "test"])

    def test_invalid_arguments_are_preserved_without_execution(self):
        data = transcript()
        data["steps"][0]["arguments"] = {"path": "../escape.py"}
        result = replay(None, data)
        self.assertFalse(result.completed)
        self.assertNotIn("read", result.calls)
        self.assertTrue(any("escapes" in item or "path" in item for item in result.failures))
        self.assertTrue(result.project_test_passed)

    def test_cancelled_output_and_wrong_result_call(self):
        data = transcript()
        data["steps"][1]["cancelled"] = True
        result = replay(None, data)
        self.assertFalse(result.completed)
        self.assertTrue(any("cancelled" in item for item in result.failures))
        self.assertEqual(result.calls, ["read"])
        data = transcript()
        data["steps"][2]["result_call_id"] = "wrong-call"
        result = replay(None, data)
        self.assertFalse(result.completed)
        self.assertTrue(any("wrong call" in item for item in result.failures))
        self.assertNotIn("test", result.calls)
        self.assertFalse(result.project_test_passed)

    def test_duplicate_call_id_is_rejected(self):
        data = transcript()
        duplicate = copy.deepcopy(data["steps"][0])
        data["steps"].insert(1, duplicate)
        result = replay(None, data)
        self.assertFalse(result.completed)
        self.assertTrue(any("duplicate call ID" in item for item in result.failures))

    def test_tcp_and_uds_endpoint_replay(self):
        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), ToolHandler)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = replay(f"http://127.0.0.1:{server.server_address[1]}", transcript())
            self.assertTrue(result.completed, result.failures)
            self.assertEqual(result.calls, ["read", "edit", "test"])
        finally:
            server.shutdown()
            server.server_close()
        path = os.path.join(tempfile.gettempdir(), f"bz-agent-{os.getpid()}.sock")
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        unix_server = socketserver.UnixStreamServer(path, ToolHandler)
        unix_server.daemon_threads = True
        thread = threading.Thread(target=unix_server.serve_forever, daemon=True)
        thread.start()
        try:
            result = replay(f"unix://{path}", transcript())
            self.assertTrue(result.completed, result.failures)
            self.assertEqual(result.calls, ["read", "edit", "test"])
        finally:
            unix_server.shutdown()
            unix_server.server_close()
            os.unlink(path)

    def test_meter_callback_and_failed_jobs_have_no_energy(self):
        data = transcript()
        windows = []
        def meter(info):
            windows.append(info)
            return {"joules": 300.0}
        data["meter"] = meter
        result = replay(None, data)
        self.assertTrue(result.completed, result.failures)
        self.assertEqual(result.energy_joules, 300.0)
        self.assertEqual(len(windows), 1)
        self.assertGreater(windows[0]["end_ns"], windows[0]["start_ns"])
        data = transcript()
        data["meter"] = lambda info: {"joules": -1.0}
        result = replay(None, data)
        self.assertFalse(result.completed)
        self.assertIsNone(result.energy_joules)
        data = transcript()
        data["meter"] = lambda info: {"joules": 300.0}
        data["steps"][0]["arguments"] = {"path": "../escape.py"}
        result = replay(None, data)
        self.assertFalse(result.completed)
        self.assertIsNone(result.energy_joules)



class AdditionalReplayTests(unittest.TestCase):
    def test_rewriting_test_file_and_initially_passing_project_rejected(self):
        data = transcript()
        data["steps"][1]["arguments"] = {"path": "test_calc.py", "content": "import unittest\nclass T(unittest.TestCase):\n    def test_x(self): pass\n"}
        result = replay(None, data)
        self.assertFalse(result.completed)
        self.assertTrue(any("restricted to calc.py" in item for item in result.failures))
        data = transcript()
        data["project"]["files"]["calc.py"] = "def add(a, b):\n    return a + b\n"
        result = replay(None, data)
        self.assertFalse(result.completed)
        self.assertTrue(any("initial project test must fail" in item for item in result.failures))

    def test_hanging_test_timeout_returns_report(self):
        data = transcript()
        data["steps"][1]["arguments"] = {"path": "calc.py", "content": "while True:\n    pass\n"}
        data["test_timeout"] = 0.2
        result = replay(None, data)
        self.assertFalse(result.completed)
        self.assertIn("test timeout", " ".join(result.outputs + result.failures))

    def test_required_tools_and_failed_attempts_have_data(self):
        data = transcript()
        data["steps"] = [data["steps"][0], data["steps"][1]]
        result = replay(None, data)
        self.assertFalse(result.completed)
        self.assertTrue(any("read, edit and test" in item for item in result.failures))
        data = transcript()
        data["steps"][0]["arguments"] = {"path": "../bad"}
        result = replay(None, data)
        self.assertFalse(result.completed)
        failed = [attempt for attempt in result.attempts if attempt["status"] != "ok"]
        self.assertTrue(failed)
        self.assertEqual(failed[0]["call_id"], "call-1")
        self.assertEqual(failed[0]["tool"], "read")

    def test_endpoint_wrong_tool_or_extra_call_is_rejected(self):
        data = transcript()
        self.assertEqual(len(data["steps"]), 3)
        # wrong tool response through TCP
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
                payload = json_module.dumps({"choices": [{"index": 0, "message": {"role": "assistant", "content": None, "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "edit", "arguments": "{}"}}]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
                self.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + str(len(payload)).encode() + b"\r\n\r\n" + payload)
                self.wfile.flush()
        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            result = replay(f"http://127.0.0.1:{server.server_address[1]}", data)
            self.assertFalse(result.completed)
            self.assertTrue(any("different tool" in item for item in result.failures))
            self.assertIsNone(result.energy_joules)
        finally:
            server.shutdown(); server.server_close()

    def test_cli_exit_codes_and_report(self):
        import json as json_module
        import subprocess
        import sys
        from pathlib import Path
        root = Path(__file__).resolve().parents[2]
        script = root / "tools" / "agent" / "replay.py"
        fixture = root / "fixtures" / "agent" / "transcript.json"
        completed = subprocess.run([sys.executable, str(script), "--transcript", str(fixture)], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn('"completed": true', completed.stdout)
        self.assertIn('"replay_invocation"', completed.stdout)
        self.assertNotIn("--endpoint ", completed.stdout.split('"replay_invocation"')[1].splitlines()[0])
        bad = json_module.loads(fixture.read_text(encoding="utf-8"))
        bad["steps"] = bad["steps"][:1]
        import tempfile as tempfile_module
        with tempfile_module.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            json_module.dump(bad, handle)
            path = handle.name
        try:
            failed = subprocess.run([sys.executable, str(script), "--transcript", str(path)], capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
        finally:
            Path(path).unlink(missing_ok=True)



class RoundTwoReplayTests(unittest.TestCase):
    def test_other_file_edits_and_test_bypasses_rejected(self):
        for target in ("unittest.py", "Test_Calc.py"):
            data = transcript()
            data["steps"][1]["arguments"] = {"path": target, "content": "x"}
            result = replay(None, data)
            self.assertFalse(result.completed)
            self.assertTrue(any("restricted to calc.py" in item for item in result.failures))
        data = transcript()
        data["steps"][1]["arguments"] = {"path": "calc.py", "content": "import os\nos._exit(0)\n"}
        result = replay(None, data)
        self.assertFalse(result.completed)
        self.assertFalse(result.project_test_passed)

    def test_elapsed_ns_is_int_not_uptime(self):
        result = replay(None, transcript())
        self.assertTrue(result.completed)
        for attempt in result.attempts:
            self.assertIsInstance(attempt["elapsed_ns"], int)
            self.assertGreaterEqual(attempt["elapsed_ns"], 0)
            self.assertLessEqual(attempt["elapsed_ns"], result.wall_ns)

    def test_failed_test_attempt_status_and_extra_endpoint_calls(self):
        data = transcript()
        data["steps"][1]["arguments"] = {"path": "calc.py", "content": "def add(a, b):\n    return a - b\n"}
        data["delays"] = {}
        result = replay(None, data)
        self.assertFalse(result.completed)
        test_attempts = [item for item in result.attempts if item["tool"] == "test"]
        self.assertTrue(test_attempts)
        self.assertEqual(test_attempts[-1]["status"], "failed")
        self.assertIsNotNone(test_attempts[-1]["error"])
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
                payload = json_module.dumps({"choices": [{"index": 0, "message": {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "call-1", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"calc.py\"}"}},
                    {"id": "call-2", "type": "function", "function": {"name": "write", "arguments": "{}"}},
                ]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
                self.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + str(len(payload)).encode() + b"\r\n\r\n" + payload)
                self.wfile.flush()
        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            result = replay(f"http://127.0.0.1:{server.server_address[1]}", transcript())
            self.assertFalse(result.completed)
            self.assertTrue(any("exactly one tool call" in item for item in result.failures))
            self.assertTrue(result.attempts[0].get("observed_tool_calls"))
        finally:
            server.shutdown(); server.server_close()

    def test_invalid_timeout_and_nested_project_file_do_not_raise(self):
        data = transcript()
        data["test_timeout"] = "bad"
        result = replay(None, data)
        self.assertFalse(result.completed)
        self.assertTrue(any("timeout" in item for item in result.failures))
        data = transcript()
        data["project"]["files"] = {"pkg/calc.py": "def add(a, b):\n    return a + b\n"}
        data["steps"] = []
        result = replay(None, data)
        self.assertFalse(result.completed)
        self.assertTrue(any("initial project test" in item or "no passing test" in item for item in result.failures))



class RoundThreeReplayTests(unittest.TestCase):
    def test_skipped_test_is_not_a_pass(self):
        data = transcript()
        data["steps"][1]["arguments"] = {"path": "calc.py", "content": "import unittest\n\ndef add(a, b):\n    raise unittest.SkipTest('x')\n"}
        result = replay(None, data)
        self.assertFalse(result.completed)
        self.assertFalse(result.project_test_passed)

    def test_meter_window_excludes_setup_and_final_check(self):
        import replay as replay_module
        original = replay_module._run_test
        runs = []
        def tracked(project, timeout=10.0):
            started = time.monotonic_ns()
            outcome = original(project, timeout)
            runs.append((started, time.monotonic_ns()))
            return outcome
        replay_module._run_test = tracked
        windows = []
        data = transcript()
        data["meter"] = lambda info: (windows.append(info) or {"joules": 300.0})
        try:
            result = replay_module.replay(None, data)
        finally:
            replay_module._run_test = original
        self.assertTrue(result.completed)
        self.assertEqual(len(runs), 3)
        self.assertLessEqual(runs[0][1], windows[0]["start_ns"])
        self.assertLessEqual(windows[0]["end_ns"], runs[-1][0])
        self.assertLessEqual(windows[0]["start_ns"], runs[1][0])
        self.assertLessEqual(runs[1][1], windows[0]["end_ns"])
        self.assertGreaterEqual(
            windows[0]["end_ns"] - windows[0]["start_ns"],
            sum(attempt["elapsed_ns"] for attempt in result.attempts),
        )
        self.assertGreater(result.wall_ns, windows[0]["end_ns"] - windows[0]["start_ns"])

    def test_endpoint_error_choices_finish_id_and_args(self):
        cases = [
            ("choices", 2, "tool_calls", "call-1", "read", '{"path":"calc.py"}', "exactly one choice"),
            ("finish", 1, "length", "call-1", "read", '{"path":"calc.py"}', "finish_reason must be tool_calls"),
            ("id", 1, "tool_calls", "call-x", "read", '{"path":"calc.py"}', "wrong call ID"),
            ("args", 1, "tool_calls", "call-1", "read", '{"path":"other.py"}', "different arguments"),
            ("error", 1, "tool_calls", "call-1", "read", '{"path":"calc.py"}', "HTTP 500"),
        ]
        for name, choices, finish, call_id, tool, args, expected in cases:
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
                    if name == "error":
                        self.wfile.write(b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 4\r\n\r\nboom")
                        self.wfile.flush()
                        return
                    import json as json_module
                    choice_items = [{
                        "index": 0,
                        "message": {"role": "assistant", "content": None, "tool_calls": [
                            {"id": call_id, "type": "function", "function": {"name": tool, "arguments": args}}
                        ]},
                        "finish_reason": finish,
                    }]
                    if choices == 2:
                        choice_items.append({
                            "index": 1,
                            "message": {"role": "assistant", "content": None},
                            "finish_reason": "stop",
                        })
                    payload = json_module.dumps({"choices": choice_items, "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
                    self.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + str(len(payload)).encode() + b"\r\n\r\n" + payload)
                    self.wfile.flush()
            server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
            server.daemon_threads = True
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                result = replay(f"http://127.0.0.1:{server.server_address[1]}", transcript())
                self.assertFalse(result.completed, name)
                self.assertIn(expected, result.attempts[0].get("error") or "", name)
            finally:
                server.shutdown(); server.server_close()

    def test_initial_two_passing_tests_is_not_a_failing_project(self):
        data = transcript()
        data["project"]["files"]["test_calc.py"] = (
            "import unittest\n\nclass T(unittest.TestCase):\n"
            "    def test_a(self):\n        self.assertTrue(True)\n"
            "    def test_b(self):\n        self.assertTrue(True)\n"
        )
        result = replay(None, data)
        self.assertFalse(result.completed)
        self.assertFalse(result.initial_test_failed)



class RoundFourReplayTests(unittest.TestCase):
    def test_cancelled_attempt_keeps_identity(self):
        data = transcript()
        data["steps"][0]["cancelled"] = True
        result = replay(None, data)
        self.assertFalse(result.completed)
        attempt = result.attempts[0]
        self.assertEqual(attempt["call_id"], "call-1")
        self.assertEqual(attempt["tool"], "read")
        self.assertEqual(attempt["arguments"], {"path": "calc.py"})

    def test_initial_timeout_is_not_initial_failure(self):
        data = transcript()
        data["project"]["files"]["calc.py"] = "while True:\n    pass\n"
        data["test_timeout"] = 0.2
        result = replay(None, data)
        self.assertFalse(result.completed)
        self.assertFalse(result.initial_test_failed)

    def test_cli_endpoint_invocation_recorded(self):
        import json as json_module
        import subprocess
        import sys
        from pathlib import Path
        root = Path(__file__).resolve().parents[2]
        script = root / "tools" / "agent" / "replay.py"
        fixture = root / "fixtures" / "agent" / "transcript.json"
        failed = subprocess.run(
            [sys.executable, str(script), "--transcript", str(fixture), "--endpoint", "http://127.0.0.1:1"],
            capture_output=True, text=True,
        )
        self.assertNotEqual(failed.returncode, 0)
        payload = json_module.loads(failed.stdout)
        self.assertIn("--endpoint http://127.0.0.1:1", payload["replay_invocation"])
        self.assertIn(str(fixture.resolve()), payload["replay_invocation"])
        self.assertNotEqual(payload["invocation"], payload["replay_invocation"])



class RoundSixReplayTests(unittest.TestCase):
    def test_extra_read_unique_id_and_bad_meter_values(self):
        data = transcript()
        extra = dict(data["steps"][0])
        extra["call_id"] = "call-4"
        data["steps"].insert(1, extra)
        result = replay(None, data)
        self.assertFalse(result.completed)
        self.assertTrue(any("read, edit and test once each" in item for item in result.failures))
        data = transcript()
        data["meter"] = lambda info: float("nan")
        result = replay(None, data)
        self.assertFalse(result.completed)
        self.assertIsNone(result.energy_joules)
        data = transcript()
        data["meter"] = 300
        result = replay(None, data)
        self.assertFalse(result.completed)
        self.assertIsNone(result.energy_joules)



class RoundSevenReplayTests(unittest.TestCase):
    def test_reordered_episode_is_not_completed(self):
        data = transcript()
        data["steps"] = [data["steps"][1], data["steps"][2], data["steps"][0]]
        result = replay(None, data)
        self.assertFalse(result.completed)
        self.assertTrue(any("in order" in item for item in result.failures))



class RoundEightReplayTests(unittest.TestCase):
    def test_final_project_check_rejects_dirty_rerun(self):
        data = transcript()
        data["steps"][1]["arguments"] = {"path": "calc.py", "content": (
            "from pathlib import Path\n"
            "marker = Path('ran')\n"
            "again = marker.exists()\n"
            "marker.touch()\n\n"
            "def add(a, b):\n"
            "    return a - b if again else a + b\n"
        )}
        data["meter"] = lambda info: {"joules": 300.0}
        result = replay(None, data)
        self.assertEqual(result.calls, ["read", "edit", "test"])
        self.assertFalse(result.completed)
        self.assertFalse(result.project_test_passed)
        self.assertIsNone(result.energy_joules)
        self.assertIn("project test failed after replay", result.failures)


if __name__ == "__main__":
    unittest.main()
