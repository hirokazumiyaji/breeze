#!/usr/bin/env python3
"""Deterministic coding-agent episode replay (B28).

Runs a fixed read/edit/test transcript against a disposable sample project with
pinned mock delays.  Tool execution stays external and restricted to that
project.  Failed attempts, cancellations, wrong call IDs and invalid arguments
are preserved and never reported as a passing job.  Optional energy is only
reported when the transcript supplies an external meter callback invoked with
the actual replay window; canned transcript energy is rejected.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

BENCH = Path(__file__).resolve().parents[1] / "bench"
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))
try:
    from client import stream_chat
except ImportError:  # pragma: no cover
    stream_chat = None


@dataclass
class JobReport:
    calls: list[str] = field(default_factory=list)
    call_ids: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    timings: list[float] = field(default_factory=list)
    attempts: list[dict] = field(default_factory=list)
    energy_joules: float | None = None
    completed: bool = False
    project_test_passed: bool = False
    initial_test_failed: bool = False
    failures: list[str] = field(default_factory=list)
    agent: str = ""
    version: str = ""
    invocation: str = ""
    replay_invocation: str = ""
    wall_ns: int = 0


def _safe_path(project: Path, relative: object) -> Path:
    if not isinstance(relative, str) or not relative or relative.startswith("/"):
        raise ValueError("path must be a nonempty relative path")
    path = (project / relative).resolve()
    if not path.is_relative_to(project.resolve()):
        raise ValueError("path escapes the disposable project")
    return path


def _validate(tool: str, arguments: object, project: Path) -> tuple:
    if not isinstance(arguments, dict):
        raise ValueError("arguments must be an object")
    if tool == "read":
        if set(arguments) != {"path"}:
            raise ValueError("read requires only path")
        return (_safe_path(project, arguments["path"]),)
    if tool == "edit":
        if set(arguments) != {"path", "content"} or not isinstance(arguments["content"], str):
            raise ValueError("edit requires path and string content")
        path = _safe_path(project, arguments["path"])
        if path != (project / "calc.py").resolve():
            raise ValueError("editing is restricted to calc.py")
        return (path, arguments["content"])
    if tool == "test":
        if arguments:
            raise ValueError("test takes no arguments")
        return ()
    raise ValueError(f"unknown tool {tool!r}")


def _run_test(project: Path, timeout: float = 10.0) -> tuple[bool, str]:
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        result = subprocess.run(
            [sys.executable, "-m", "unittest", "test_calc"],
            cwd=project,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            errors="replace",
        )
    except subprocess.TimeoutExpired:
        return False, "test timeout"
    except Exception as error:
        return False, f"test execution error: {error}"
    output = (result.stdout + result.stderr).strip()
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    summary_ok = bool(lines) and lines[-1] == "OK"
    if result.returncode == 0 and "Ran " in output and summary_ok:
        return True, output
    return False, output or f"test exit {result.returncode}"


def _execute(tool: str, arguments: object, project: Path, timeout: float) -> tuple[str, bool]:
    checked = _validate(tool, arguments, project)
    if tool == "read":
        return checked[0].read_text(encoding="utf-8"), True
    if tool == "edit":
        path, content = checked
        path.write_text(content, encoding="utf-8")
        shutil.rmtree(project / "__pycache__", ignore_errors=True)
        return "edited", True
    if tool == "test":
        passed, output = _run_test(project, timeout)
        return output, passed
    raise ValueError(f"unknown tool {tool!r}")


def _endpoint_step(endpoint: str, step: dict, timeout: float, model: str) -> dict:
    if stream_chat is None:
        raise RuntimeError("bench client is unavailable")
    prompt = (
        f"tool={step.get('tool')} call_id={step.get('call_id')} "
        f"arguments={json.dumps(step.get('arguments', {}), sort_keys=True)}"
    )
    timing = stream_chat(
        endpoint,
        {"stream": False, "model": model, "messages": [{"role": "user", "content": prompt}]},
        timeout=timeout,
    )
    if timing.error:
        raise RuntimeError(timing.error)
    return {
        "tool_calls": list(timing.tool_calls),
        "finish_reason": timing.finish_reason,
        "choices": timing.choices,
    }


def _validate_endpoint(step: dict, response: dict) -> None:
    if response["choices"] != 1:
        raise RuntimeError("endpoint must return exactly one choice")
    if response["finish_reason"] != "tool_calls":
        raise RuntimeError("endpoint finish_reason must be tool_calls")
    calls = response["tool_calls"]
    if len(calls) != 1:
        raise RuntimeError("endpoint must return exactly one tool call")
    call = calls[0]
    function = call.get("function", {}) if isinstance(call, dict) else {}
    arguments = function.get("arguments", "{}")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as error:
            raise RuntimeError("endpoint arguments are not valid JSON") from error
    if call.get("id") != step.get("call_id"):
        raise RuntimeError("endpoint returned wrong call ID")
    if function.get("name") != step.get("tool"):
        raise RuntimeError("endpoint returned a different tool than scripted")
    if arguments != step.get("arguments", {}):
        raise RuntimeError("endpoint returned different arguments than scripted")


def replay(endpoint: str | None, transcript: dict) -> JobReport:
    report = JobReport(
        agent=str(transcript.get("agent", "")),
        version=str(transcript.get("version", "")),
        invocation=str(transcript.get("invocation", "")),
    )
    try:
        timeout = float(transcript.get("test_timeout", 10.0))
        endpoint_timeout = float(transcript.get("endpoint_timeout", 10.0))
    except (TypeError, ValueError):
        report.failures.append("invalid timeout in transcript")
        timeout, endpoint_timeout = 10.0, 10.0
    wall_start = time.monotonic_ns()
    project = Path(tempfile.mkdtemp(prefix="breeze-agent-"))
    model = str(transcript.get("model", "test-model"))
    try:
        for name, content in transcript.get("project", {}).get("files", {}).items():
            path = _safe_path(project, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        initial_test, initial_output = _run_test(project, timeout)
        initial_lines = [line.strip() for line in initial_output.splitlines() if line.strip()]
        real_failure = (
            not initial_test
            and bool(initial_lines)
            and initial_lines[-1].startswith("FAILED (")
        )
        report.initial_test_failed = real_failure
        if not report.initial_test_failed:
            report.failures.append("initial project test must fail with a failing test")
        seen_ids = set()
        meter_start = time.monotonic_ns()
        test_passes = 0
        for index, step in enumerate(transcript.get("steps", [])):
            attempt = {
                "index": index,
                "call_id": None,
                "tool": None,
                "arguments": None,
                "status": "error",
                "error": None,
                "elapsed_ns": 0,
            }
            report.attempts.append(attempt)
            if not isinstance(step, dict):
                report.failures.append(f"step {index}: invalid step")
                attempt["error"] = "invalid step"
                continue
            call_id = step.get("call_id")
            tool = step.get("tool")
            attempt["call_id"] = call_id
            attempt["tool"] = tool
            attempt["arguments"] = step.get("arguments", {})
            if step.get("cancelled"):
                report.failures.append(f"step {index}: cancelled output")
                attempt["error"] = "cancelled output"
                break
            if not isinstance(tool, str):
                report.failures.append(f"step {index}: invalid tool name")
                attempt["error"] = "invalid tool name"
                continue
            if not isinstance(call_id, str) or not call_id:
                report.failures.append(f"step {index}: missing call ID")
                attempt["error"] = "missing call ID"
                continue
            if call_id in seen_ids:
                report.failures.append(f"step {index}: duplicate call ID {call_id}")
                attempt["error"] = "duplicate call ID"
                continue
            seen_ids.add(call_id)
            arguments = step.get("arguments", {})
            result_id = step.get("result_call_id", call_id)
            if result_id != call_id:
                report.failures.append(f"step {index}: tool result for wrong call {result_id}")
                attempt["error"] = "wrong result call ID"
                continue
            started = time.monotonic_ns()
            try:
                delay = float(transcript.get("delays", {}).get(tool, step.get("delay_s", 0.0)))
                if endpoint is not None:
                    response = _endpoint_step(
                        endpoint, {**step, "call_id": call_id}, endpoint_timeout, model
                    )
                    attempt["observed_tool_calls"] = response["tool_calls"]
                    attempt["finish_reason"] = response["finish_reason"]
                    attempt["choices"] = response["choices"]
                    _validate_endpoint(step, response)
                    call = response["tool_calls"][0]
                    function = call.get("function", {})
                    arguments = function.get("arguments", "{}")
                    if isinstance(arguments, str):
                        arguments = json.loads(arguments)
                    tool = function.get("name")
                    attempt["tool"] = tool
                    attempt["arguments"] = arguments
                if delay > 0:
                    time.sleep(delay)
                output, passed = _execute(tool, arguments, project, timeout)
            except Exception as error:
                report.failures.append(f"step {index}: {type(error).__name__}: {error}")
                attempt["error"] = f"{type(error).__name__}: {error}"
                attempt["elapsed_ns"] = time.monotonic_ns() - started
                continue
            elapsed_ns = time.monotonic_ns() - started
            attempt["status"] = "ok" if not (tool == "test" and not passed) else "failed"
            attempt["elapsed_ns"] = elapsed_ns
            if tool == "test" and not passed:
                attempt["error"] = output
            report.calls.append(tool)
            report.call_ids.append(call_id)
            report.outputs.append(output)
            report.timings.append(elapsed_ns / 1_000_000_000)
            if tool == "test" and passed:
                test_passes += 1
        meter_end = time.monotonic_ns()
        final_ok, _ = _run_test(project, timeout)
        report.project_test_passed = final_ok and test_passes > 0
        if not final_ok:
            report.failures.append("project test failed after replay")
        if report.calls != ["read", "edit", "test"]:
            report.failures.append("fixed episode must execute read, edit and test once each, in order")
        if test_passes == 0:
            report.failures.append("no passing test call")
        report.completed = not report.failures and report.project_test_passed
        wall_end = time.monotonic_ns()
        report.wall_ns = wall_end - wall_start
        meter = transcript.get("meter")
        if meter is not None:
            if not callable(meter):
                report.failures.append("meter must be callable")
                report.completed = False
            elif report.completed:
                try:
                    reading = meter({"start_ns": meter_start, "end_ns": meter_end, "jobs": 1})
                    joules = float(reading["joules"]) if isinstance(reading, dict) else float(reading)
                    if not math.isfinite(joules) or joules < 0:
                        raise ValueError("meter joules must be finite and nonnegative")
                    report.energy_joules = joules
                except Exception as error:
                    report.failures.append(f"meter: {error}")
                    report.completed = False
    finally:
        shutil.rmtree(project, ignore_errors=True)
        if report.wall_ns == 0:
            report.wall_ns = time.monotonic_ns() - wall_start
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay a deterministic coding-agent transcript")
    parser.add_argument("--transcript", required=True)
    parser.add_argument("--endpoint", default=None)
    arguments = parser.parse_args(argv)
    with open(arguments.transcript, encoding="utf-8") as handle:
        transcript = json.load(handle)
    report = replay(arguments.endpoint, transcript)
    import shlex
    command = [
        "python3", str(Path(__file__).resolve()),
        "--transcript", str(Path(arguments.transcript).resolve()),
    ]
    if arguments.endpoint:
        command.extend(["--endpoint", arguments.endpoint])
    report.replay_invocation = shlex.join(command)
    print(json.dumps(asdict(report), indent=2, sort_keys=True))
    return 0 if report.completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
