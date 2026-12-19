"""One external loopback streaming client for B27 comparisons.

Uses stdlib http.client (with a Unix-socket connection subclass) so chunked
transfer encoding and incremental SSE lines are decoded correctly.  Monotonic
nanosecond timestamps are taken at send, first visible content/tool delta and
final response.  Failures are returned in Timing, never raised to the caller.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import http.client
import json
import socket
import time
from urllib.parse import urlsplit


@dataclass
class Timing:
    sent_ns: int
    first_visible_ns: int | None = None
    finished_ns: int = 0
    content: str = ""
    tokens: list[str] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    finish_reason: str | None = None
    choices: int = 0
    usage: dict | None = None
    diagnostics: dict | None = None
    server_timings: dict | None = None
    error: str | None = None
    done: bool = False

    @property
    def ttft_ns(self) -> int | None:
        if self.first_visible_ns is None:
            return None
        return self.first_visible_ns - self.sent_ns

    @property
    def elapsed_ns(self) -> int:
        return self.finished_ns - self.sent_ns


class UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path: str):
        super().__init__("localhost", timeout=10)
        self.unix_path = path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if self.timeout is not None:
            sock.settimeout(self.timeout)
        sock.connect(self.unix_path)
        self.sock = sock


def parse_endpoint(endpoint: str) -> tuple[str, str]:
    if endpoint.startswith("unix://"):
        return "unix", endpoint[len("unix://"):]
    if endpoint.startswith("http://"):
        return "tcp", endpoint[len("http://"):]
    raise ValueError("unsupported endpoint")


def _connection(endpoint: str, timeout: float) -> http.client.HTTPConnection:
    kind, target = parse_endpoint(endpoint)
    if kind == "unix":
        conn = UnixHTTPConnection(target)
    else:
        parsed = urlsplit(endpoint)
        conn = http.client.HTTPConnection(
            parsed.hostname or "localhost", parsed.port or 80, timeout=timeout
        )
    conn.timeout = timeout
    return conn


def _mark_visible(timing: Timing) -> None:
    if timing.first_visible_ns is None:
        timing.first_visible_ns = time.monotonic_ns()


def _handle_event(timing: Timing, event: dict) -> None:
    if "error" in event:
        timing.error = timing.error or json.dumps(event["error"], sort_keys=True)
        return
    if "breeze_diagnostics" in event:
        timing.diagnostics = event["breeze_diagnostics"]
    if "timings" in event and isinstance(event["timings"], dict):
        timing.server_timings = event["timings"]
    choices = event.get("choices", [])
    if isinstance(choices, list):
        timing.choices = max(
            timing.choices,
            len(choices),
            *(choice.get("index", 0) + 1 for choice in choices if isinstance(choice, dict)),
        )
    for choice in choices:
        delta = choice.get("delta") or {}
        piece = delta.get("content") or ""
        tool_calls = delta.get("tool_calls") or []
        if piece:
            _mark_visible(timing)
            timing.content += piece
            timing.tokens.append(piece)
        if tool_calls:
            _mark_visible(timing)
            for call in tool_calls:
                call_id = call.get("id")
                index = call.get("index")
                existing = None
                if call_id:
                    existing = next((item for item in timing.tool_calls if item.get("id") == call_id), None)
                if existing is None and not call_id:
                    existing = next((item for item in reversed(timing.tool_calls) if item.get("index") == index), None)
                if existing is None and call_id:
                    existing = next(
                        (item for item in reversed(timing.tool_calls)
                         if item.get("index") == index and not item.get("id")),
                        None,
                    )
                if existing is None:
                    timing.tool_calls.append(dict(call))
                    continue
                function = existing.setdefault("function", {})
                new_function = call.get("function") or {}
                if new_function.get("name"):
                    function["name"] = new_function["name"]
                if "arguments" in new_function:
                    old_args = function.get("arguments") or ""
                    function["arguments"] = str(old_args) + str(new_function.get("arguments") or "")
                if call_id:
                    existing["id"] = call_id
        if choice.get("finish_reason"):
            timing.finish_reason = choice["finish_reason"]
    if "usage" in event:
        timing.usage = event["usage"]


def stream_chat(endpoint: str, payload: dict, timeout: float | None = None) -> Timing:
    timing = Timing(sent_ns=time.monotonic_ns())
    body = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json", "Connection": "close"}
    connection = None
    try:
        connection = _connection(endpoint, timeout)
        connection.request("POST", "/v1/chat/completions", body=body, headers=headers)
        response = connection.getresponse()
        if response.status != 200:
            timing.error = f"HTTP {response.status}"
            try:
                text = response.read().decode("utf-8", errors="replace")
            except Exception as error:
                timing.error = f"{timing.error}: {type(error).__name__}"
            else:
                timing.error = f"{timing.error}: {text[:200]}"
            return timing
        if payload.get("stream"):
            data_lines: list[str] = []
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if line == "":
                    if data_lines:
                        data = "\n".join(data_lines)
                        data_lines.clear()
                        if data == "[DONE]":
                            timing.done = True
                            break
                        try:
                            _handle_event(timing, json.loads(data))
                        except json.JSONDecodeError:
                            timing.error = timing.error or "invalid SSE JSON"
                    continue
                if line.startswith("data:"):
                    data_lines.append(line[len("data:"):].lstrip())
            if data_lines and not timing.done:
                data = "\n".join(data_lines)
                if data == "[DONE]":
                    timing.done = True
                else:
                    try:
                        _handle_event(timing, json.loads(data))
                    except json.JSONDecodeError:
                        timing.error = timing.error or "invalid SSE JSON"
            if not timing.done and timeline_ok(timing):
                timing.error = timing.error or "stream ended before [DONE]"
        else:
            text = response.read().decode("utf-8", errors="replace")
            try:
                event = json.loads(text)
            except json.JSONDecodeError:
                timing.error = "invalid completion JSON"
            else:
                if "error" in event:
                    timing.error = json.dumps(event["error"], sort_keys=True)
                else:
                    choices = event.get("choices", [])
                    if isinstance(choices, list):
                        timing.choices = max(
                            timing.choices,
                            len(choices),
                            *(choice.get("index", 0) + 1 for choice in choices if isinstance(choice, dict)),
                        )
                    for choice in choices:
                        message = choice.get("message") or {}
                        piece = message.get("content") or ""
                        if piece:
                            _mark_visible(timing)
                            timing.content = piece
                        if message.get("tool_calls"):
                            _mark_visible(timing)
                            timing.tool_calls.extend(message["tool_calls"])
                        timing.finish_reason = choice.get("finish_reason")
                    timing.usage = event.get("usage")
                    timing.diagnostics = event.get("breeze_diagnostics")
                    if isinstance(event.get("timings"), dict):
                        timing.server_timings = event["timings"]
                    timing.done = True
    except Exception as error:  # raw failure is preserved, never raised
        timing.error = timing.error or f"{type(error).__name__}: {error}"
    finally:
        if connection is not None:
            connection.close()
        timing.finished_ns = time.monotonic_ns()
    return timing


def timeline_ok(timing: Timing) -> bool:
    return timing.error is None
