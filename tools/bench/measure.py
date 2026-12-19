#!/usr/bin/env python3
"""Measure one OpenAI-compatible endpoint and build qualification rows.

This is the measurement producer between a running engine and the qualification
rows consumed by ``qualify.py``. It records per-run timings, usage, optional
Breeze diagnostics (token IDs and phase timings), process-tree memory and raw
failures. Rows are never fabricated: a missing measurement or token-ID capture
is reported as blocked with an explicit reason.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import statistics
import sys
import time

try:
    from client import stream_chat
    from memory import MemorySampler
    from qualify import ARTIFACT_PATTERN, config_digest
except ImportError:  # pragma: no cover
    from .client import stream_chat
    from .memory import MemorySampler
    from .qualify import ARTIFACT_PATTERN, config_digest


def percentile(values: list[int], fraction: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return int(ordered[lower] + (ordered[upper] - ordered[lower]) * weight)


def build_request(engine: str, model: str, messages: list[dict], max_tokens: int) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    if engine == "breeze":
        payload["breeze_diagnostics"] = True
    elif engine == "ollama":
        payload["stream_options"] = {"include_usage": True}
        payload["reasoning_effort"] = "none"
    elif engine == "llama.cpp":
        payload["stream_options"] = {"include_usage": True}
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["cache_prompt"] = False
    else:
        raise ValueError(f"unknown engine {engine!r}")
    return payload


def run_once(endpoint: str, engine: str, model: str, messages: list[dict],
             max_tokens: int, timeout: float) -> dict:
    payload = build_request(engine, model, messages, max_tokens)
    timing = stream_chat(endpoint, payload, timeout=timeout)
    diagnostics = timing.diagnostics if isinstance(timing.diagnostics, dict) else None
    usage = timing.usage if isinstance(timing.usage, dict) else {}
    completion_tokens = usage.get("completion_tokens")
    if not isinstance(completion_tokens, int) or isinstance(completion_tokens, bool):
        completion_tokens = None
    run = {
        "status": "ok" if timing.error is None and timing.done else "failed",
        "error": timing.error,
        "sent_ns": timing.sent_ns,
        "first_visible_ns": timing.first_visible_ns,
        "finished_ns": timing.finished_ns,
        "elapsed_ns": timing.elapsed_ns if timing.elapsed_ns > 0 else None,
        "ttft_ns": timing.ttft_ns,
        "finish_reason": timing.finish_reason,
        "usage": timing.usage,
        "output_tokens": completion_tokens,
        "output_tokens_per_second": (
            completion_tokens / (timing.elapsed_ns / 1_000_000_000)
            if completion_tokens is not None and timing.elapsed_ns > 0 else None
        ),
        "content": timing.content,
        "diagnostics": diagnostics,
        "server_timings": timing.server_timings,
    }
    if diagnostics is not None:
        run["prompt_ids"] = diagnostics.get("prompt_ids")
        run["output_ids"] = diagnostics.get("output_ids")
        for name in ("prefill_ns", "ttft_ns", "decode_ns", "total_ns"):
            if name in diagnostics:
                run[f"server_{name}"] = diagnostics[name]
    return run


def summarize_runs(runs: list[dict]) -> dict:
    ok = [run for run in runs if run.get("status") == "ok"]
    failed = [run for run in runs if run.get("status") != "ok"]
    ttft = [run["ttft_ns"] for run in ok if isinstance(run.get("ttft_ns"), int) and run["ttft_ns"] > 0]
    elapsed = [run["elapsed_ns"] for run in ok if isinstance(run.get("elapsed_ns"), int) and run["elapsed_ns"] > 0]
    rates = [run["output_tokens_per_second"] for run in ok
             if isinstance(run.get("output_tokens_per_second"), (int, float))
             and run["output_tokens_per_second"] > 0]
    phase: dict[str, int | None] = {}
    for name in ("prefill_ns", "decode_ns", "total_ns"):
        values = [run[f"server_{name}"] for run in ok
                  if isinstance(run.get(f"server_{name}"), int)]
        phase[name] = percentile(values, 0.5) if values else None
    token_ids = [run.get("output_ids") for run in ok]
    prompt_ids = ok[0].get("prompt_ids") if ok else None
    token_ids_available = bool(ok) and all(
        isinstance(run.get("prompt_ids"), list) and run.get("prompt_ids")
        and isinstance(run.get("output_ids"), list)
        for run in ok
    ) and len({tuple(ids) for ids in token_ids if isinstance(ids, list)}) <= 1
    return {
        "completed": len(ok),
        "failed": len(failed),
        "errors": [run.get("error") or "failed run" for run in failed],
        "ttft_samples_ns": ttft,
        "elapsed_samples_ns": elapsed,
        "ttft_p50_ns": percentile(ttft, 0.5),
        "ttft_p95_ns": percentile(ttft, 0.95),
        "elapsed_p50_ns": percentile(elapsed, 0.5),
        "elapsed_p95_ns": percentile(elapsed, 0.95),
        "output_tokens_per_second_p50": percentile(rates, 0.5),
        "output_tokens_per_second_p95": percentile(rates, 0.95),
        "phase_median_ns": phase,
        "server_timings_available": any(run.get("server_timings") for run in ok),
        "prompt_ids": prompt_ids,
        "output_ids": token_ids[0] if token_ids else None,
        "token_ids_available": token_ids_available,
    }


def measure(endpoint: str, engine: str, model: str, messages: list[dict],
            max_tokens: int, repetitions: int = 1, warmups: int = 0,
            timeout: float = 120.0, pid: int | None = None,
            memory_interval: float = 0.05, machine: str = "m3-max",
            workload: str = "short") -> dict:
    if not isinstance(repetitions, int) or repetitions <= 0:
        raise ValueError("repetitions must be a positive integer")
    if not isinstance(warmups, int) or warmups < 0:
        raise ValueError("warmups must be non-negative")
    sampler = MemorySampler(pid, memory_interval) if pid is not None else None
    if sampler is not None:
        sampler.start()
    warmup_runs: list[dict] = []
    runs: list[dict] = []
    try:
        for _ in range(warmups):
            warmup_runs.append(run_once(endpoint, engine, model, messages, max_tokens, timeout))
        for _ in range(repetitions):
            runs.append(run_once(endpoint, engine, model, messages, max_tokens, timeout))
    finally:
        memory = sampler.stop() if sampler is not None else {
            "samples": 0,
            "peak_rss_bytes": None,
            "peak_vsz_bytes": None,
            "peak_swap_used_bytes": None,
            "peak_page_faults": None,
            "page_fault_reason": "memory sampling not enabled (pass --pid)",
            "swap_reason": "memory sampling not enabled (pass --pid)",
        }
    report = {
        "format": "breeze-measure-v1",
        "engine": engine,
        "machine": machine,
        "workload": workload,
        "model": model,
        "endpoint": endpoint,
        "messages": messages,
        "max_tokens": max_tokens,
        "repetitions": repetitions,
        "warmups": warmups,
        "warmup_runs": warmup_runs,
        "runs": runs,
        "memory": memory,
    }
    report["summary"] = summarize_runs(runs)
    return report


def report_artifact_hash(report: dict) -> str:
    canonical = json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_qualification_rows(report: dict, weights_hash: str, manifest_hash: str,
                             settings: dict, command: str,
                             artifact_hash: str | None = None) -> list[dict]:
    if not isinstance(settings, dict) or not settings:
        raise ValueError("settings must be a nonempty object")
    config_id = config_digest(weights_hash, manifest_hash, settings)
    artifact = artifact_hash or report_artifact_hash(report)
    if not ARTIFACT_PATTERN.fullmatch(artifact):
        raise ValueError("artifact hash must be sha256:<64 hex>")
    summary = report["summary"]
    machine = report["machine"]
    base = {
        "machine": machine,
        "configuration_id": config_id,
        "weights_hash": weights_hash,
        "manifest_hash": manifest_hash,
        "settings": settings,
        "uncertainty": f"n={summary['completed']} completed; p50={summary['elapsed_p50_ns']}ns p95={summary['elapsed_p95_ns']}ns",
        "artifact_hash": artifact,
        "limitations": (
            f"single-endpoint {report['engine']} measurement on {report['workload']}; "
            "not a paired competitor comparison; energy diagnostic not included"
        ),
        "first_failure": "",
        "rerun": "",
    }
    rows = []
    run_ok = summary["completed"] == report["repetitions"] and summary["failed"] == 0
    token_ok = summary["token_ids_available"]
    latency_failure = ""
    if not run_ok:
        latency_failure = "measurement runs failed: " + "; ".join(summary["errors"] or ["incomplete"])
    elif not summary["ttft_samples_ns"] or not summary["elapsed_samples_ns"]:
        latency_failure = "TTFT or elapsed samples missing"
    latency = dict(base)
    if latency_failure:
        latency_status = "fail"
    elif not token_ok:
        latency_status = "blocked"
    else:
        latency_status = "pass"
    latency.update({
        "metric": "latency",
        "status": latency_status,
        "command": command,
        "first_failure": latency_failure if latency_failure else (
            "" if token_ok else "prompt/output token IDs unavailable for timed comparison"
        ),
        "rerun": "" if token_ok and not latency_failure else command,
    })
    rows.append(latency)
    throughput_failure = ""
    if not run_ok:
        throughput_failure = "measurement runs failed: " + "; ".join(summary["errors"] or ["incomplete"])
    elif summary["output_tokens_per_second_p50"] is None:
        throughput_failure = "output token usage missing"
    throughput = dict(base)
    if throughput_failure:
        throughput_status = "fail"
    elif not token_ok:
        throughput_status = "blocked"
    else:
        throughput_status = "pass"
    throughput.update({
        "metric": "throughput",
        "status": throughput_status,
        "command": command,
        "first_failure": throughput_failure if throughput_failure else (
            "" if token_ok else "prompt/output token IDs unavailable for timed comparison"
        ),
        "rerun": "" if token_ok and not throughput_failure else command,
    })
    rows.append(throughput)
    memory = report.get("memory") or {}
    memory_failure = ""
    if memory.get("peak_rss_bytes") is None:
        memory_failure = "process-tree RSS was not captured: " + str(memory.get("swap_reason") or "memory sampling unavailable")
    memory_row = dict(base)
    memory_row.update({
        "metric": "memory",
        "status": "pass" if memory.get("peak_rss_bytes") is not None else "blocked",
        "command": command,
        "uncertainty": f"n={memory.get('samples', 0)} samples; interval={memory.get('interval_seconds', 0)}s",
        "first_failure": memory_failure,
        "rerun": "" if memory.get("peak_rss_bytes") is not None else command,
    })
    rows.append(memory_row)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure an OpenAI-compatible endpoint and build qualification rows")
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--engine", choices=("breeze", "ollama", "llama.cpp"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--machine", choices=("m2-pro", "m3-max"), default="m3-max")
    parser.add_argument("--workload", default="short")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--system", default=None)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--warmups", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--pid", type=int, default=None)
    parser.add_argument("--memory-interval", type=float, default=0.05)
    parser.add_argument("--out", default=None)
    parser.add_argument("--qualification-out", default=None)
    parser.add_argument("--weights-hash", default=None)
    parser.add_argument("--manifest-hash", default=None)
    parser.add_argument("--settings-json", default=None)
    parser.add_argument("--command", default=None)
    arguments = parser.parse_args(argv)
    messages = []
    if arguments.system:
        messages.append({"role": "system", "content": arguments.system})
    messages.append({"role": "user", "content": arguments.prompt})
    report = measure(
        arguments.endpoint, arguments.engine, arguments.model, messages,
        arguments.max_tokens, arguments.repetitions, arguments.warmups,
        arguments.timeout, arguments.pid, arguments.memory_interval,
        arguments.machine, arguments.workload,
    )
    text = json.dumps(report, indent=2, sort_keys=True)
    if arguments.out:
        with open(arguments.out, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    if arguments.qualification_out:
        if not (arguments.weights_hash and arguments.manifest_hash and arguments.settings_json):
            parser.error("--qualification-out requires --weights-hash, --manifest-hash and --settings-json")
        settings = json.loads(arguments.settings_json)
        command = arguments.command or shlex.join(["python3", *sys.argv])
        rows = build_qualification_rows(
            report, arguments.weights_hash, arguments.manifest_hash, settings, command
        )
        with open(arguments.qualification_out, "w", encoding="utf-8") as handle:
            json.dump({"rows": rows}, handle, indent=2, sort_keys=True)
            handle.write("\n")
    if not arguments.out and not arguments.qualification_out:
        print(text)
    return 0 if report["summary"]["completed"] == report["repetitions"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
