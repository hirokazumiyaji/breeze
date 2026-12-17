#!/usr/bin/env python3
"""Paired developer-workload coexistence harness (Breeze idle reclaim vs control).

The harness measures a configured build/container/agent command twice: once
with ``BREEZE_IDLE_RECLAIM=0`` (control) and once with ``BREEZE_IDLE_RECLAIM=1``
(treatment). Process-tree RSS, wall time and exit status are recorded separately;
physical memory is reported as unavailable unless a future provider supplies it.
The 30-minute scenario is intentionally not defaulted to a short duration: the
caller must request it and both arms must be run for the same duration.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time


def process_tree_rss(root_pid: int) -> int | None:
    try:
        output = subprocess.check_output(
            ["ps", "-axo", "pid=,ppid=,rss="], text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    rows = []
    for line in output.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        try:
            pid, ppid, rss_kib = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        rows.append((pid, ppid, rss_kib))
    children: dict[int, list[int]] = {}
    rss: dict[int, int] = {}
    for pid, ppid, rss_kib in rows:
        children.setdefault(ppid, []).append(pid)
        rss[pid] = rss_kib
    stack = [root_pid]
    total = 0
    seen = set()
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        total += rss.get(pid, 0)
        stack.extend(children.get(pid, []))
    return total * 1024


def run_arm(command: str, treatment: bool, duration: float, interval: float) -> dict:
    env = dict(os.environ)
    env["BREEZE_IDLE_RECLAIM"] = "1" if treatment else "0"
    started = time.monotonic()
    process = subprocess.Popen(
        command,
        shell=True,
        env=env,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    samples: list[int] = []
    timed_out = False
    try:
        while True:
            rss = process_tree_rss(process.pid)
            if rss is not None:
                samples.append(rss)
            now = time.monotonic()
            if process.poll() is not None:
                break
            if now - started >= duration:
                timed_out = True
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except OSError:
                    process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except OSError:
                        process.kill()
                    process.wait(timeout=2)
                break
            time.sleep(interval)
        try:
            exit_code = process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            exit_code = -1
    finally:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except OSError:
                process.kill()
            process.wait(timeout=2)
    elapsed = time.monotonic() - started
    peak = max(samples) if samples else None
    mean = (sum(samples) / len(samples)) if samples else None
    return {
        "policy": "treatment" if treatment else "control",
        "command": command,
        "wall_seconds": elapsed,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "process_rss_samples": len(samples),
        "process_rss_peak_bytes": peak,
        "process_rss_mean_bytes": mean,
        "process_rss_last_bytes": samples[-1] if samples else None,
        "physical_memory": "unavailable (no OS physical-memory provider in this harness)",
    }


def delta(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return right - left


def run_scenario(scenario: str, command: str, duration: float, interval: float) -> dict:
    control = run_arm(command, False, duration, interval)
    treatment = run_arm(command, True, duration, interval)
    return {
        "schema": "breeze-coexist-v1",
        "scenario": scenario,
        "requested_duration_seconds": duration,
        "sample_interval_seconds": interval,
        "control": control,
        "treatment": treatment,
        "deltas": {
            "wall_seconds": delta(control["wall_seconds"], treatment["wall_seconds"]),
            "process_rss_peak_bytes": delta(
                control["process_rss_peak_bytes"], treatment["process_rss_peak_bytes"]
            ),
        },
        "container_memory": (
            "unavailable (container memory is owned by the runtime/VM, not the client process tree)"
            if scenario == "container"
            else None
        ),
        "notes": [
            "physical and process metrics are recorded separately",
            "deltas are not attributed to Breeze unless the workload actually uses the worker policy",
            "30-minute scenario requires explicit --duration-seconds 1800 run",
        ],
    }


def self_test() -> int:
    command = "python3 -c 'import time; time.sleep(0.05)'"
    report = run_scenario("self-test", command, 2.0, 0.02)
    assert report["control"]["exit_code"] == 0
    assert report["treatment"]["exit_code"] == 0
    assert report["schema"] == "breeze-coexist-v1"
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=["build", "container", "agent"], default="build")
    parser.add_argument("--command", help="shell command run for both arms")
    parser.add_argument("--duration-seconds", type=float, default=1800.0)
    parser.add_argument("--interval-seconds", type=float, default=0.5)
    parser.add_argument("--json-out", help="write JSON report to this path")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.command:
        parser.error("--command is required unless --self-test is used")
    if args.duration_seconds <= 0 or args.interval_seconds <= 0:
        parser.error("duration and interval must be positive")
    report = run_scenario(
        args.scenario, args.command, args.duration_seconds, args.interval_seconds
    )
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
