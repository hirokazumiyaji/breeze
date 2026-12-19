#!/usr/bin/env python3
"""Process-tree memory sampler for measurement producers.

Samples RSS/VSZ for a process tree, system swap usage and page faults where the
host API exposes them. Unavailable measurements are reported as null with a
reason; values are never synthesized.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time


def _ps_rows() -> list[tuple[int, int, int, int]]:
    try:
        output = subprocess.check_output(
            ["ps", "-axo", "pid=,ppid=,rss=,vsz="], text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for line in output.splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        try:
            pid, ppid, rss_kib, vsz_kib = (int(value) for value in parts)
        except ValueError:
            continue
        rows.append((pid, ppid, rss_kib, vsz_kib))
    return rows


def process_tree(pid: int) -> dict | None:
    rows = _ps_rows()
    if not rows:
        return None
    children: dict[int, list[int]] = {}
    data: dict[int, tuple[int, int]] = {}
    for current, parent, rss_kib, vsz_kib in rows:
        children.setdefault(parent, []).append(current)
        data[current] = (rss_kib, vsz_kib)
    stack = [pid]
    seen: set[int] = set()
    rss = 0
    vsz = 0
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        rss_kib, vsz_kib = data.get(current, (0, 0))
        rss += rss_kib
        vsz += vsz_kib
        stack.extend(children.get(current, []))
    if pid not in data:
        return None
    return {
        "root_pid": pid,
        "process_count": len(seen),
        "rss_bytes": rss * 1024,
        "vsz_bytes": vsz * 1024,
    }


def _parse_swap_usage(text: str) -> int | None:
    match = None
    for pattern in (
        r"used\s*=\s*([0-9.]+)([KMGTPE]?)",
        r"SwapTotal:\s*(\d+)\s*kB",
    ):
        match = re.search(pattern, text)
        if match:
            break
    if not match:
        return None
    if pattern.startswith("SwapTotal"):
        return int(match.group(1)) * 1024
    value = float(match.group(1))
    suffix = match.group(2) or ""
    scale = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4, "P": 1024**5, "E": 1024**6}[suffix]
    return int(value * scale)


def system_swap() -> tuple[int | None, str | None]:
    if platform.system() == "Darwin":
        try:
            output = subprocess.check_output(
                ["sysctl", "-n", "vm.swapusage"], text=True, timeout=5
            )
        except (OSError, subprocess.SubprocessError) as error:
            return None, f"swap unavailable: {error}"
        value = _parse_swap_usage(output)
        return (value, None) if value is not None else (None, "cannot parse vm.swapusage")
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            text = handle.read()
    except OSError as error:
        return None, f"swap unavailable: {error}"
    value = _parse_swap_usage(text)
    return (value, None) if value is not None else (None, "cannot parse /proc/meminfo")


def page_faults(pid: int) -> tuple[int | None, str | None]:
    if platform.system() == "Linux":
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8") as handle:
                fields = handle.read().split()
            return int(fields[9]) + int(fields[11]), None
        except (OSError, ValueError, IndexError) as error:
            return None, f"page faults unavailable: {error}"
    return None, "per-process page faults unavailable via ps on this platform"


def sample(pid: int) -> dict | None:
    tree = process_tree(pid)
    if tree is None:
        return None
    swap, swap_reason = system_swap()
    faults, faults_reason = page_faults(pid)
    return {
        "timestamp_ns": time.monotonic_ns(),
        "rss_bytes": tree["rss_bytes"],
        "vsz_bytes": tree["vsz_bytes"],
        "process_count": tree["process_count"],
        "swap_used_bytes": swap,
        "swap_reason": swap_reason,
        "page_faults": faults,
        "page_fault_reason": faults_reason,
    }


def summarize(samples: list[dict], interval_seconds: float = 0.0) -> dict:
    if not samples:
        return {
            "samples": 0,
            "interval_seconds": interval_seconds,
            "peak_rss_bytes": None,
            "mean_rss_bytes": None,
            "last_rss_bytes": None,
            "peak_vsz_bytes": None,
            "peak_swap_used_bytes": None,
            "peak_page_faults": None,
            "page_fault_reason": "no samples captured",
            "swap_reason": "no samples captured",
        }
    rss = [item["rss_bytes"] for item in samples]
    swap_values = [item["swap_used_bytes"] for item in samples if item["swap_used_bytes"] is not None]
    fault_values = [item["page_faults"] for item in samples if item["page_faults"] is not None]
    return {
        "samples": len(samples),
        "interval_seconds": interval_seconds,
        "peak_rss_bytes": max(rss),
        "mean_rss_bytes": int(sum(rss) / len(rss)),
        "last_rss_bytes": rss[-1],
        "peak_vsz_bytes": max(item["vsz_bytes"] for item in samples),
        "peak_swap_used_bytes": max(swap_values) if swap_values else None,
        "peak_page_faults": max(fault_values) if fault_values else None,
        "page_fault_reason": None if fault_values else samples[-1]["page_fault_reason"],
        "swap_reason": None if swap_values else samples[-1]["swap_reason"],
    }


class MemorySampler:
    def __init__(self, pid: int, interval_seconds: float = 0.05):
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        self.pid = pid
        self.interval_seconds = interval_seconds
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def _take(self) -> None:
        item = sample(self.pid)
        if item is not None:
            with self._lock:
                self.samples.append(item)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._take()
            self._stop.wait(self.interval_seconds)

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("sampler already started")
        self._stop.clear()
        self._take()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=5)
            self._thread = None
        self._take()
        with self._lock:
            return summarize(list(self.samples), self.interval_seconds)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sample process-tree memory while measuring")
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--duration", type=float, default=1.0)
    parser.add_argument("--interval", type=float, default=0.05)
    arguments = parser.parse_args(argv)
    sampler = MemorySampler(arguments.pid, arguments.interval)
    sampler.start()
    time.sleep(arguments.duration)
    summary = sampler.stop()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["peak_rss_bytes"] is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
