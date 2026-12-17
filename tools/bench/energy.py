"""Energy integration over timestamped wall-power samples."""

from __future__ import annotations

import math
from typing import Iterable, Sequence


class EnergyError(ValueError):
    """Raised when power samples or energy arithmetic are invalid."""


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _normalize_samples(samples: Iterable[Sequence[object]]) -> list[tuple[int, float]]:
    normalized: list[tuple[int, float]] = []
    for sample in samples:
        if not isinstance(sample, (tuple, list)) or len(sample) != 2:
            raise EnergyError("each power sample must be a (timestamp_ns, watts) pair")
        timestamp, watts = sample
        if not _is_integer(timestamp) or timestamp < 0:
            raise EnergyError("sample timestamps must be non-negative integers")
        if not _is_number(watts):
            raise EnergyError("sample watts must be a finite non-negative number")
        watts_value = float(watts)
        if not math.isfinite(watts_value) or watts_value < 0.0:
            raise EnergyError("sample watts must be a finite non-negative number")
        if normalized and timestamp <= normalized[-1][0]:
            raise EnergyError("sample timestamps must be strictly increasing")
        normalized.append((int(timestamp), watts_value))
    return normalized


def integrate(
    samples: Iterable[Sequence[object]],
    start_ns: int,
    end_ns: int,
    sample_period_ns: int | None = None,
) -> float:
    """Integrate timestamped wall power over [start_ns, end_ns] in joules.

    Watts are linearly interpolated at the interval boundaries and integrated
    with the trapezoid rule. Timestamps are monotonic integer nanoseconds and
    samples must bracket the interval. A gap inside the requested interval
    larger than two sample periods is rejected. The period is the explicit
    `sample_period_ns` if supplied, otherwise the median adjacent interval for
    three or more intervals (four or more samples), or the minimum interval
    otherwise.
    """

    if not _is_integer(start_ns) or not _is_integer(end_ns):
        raise EnergyError("interval boundaries must be integer nanoseconds")
    if start_ns < 0 or end_ns <= start_ns:
        raise EnergyError("energy interval must satisfy 0 <= start < end")
    points = _normalize_samples(samples)
    if len(points) < 2:
        raise EnergyError("at least two power samples are required")
    if points[0][0] > start_ns or points[-1][0] < end_ns:
        raise EnergyError("samples do not cover the requested interval boundaries")
    deltas = [points[index + 1][0] - points[index][0] for index in range(len(points) - 1)]
    if sample_period_ns is not None:
        if not _is_integer(sample_period_ns) or sample_period_ns <= 0:
            raise EnergyError("sample_period_ns must be a positive integer")
        nominal = int(sample_period_ns)
    elif len(deltas) >= 3:
        ordered = sorted(deltas)
        nominal = ordered[len(ordered) // 2]
    else:
        nominal = min(deltas)
    if nominal <= 0:
        raise EnergyError("invalid sample period")
    for index, delta in enumerate(deltas):
        if delta <= 2 * nominal:
            continue
        if points[index + 1][0] <= start_ns or points[index][0] >= end_ns:
            continue
        raise EnergyError("power sample gap exceeds two sample periods")

    joules = 0.0
    for index in range(len(points) - 1):
        t0, w0 = points[index]
        t1, w1 = points[index + 1]
        if t1 <= start_ns or t0 >= end_ns:
            continue
        a = max(t0, start_ns)
        b = min(t1, end_ns)
        if b <= a:
            continue
        span = t1 - t0
        wa = w0 + (w1 - w0) * ((a - t0) / span)
        wb = w0 + (w1 - w0) * ((b - t0) / span)
        joules += (wa + wb) / 2.0 * ((b - a) / 1_000_000_000.0)
    if not math.isfinite(joules) or joules < 0.0:
        raise EnergyError("energy integration produced an invalid result")
    return joules


def joules_per_job(total_joules: float, jobs: int) -> float:
    """Divide an integrated block energy by completed jobs."""

    if not _is_number(total_joules) or not math.isfinite(float(total_joules)):
        raise EnergyError("energy must be finite")
    if float(total_joules) < 0.0:
        raise EnergyError("energy must be non-negative")
    if not _is_integer(jobs) or jobs <= 0:
        raise EnergyError("jobs must be a positive integer")
    return float(total_joules) / jobs


def joules_per_token(total_joules: float, tokens: int) -> float:
    """Divide an integrated block energy by committed output tokens."""

    if not _is_number(total_joules) or not math.isfinite(float(total_joules)):
        raise EnergyError("energy must be finite")
    if float(total_joules) < 0.0:
        raise EnergyError("energy must be non-negative")
    if not _is_integer(tokens) or tokens <= 0:
        raise EnergyError("tokens must be a positive integer")
    return float(total_joules) / tokens
