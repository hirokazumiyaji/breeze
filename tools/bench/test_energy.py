import json
import math
import os
import unittest
from pathlib import Path
from unittest import mock

import coexist
import energy
import events


def make_record(**overrides):
    record = {
        "schema_version": 1,
        "machine": "Apple M3 Max 48GiB 40 cores",
        "workload": "cli-bench-4096-256",
        "block": 0,
        "engine": "breeze",
        "repetition": 0,
        "manifest_hash": "fnv1a64:0123456789abcdef",
        "status": "completed",
        "timestamps_ns": {
            "start": 0,
            "prefill_end": 100_000_000,
            "first_token": 200_000_000,
            "end": 900_000_000,
            "tokens": [200_000_000, 400_000_000, 600_000_000, 800_000_000],
        },
        "counts": {
            "prompt_tokens": 4096,
            "prefill_tokens": 4096,
            "committed_tokens": 4,
            "decode_tokens": 4,
            "requested_tokens": 4,
            "stop_reason": "length",
            "cancelled": False,
        },
        "rates": {
            "ttft_ns": 200_000_000,
            "prefill_tokens_per_second": 40960.0,
            "decode_tokens_per_second": 5.0,
            "decode_rate_reason": None,
        },
        "memory": {
            "peak_bytes": 123456,
            "rss_bytes": 120000,
            "source": "test",
            "reason": None,
        },
        "cache": {"hits": 0, "hit_bytes": 0, "misses": 0},
        "draft": {"proposed": 0, "accepted": 0, "rejected": 0},
        "device": {
            "chip": "M3Max",
            "physical_ram_bytes": 51539607552,
            "gpu_cores": 40,
            "unified_memory": True,
            "metal_device": True,
        },
        "artifact": {
            "path": "/models/tiny",
            "kind": "source",
            "recipe": "source",
            "lossy": False,
        },
        "meter_trace_id": None,
        "power_watts": None,
        "energy_joules": None,
        "measurement_reason": "no power meter configured",
        "errors": [],
    }
    for key, value in overrides.items():
        record[key] = value
    return record


def make_record_with(rep, **fields):
    record = make_record(repetition=rep)
    for key, value in fields.items():
        record[key] = value
    return record


class EnergyIntegrateTest(unittest.TestCase):
    def test_constant_ten_watts_thirty_seconds_and_three_jobs(self):
        samples = [(0, 10.0), (30_000_000_000, 10.0)]
        joules = energy.integrate(samples, 0, 30_000_000_000)
        self.assertAlmostEqual(joules, 300.0, places=9)
        self.assertAlmostEqual(energy.joules_per_job(joules, 3), 100.0, places=9)

    def test_fixture_csv_reproduces_three_jobs_at_one_hundred_joules(self):
        fixture = Path(__file__).resolve().parents[2] / "fixtures" / "bench" / "power.csv"
        samples = events.load_power_csv(fixture)
        joules = energy.integrate(samples, 0, 30_000_000_000)
        self.assertAlmostEqual(joules, 300.0, places=6)
        self.assertAlmostEqual(energy.joules_per_job(joules, 3), 100.0, places=6)

    def test_ramp_with_linearly_interpolated_boundaries(self):
        samples = [(0, 0.0), (1_000_000_000, 10.0), (2_000_000_000, 30.0)]
        joules = energy.integrate(samples, 500_000_000, 1_500_000_000)
        self.assertAlmostEqual(joules, 11.25, places=9)


    def test_jitter_uses_median_period_and_ignores_gaps_outside_interval(self):
        samples = [
            (0, 10.0),
            (49_000_000, 10.0),
            (149_000_000, 10.0),
            (249_000_000, 10.0),
        ]
        self.assertAlmostEqual(energy.integrate(samples, 0, 249_000_000), 2.49, places=9)
        with self.assertRaises(energy.EnergyError):
            energy.integrate(samples, 0, 249_000_000, sample_period_ns=40_000_000)
        outside = [(0, 10.0), (1_000_000_000, 10.0), (9_000_000_000, 10.0), (10_000_000_000, 10.0)]
        self.assertAlmostEqual(energy.integrate(outside, 0, 1_000_000_000), 10.0, places=9)

    def test_rejects_nonmonotonic_and_duplicate_samples(self):
        with self.assertRaises(energy.EnergyError):
            energy.integrate(
                [(0, 10.0), (2_000_000_000, 10.0), (1_000_000_000, 10.0), (3_000_000_000, 10.0)],
                0,
                3_000_000_000,
            )
        with self.assertRaises(energy.EnergyError):
            energy.integrate(
                [(0, 10.0), (1_000_000_000, 10.0), (1_000_000_000, 12.0), (2_000_000_000, 10.0)],
                0,
                2_000_000_000,
            )

    def test_rejects_gaps_over_two_sample_periods(self):
        samples = [
            (0, 10.0),
            (1_000_000_000, 10.0),
            (4_000_000_000, 10.0),
            (5_000_000_000, 10.0),
        ]
        with self.assertRaises(energy.EnergyError):
            energy.integrate(samples, 0, 5_000_000_000)

    def test_rejects_missing_boundaries(self):
        samples = [(1_000_000_000, 10.0), (30_000_000_000, 10.0)]
        with self.assertRaises(energy.EnergyError):
            energy.integrate(samples, 0, 30_000_000_000)
        with self.assertRaises(energy.EnergyError):
            energy.integrate([(0, 10.0), (10_000_000_000, 10.0)], 0, 11_000_000_000)

    def test_rejects_empty_zero_interval_and_invalid_values(self):
        for samples, start, end in [
            ([], 0, 1_000_000_000),
            ([(0, 10.0)], 0, 0),
            ([(0, float("nan")), (1_000_000_000, 10.0)], 0, 1_000_000_000),
            ([(0, -1.0), (1_000_000_000, 10.0)], 0, 1_000_000_000),
            ([(0, 10.0), (1_000_000_000, float("inf"))], 0, 1_000_000_000),
        ]:
            with self.assertRaises(energy.EnergyError):
                energy.integrate(samples, start, end)

    def test_per_job_and_per_token_validation_and_one_token_output(self):
        self.assertAlmostEqual(energy.joules_per_token(300.0, 1), 300.0)
        self.assertAlmostEqual(energy.joules_per_token(300.0, 4), 75.0)
        with self.assertRaises(energy.EnergyError):
            energy.joules_per_job(300.0, 0)
        with self.assertRaises(energy.EnergyError):
            energy.joules_per_token(300.0, 0)
        with self.assertRaises(energy.EnergyError):
            energy.joules_per_token(-1.0, 1)


class EventsTest(unittest.TestCase):
    def test_parse_and_validate_versioned_jsonl(self):
        records = [make_record(repetition=0), make_record(repetition=1)]
        lines = "\n".join(json.dumps(record, separators=(",", ":")) for record in records)
        parsed = events.parse_jsonl(lines)
        self.assertEqual(len(parsed), 2)
        with self.assertRaises(events.EventError):
            events.parse_jsonl(json.dumps(make_record(schema_version=2)))
        with self.assertRaises(events.EventError):
            events.parse_jsonl(json.dumps(make_record(repetition=0)) + "\n" + json.dumps(make_record(repetition=0)))
        with self.assertRaises(events.EventError):
            events.parse_jsonl(
                json.dumps(make_record(repetition=0))
                + "\n"
                + json.dumps(make_record(repetition=1, manifest_hash="fnv1a64:ffffffffffffffff"))
            )

    def test_one_token_output_has_no_decode_rate_and_counts_once(self):
        record = make_record(
            timestamps_ns={
                "start": 0,
                "prefill_end": 10_000_000,
                "first_token": 20_000_000,
                "end": 30_000_000,
                "tokens": [20_000_000],
            },
            counts={
                "prompt_tokens": 4,
                "prefill_tokens": 4,
                "committed_tokens": 1,
                "decode_tokens": 1,
                "requested_tokens": 1,
                "stop_reason": "length",
                "cancelled": False,
            },
            rates={
                "ttft_ns": 20_000_000,
                "prefill_tokens_per_second": 400.0,
                "decode_tokens_per_second": None,
                "decode_rate_reason": "fewer than two committed tokens",
            },
        )
        events.validate_record(record)
        self.assertIsNone(events.decode_rate(record))
        self.assertEqual(events.useful_work([record]), (1, 1))
        with self.assertRaises(events.EventError):
            invalid = make_record(
                counts=record["counts"],
                rates={**record["rates"], "decode_rate_reason": None},
            )
            events.validate_record(invalid)

    def test_make_record_rejects_bad_timestamps_and_missing_reason(self):
        bad = make_record()
        bad["timestamps_ns"]["end"] = 1
        with self.assertRaises(events.EventError):
            events.validate_record(bad)
        bad = make_record()
        bad["measurement_reason"] = None
        with self.assertRaises(events.EventError):
            events.validate_record(bad)
        bad = make_record(errors=[])
        bad["status"] = "failed"
        with self.assertRaises(events.EventError):
            events.validate_record(bad)

    def test_block_energy_integrated_once_and_cancelled_excluded(self):
        samples = [(0, 10.0), (30_000_000_000, 10.0)]
        completed = [make_record_with(rep, repetition=rep) for rep in range(3)]
        cancelled = make_record(
            repetition=3,
            status="cancelled",
            timestamps_ns={
                "start": 0,
                "prefill_end": 10_000_000,
                "first_token": 20_000_000,
                "end": 30_000_000,
                "tokens": [20_000_000],
            },
            counts={
                "prompt_tokens": 4,
                "prefill_tokens": 4,
                "committed_tokens": 1,
                "decode_tokens": 1,
                "requested_tokens": 8,
                "stop_reason": "cancel",
                "cancelled": True,
            },
            rates={
                "ttft_ns": 20_000_000,
                "prefill_tokens_per_second": None,
                "decode_tokens_per_second": None,
                "decode_rate_reason": "cancelled before two tokens",
            },
        )
        records = completed + [cancelled]
        with mock.patch.object(energy, "integrate", wraps=energy.integrate) as patched:
            summary = events.summarize_block(records, samples, 0, 30_000_000_000)
        self.assertEqual(patched.call_count, 1)
        self.assertAlmostEqual(summary.energy_joules, 300.0)
        self.assertEqual(summary.jobs, 3)
        self.assertEqual(summary.useful_tokens, 12)
        self.assertAlmostEqual(summary.joules_per_job, 100.0)
        self.assertAlmostEqual(summary.joules_per_token, 25.0)
        self.assertEqual(summary.block, 0)

    def test_cancelled_record_counts_no_useful_work(self):
        cancelled = make_record(
            status="cancelled",
            timestamps_ns={
                "start": 0,
                "prefill_end": 0,
                "first_token": None,
                "end": 1_000_000,
                "tokens": [],
            },
            counts={
                "prompt_tokens": 4,
                "prefill_tokens": 4,
                "committed_tokens": 0,
                "decode_tokens": 0,
                "requested_tokens": 8,
                "stop_reason": "cancel",
                "cancelled": True,
            },
            rates={
                "ttft_ns": None,
                "prefill_tokens_per_second": None,
                "decode_tokens_per_second": None,
                "decode_rate_reason": "cancelled before first token",
            },
        )
        events.validate_record(cancelled)
        self.assertEqual(events.useful_work([cancelled]), (0, 0))


    def test_failed_status_and_errors_rules_and_multi_token_decode_rate(self):
        failed = make_record(status="failed", errors=["boom"])
        failed["counts"] = {**failed["counts"], "stop_reason": "error", "cancelled": False}
        events.validate_record(failed)
        for errors, stop_reason, cancelled in [
            ([], "error", False),
            (["boom"], "length", False),
            (["boom"], "error", True),
        ]:
            bad = make_record(status="failed", errors=errors)
            bad["counts"] = {
                **bad["counts"],
                "stop_reason": stop_reason,
                "cancelled": cancelled,
            }
            with self.assertRaises(events.EventError):
                events.validate_record(bad)
        completed_with_errors = make_record(errors=["boom"])
        with self.assertRaises(events.EventError):
            events.validate_record(completed_with_errors)
        self.assertAlmostEqual(events.decode_rate(make_record()), 5.0)
        wrong_rate = make_record()
        wrong_rate["rates"] = {**wrong_rate["rates"], "decode_tokens_per_second": 25.0}
        with self.assertRaises(events.EventError):
            events.validate_record(wrong_rate)
        no_advance = make_record()
        no_advance["timestamps_ns"] = {
            "start": 0,
            "prefill_end": 100_000_000,
            "first_token": 200_000_000,
            "end": 900_000_000,
            "tokens": [200_000_000, 200_000_000, 200_000_000, 200_000_000],
        }
        no_advance["rates"] = {
            **no_advance["rates"],
            "decode_tokens_per_second": None,
            "decode_rate_reason": "tokens did not advance",
        }
        events.validate_record(no_advance)
        empty_meter = make_record(
            meter_trace_id="",
            power_watts=10.0,
            energy_joules=300.0,
            measurement_reason=None,
        )
        with self.assertRaises(events.EventError):
            events.validate_record(empty_meter)


class CoexistHarnessTest(unittest.TestCase):
    def test_delta_handles_available_and_missing_samples(self):
        self.assertEqual(coexist.delta(10.0, 12.5), 2.5)
        self.assertIsNone(coexist.delta(None, 2.0))
        self.assertIsNone(coexist.delta(2.0, None))

    def test_process_tree_rss_reports_own_process(self):
        rss = coexist.process_tree_rss(os.getpid())
        self.assertIsNotNone(rss)
        self.assertGreater(rss, 0)


if __name__ == "__main__":
    unittest.main()
