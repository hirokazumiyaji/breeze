import unittest

from muse_roofline import ceilings, report


CONFIG = {
    "hidden_size": 256, "intermediate_size": 256, "vocab_size": 512,
    "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 128,
    "num_hidden_layers": 1, "layer_types": ["sliding_attention"], "sliding_window": 2,
}


def record(rate):
    return {
        "status": "completed", "errors": [], "manifest_hash": "model",
        "counts": {"prompt_tokens": 3, "prefill_tokens": 3,
                   "committed_tokens": 2, "requested_tokens": 2},
        "rates": {"prefill_tokens_per_second": 100, "decode_tokens_per_second": rate},
    }


class MuseRooflineTests(unittest.TestCase):
    def test_native_decode_includes_output_head_once(self):
        peak = ceilings(CONFIG, 1, 400, 14.1)
        self.assertEqual(peak["projection_weights"], 10 * 256**2)
        self.assertEqual(peak["decode_weight_bytes"], 368640)
        self.assertAlmostEqual(peak["decode_tok_s"], 400e9 / 368640)

    def test_prompt_counts_causal_pairs_and_caps_sliding_layers(self):
        full = dict(CONFIG, layer_types=["full_attention"])
        dense = 2 * (3 * 8 + 2) * 256**2
        self.assertEqual(ceilings(full, 3, 400, 14.1)["prefill_flops"], dense + 6 * 4 * 256)
        self.assertEqual(ceilings(CONFIG, 3, 400, 14.1)["prefill_flops"], dense + 5 * 4 * 256)

    def test_three_batches_with_a_partial_tail_use_one_readout(self):
        peak = ceilings(CONFIG, 1025, 1, 1000)
        size = 2 * 147456 + 294912 + 73728
        self.assertEqual(peak["prefill_min_weight_bytes"], size)
        self.assertAlmostEqual(peak["prefill_tok_s"], 1025 * 1e9 / size)

    def test_last_layer_only_builds_kv_for_intermediate_batches(self):
        for kind, pairs in [("full_attention", 513), ("sliding_attention", 2)]:
            peak = ceilings(dict(CONFIG, layer_types=[kind]), 513, 400, 14.1)
            dense = 2 * (512 * 4 + 8 + 2) * 256**2
            self.assertEqual(peak["prefill_flops"], dense + 4 * 256 * pairs)

    def test_median_and_comparability(self):
        rows = [record(11), record(13), record(9)]
        self.assertEqual(report(CONFIG, rows, 400, 14.1)["decode"]["median_tok_s"], 11)
        rows[0]["manifest_hash"] = "other"
        with self.assertRaises(ValueError):
            report(CONFIG, rows, 400, 14.1)

    def test_rejects_unsupported_dimensions_and_incomplete_runs(self):
        with self.assertRaises(ValueError):
            ceilings(CONFIG, 1, 400, 14.1, 0)
        with self.assertRaises(ValueError):
            ceilings(dict(CONFIG, hidden_size=255), 1, 400, 14.1)
        row = record(10)
        row["counts"]["committed_tokens"] = 1
        with self.assertRaises(ValueError):
            report(CONFIG, [row], 400, 14.1)

    def test_kv_scan_starts_after_prefill_and_counts_each_kv_head_once(self):
        config = dict(CONFIG, num_hidden_layers=2, num_attention_heads=8,
                      layer_types=["sliding_attention", "full_attention"])
        row = record(10)
        row["counts"].update(committed_tokens=3, requested_tokens=3)
        result = report(config, [row], 400, 14.1)
        peak = result["ideal"]
        expected = (4 + 2 + 5 + 2) / 2 * 2 * 4 * 256
        self.assertEqual(peak["mean_kv_scan_bytes"], expected)
        self.assertAlmostEqual(peak["decode_with_kv_tok_s"],
                               400e9 / (peak["decode_weight_bytes"] + expected))
        self.assertAlmostEqual(peak["total_min_s"], 3 / peak["prefill_tok_s"] + 2 / peak["decode_with_kv_tok_s"])
        self.assertGreater(result["decode"]["percent_with_kv"], result["decode"]["percent"])

    def test_one_output_has_no_decode_interval(self):
        row = record(None)
        row["counts"].update(committed_tokens=1, requested_tokens=1)
        result = report(CONFIG, [row], 400, 14.1)
        self.assertIsNone(result["decode"])
        self.assertNotIn("decode_with_kv_tok_s", result["ideal"])
        self.assertEqual(result["ideal"]["decode_min_s"], 0)
        self.assertEqual(result["ideal"]["total_min_s"], result["ideal"]["prefill_min_s"])
