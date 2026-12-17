import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

REFERENCE_DIR = Path(__file__).resolve().parent
REPO_ROOT = REFERENCE_DIR.parents[1]
QUALITY_MANIFEST = REPO_ROOT / "fixtures" / "quality" / "manifest.json"
sys.path.insert(0, str(REFERENCE_DIR))

import export as reference_export  # noqa: E402


def canonical_bytes(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")


def canonical_sha256(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


class TinyOracleTest(unittest.TestCase):
    def setUp(self):
        self.source = REPO_ROOT / "fixtures" / "tiny"

    def test_repeat_export_is_deterministic_and_id_sensitive(self):
        with tempfile.TemporaryDirectory() as first_dir, tempfile.TemporaryDirectory() as second_dir:
            first = reference_export.export(
                self.source,
                first_dir,
                seed=reference_export.DEFAULT_SEED,
                quality_manifest=QUALITY_MANIFEST,
            )
            second = reference_export.export(
                self.source,
                second_dir,
                seed=reference_export.DEFAULT_SEED,
                quality_manifest=QUALITY_MANIFEST,
            )
            self.assertEqual(first["digest"], second["digest"])
            self.assertEqual(first, second)

            changed_ids = list(reference_export.DEFAULT_PROBE_IDS)
            changed_ids[0] += 1
            with tempfile.TemporaryDirectory() as changed_dir:
                changed = reference_export.export(
                    self.source,
                    changed_dir,
                    seed=reference_export.DEFAULT_SEED,
                    ids=changed_ids,
                    quality_manifest=QUALITY_MANIFEST,
                )
            self.assertNotEqual(first["digest"], changed["digest"])
            self.assertEqual(
                first["hashes"]["tensor_sha256"],
                changed["hashes"]["tensor_sha256"],
            )
            self.assertNotEqual(
                first["hashes"]["logit_sha256"],
                changed["hashes"]["logit_sha256"],
            )
            self.assertNotEqual(
                first["hashes"]["corpus_sha256"],
                changed["hashes"]["corpus_sha256"],
            )
            self.assertNotEqual(
                first["hashes"]["token_sha256"],
                changed["hashes"]["token_sha256"],
            )
            self.assertNotEqual(first["trace"]["logits"], changed["trace"]["logits"])

    def test_seed_changes_weight_and_logit_hashes(self):
        with tempfile.TemporaryDirectory() as first_dir, tempfile.TemporaryDirectory() as second_dir:
            first = reference_export.export(
                self.source,
                first_dir,
                seed=17,
                quality_manifest=QUALITY_MANIFEST,
            )
            second = reference_export.export(
                self.source,
                second_dir,
                seed=18,
                quality_manifest=QUALITY_MANIFEST,
            )
        self.assertNotEqual(first["digest"], second["digest"])
        self.assertNotEqual(
            first["hashes"]["tensor_sha256"], second["hashes"]["tensor_sha256"]
        )
        self.assertNotEqual(
            first["hashes"]["logit_sha256"], second["hashes"]["logit_sha256"]
        )

    def test_manifest_contains_frozen_oracle_sections_and_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = reference_export.export(
                self.source,
                directory,
                seed=17,
                quality_manifest=QUALITY_MANIFEST,
            )
            written = json.loads((Path(directory) / "manifest.json").read_text())
        self.assertEqual(written, manifest)
        self.assertEqual(manifest["format"], reference_export.FORMAT)
        self.assertEqual(manifest["mode"], "tiny-test-fixture")
        self.assertEqual(manifest["seed"], 17)
        self.assertEqual(
            manifest["trace"]["ids"],
            list(reference_export.DEFAULT_PROBE_IDS),
        )
        self.assertEqual(len(manifest["trace"]["layer_hidden"]), 4)
        self.assertEqual(len(manifest["trace"]["logits"]), 13)
        self.assertEqual(len(manifest["trace"]["logits"][0]), 64)
        self.assertEqual(len(manifest["trace"]["greedy"]), 13)
        self.assertEqual(len(manifest["trace"]["selected_experts"]), 4)
        for layer in manifest["trace"]["selected_experts"]:
            self.assertEqual(len(layer["positions"]), 13)
            for position in layer["positions"]:
                self.assertEqual(len(position["experts"]), 2)
                self.assertAlmostEqual(sum(position["weights"]), 1.0, delta=0.02)
        self.assertEqual(len(manifest["trace"]["attention_groups"]), 1)
        attention = manifest["trace"]["attention_groups"][0]
        self.assertEqual(attention["layer"], 3)
        self.assertEqual(len(attention["positions"]), 13)
        for position in attention["positions"]:
            visible = position["position"] + 1
            self.assertTrue(position["selected_positions"])
            self.assertTrue(
                all(0 <= index < visible for index in position["selected_positions"])
            )
            self.assertEqual(
                position["selected_positions"], sorted(position["selected_positions"])
            )
            self.assertEqual(
                sorted(position["selected_positions"]),
                sorted(set(position["selected_positions"])),
            )
        self.assertEqual(manifest["ple"]["layer_ids"], [2])
        self.assertEqual(manifest["ple"]["layers"][0]["layer_id"], 2)
        self.assertEqual(manifest["ple"]["layers"][0]["layout"]["head_vocab_sizes"], [101, 103, 107, 109])
        self.assertEqual(manifest["ple"]["layers"][0]["layout"]["padded_vocab_size"], 424)
        self.assertEqual(len(manifest["ple"]["layers"][0]["rows"]), 13)
        self.assertEqual(manifest["layer_defaults"]["rotary_width"], 4)
        self.assertEqual(manifest["layer_defaults"]["output_gate_type"], "sigmoid")
        self.assertEqual(manifest["layer_defaults"]["num_experts"], 4)
        self.assertEqual(manifest["layer_defaults"]["num_experts_per_tok"], 2)
        self.assertTrue(manifest["layer_defaults"]["norm_topk_prob"])
        self.assertEqual(manifest["layer_defaults"]["layers"][1]["type"], "linear_attention")
        self.assertTrue(manifest["layer_defaults"]["layers"][1]["ple"])
        self.assertEqual(manifest["precision"]["weights"], "bfloat16")
        self.assertEqual(manifest["precision"]["reductions"], "float32")
        self.assertEqual(manifest["precision"]["rounding"], "round-to-nearest-even bfloat16")
        self.assertEqual(manifest["discrepancies"][0]["field"], "output_gate_type")
        self.assertIn("sigmoid", manifest["discrepancies"][0]["resolution"])
        self.assertEqual(len(manifest["trace"]["state_boundaries"]["gdn"]), 3)
        for layer in manifest["trace"]["state_boundaries"]["gdn"]:
            self.assertEqual(len(layer["after_token"]), 13)
        self.assertEqual(manifest["trace"]["state_boundaries"]["conv_state"]["model.layers.0"]["shape"], [3, 64])
        self.assertEqual(len(manifest["trace"]["state_boundaries"]["conv_state"]["model.layers.0"]["values"]), 3)
        self.assertEqual(len(manifest["trace"]["state_boundaries"]["ple"]), 1)
        ple_boundary = manifest["trace"]["state_boundaries"]["ple"][0]
        self.assertEqual(ple_boundary["layer_id"], 2)
        self.assertEqual(ple_boundary["history_length"], 2)
        self.assertEqual(ple_boundary["conv_shape"], [9, 128])
        self.assertEqual(len(ple_boundary["conv_buffer"]), 9)
        names = [tensor["name"] for tensor in manifest["tensors"]]
        self.assertEqual(names, sorted(names))
        self.assertEqual(len(set(names)), len(names))
        for tensor in manifest["tensors"]:
            self.assertEqual(len(tensor["sha256"]), 64)
            self.assertEqual(tensor["dtype"], "bfloat16")
        for key in ("tensor_sha256", "token_sha256", "logit_sha256", "corpus_sha256"):
            self.assertEqual(len(manifest["hashes"][key]), 64)
        self.assertEqual(manifest["evidence"]["tiny_reference"]["status"], "complete")
        self.assertEqual(manifest["evidence"]["full_bf16_oracle"]["status"], "blocked")
        self.assertEqual(manifest["evidence"]["quality_corpus"]["status"], "blocked")
        self.assertNotIn(
            "ple_conv1d_weights",
            manifest["model"]["weight_generator"]["constants"],
        )
        without_digest = dict(manifest)
        digest = without_digest.pop("digest")
        self.assertEqual(digest, canonical_sha256(without_digest))

    def test_repository_tiny_manifest_is_frozen(self):
        frozen_path = self.source / "manifest.json"
        self.assertTrue(frozen_path.is_file(), "fixtures/tiny/manifest.json must exist")
        frozen = json.loads(frozen_path.read_text())
        with tempfile.TemporaryDirectory() as directory:
            generated = reference_export.export(
                self.source,
                directory,
                seed=17,
                quality_manifest=QUALITY_MANIFEST,
            )
        self.assertEqual(frozen["digest"], generated["digest"])
        self.assertEqual(frozen, generated)

    def test_quality_manifest_has_separate_splits_and_provenance(self):
        quality = json.loads(
            (REPO_ROOT / "fixtures" / "quality" / "manifest.json").read_text()
        )
        self.assertEqual(quality["format"], "breeze-quality-corpus-v1")
        self.assertEqual(quality["status"], "blocked")
        self.assertEqual(
            quality["model"]["revision"],
            reference_export.PINNED_REVISION,
        )
        self.assertEqual(
            quality["model"]["repository"],
            reference_export.PINNED_REPOSITORY,
        )
        held_out = quality["splits"]["held_out"]
        tuning = quality["splits"]["tuning"]
        self.assertEqual(held_out["status"], "blocked")
        self.assertEqual(tuning["status"], "blocked")
        self.assertNotEqual(
            held_out["provenance"]["split_id"], tuning["provenance"]["split_id"]
        )
        self.assertIn("disjoint", held_out["provenance"]["isolation"])
        self.assertIn("separate", tuning["provenance"]["isolation"])
        held_out_names = [suite["name"] for suite in held_out["suites"]]
        self.assertEqual(
            held_out_names,
            [
                "deterministic_continuations",
                "likelihood",
                "coding_tasks",
                "structured_output_json",
                "structured_output_tools",
            ],
        )
        self.assertEqual(
            [suite["name"] for suite in tuning["suites"]], held_out_names
        )
        protocol_path = REPO_ROOT / quality["protocol"]["document"]
        self.assertEqual(
            hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
            quality["protocol"]["sha256"],
        )
        for suite in held_out["suites"]:
            self.assertEqual(suite["reference_status"], "blocked")
        for suite in tuning["suites"]:
            self.assertEqual(suite["reference_status"], "blocked")

    def test_real_checkpoint_export_is_blocked(self):
        with tempfile.TemporaryDirectory() as source_dir, tempfile.TemporaryDirectory() as output_dir:
            source = Path(source_dir)
            source_config = json.loads((self.source / "config.json").read_text())
            (source / "config.json").write_text(json.dumps(source_config))
            (source / "model.safetensors").write_bytes(b"not a real checkpoint")
            with self.assertRaises(reference_export.FullOracleBlocked):
                reference_export.export(
                    source,
                    output_dir,
                    seed=17,
                    quality_manifest=QUALITY_MANIFEST,
                )
            self.assertFalse((Path(output_dir) / "manifest.json").exists())

    def test_config_validation_edges_and_list_eos(self):
        def run_with(mutator):
            with tempfile.TemporaryDirectory() as source_dir, tempfile.TemporaryDirectory() as output_dir:
                config = json.loads((self.source / "config.json").read_text())
                mutator(config)
                (Path(source_dir) / "config.json").write_text(json.dumps(config))
                return reference_export.export(
                    Path(source_dir),
                    output_dir,
                    seed=17,
                    quality_manifest=QUALITY_MANIFEST,
                )

        for key, value in [
            ("linear_conv_kernel_dim", 0),
            ("ple_conv_kernel_size", 0),
            ("ple_embed_dim", 0),
            ("num_key_value_heads", 0),
            ("linear_num_key_heads", 0),
            ("heads_per_ngram", 0),
            ("ngram_size", 1),
        ]:
            with self.assertRaises(ValueError):
                run_with(
                    lambda config, key=key, value=value: config["text_config"].__setitem__(
                        key, value
                    )
                )
        with self.assertRaises(ValueError):
            run_with(
                lambda config: config["text_config"]["rope_parameters"].__setitem__(
                    "partial_rotary_factor", 1.5
                )
            )
        manifest = run_with(
            lambda config: (
                config["text_config"].__setitem__("eos_token_id", [1]),
                config["text_config"].__setitem__("bos_token_id", None),
            )
        )
        self.assertEqual(manifest["tokenizer"]["eos_token_id"], 1)
        self.assertEqual(manifest["tokenizer"]["bos_token_id"], 1)
        manifest = run_with(
            lambda config: config["text_config"].__setitem__(
                "ple_layer_ids", [3, 1, 1]
            )
        )
        self.assertEqual(manifest["ple"]["layer_ids"], [1, 3])
        self.assertEqual(
            [layer["layer_id"] for layer in manifest["ple"]["layers"]],
            [1, 3],
        )
        manifest = run_with(
            lambda config: config["text_config"].__setitem__(
                "ple_layer_ids", None
            )
        )
        self.assertEqual(manifest["ple"]["layer_ids"], [])
        self.assertEqual(manifest["ple"]["layers"], [])


if __name__ == "__main__":
    unittest.main()
