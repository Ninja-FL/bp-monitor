"""Independent BS1 contract consistency checks; no raw-data reads or fits.

These checks derive dimensions and budgets from the declared design and compare
scientific identities with the established protocol. Model/cache behavior is
deliberately left to BS2/BS3 acceptance rather than simulated here.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/methods/att_fusion/beat_sequence_v1.yaml"


def read_configuration(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


class BeatSequenceProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = read_configuration(CONFIG)
        cls.parent = read_configuration(ROOT / cls.config["parent_config"])

    def test_frozen_contract_reuses_exact_partition_and_source_identities(self):
        config, parent = self.config, self.parent
        self.assertEqual(config["status"], "frozen")
        self.assertTrue((ROOT / config["protocol"]).is_file())
        for key in ("upstream_commit", "parent_cache", "parent_manifest_sha256",
                    "split_manifest", "split_manifest_sha256"):
            self.assertEqual(config[key], parent[key], key)
        split_path = ROOT / config["split_manifest"]
        self.assertEqual(hashlib.sha256(split_path.read_bytes()).hexdigest(),
                         config["split_manifest_sha256"])
        split = json.loads(split_path.read_text())
        for partition in ("train", "validation"):
            ids, subjects = split[f"{partition}_ids"], split[f"{partition}_subjects"]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(len(subjects), len(set(subjects)))
            self.assertEqual(len(ids), config["partitions"][partition]["recordings"])
            self.assertEqual(len(subjects), config["partitions"][partition]["subjects"])
            self.assertEqual(config["partitions"][partition], parent["partitions"][partition])
            self.assertEqual({rid.rsplit("_", 1)[0].removeprefix("subject_") for rid in ids},
                             set(subjects))
        self.assertFalse(set(split["train_ids"]) & set(split["validation_ids"]))
        self.assertFalse(set(split["train_subjects"]) & set(split["validation_subjects"]))

    def test_sample_grid_and_cnn_projection_dimensions_are_compatible(self):
        inputs = self.config["inputs"]
        architecture = self.config["architecture"]
        channels, length = inputs["beat_shape"]
        self.assertEqual(channels, len(inputs["beat_channels"]))
        self.assertEqual(inputs["beat_channels"], self.parent["inputs"]["paired_channel_order"])
        duration = inputs["pre_seconds"] + inputs["post_seconds"]
        self.assertEqual(round(duration * inputs["sample_rate_hz"]), length)
        ratio = inputs["source_sample_rate_hz"] / inputs["sample_rate_hz"]
        self.assertTrue(ratio.is_integer())
        self.assertEqual(round(duration * inputs["source_sample_rate_hz"]), int(ratio) * length)
        for block in architecture["joint_beat_cnn"]["blocks"]:
            length = (length + 2 * block["padding"] - block["kernel"]) // block["stride"] + 1
            self.assertGreater(length, 0)
            channels = block["out_channels"]
        projection = architecture["joint_beat_cnn"]["global_projection"]
        widths = re.search(r"Linear_(\d+)_to_(\d+)", projection)
        self.assertIsNotNone(widths)
        self.assertEqual(int(widths[1]), channels * 2)
        self.assertEqual(int(widths[2]), architecture["embedding_dimension"])

    def test_outer_fusion_preserves_original_head_and_has_one_new_summary(self):
        architecture = self.config["architecture"]
        context = self.config["inputs"]["context_stream_order"]
        outer = architecture["outer_fusion"]
        self.assertEqual(context, self.parent["inputs"]["stream_order"])
        self.assertEqual(outer["token_order"], ["cls", *context, "beat_summary"])
        self.assertEqual(outer["sequence_length"], len(outer["token_order"]))
        head_width = int(re.search(r"unchanged_(\d+)_to_", outer["head"])[1])
        self.assertEqual(head_width, architecture["embedding_dimension"] * (1 + len(context)))
        self.assertFalse(outer["new_summary_direct_head_bypass"])
        attention = architecture["sequence_attention"]
        self.assertEqual(attention["dimension"], architecture["embedding_dimension"])
        self.assertEqual(attention["dimension"] % attention["heads"], 0)
        self.assertFalse(attention["cls_token"])

    def test_optimizer_and_checkpoint_budgets_follow_recordings_seeds_and_variants(self):
        config = self.config
        training, budget = config["training"], config["budget"]
        variants = config["architecture"]["variants"]
        self.assertEqual(len(variants), len(set(variants)))
        self.assertEqual(len(training["seeds"]), len(set(training["seeds"])))
        batches = math.ceil(config["partitions"]["train"]["recordings"] / training["batch_size"])
        updates = batches * training["epochs"]
        fits = len(variants) * len(training["seeds"])
        self.assertEqual(training["updates_per_epoch"], batches)
        self.assertEqual(training["updates_per_fit"], updates)
        self.assertEqual(training["scheduler"]["total_steps"], updates)
        self.assertEqual(training["scheduler"]["max_lr"], training["max_learning_rate"])
        self.assertEqual(budget["new_development_fits"], fits)
        self.assertEqual(budget["development_optimizer_updates"], fits * updates)
        self.assertEqual(config["checkpoint"]["primary"], f"final_epoch_{training['epochs']}")
        self.assertEqual(budget["new_BS1_model_fits"], 0)
        self.assertFalse(config["checkpoint"]["keep_all_epoch_model_files"])

    def test_declared_parameter_costs_follow_shared_cnn_and_attention_geometry(self):
        architecture = self.config["architecture"]
        dimension = architecture["embedding_dimension"]
        cnn = architecture["joint_beat_cnn"]
        in_channels = self.config["inputs"]["beat_shape"][0] * 2
        cnn_parameters = 0
        for block in cnn["blocks"]:
            out_channels = block["out_channels"]
            cnn_parameters += in_channels * out_channels * block["kernel"]
            if cnn["convolution_bias"]:
                cnn_parameters += out_channels
            in_channels = out_channels
        cnn_parameters += (in_channels * 2 + 1) * dimension
        base_parameters = self.parent["architecture"]["expected_parameters_each"]
        with_summary = base_parameters + cnn_parameters + 2 * dimension
        sequence = architecture["sequence_attention"]
        feedforward = sequence["feedforward"]
        # Q/K/V and output projections, two FF projections, two affine norms.
        per_layer = (4 * dimension * dimension + 4 * dimension
                     + 2 * dimension * feedforward + feedforward + dimension
                     + 4 * dimension)
        with_attention = with_summary + sequence["layers"] * per_layer
        expected = architecture["expected_active_parameters"]
        retention = self.config["comparison"]["primary_contrasts"]["retention"]
        timing = self.config["comparison"]["primary_contrasts"]["timing"]
        self.assertEqual(set(expected), set(architecture["variants"]))
        for variant in retention:
            self.assertEqual(expected[variant], with_summary)
        for variant in timing:
            self.assertEqual(expected[variant], with_attention)

    def test_comparison_graph_separates_retention_and_timing_without_extra_arms(self):
        config = self.config
        architecture, comparison = config["architecture"], config["comparison"]
        variants = set(architecture["variants"])
        self.assertEqual(set(architecture["summaries"]), variants)
        primary = comparison["primary_contrasts"]
        self.assertEqual(set(primary), {"retention", "timing"})
        self.assertFalse(set(primary["retention"]) & set(primary["timing"]))
        self.assertEqual(set(primary["retention"]) | set(primary["timing"]), variants)
        for contrast in (*primary.values(), *comparison["secondary_contrasts"].values()):
            self.assertEqual(len(contrast), 2)
            self.assertEqual(len(set(contrast)), 2)
            self.assertTrue(set(contrast).issubset(variants))
        # Timing is changed within the attention pair; waveform averaging is
        # changed within the non-attention pair, not confounded with capacity.
        for variant in primary["timing"]:
            self.assertIn("attention", architecture["summaries"][variant])
        for variant in primary["retention"]:
            self.assertNotIn("attention", architecture["summaries"][variant])
        self.assertTrue(architecture["time_encoding"]["applied_to"].startswith(primary["timing"][0]))
        self.assertEqual(architecture["joint_beat_cnn"]["normalization"], "none")
        self.assertEqual(architecture["joint_beat_cnn"]["dropout"], 0.0)

    def test_preprocessing_and_audit_scope_do_not_admit_validation_or_test_fitting(self):
        config = self.config
        self.assertEqual(config["partitions"]["diagnostic_population"], "frozen_training_recordings_only")
        self.assertEqual(config["partitions"]["test_use"], self.parent["partitions"]["test_use"])
        self.assertIn("training_rows_only", config["normalization"]["context_population_statistics"])
        self.assertEqual(config["normalization"]["population_fit_for_new_wave_branch"], "none")
        self.assertIn("training_partition", config["training"]["target_center"])
        for key in ("additional_search", "cross_validation", "final_refit", "test_prediction"):
            self.assertFalse(config["budget"][key], key)
        self.assertEqual(config["inference"]["postprocessing"], "none")
        self.assertTrue(config["inputs"]["retain_all_recordings"])
        self.assertFalse(config["inputs"]["zero_channel_implies_missing"])
        self.assertFalse(config["architecture"]["time_encoding"]["per_record_time_rescaling"])
        self.assertFalse(config["architecture"]["time_encoding"]["explicit_RR_or_quality_covariates"])
        self.assertIn("original_center_sample_index", config["sampling"]["timestamps_after_selection"])
        self.assertIn("before_K_sampling", config["normalization"]["scope"])

    def test_new_namespace_and_randomness_do_not_replace_historical_inputs(self):
        config = self.config
        study = config["study"]
        for key in ("cache_root", "result_root", "report_root"):
            path = Path(config[key])
            self.assertEqual(path.name, study)
            self.assertIn("att_fusion", path.parts)
            self.assertNotEqual(path, Path(config["parent_cache"]))
        for key in ("result_root", "report_root"):
            self.assertNotEqual(config[key], self.parent[key])
        sampling = config["sampling"]
        self.assertNotEqual(sampling["context_data_rng_seed_offset"], sampling["beat_selection_rng_seed_offset"])
        self.assertTrue(sampling["same_selection_for_all_channels_and_variants"])
        initialization = config["architecture"]["initialization"]
        self.assertTrue(initialization["restore_global_rng_after_each_new_component"])
        self.assertTrue(initialization["common_named_parameters_identical_across_variants"])
        self.assertTrue(initialization["sequence_attention_identical_between_C_and_D"])


class BeatAuditArithmeticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "scripts/audit_track1_att_fusion_bs1.py"
        spec = importlib.util.spec_from_file_location("bs1_audit_acceptance", path)
        cls.audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.audit)
        cls.config = read_configuration(CONFIG)

    def test_audit_midpoint_coverage_uses_integer_rank_bins_and_original_seconds(self):
        import numpy as np
        k = self.config["sampling"]["max_beats"]
        source_hz = self.config["inputs"]["source_sample_rate_hz"]
        for n in (0, 1, k - 1, k, k + 1, 2 * k + 1):
            with self.subTest(n=n):
                # Deliberately irregular elapsed time makes rank-index sampling
                # distinguishable from uniform-time or renumbered timestamps.
                centres = np.cumsum(np.arange(n, dtype=np.int64) + source_hz)
                trace = {
                    "centres": centres, "candidate_centres": centres,
                    "keep": np.ones(n, dtype=bool), "correlation": np.ones(n),
                    "beats": np.zeros((n, 5, 120)), "reference": "direct",
                }
                row = self.audit.describe(trace)["effective_pool_k_sampling"][str(k)]
                indices = list(range(n)) if n <= k else [
                    (j * n // k + (j + 1) * n // k - 1) // 2 for j in range(k)
                ]
                selected = centres[indices]
                self.assertEqual(len(indices), len(set(indices)))
                self.assertEqual(row["valid"], len(indices))
                self.assertEqual(row["padding"], k - len(indices))
                expected_span = float((selected[-1] - selected[0]) / source_hz) if len(indices) > 1 else 0.0
                self.assertEqual(row["span_seconds"], expected_span)
                expected_gap = float(np.diff(selected).max() / source_hz) if len(indices) > 1 else None
                self.assertEqual(row["max_gap_seconds"], expected_gap)


if __name__ == "__main__":
    unittest.main()
