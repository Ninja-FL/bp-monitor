"""Meaningful acceptance checks for separating diagnostics from final fitting."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("mean_beat_final_v2_verifier_tests",
    ROOT / "scripts/verify_track1_att_fusion_mean_beat_final_v2.py")
verification = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verification)


class PredictionNumericsTests(unittest.TestCase):
    def setUp(self):
        self.state = {"bp_center": [115.95759582519531, 75.6153335571289], "bp_scale": 12.}

    def values(self):
        result = {}
        for role, count in (("train", 3), ("test", 2)):
            views = np.random.default_rng(count).normal(size=(5, count, 2)).astype(np.float32)
            result[role + "_views"] = views
            result[role] = views.mean(axis=0) * np.float32(12.) + np.asarray(self.state["bp_center"], np.float32)
        return result

    def test_tiny_independent_prediction_drift_is_reported_not_rejected(self):
        expected = np.array([[120., 80.]], np.float32)
        actual = expected.copy()
        actual[0, 0] = np.nextafter(actual[0, 0], np.float32(np.inf))
        self.assertFalse(np.array_equal(actual, expected))
        result = verification.numerical_match(actual, expected, "model replay")
        self.assertTrue(result["passed"])
        self.assertGreater(result["max_absolute_difference_mmhg"], 0)

    def test_material_prediction_drift_fails(self):
        with self.assertRaisesRegex(ValueError, "tolerance"):
            verification.numerical_match([[120.01, 80]], [[120, 80]], "model replay")

    def test_shape_nonfinite_and_empty_replays_fail(self):
        for actual, expected in (([[120, np.nan]], [[120, 80]]),
                ([[120, 80]], [120, 80]), ([], []), ([[120, np.inf]], [[120, 80]])):
            with self.subTest(actual=actual):
                with self.assertRaises(ValueError):
                    verification.numerical_match(actual, expected, "invalid")

    def test_view_tolerance_is_applied_in_mmhg(self):
        expected = self.values()
        actual = copy.deepcopy(expected)
        # 0.001 standardized is 0.012 mmHg, above the registered tolerance.
        actual["train_views"][0, 0, 0] += np.float32(.001)
        with self.assertRaisesRegex(ValueError, "train_views"):
            verification.compare_seed_predictions(actual, expected, self.state)

    def test_view_difference_report_is_in_mmhg(self):
        expected = self.values()
        actual = copy.deepcopy(expected)
        actual["test_views"][0, 0, 0] += np.float32(1e-6)
        result = verification.compare_seed_predictions(actual, expected, self.state)
        centre = np.asarray(self.state["bp_center"], np.float32)
        mmhg = np.abs((actual["test_views"] * np.float32(12) + centre).astype(np.float64)
                      - (expected["test_views"] * np.float32(12) + centre).astype(np.float64)).max()
        self.assertEqual(result["test_views"]["max_absolute_difference_mmhg"], mmhg)

    def test_saved_arrays_require_exact_internal_arithmetic(self):
        values = self.values()
        verification.verify_seed_predictions(values, self.state, 3, 2)
        values["train"][0, 0] = np.nextafter(values["train"][0, 0], np.float32(np.inf))
        with self.assertRaisesRegex(ValueError, "within-artifact"):
            verification.verify_seed_predictions(values, self.state, 3, 2)

    def test_saved_views_cannot_drop_view_or_change_precision(self):
        for invalid in (self.values()["test_views"][:4], self.values()["test_views"].astype(np.float64)):
            values = self.values()
            values["test_views"] = invalid
            with self.assertRaisesRegex(ValueError, "shape, precision"):
                verification.verify_seed_predictions(values, self.state, 3, 2)


class ConfigurationPolicyTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        import yaml
        self.config = yaml.safe_load((ROOT / "configs/methods/att_fusion/mean_beat_final_v2.yaml").read_text())
        self.previous = yaml.safe_load((ROOT / "configs/methods/att_fusion/mean_beat_final_v1.yaml").read_text())

    def check(self, value):
        import yaml
        path = self.directory / "configuration.yaml"
        path.write_text(yaml.safe_dump(value))
        # Avoid actual cache/package work: these tests exercise the policy
        # boundary while the inherited verifier covers file/JSON primitives.
        with patch.object(verification.science, "check_config", return_value=self.previous), \
                patch.object(verification, "verify_files"):
            return verification.check_config(path)

    def test_only_execution_revision_changes_science_is_fixed(self):
        self.check(self.config)
        self.config["settings"]["epochs"] = 12
        with self.assertRaisesRegex(ValueError, "scientific recipe"):
            self.check(self.config)

    def test_old_checkpoint_import_is_rejected(self):
        self.config["execution"]["import_v1_checkpoints"] = True
        with self.assertRaisesRegex(ValueError, "execution policy"):
            self.check(self.config)

    def test_reintroducing_batch_hash_gate_is_rejected(self):
        self.config["execution"]["canonical_batch_hash_checks"] = True
        with self.assertRaisesRegex(ValueError, "execution policy"):
            self.check(self.config)

    def test_new_preservation_snapshot_does_not_unbind_old_one(self):
        self.check(self.config)
        key = self.previous["paths"]["preservation_before"]
        self.config["expected_hashes"][key] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Historical input binding"):
            self.check(self.config)

    def test_prediction_tolerance_cannot_be_silently_expanded(self):
        self.config["verification"]["prediction_atol_mmHg"] = .1
        with self.assertRaisesRegex(ValueError, "tolerance"):
            self.check(self.config)


class PredictionArtifactTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.state = {"bp_center": [120., 80.], "bp_scale": 12.}
        self.manifests = [{"files": {"final.pt": str(seed) * 16}} for seed in verification.SEEDS]
        for seed, fitted in zip(verification.SEEDS, self.manifests):
            path = self.directory / f"seed{seed}.npz"
            values = {}
            for role, count in (("train", 3), ("test", 2)):
                values[role + "_views"] = np.zeros((5, count, 2), np.float32)
                values[role] = np.broadcast_to(np.asarray(self.state["bp_center"], np.float32), (count, 2)).copy()
            np.savez_compressed(path, **values)
            self.write_seal(self.directory / f"seed{seed}.json", {
                "seed": seed, "status": "complete", "model_sha256": fitted["files"]["final.pt"],
                "file_sha256": verification.hash_file(path), "fitting_updates": 0,
                "source_hashes": {"scripts/verify_track1_att_fusion_mean_beat_final.py":
                    verification.hash_file(ROOT / "scripts/verify_track1_att_fusion_mean_beat_final.py")}})
        self.update_manifest()

    def write_seal(self, path, value):
        verification.write_json(path, {**value, "sha256": verification.hash_json(value)})

    def update_manifest(self):
        self.write_seal(self.directory / "manifest.json", {"status": "complete",
            "seeds": list(verification.SEEDS), "fitting_updates": 0,
            "files": {path.name: verification.hash_file(path) for path in self.directory.iterdir()
                      if path.name != "manifest.json"}})

    def test_all_five_saved_models_bound_to_prediction_files(self):
        result = verification.prediction_set(self.directory, self.manifests, self.state, 3, 2)
        self.assertEqual(len(result), 5)

    def test_wrong_checkpoint_prediction_binding_is_rejected(self):
        self.manifests[0]["files"]["final.pt"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "model/file identity"):
            verification.prediction_set(self.directory, self.manifests, self.state, 3, 2)

    def test_prediction_generation_cannot_include_new_updates(self):
        path = self.directory / "seed1000.json"
        receipt = verification.read_json(path)
        receipt.pop("sha256")
        receipt["fitting_updates"] = 1
        self.write_seal(path, receipt)
        self.update_manifest()
        with self.assertRaisesRegex(ValueError, "model/file identity"):
            verification.prediction_set(self.directory, self.manifests, self.state, 3, 2)


if __name__ == "__main__":
    unittest.main()
