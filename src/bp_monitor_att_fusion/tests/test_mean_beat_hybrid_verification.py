"""Independent M6 numerical and artifact checks, without model execution."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("independent_mean_beat_hybrid_verifier",
    ROOT / "scripts/verify_track1_att_fusion_mean_beat_hybrid.py")
verification = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verification)


class IndependentPipelineTests(unittest.TestCase):
    def test_selection_subject_averages_before_scoring(self):
        targets = np.zeros((2, 2))
        gbm = np.array([[-10., -10.], [10., 10.]])
        neural = np.ones((2, 2))
        selected = verification.select_weight(targets, ["a", "a"], gbm, neural)
        self.assertEqual(selected["weight"], 0.)
        self.assertEqual(len(selected["candidates"]), 11)
        raw_scores = [verification.metrics(targets, (1-w)*gbm+w*neural)["weighted_MAE"] for w in verification.WEIGHTS]
        self.assertNotEqual(verification.WEIGHTS[int(np.argmin(raw_scores))], selected["weight"])

    def test_tie_requires_more_than_one_nanounit_improvement(self):
        targets = np.zeros((1, 2))
        gbm = np.ones((1, 2))
        self.assertEqual(verification.select_weight(targets, ["a"], gbm, gbm-5e-10)["weight"], 0.)
        self.assertEqual(verification.select_weight(targets, ["a"], gbm, gbm)["weight"], 0.)
        changed = verification.select_weight(targets, ["a"], gbm, gbm-2e-8)
        self.assertEqual(changed["weight"], 1.)

    def test_calibration_uses_round_median_of_within_subject_deviations(self):
        targets = np.array([[12., 7.], [8., 3.], [100., 50.], [90., 40.], [30., 20.]])
        subjects, rounds = ["a", "a", "b", "b", "c"], [1, 2, 1, 2, 1]
        result = verification.fit_calibration(targets, subjects, rounds, ["a1", "a2", "b1", "b2", "c1"])
        self.assertEqual(result["round_offsets"], {"1": [2., 2.], "2": [-3.5, -3.5]})
        self.assertEqual(result["centre"], [30., 20.])
        self.assertEqual(result["fit_subject_ids"], ["a", "b", "c"])

    def test_missing_round_offsets_are_zero_then_recipient_centered(self):
        calibration = {"target_order": ["sbp", "dbp"], "high_bp_factor": 1.3,
                       "round_offsets": {"1": [2., 4.], "2": [-2., -4.]}, "centre": [100., 70.]}
        values = verification.pipeline(["a", "a", "b"], [1, 3, 3],
            np.array([[90., 60.], [110., 80.], [120., 80.]]), np.zeros((3, 2)), 0., calibration)
        np.testing.assert_array_equal(values["blend_round_corrected"], [[101., 72.], [99., 68.], [120., 80.]])
        np.testing.assert_array_equal(verification.subject_average(values["blend_round_corrected"], ["a", "a", "b"]),
                                      values["blend_subject_average"])
        np.testing.assert_allclose(values["blend_high_bp"], [[101.3, 72.6], [99., 68.], [126., 83.]], rtol=0, atol=1e-13)

    def test_invalid_rounds_and_duplicate_sessions_are_rejected(self):
        for rounds in ([1, 1], [1, np.nan], [1, 1.5], [1, 0]):
            with self.assertRaises(ValueError):
                verification.fit_calibration(np.ones((2, 2)), ["a", "a"], rounds, ["a1", "a2"])

    def test_bootstrap_is_whole_subject_and_recording_weighted(self):
        targets = np.zeros((4, 2))
        first = np.array([[1., 2.], [2., 4.], [3., 6.], [10., 20.]])
        subjects = ["z", "z", "z", "a"]
        result, interval = verification.bootstrap(targets, first, targets, subjects, draws=50)
        groups = [np.array([3]), np.array([0, 1, 2])]
        draws = np.random.default_rng(20261012).integers(0, 2, size=(50, 2))
        expected = []
        for draw in draws:
            rows = np.concatenate([groups[index] for index in draw])
            expected.append(list(verification.metrics(targets[rows], first[rows]).values()))
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-15)
        np.testing.assert_array_equal(interval["weighted_MAE"], np.percentile(result[:, 2], [2.5, 97.5], method="linear"))
        self.assertIn(4., result[:, 0])
        reverse, _ = verification.bootstrap(targets, targets, first, subjects, draws=50)
        np.testing.assert_array_equal(result, -reverse)

    def test_seed_diagnostics_reuse_ensemble_weight_without_reselection(self):
        subjects, rounds = ["a", "b"], [1, 1]
        targets = np.zeros((2, 2))
        calibration = verification.fit_calibration(targets, subjects, rounds, ["a1", "b1"])
        gbm = np.full((2, 2), 2.)
        seed_values = {0: np.full((2, 2), -5.), 1: np.full((2, 2), 2.), 2: np.full((2, 2), 6.)}
        ensemble = np.mean(list(seed_values.values()), axis=0)
        result, arrays = verification.recompute(targets, subjects, rounds, gbm,
            {arm: ensemble for arm in verification.ARMS}, {arm: seed_values for arm in verification.ARMS}, calibration)
        weight = result["arms"]["candidate"]["selection"]["weight"]
        self.assertNotEqual(verification.select_weight(targets, subjects, gbm, seed_values[0])["weight"], weight)
        for seed in range(3):
            expected = verification.pipeline(subjects, rounds, gbm, seed_values[seed], weight, calibration)
            np.testing.assert_array_equal(arrays[f"per_seed/candidate/seed{seed}/blend_raw"], expected["blend_raw"])
        self.assertEqual(len(result["contrasts"]), 6)
        self.assertEqual(result["primary_stage"], "blend_round_corrected")
        self.assertEqual(len(arrays), 70)
        for stage in verification.PAIRED_STAGES:
            np.testing.assert_array_equal(arrays[f"bootstrap/{stage}"], np.zeros((10000, 3)))


class ImmutableArtifactTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / "prediction.npy"
        np.save(self.path, np.ones((2, 2)), allow_pickle=False)
        self.files = {self.path.name: verification.hash_file(self.path)}

    def test_corrupt_saved_predictions_are_rejected(self):
        verification.verify_files(self.root, self.files, exact=True)
        np.save(self.path, np.zeros((2, 2)), allow_pickle=False)
        with self.assertRaisesRegex(ValueError, "checksum"):
            verification.verify_files(self.root, self.files)

    def test_unexpected_output_or_escaped_artifact_is_rejected(self):
        (self.root / "extra.npy").write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError, "inventory"):
            verification.verify_files(self.root, self.files, exact=True)
        with self.assertRaisesRegex(ValueError, "escapes"):
            verification.checked_file(self.root, "../outside", "0"*64)

    def test_modified_receipt_is_rejected(self):
        path = self.root / "receipt.json"
        value = {"status": "complete", "training_performed": False}
        verification.atomic_json(path, {**value, "sha256": verification.hash_json(value)})
        verification.sealed(path)
        verification.atomic_json(path, {**value, "training_performed": True, "sha256": verification.hash_json(value)})
        with self.assertRaisesRegex(ValueError, "seal"):
            verification.sealed(path)


if __name__ == "__main__":
    unittest.main()
