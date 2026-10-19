"""Synthetic checks of the independent updated-GBM/Mean-Beats acceptance path."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("updated_gbm_mean_beats_independent_verifier",
    ROOT / "scripts/verify_track1_att_fusion_updated_gbm_mean_beats.py")
verification = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verification)


def calibration(offsets=None, centre=(100., 60.)):
    return {"round_offsets": offsets or {}, "centre": list(centre)}


class ScientificAcceptanceTests(unittest.TestCase):
    def test_selection_includes_round_correction(self):
        targets = np.array([[0., 0.], [0., 0.], [10., 10.]])
        subjects, rounds = ["a"] * 3, [1, 2, 3]
        gbm, neural = np.zeros((3, 2)), np.full((3, 2), 10.)
        fitted = calibration({"1": [2., 2.], "2": [-1., -1.], "3": [-1., -1.]})
        selected = verification.select_weight(targets, subjects, rounds, gbm, neural, fitted)
        uncorrected = verification.select_weight(targets, subjects, rounds, gbm, neural, calibration())
        self.assertEqual(selected["weight"], .1)
        self.assertEqual(uncorrected["weight"], 0.)
        self.assertEqual(len(selected["candidates"]), 11)

    def test_selection_uses_subject_mean_not_each_recording(self):
        gbm = np.array([[-10., -10.], [10., 10.]])
        neural, targets = np.ones((2, 2)), np.zeros((2, 2))
        same = verification.select_weight(targets, ["a", "a"], [1, 2], gbm, neural, calibration())
        separate = verification.select_weight(targets, ["a", "b"], [1, 1], gbm, neural, calibration())
        self.assertEqual(same["weight"], 0.)
        self.assertNotEqual(separate["weight"], same["weight"])

    def test_ties_retain_smaller_weight(self):
        target, gbm = np.zeros((1, 2)), np.ones((1, 2))
        for neural in (gbm, gbm - 5e-10):
            result = verification.select_weight(target, ["a"], [1], gbm, neural, calibration())
            self.assertEqual(result["weight"], 0.)
        improved = verification.select_weight(target, ["a"], [1], gbm, gbm - 2e-8, calibration())
        self.assertEqual(improved["weight"], 1.)

    def test_recipient_rounds_are_centered_and_missing_offsets_are_zero(self):
        values = np.array([[110., 70.], [110., 70.], [120., 80.]])
        fitted = calibration({"1": [2., 4.], "2": [-2., -4.]})
        actual = verification.apply_rounds(values, ["a", "a", "b"], [1, 3, 3], fitted)
        np.testing.assert_array_equal(actual, [[111., 72.], [109., 68.], [120., 80.]])
        np.testing.assert_array_equal(verification.subject_average(actual, ["a", "a", "b"]), values)

    def test_stretch_follows_correction_and_below_median_is_unchanged(self):
        fitted = calibration({"1": [2., 2.], "2": [-2., -2.]})
        gbm = np.array([[100., 60.], [100., 60.]])
        stages = verification.pipeline(["a", "a"], [1, 2], gbm, gbm, 0., fitted)
        np.testing.assert_array_equal(stages["blend_round_corrected"], [[102., 62.], [98., 58.]])
        np.testing.assert_allclose(stages["blend_high_bp_1_3"], [[102.6, 62.6], [98., 58.]])
        np.testing.assert_allclose(stages["blend_high_bp_1_7"], [[103.4, 63.4], [98., 58.]])
        self.assertEqual(set(stages), set(verification.STAGES))

    def test_unregistered_weight_stretch_or_invalid_predictions_are_rejected(self):
        values = np.array([[110., 70.]])
        with self.assertRaisesRegex(ValueError, "weight"):
            verification.pipeline(["a"], [1], values, values, .25, calibration())
        with self.assertRaisesRegex(ValueError, "transformation"):
            verification.stretch(values, [100., 60.], 2.)
        with self.assertRaisesRegex(ValueError, "finite"):
            verification.pipeline(["a"], [1], values * np.nan, values, 0., calibration())

    def test_bootstrap_resamples_whole_subjects_with_recording_weights(self):
        subjects = ["z", "z", "z", "a"]
        target = np.zeros((4, 2))
        candidate = np.array([[1., 2.], [2., 4.], [3., 6.], [10., 20.]])
        samples, result = verification.paired_bootstrap(target, candidate, target, subjects, draws=50)
        indices = np.random.default_rng(20261019).integers(0, 2, size=(50, 2))
        grouped = [np.array([3]), np.array([0, 1, 2])]
        expected = []
        for draw in indices:
            rows = np.concatenate([grouped[index] for index in draw])
            expected.append(list(verification.metrics(target[rows], candidate[rows]).values()))
        np.testing.assert_allclose(samples, expected, atol=1e-15, rtol=0)
        self.assertEqual(result["point_delta"], verification.metrics(target, candidate))
        self.assertEqual(result["ci_low"]["weighted_MAE"], np.percentile(samples[:, 2], 2.5))
        reverse, _ = verification.paired_bootstrap(target, target, candidate, subjects, draws=50)
        np.testing.assert_array_equal(samples, -reverse)

    def test_calibration_depends_only_on_supplied_training_labels(self):
        target = np.array([[102., 62.], [98., 58.], [112., 72.], [108., 68.]])
        subjects, rounds, ids = ["a", "a", "b", "b"], [1, 2, 1, 2], ["a1", "a2", "b1", "b2"]
        fitted = verification.science.fit_calibration(target, subjects, rounds, ids)
        self.assertEqual(fitted["round_offsets"], {"1": [2., 2.], "2": [-2., -2.]})
        self.assertEqual(fitted["centre"], [105., 65.])
        self.assertEqual(fitted["fit_recording_ids"], ids)

    def test_final_calibration_refits_without_test_reselection(self):
        inputs = {}
        for role, ids, subjects, targets in (
                ("train", ["a1", "a2"], ["a", "a"], [[102., 62.], [98., 58.]]),
                ("validation", ["b1", "b2"], ["b", "b"], [[122., 82.], [118., 78.]]),
                ("all_labelled", ["a1", "a2", "b1", "b2"], ["a", "a", "b", "b"],
                 [[102., 62.], [98., 58.], [122., 82.], [118., 78.]])):
            inputs[role + "_ids"] = np.array(ids)
            inputs[role + "_subjects"] = np.array(subjects)
            inputs[role + "_rounds"] = np.tile([1, 2], len(ids) // 2)
            inputs[role + "_targets"] = np.array(targets)
        inputs.update(test_ids=np.array(["c1"]), test_subjects=np.array(["c"]), test_rounds=np.array([1]))
        for source in ("original_gbm", "updated_gbm", "updated_fusion", "mean_beats"):
            inputs[source + "_validation"] = np.array([[120., 80.], [120., 80.]])
            inputs[source + "_test"] = np.array([[125., 85.]])
        first = verification.independently_recompute(inputs)
        self.assertEqual(first["calibration"]["development"]["centre"], [100., 60.])
        self.assertEqual(first["calibration"]["final"]["centre"], [110., 70.])
        inputs["mean_beats_test"] = np.array([[150., 90.]])
        second = verification.independently_recompute(inputs)
        self.assertEqual(first["selection"], second["selection"])
        self.assertEqual(first["metrics"], second["metrics"])
        self.assertEqual(first["selection"]["arms"][verification.ARMS[2]]["weight"], 0.)
        for name in ("primary", "secondary"):
            np.testing.assert_array_equal(first["bootstrap"][name], np.zeros((10000, 3)))


class ArtifactAcceptanceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_official_csv_order_and_rounding(self):
        values = np.array([[120.1234, 80.1234], [110.9876, 70.9876]])
        data = verification.submission_bytes(["b", "a"], values, ["a", "b"])
        self.assertEqual(data.decode(), "ID,Predicted_SBP,Predicted_DBP\na,110.99,70.99\nb,120.12,80.12\n")
        path = self.root / "sub.csv"
        path.write_bytes(data)
        self.assertEqual(verification.check_submission(path, ["b", "a"], values, ["a", "b"])["rows"], 2)
        path.write_bytes(data.replace(b"110.99", b"111.99"))
        with self.assertRaisesRegex(ValueError, "bytes"):
            verification.check_submission(path, ["b", "a"], values, ["a", "b"])

    def test_duplicate_missing_ids_and_swapped_bp_are_rejected(self):
        values = np.array([[120., 80.], [110., 70.]])
        for ids, expected in ((["a", "a"], ["a", "b"]), (["a", "c"], ["a", "b"])):
            with self.assertRaisesRegex(ValueError, "IDs"):
                verification.submission_bytes(ids, values, expected)
        with self.assertRaisesRegex(ValueError, "ordering"):
            verification.submission_bytes(["a", "b"], values[:, ::-1], ["a", "b"])

    def test_identity_reordering_is_detected(self):
        verification.check_identity(["a1", "b1"], ["a", "b"], ["a1", "b1"], ["a", "b"], "validation")
        with self.assertRaisesRegex(ValueError, "recording IDs"):
            verification.check_identity(["b1", "a1"], ["b", "a"], ["a1", "b1"], ["a", "b"], "validation")

    def test_source_corruption_and_unexpected_array_keys_are_detected(self):
        path = self.root / "source.npy"
        path.write_bytes(b"original")
        digest = verification.hash_file(path)
        verification.bound_reference(path, digest)
        path.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "checksum"):
            verification.bound_reference(path, digest)
        with self.assertRaisesRegex(ValueError, "inventory"):
            verification.validate_npz({"targets": np.ones((2, 2)), "test_targets": np.zeros((2, 2))},
                                      {"targets": np.ones((2, 2))}, "source")

    def test_archive_md5_and_source_permutation_are_verified(self):
        import hashlib
        path = self.root / "source.csv"
        path.write_bytes(b"abc")
        manifest = self.root / "checksums.md5"
        manifest.write_text(hashlib.md5(b"abc").hexdigest() + "  source.csv\n")
        self.assertEqual(verification.check_archive_checksums(manifest)["checked_files"], 1)
        path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "MD5"):
            verification.check_archive_checksums(manifest)
        np.testing.assert_array_equal(verification.reorder(["b", "a"], ["a", "b"], "test"), [1, 0])
        with self.assertRaisesRegex(ValueError, "population"):
            verification.reorder(["b", "b"], ["a", "b"], "test")

    def test_numerical_reduction_tolerance_without_disabling_identity_checks(self):
        expected = {"predictions": np.array([[120., 80.]]), "ids": np.array(["a"])}
        actual = {"predictions": expected["predictions"] + 1e-13, "ids": np.array(["a"])}
        verification.compare_numeric_npz(actual, expected, "independent")
        actual["predictions"] += .001
        with self.assertRaisesRegex(ValueError, "numerical"):
            verification.compare_numeric_npz(actual, expected, "independent")
        actual = {"predictions": expected["predictions"], "ids": np.array(["b"])}
        with self.assertRaisesRegex(ValueError, "Exact"):
            verification.compare_numeric_npz(actual, expected, "independent")

    def test_sealed_receipt_tampering_is_rejected(self):
        value = {"status": "passed", "new_model_fits": 0}
        verification.write_receipt(self.root, value)
        path = self.root / "verification.json"
        verification.sealed(path)
        path.write_text(path.read_text().replace('"new_model_fits": 0', '"new_model_fits": 1'))
        with self.assertRaisesRegex(ValueError, "seal"):
            verification.sealed(path)


if __name__ == "__main__":
    unittest.main()
