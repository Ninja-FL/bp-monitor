"""Independent full-data final-submission acceptance arithmetic and guards."""
from __future__ import annotations

import copy
import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("independent_mean_beat_final_verifier",
    ROOT / "scripts/verify_track1_att_fusion_mean_beat_final.py")
verification = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verification)


class FinalArithmeticTests(unittest.TestCase):
    def test_full_cohort_union_and_official_order(self):
        counts = verification.validate_cohorts(["a1", "b1"], ["a", "b"], [1, 1], [[110, 70], [120, 80]],
            ["c1"], ["c"], [1], ["c1"], frozen_train_ids=["a1"], frozen_validation_ids=["b1"], full=False)
        self.assertEqual(counts, {"train_recordings": 2, "train_subjects": 2, "test_recordings": 1, "test_subjects": 1})

    def test_missing_validation_subject_in_final_refit_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "union"):
            verification.validate_cohorts(["a1"], ["a"], [1], [[110, 70]], ["c1"], ["c"], [1], ["c1"],
                frozen_train_ids=["a1"], frozen_validation_ids=["b1"], full=False)

    def test_test_identity_reordering_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "official competition order"):
            verification.validate_cohorts(["a1", "b1"], ["a", "b"], [1, 1], [[110, 70], [120, 80]],
                ["c1", "c2"], ["c", "c"], [1, 2], ["c2", "c1"],
                frozen_train_ids=["a1"], frozen_validation_ids=["b1"], full=False)

    def test_training_test_subject_overlap_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            verification.validate_cohorts(["a1", "b1"], ["a", "b"], [1, 1], [[110, 70], [120, 80]],
                ["a2"], ["a"], [2], ["a2"], frozen_train_ids=["a1"], frozen_validation_ids=["b1"], full=False)

    def test_calibration_medians_and_recipient_round_centering(self):
        calibration = verification.fit_calibration([[112, 72], [108, 68], [130, 90]],
            ["a", "a", "b"], [1, 2, 1], ["a1", "a2", "b1"])
        self.assertEqual(calibration["round_offsets"], {"1": [1., 1.], "2": [-2., -2.]})
        self.assertEqual(calibration["centre"], [112., 72.])
        values = np.array([[100., 60.], [120., 80.], [130., 90.]])
        result = verification.pipeline(["c", "c", "d"], [1, 3, 2], ["c1", "c3", "d2"],
            values, values, calibration)
        np.testing.assert_allclose(result["blend_round_corrected"], [[110.5, 70.5], [109.5, 69.5], [130, 90]])
        np.testing.assert_allclose(verification.subject_average(result["blend_round_corrected"], ["c", "c", "d"]),
            result["blend_subject_average"])
        np.testing.assert_allclose(result["blend_high_bp"], [[110.5, 70.5], [109.5, 69.5], [135.4, 95.4]])

    def test_weight_is_frozen_and_never_reselected(self):
        calibration = verification.fit_calibration([[110, 70]], ["a"], [1], ["a1"])
        with self.assertRaisesRegex(ValueError, "validation-selected blend"):
            verification.pipeline(["c"], [1], ["c1"], [[110, 70]], [[120, 80]], calibration, weight=.6)
        result = verification.pipeline(["c"], [1], ["c1"], [[110, 70]], [[120, 80]], calibration)
        np.testing.assert_allclose(result["blend_raw"], [[117., 77.]])

    def test_five_view_inverse_transform_then_float64_seed_average(self):
        views = np.random.default_rng(2).normal(size=(5, 5, 3, 2)).astype(np.float32)
        target = {"bp_center": [115.95759582519531, 75.6153335571289], "bp_scale": 12.}
        per_seed = views.mean(axis=1) * np.float32(12) + np.asarray(target["bp_center"], np.float32)
        ensemble = verification.neural_ensemble(views, per_seed, target)
        self.assertEqual(ensemble.dtype, np.float64)
        np.testing.assert_array_equal(ensemble, per_seed.astype(np.float64).mean(axis=0))
        changed = per_seed.copy()
        changed[0, 0, 0] += np.float32(.001)
        with self.assertRaisesRegex(ValueError, "five-view"):
            verification.neural_ensemble(views, changed, target)

    def test_missing_seed_or_float64_views_rejected(self):
        views = np.zeros((5, 5, 2, 2), np.float32)
        target = {"bp_center": [100., 70.], "bp_scale": 12.}
        per_seed = np.tile(np.array([[100., 70.]], np.float32), (5, 2, 1))
        for invalid in (views[:4], views.astype(np.float64), np.full_like(views, np.nan)):
            with self.assertRaises(ValueError):
                verification.neural_ensemble(invalid, per_seed, target)

    def test_schedule_is_first_eleven_epochs_of_full_cycle(self):
        first = verification.schedule_value(0)
        self.assertAlmostEqual(first["learning_rate"], .002 / 25.)
        self.assertAlmostEqual(first["beta1"], .95)
        last = verification.schedule_value(626)
        compressed_last = verification.schedule_value(626, total_steps=627)
        self.assertGreater(last["learning_rate"], .001)
        self.assertAlmostEqual(compressed_last["learning_rate"], .002 / 25. / 10000.)

    def test_compressed_schedule_history_rejected(self):
        history = {"epochs": [{"epoch": epoch, "rows_seen": 3620, "optimizer_steps": 57,
            "complete_epoch": True, "validation": None, "test_metrics": None} for epoch in range(1, 12)],
            "steps": []}
        for index in range(627):
            used, next_value = verification.schedule_value(index), verification.schedule_value(index + 1)
            history["steps"].append({"step": index + 1, "epoch": index // 57 + 1,
                "rows": 36 if index % 57 == 56 else 64, "learning_rate_used": used["learning_rate"],
                "learning_rate_next": next_value["learning_rate"], "beta1_used": used["beta1"]})
        verification.verify_history(history)
        history["steps"][-1]["learning_rate_used"] = verification.schedule_value(626, total_steps=627)["learning_rate"]
        with self.assertRaisesRegex(ValueError, "32-epoch schedule prefix"):
            verification.verify_history(history)

    def test_train_only_sample_statistics_with_missing_columns(self):
        frame = {"ID": ["a1", "b1", "c1"], "pid": ["a", "b", "c"],
                 "sbp": [110., 120., 130.], "dbp": [70., 80., 90.],
                 "x": [1., 2., 3.], "missing": [np.nan] * 3, "single": [2., np.nan, np.nan]}
        state = {"bp_scale": 12., "training_rows": 3, "training_subjects": 3,
            "training_ids_sha256": verification.hash_json(frame["ID"]), "bp_center": [120., 80.],
            "columns": {"tab": ["x", "missing"], "acc": ["single"]}}
        state["stats"] = verification.preprocessing_statistics(frame, state["columns"])
        self.assertEqual(state["stats"]["tab"]["std_plus_epsilon"], [1.000001, None])
        self.assertEqual(state["stats"]["acc"]["std_plus_epsilon"], [None])
        # A DataFrame supplies number of rows rather than dictionary width.
        import pandas as pd
        verification.verify_preprocessing(state, pd.DataFrame(frame), full=False)
        altered = copy.deepcopy(state)
        altered["stats"]["tab"]["mean"][0] = 1.5
        with self.assertRaisesRegex(ValueError, "Training-only"):
            verification.verify_preprocessing(altered, pd.DataFrame(frame), full=False)


class FinalArtifactTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write_submission(self, rows):
        path = self.root / "sub_blend.csv"
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["ID", "Predicted_SBP", "Predicted_DBP"])
            writer.writerows(rows)
        return path

    def test_official_submission_rounding(self):
        values = np.array([[110.123, 70.456], [122.9, 81.1]])
        path = self.write_submission([["a1", 110.12, 70.46], ["a2", 122.9, 81.1]])
        result = verification.verify_submission(path, ["a1", "a2"], values)
        self.assertEqual(result["rows"], 2)
        self.assertTrue(result["official_order"])

    def test_raw_metadata_reconstruction_preserves_loader_parser_and_missing_features(self):
        import pandas as pd
        path = self.root / "features.csv"
        path.write_text("ID,pid,sex,height,weight,med_his,med_today,med_type,signal\n"
            "subject_0001_1,0001,male,200,80,yes,no,2,0.30000000000000004\n"
            "subject_0002_1,0002,female,160,64,no,yes,unknown,1\n")
        actual = verification.reconstruct_features(path, ["signal", "missing_signal"])
        np.testing.assert_array_equal(actual["male"], [1, 0])
        np.testing.assert_array_equal(actual["bmi"], [20., 64. / (1.6 ** 2)])
        np.testing.assert_array_equal(actual["med_his_yes"], [1, 0])
        np.testing.assert_array_equal(actual["med_today_yes"], [0, 1])
        self.assertEqual(actual["pid"].tolist(), ["0001", "0002"])
        self.assertEqual(actual["med_type_num"].iloc[0], 2.)
        self.assertTrue(np.isnan(actual["med_type_num"].iloc[1]))
        self.assertTrue(actual["missing_signal"].isna().all())
        self.assertEqual(actual["signal"].iloc[0], pd.read_csv(path)["signal"].iloc[0])
        self.assertNotEqual(actual["signal"].iloc[0], pd.read_csv(path, float_precision="round_trip")["signal"].iloc[0])
        self.assertEqual(actual.columns[-6:].tolist(), ["male", "bmi", "med_his_yes", "med_today_yes", "med_type_num", "missing_signal"])

    def test_swapped_submission_targets_rejected(self):
        path = self.write_submission([["a1", 70, 110]])
        with self.assertRaisesRegex(ValueError, "Rounded SBP"):
            verification.verify_submission(path, ["a1"], [[110, 70]])

    def test_wrong_submission_rounding_rejected(self):
        path = self.write_submission([["a1", 110.13, 70.45]])
        with self.assertRaisesRegex(ValueError, "two-decimal"):
            verification.verify_submission(path, ["a1"], [[110.123, 70.456]])

    def test_duplicate_or_reordered_submission_ids_rejected(self):
        path = self.write_submission([["a2", 110, 70], ["a1", 110, 70]])
        with self.assertRaisesRegex(ValueError, "ID order"):
            verification.verify_submission(path, ["a1", "a2"], [[110, 70], [110, 70]])

    def test_checksum_change_and_extra_file_rejected(self):
        path = self.root / "model.pt"
        path.write_bytes(b"model")
        files = {path.name: verification.hash_file(path)}
        verification.verify_files(self.root, files, exact=True)
        (self.root / "extra").write_text("extra")
        with self.assertRaisesRegex(ValueError, "inventory"):
            verification.verify_files(self.root, files, exact=True)
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            verification.verify_files(self.root, files)

    def test_root_escape_rejected(self):
        with self.assertRaisesRegex(ValueError, "escapes"):
            verification.checked_file(self.root, "../other", "0" * 64)

    def test_tampered_seal_rejected(self):
        path = self.root / "bundle.json"
        value = {"status": "complete", "weight": verification.WEIGHT}
        path.write_text(verification.json.dumps({**value, "sha256": verification.hash_json(value)}))
        verification.sealed(path)
        path.write_text(verification.json.dumps({**value, "weight": .6, "sha256": verification.hash_json(value)}))
        with self.assertRaisesRegex(ValueError, "seal"):
            verification.sealed(path)


if __name__ == "__main__":
    unittest.main()
