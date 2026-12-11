"""Leakage and scoring checks without additional scientific estimator fits."""
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from bp_monitor_report.classical_data import fold_plan
from bp_monitor_report.classical_training import FitRecorder, age_pipeline, count_records
from bp_monitor_report.classical_utils import array_hash, metrics, prediction_mean


class MeanAge:
    def __init__(self, value):
        self.value = value

    def predict(self, frame, **kwargs):
        return np.full(len(frame), self.value, dtype=np.float64)


class RecordingAgeFits:
    def __init__(self):
        self.fits = []

    def fit(self, key, frame, heldout, columns, target, parameters, **metadata):
        self.fits.append((key, frame.ID.tolist(), frame.age.tolist(), heldout.ID.tolist()))
        return MeanAge(frame.age.mean())


class TrainingContractTests(unittest.TestCase):
    def test_ensemble_scores_predictions_not_average_seed_errors(self):
        truth = np.array([[100., 70.]])
        seeds = [truth + 3, truth - 3, truth]
        self.assertEqual(metrics(truth, prediction_mean(seeds))["weighted_MAE"], 0.)
        self.assertGreater(np.mean([metrics(truth, p)["weighted_MAE"] for p in seeds]), 0.)

    def test_ensemble_requires_all_three_seeds_and_finite_predictions(self):
        with self.assertRaises(ValueError):
            prediction_mean([np.zeros((2, 2))])
        with self.assertRaises(ValueError):
            prediction_mean([np.full((2, 2), np.nan)] * 3)

    def test_matrix_identity_includes_order_shape_and_dtype(self):
        a = np.arange(6, dtype=np.float64).reshape(2, 3)
        self.assertNotEqual(array_hash(a), array_hash(a[:, ::-1]))
        self.assertNotEqual(array_hash(a), array_hash(a.reshape(3, 2)))
        self.assertNotEqual(array_hash(a), array_hash(a.astype(np.float32)))

    def test_metrics_reject_missing_rows_and_nonfinite_targets(self):
        with self.assertRaises(ValueError):
            metrics(np.zeros((2, 2)), np.zeros((1, 2)))
        with self.assertRaises(ValueError):
            metrics(np.full((1, 2), np.nan), np.zeros((1, 2)))

    def test_fit_population_guard_rejects_subject_leakage_before_estimator(self):
        train = pd.DataFrame({"ID": ["a1"], "pid": ["a"], "x": [1.], "sbp": [110.]})
        overlap = train.copy()
        unknown = train.assign(ID="b1", pid="b")
        with tempfile.TemporaryDirectory() as directory:
            recorder = FitRecorder(directory, ["a"])
            with self.assertRaisesRegex(ValueError, "overlap"):
                recorder._record("x", train, overlap, ["x"], "sbp", {}, {})
            with self.assertRaisesRegex(ValueError, "nontraining"):
                recorder._record("x", unknown, train, ["x"], "sbp", {}, {})

    def test_age_oof_excludes_heldout_targets_and_external_changes_do_not_change_fits(self):
        train = pd.DataFrame({"ID": [f"r{i}" for i in range(40)],
                              "pid": [f"s{i//2}" for i in range(40)],
                              "age": np.arange(40, dtype=float) + 20,
                              "signal": np.arange(40, dtype=float)})
        validation = pd.DataFrame({"ID": ["v1", "v2"], "pid": ["v", "v"],
                                   "age": [30., 30.], "signal": [1., 2.]})
        plan = fold_plan(train, 5, 7)
        first, second = RecordingAgeFits(), RecordingAgeFits()
        with patch("bp_monitor_report.classical_training.AGE_FEATURES", ["signal"]):
            oof, held, full = age_pipeline(train, validation, plan, first, "top")
            changed = validation.assign(age=[999., -999.], signal=[9999., -9999.])
            other, _, _ = age_pipeline(train, changed, plan, second, "top")
        self.assertEqual(first.fits, second.fits)
        np.testing.assert_array_equal(oof, other)
        np.testing.assert_array_equal(held, np.full(2, train.age.mean()))
        for fold in plan['folds']:
            expected = train.iloc[fold['train_indices']].age.mean()
            np.testing.assert_array_equal(oof[fold['heldout_indices']], np.full(len(fold['heldout_indices']), expected))
            self.assertFalse(set(fold['train_subjects']) & set(fold['heldout_subjects']))
        self.assertTrue(np.any(oof != full.value))
        with self.assertRaisesRegex(ValueError, "row order"):
            age_pipeline(train.iloc[::-1], validation, plan, RecordingAgeFits(), "top")

    def test_accounting_rejects_partial_primary_pair(self):
        record = {"kind": "bp", "role": "standard", "origin": "trained",
                  "method": "C01", "seed": 0, "target": "sbp"}
        with self.assertRaisesRegex(ValueError, "target"):
            count_records([record])


if __name__ == "__main__":
    unittest.main()
