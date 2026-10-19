"""Independent numerical expectations and parity with the pinned upstream."""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bp_monitor_hybrid.blending import apply_pipeline, fit_calibration, metrics, select_blend


def train():
    # Unequal recording counts distinguish recording medians from subject medians.
    return pd.DataFrame(
        {
            "ID": ["a1", "a2", "a4", "b1", "b2"],
            "pid": ["a", "a", "a", "b", "b"],
            "round": [1, 2, 4, 1, 2],
            "sbp": [150, 140, 130, 110, 100],
            "dbp": [90, 80, 70, 70, 60],
        },
        index=[9, 4, 20, 1, 8],
    )


def heldout():
    return pd.DataFrame(
        {"ID": ["c1", "c3", "d2"], "pid": ["c", "c", "d"], "round": [1, 3, 2]},
        index=[15, 1, 8],
    )


def predictions():
    return np.array([[120, 70], [140, 90], [110, 65]]), np.array([[140, 80], [160, 100], [150, 85]])


def upstream():
    source = Path(__file__).resolve().parents[1] / "upstream" / "t1_common.py"
    spec = importlib.util.spec_from_file_location("_hybrid_blending_parity_upstream", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BlendingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.upstream = upstream()

    def setUp(self):
        self.train = train()
        self.heldout = heldout()
        self.predictions = predictions()

    def test_training_calibration_uses_subject_deviations_and_recording_medians(self):
        train = self.train
        fitted = fit_calibration(train)
        self.assertEqual(fitted["round_offsets"], {"1": [7.5, 7.5], "2": [-2.5, -2.5], "4": [-10.0, -10.0]})
        self.assertEqual(fitted["centre"], [130.0, 70.0])
        self.assertEqual(fitted["high_bp_factor"], 1.3)
        self.assertEqual(fitted["fit_recording_ids"], train.ID.tolist())
        self.assertEqual(fitted["fit_subject_ids"], ["a", "b"])
        self.assertEqual(json.loads(json.dumps(fitted, allow_nan=False)), fitted)

    def test_pipeline_stages_with_missing_round_and_singleton_subject(self):
        train = self.train
        heldout = self.heldout
        predictions = self.predictions
        gbm, nn = predictions
        stages = apply_pipeline(heldout, gbm, nn, 0.5, fit_calibration(train))
        expected = {
            "gbm_raw": gbm,
            "fusion_raw": nn,
            "blend_raw": [[130, 75], [150, 95], [130, 75]],
            "gbm_subject_average": [[130, 80], [130, 80], [110, 65]],
            "fusion_subject_average": [[150, 90], [150, 90], [150, 85]],
            "blend_subject_average": [[140, 85], [140, 85], [130, 75]],
            "blend_round_corrected": [[143.75, 88.75], [136.25, 81.25], [130, 75]],
            "blend_high_bp": [[147.875, 94.375], [138.125, 84.625], [130, 76.5]],
        }
        self.assertEqual(stages.keys(), expected.keys())
        for name, values in expected.items():
            np.testing.assert_allclose(stages[name], values, rtol=0, atol=1e-12)
        # No round correction may move a subject's mean, even with missing rounds.
        for positions in ([0, 1], [2]):
            np.testing.assert_allclose(
                stages["blend_round_corrected"][positions].mean(axis=0),
                stages["blend_subject_average"][positions].mean(axis=0),
            )

    def test_apply_ignores_heldout_targets_and_does_not_mutate_inputs(self):
        train = self.train
        heldout = self.heldout
        predictions = self.predictions
        gbm, nn = predictions
        before_gbm, before_nn = gbm.copy(), nn.copy()
        calibration = fit_calibration(train)
        before_calibration = copy.deepcopy(calibration)
        baseline = apply_pipeline(heldout, gbm, nn, 0.7, calibration)
        changed_labels = heldout.assign(sbp=[np.nan, np.inf, -9999], dbp=[np.inf, np.nan, 99999])
        other = apply_pipeline(changed_labels, gbm, nn, 0.7, calibration)
        for stage in baseline:
            np.testing.assert_array_equal(baseline[stage], other[stage])
        np.testing.assert_array_equal(gbm, before_gbm)
        np.testing.assert_array_equal(nn, before_nn)
        self.assertEqual(calibration, before_calibration)
        baseline["gbm_raw"][0, 0] = -1000
        self.assertEqual(gbm[0, 0], before_gbm[0, 0])

    def test_high_bp_stretch_leaves_below_centre_predictions_unchanged(self):
        train = self.train
        heldout = self.heldout
        raw = np.full((3, 2), [100.0, 50.0])
        stages = apply_pipeline(heldout, raw, raw, 0.0, fit_calibration(train))
        np.testing.assert_array_equal(stages["blend_high_bp"], stages["blend_round_corrected"])

    def test_subject_groups_and_output_order_survive_row_permutation(self):
        train = self.train
        heldout = self.heldout
        predictions = self.predictions
        gbm, nn = predictions
        calibration = fit_calibration(train)
        expected = apply_pipeline(heldout, gbm, nn, 0.3, calibration)
        order = [2, 0, 1]
        actual = apply_pipeline(heldout.iloc[order], gbm[order], nn[order], 0.3, calibration)
        for name in expected:
            np.testing.assert_allclose(actual[name], expected[name][order], rtol=0, atol=1e-12)

    def test_metrics_are_recording_weighted_with_sbp_first(self):
        train = self.train
        pred = train[["sbp", "dbp"]].to_numpy(dtype=float, copy=True)
        pred[:3, 0] += 10
        pred[:3, 1] -= 5
        self.assertEqual(metrics(train, pred), {"SBP_MAE": 6.0, "DBP_MAE": 3.0, "weighted_MAE": 4.8})

    def test_weight_search_evaluates_all_eleven_weights(self):
        train = self.train
        gbm = train[["sbp", "dbp"]].to_numpy(dtype=float)
        # With one recording per subject, the exact optimum is w=0.6.
        validation = train.assign(pid=train.ID)
        selected = select_blend(validation, gbm - [12, 6], gbm + [8, 4])
        self.assertAlmostEqual(selected["weight"], 0.6)
        self.assertEqual(len(selected["candidates"]), 11)
        np.testing.assert_allclose([c["weight"] for c in selected["candidates"]], np.arange(11) / 10)
        self.assertAlmostEqual(selected["candidates"][6]["weighted_MAE"], 0, delta=1e-12)
        self.assertTrue(all(set(c) == {"weight", "SBP_MAE", "DBP_MAE", "weighted_MAE"} for c in selected["candidates"]))

    def test_selection_averages_subjects_before_scoring_and_favours_lower_ties(self):
        validation = pd.DataFrame({"ID": ["a1", "a2"], "pid": ["a", "a"], "sbp": [120, 120], "dbp": [70, 70]})
        # Raw-row scoring would select w=1. All weights tie after subject averaging.
        selected = select_blend(validation, np.array([[100, 70], [140, 70]]), np.array([[120, 70], [120, 70]]))
        self.assertEqual(selected["weight"], 0.0)
        self.assertTrue(all(abs(c["weighted_MAE"]) <= 1e-12 for c in selected["candidates"]))

    def test_sub_nanounit_improvements_do_not_change_selected_weight(self):
        train = self.train
        labels = train[["sbp", "dbp"]].to_numpy(dtype=float)
        validation = train.assign(pid=train.ID)
        selected = select_blend(validation, labels + 5e-10, labels)
        self.assertEqual(selected["weight"], 0.0)

    def test_every_stage_matches_pinned_upstream(self):
        train = self.train
        heldout = self.heldout
        predictions = self.predictions
        upstream = self.upstream
        gbm, nn = predictions
        weight = 0.4
        calibration = fit_calibration(train)
        offset = upstream.round_offsets(train)
        np.testing.assert_allclose(list(calibration["round_offsets"].values()), offset.to_numpy())
        subject = upstream.subject_average(heldout, (1 - weight) * gbm + weight * nn)
        corrected = upstream.add_round_offsets(heldout, subject, offset)
        expected_high = upstream.stretch_high(corrected, train[["sbp", "dbp"]].median().to_numpy(), 1.3)
        actual = apply_pipeline(heldout, gbm, nn, weight, calibration)
        np.testing.assert_allclose(actual["blend_subject_average"], subject, rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual["blend_round_corrected"], corrected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual["blend_high_bp"], expected_high, rtol=0, atol=1e-12)
        pred = train[["sbp", "dbp"]].to_numpy() + np.arange(10).reshape(5, 2)
        actual_metrics, upstream_metrics = metrics(train, pred), upstream.score(train, pred)
        self.assertEqual(actual_metrics["SBP_MAE"], upstream_metrics["MAE_SBP"])
        self.assertEqual(actual_metrics["DBP_MAE"], upstream_metrics["MAE_DBP"])
        self.assertEqual(actual_metrics["weighted_MAE"], upstream_metrics["MAE"])

    def test_weight_search_matches_pinned_upstream(self):
        train = self.train
        upstream = self.upstream
        rng = np.random.default_rng(2026)
        labels = train[["sbp", "dbp"]].to_numpy()
        gbm, nn = labels + rng.normal(0, 8, labels.shape), labels + rng.normal(0, 11, labels.shape)
        selected = select_blend(train, gbm, nn)
        best, best_weight = np.inf, 0.0
        for candidate, weight in zip(selected["candidates"], np.arange(0, 1.01, 0.1)):
            score = upstream.score(train, upstream.subject_average(train, (1 - weight) * gbm + weight * nn))["MAE"]
            self.assertAlmostEqual(candidate["weighted_MAE"], score, delta=1e-12)
            if score < best - 1e-9:
                best, best_weight = score, weight
        self.assertEqual(selected["weight"], best_weight)

    def _check_apply_rejects_invalid_prediction_arrays(self, bad_pred):
        train = self.train
        heldout = self.heldout
        predictions = self.predictions
        with self.assertRaisesRegex(ValueError, "shape|finite"):
            apply_pipeline(heldout, bad_pred, predictions[1], 0.5, fit_calibration(train))

    def _check_apply_rejects_invalid_weights(self, weight):
        train = self.train
        heldout = self.heldout
        predictions = self.predictions
        with self.assertRaisesRegex(ValueError, "weight"):
            apply_pipeline(heldout, *predictions, weight, fit_calibration(train))

    def _check_apply_rejects_ambiguous_or_invalid_recording_groups(self, column, values):
        train = self.train
        heldout = self.heldout
        predictions = self.predictions
        with self.assertRaises(ValueError):
            apply_pipeline(heldout.assign(**{column: values}), *predictions, 0.5, fit_calibration(train))

    def _check_apply_rejects_nonfinite_or_invalid_calibration(self, key, value):
        train = self.train
        heldout = self.heldout
        predictions = self.predictions
        calibration = fit_calibration(train)
        calibration[key] = value
        with self.assertRaises(ValueError):
            apply_pipeline(heldout, *predictions, 0.5, calibration)

    def test_fitting_and_scoring_reject_missing_targets(self):
        train = self.train
        with self.assertRaisesRegex(ValueError, "finite"):
            fit_calibration(train.assign(sbp=np.nan))
        with self.assertRaisesRegex(ValueError, "Missing target"):
            metrics(train.drop(columns="dbp"), np.ones((len(train), 2)))


def _parameter_case(method_name, arguments):
    """Expose each input case as a separate standard-library unittest test."""
    def run_case(self):
        getattr(self, method_name)(*arguments)
    return run_case


_PARAMETER_CASES = {
    '_check_apply_rejects_invalid_prediction_arrays': [np.ones((2, 2)), np.ones((3, 1)), [[1, 2], [3, np.nan], [4, 5]], [[1, 2], [3, 4], [np.inf, 5]]],
    '_check_apply_rejects_invalid_weights': [-0.01, 1.01, np.nan, np.inf, [0.5]],
    '_check_apply_rejects_ambiguous_or_invalid_recording_groups': [("ID", ["same", "same", "other"]), ("ID", ["", "c3", "d2"]), ("pid", [None, "c", "d"]), ("round", [1, 1, 2]), ("round", [1, np.nan, 2]), ("round", [1, 1.5, 2])],
    '_check_apply_rejects_nonfinite_or_invalid_calibration': [("centre", [np.inf, 80]), ("round_offsets", {"1": [0, np.nan]}), ("high_bp_factor", 1.4), ("round_offsets", {"01": [0, 0]}), ("fit_recording_ids", ["same", "same"]), ("centre", np.array([120, 80]))],
}
for _method, _cases in _PARAMETER_CASES.items():
    for _number, _arguments in enumerate(_cases, start=1):
        if not isinstance(_arguments, tuple):
            _arguments = (_arguments,)
        _name = _method.replace("_check_", "test_", 1) + f"_{_number}"
        setattr(BlendingTests, _name, _parameter_case(_method, _arguments))


if __name__ == "__main__":
    unittest.main()
