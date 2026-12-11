"""Synthetic tests for frozen postprocessing and paired subject uncertainty."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from bp_monitor_report import final_analysis as analysis


def source_metric_fixture():
    conditions = ("N01-01", "N02-01", "N03-01", "N03-02", "N03-03", "N03-04",
                  "N04-01", "N04-02", "N04-03", "N04-04", "N05-01", "N06-01",
                  "N07-01", "N08-01", "N09-01", "N10-01")
    return {"classical": {f"C{i:02d}": {"name": f"Classical {i}"} for i in range(10)},
            "candidates": {name: {"name": name, "architecture_id": name.split("-")[0],
                "condition_id": name, "main_policy": "final" if name in ("N02-01", "N03-01", "N04-01") else "best_validation_selected",
                "epochs": {"main": {"0": 1}, "final": {"0": 2}}} for name in conditions}}


class FinalAnalysisTests(unittest.TestCase):
    def calibration(self):
        return analysis.fit_calibration(np.array([[120., 80.], [100., 60.], [140., 90.]]),
                                        ["a", "a", "b"], [1, 2, 1], ["a1", "a2", "b1"])

    def test_round_offsets_use_training_subject_deviations_and_recording_medians(self):
        result = self.calibration()
        self.assertEqual(result["round_offsets"], {"1": [5., 5.], "2": [-10., -10.]})
        self.assertEqual(result["target_medians"], [120., 80.])
        self.assertEqual(result["fit_ids"], ["a1", "a2", "b1"])
        self.assertEqual(result["fit_subjects"], ["a", "b"])
        self.assertFalse(result["validation_labels_used"])

    def test_correction_preserves_recipient_mean_with_missing_and_unseen_rounds(self):
        raw = np.array([[130., 80.], [110., 70.], [100., 60.]])
        stages = analysis.pipeline_stages(raw, ["c", "c", "d"], [1, 2, 3], self.calibration())
        np.testing.assert_array_equal(stages["subject_average"], [[120., 75.], [120., 75.], [100., 60.]])
        np.testing.assert_array_equal(stages["round_corrected"], [[127.5, 82.5], [112.5, 67.5], [100., 60.]])
        np.testing.assert_array_equal(analysis.subject_average(stages["round_corrected"], ["c", "c", "d"]),
                                      stages["subject_average"])
        np.testing.assert_array_equal(raw, stages["raw"])

    def test_stretch_is_target_specific_above_training_median_only(self):
        raw = np.array([[130., 80.], [110., 70.], [100., 60.]])
        stages = analysis.pipeline_stages(raw, ["c", "c", "d"], [1, 2, 3], self.calibration())
        np.testing.assert_allclose(stages["stretch_1p3"], [[129.75, 83.25], [112.5, 67.5], [100., 60.]], atol=1e-12)
        np.testing.assert_allclose(stages["stretch_1p7"], [[132.75, 84.25], [112.5, 67.5], [100., 60.]], atol=1e-12)

    def test_bootstrap_retains_recording_weights_and_subject_multiplicities(self):
        subjects = np.array(["a", "a", "b"])
        plan = analysis.draw_subjects(subjects, draws=100, seed=7)
        targets = np.zeros((3, 2))
        prediction = np.array([[1., 2.], [3., 6.], [10., 20.]])
        actual = analysis.bootstrap_metrics(targets, np.stack([prediction, prediction + 1.]), plan)
        expected = []
        for draw in plan["draw_indices"]:
            rows = np.concatenate([np.flatnonzero(subjects == plan["subjects"][index]) for index in draw])
            expected.append([analysis.metric_values(targets[rows], values[rows]) for values in (prediction, prediction + 1.)])
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        mixed = np.flatnonzero(np.all(np.sort(plan["draw_indices"], axis=1) == [0, 1], axis=1))[0]
        self.assertAlmostEqual(actual[mixed, 0, 0], 14 / 3)
        self.assertNotEqual(actual[mixed, 0, 0], (2 + 10) / 2)
        duplicated = np.flatnonzero(np.all(plan["draw_indices"] == [0, 0], axis=1))[0]
        self.assertEqual(plan["sample_record_counts"][duplicated], 4)

    def test_bootstrap_uses_sorted_subjects_and_exact_frozen_rng_draws(self):
        plan = analysis.draw_subjects(["z", "a", "z", "m"], draws=25, seed=20261022)
        self.assertEqual(plan["subjects"].tolist(), ["a", "m", "z"])
        np.testing.assert_array_equal(plan["draw_indices"], np.random.default_rng(20261022).integers(0, 3, size=(25, 3)))
        np.testing.assert_array_equal(plan["record_counts"], [1, 1, 2])
        np.testing.assert_array_equal(plan["multiplicities"].sum(axis=1), np.full(25, 3))

    def test_paired_identical_rows_have_zero_difference_interval(self):
        targets = np.array([[100., 70.], [110., 80.], [120., 90.]])
        prediction = targets + np.array([[1., -2.], [3., -4.], [5., -6.]])
        plan = analysis.draw_subjects(["a", "a", "b"], draws=50, seed=8)
        samples = analysis.bootstrap_metrics(targets, np.stack([prediction, prediction]), plan)
        self.assertEqual(analysis.interval_dict(samples[:, 0] - samples[:, 1]),
                         {name: [0., 0.] for name in analysis.METRICS})

    def test_intervals_use_linear_percentiles_for_each_metric(self):
        samples = np.column_stack([np.arange(101), 2 * np.arange(101), 3 * np.arange(101)])
        result = analysis.interval_dict(samples)
        self.assertEqual(result, {"SBP_MAE": [2.5, 97.5], "DBP_MAE": [5., 195.], "weighted_MAE": [7.5, 292.5]})

    def test_catalog_and_contrasts_preserve_full_scope_and_exploratory_labels(self):
        catalog = analysis.catalog_rows(source_metric_fixture())
        self.assertEqual(len(catalog["row_order"]), 54)
        rows = catalog["rows"]
        self.assertEqual(sum(row["kind"] == "raw_classical" for row in rows.values()), 10)
        self.assertEqual(sum(row["kind"] == "raw_neural_main" for row in rows.values()), 16)
        self.assertEqual(sum(row["kind"] == "raw_neural_final" for row in rows.values()), 13)
        self.assertEqual(sum(row["kind"] == "selected_pipeline" for row in rows.values()), 15)
        self.assertNotIn("raw_neural_N02-01_final", rows)
        contrasts = analysis.contrast_rows()
        self.assertEqual(len(contrasts), 24)
        self.assertEqual(sum(row["exploratory"] for row in contrasts.values()), 10)
        self.assertTrue(all(row["left"] in rows and row["right"] in rows for row in contrasts.values()))
        self.assertEqual(analysis.FIXED_SELECTION, {"classical": "C09", "dnn": "N08-01", "alpha": .4})

    def test_existing_analysis_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as output, patch.object(analysis, "load_inputs") as load:
            with self.assertRaisesRegex(ValueError, "fresh directory"):
                analysis.analyze("unused.json", Path(output))
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
