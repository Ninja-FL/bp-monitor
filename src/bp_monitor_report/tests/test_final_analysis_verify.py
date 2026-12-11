"""Targeted independent checks of calibration, weighting and paired inference."""
import unittest

import numpy as np

from bp_monitor_report import final_analysis_verify as verifier


class FinalAnalysisVerifyTests(unittest.TestCase):
    def test_calibration_uses_within_subject_deviations_and_recording_medians(self):
        targets = np.array([[100., 50.], [140., 70.], [150., 75.], [160., 80.], [170., 85.]])
        offsets, medians = verifier.fit_training_calibration(targets, ["a", "a", "b", "b", "b"], [1, 2, 1, 2, 3])
        np.testing.assert_array_equal(offsets["1"], [-15., -7.5])
        np.testing.assert_array_equal(offsets["2"], [10., 5.])
        np.testing.assert_array_equal(offsets["3"], [10., 5.])
        np.testing.assert_array_equal(medians, [150., 75.])

    def test_recipient_round_centering_and_fixed_above_median_stretch(self):
        raw = np.array([[100., 50.], [120., 70.], [140., 90.]])
        offsets = {"1": np.array([-15., -7.5]), "3": np.array([10., 5.])}
        result = verifier.processed_stages(raw, ["a", "a", "b"], [1, 3, 9], offsets, [100., 60.])
        np.testing.assert_array_equal(result["subject_average"], [[110., 60.], [110., 60.], [140., 90.]])
        corrected = np.array([[97.5, 53.75], [122.5, 66.25], [140., 90.]])
        np.testing.assert_array_equal(result["round_corrected"], corrected)
        np.testing.assert_array_equal(verifier.grouped_mean(corrected, ["a", "a", "b"]), result["subject_average"])
        np.testing.assert_allclose(result["stretch_1p3"], [[97.5, 53.75], [129.25, 68.125], [152., 99.]])
        np.testing.assert_allclose(result["stretch_1p7"], [[97.5, 53.75], [138.25, 70.625], [168., 111.]])
        np.testing.assert_array_equal(raw, [[100., 50.], [120., 70.], [140., 90.]])

    def test_whole_subject_sampling_retains_unequal_record_counts_and_multiplicity(self):
        truth = np.zeros((4, 2))
        first = np.array([[10., 5.], [0., 0.], [0., 0.], [0., 0.]])
        second = np.array([[0., 0.], [5., 2.5], [5., 2.5], [5., 2.5]])
        subjects = ["a", "b", "b", "b"]
        draws = np.array([[0, 1], [0, 0], [1, 1]])
        values, counts, denominators = verifier.bootstrap_errors(truth, first, subjects, draws)
        np.testing.assert_array_equal(counts, [1, 3])
        np.testing.assert_array_equal(denominators, [4, 2, 6])
        np.testing.assert_array_equal(values, [[2.5, 1.25, 2.], [10., 5., 8.], [0., 0., 0.]])
        other, _, _ = verifier.bootstrap_errors(truth, second, subjects, draws)
        np.testing.assert_array_equal((values - other)[:, 0], [-1.25, 10., -5.])
        np.testing.assert_allclose(verifier.percentile_interval(values)[0], [.125, 9.625])

    def test_tolerated_accumulation_noise_does_not_hide_material_or_structural_errors(self):
        verifier.close([6.4 + 1e-12], [6.4], "accumulation")
        for actual in ([6.4001], [np.nan], [6.4, 6.4]):
            with self.subTest(actual=actual), self.assertRaises(ValueError):
                verifier.close(actual, [6.4], "incorrect")
        with self.assertRaisesRegex(ValueError, "Invalid subject bootstrap"):
            verifier.bootstrap_errors(np.zeros((2, 2)), np.zeros((2, 2)), ["a", "b"], np.array([[0., 1.]]))


if __name__ == "__main__":
    unittest.main()
