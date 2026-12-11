"""Focused checks for dynamic selection and proportionate saved-model replay."""
import unittest

import numpy as np

from bp_monitor_report import matched_analysis_verify as analysis
from bp_monitor_report import matched_fusion_verify as fusion


class MatchedVerificationTests(unittest.TestCase):
    def test_final_processing_follows_new_winner_and_blend_weight(self):
        source = {}
        for part in analysis.PARTITIONS:
            source[part + "_subjects"] = np.array(["a", "a", "b"])
            source[part + "_rounds"] = np.array([1, 2, 1])
            for index, method in enumerate(analysis.CLASSICAL):
                source[method + "_ensemble_" + part] = np.full((3, 2), 100. + index)
            for index, method in enumerate(analysis.CANDIDATES):
                for policy in ("main", "final"):
                    source[f"{method}__{policy}__{part}"] = np.full((3, 2), 80. + index)
        selection = {"classical": "C09", "dnn": "N02-02", "alpha": .7, "alpha_index": 7}
        rows = analysis.final_expected_rows(source, selection, {"1": np.array([-1., -2.]), "2": np.array([1., 2.])}, [100., 70.])
        self.assertEqual(len(rows), 45)
        np.testing.assert_array_equal(rows["selected_neural_raw"]["validation"], np.full((3, 2), 81.))
        np.testing.assert_allclose(rows["selected_hybrid_raw"]["validation"], np.full((3, 2), 89.4))
        np.testing.assert_allclose(rows["selected_hybrid_round_corrected"]["validation"],
                                   [[88.4, 87.4], [90.4, 91.4], [89.4, 89.4]])

    def test_selection_excludes_unmatched_historical_conditions(self):
        classical = {method: float(index) for index, method in enumerate(analysis.CLASSICAL[1:])}
        neural = {method: float(index) for index, method in enumerate(analysis.CANDIDATES)}
        selection = {"classical": "C01", "dnn": "N01-01", "tolerance": 1e-9,
                     "best_by_architecture": {key[:3]: key for key in analysis.CANDIDATES},
                     "candidate_pool": list(analysis.CANDIDATES), "official_baseline_eligible": True}
        analysis.verify_selection(selection, classical, neural)
        with self.assertRaisesRegex(ValueError, "selection differs|pool differs"):
            analysis.verify_selection(selection, classical, {**neural, "N03-03": -100.})

    def test_checkpoint_selection_requires_complete_history_but_not_same_epoch(self):
        rows = []
        for epoch in range(1, 33):
            error = 5. + abs(epoch - 13) / 10
            score = {"SBP_MAE": error, "DBP_MAE": error, "weighted_MAE": error}
            rows.append({"epoch": epoch, "train": score, "validation": score})
        history = {"seed": 1, "epochs": rows, "best_epoch": 13}
        self.assertEqual(fusion.check_history(history, 1), {"main": 13, "final": 32})
        with self.assertRaisesRegex(ValueError, "32 training epochs"):
            fusion.check_history({**history, "epochs": rows[:-1]}, 1)
        with self.assertRaisesRegex(ValueError, "selected checkpoint"):
            fusion.check_history({**history, "best_epoch": 32}, 1)

    def test_small_replay_differences_warn_but_material_or_invalid_values_fail(self):
        warnings = []
        self.assertGreater(fusion.replay_close([120.001], [120.], .002, "replay", warnings), 0)
        self.assertEqual(len(warnings), 1)
        self.assertEqual(warnings[0]["disposition"], "accepted_within_existing_tolerance")
        for value in ([120.01], [np.nan], [120., 120.]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                fusion.replay_close(value, [120.], .002, "replay", warnings)


if __name__ == "__main__":
    unittest.main()
