"""Checks for the added matched recipe pool and dynamic downstream selection."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from bp_monitor_report import matched_analysis as analysis
from bp_monitor_report import matched_comparison as comparison


def candidate(key):
    seeds = [42, 43, 44] if key == "N01-01" else [0, 1, 2]
    epochs = 15 if key == "N01-01" else 32
    return {"name": key, "architecture_id": key[:3], "condition_id": "condition " + key,
            "seeds": seeds, "main_policy": "best_validation_selected",
            "epochs": {"main": {str(seed): 8 for seed in seeds}, "final": {str(seed): epochs for seed in seeds}},
            "comparison_role": "official_recipe_reference" if key == "N01-01" else "matched_fusion"}


def source_metrics():
    return {"classical": {f"C{i:02d}": {"name": f"Classical {i}"} for i in range(10)},
            "candidates": {key: candidate(key) for key in comparison.CANDIDATES}}


class MatchedAnalysisTests(unittest.TestCase):
    def test_pool_excludes_historical_short_and_high_lr_fusion_conditions(self):
        pool = comparison.CANDIDATES
        self.assertEqual(len(pool), 10)
        self.assertEqual(len({name[:3] for name in pool}), 10)
        self.assertIn("N02-02", pool)
        self.assertNotIn("N02-01", pool)
        for key in ("N03-01", "N03-03", "N03-04", "N04-01", "N04-03", "N04-04"):
            self.assertNotIn(key, pool)
        for key in pool:
            comparison.validate_candidate(key, candidate(key))
        wrong = candidate("N02-02")
        wrong["epochs"]["final"]["0"] = 8
        with self.assertRaisesRegex(ValueError, "epoch differs"):
            comparison.validate_candidate("N02-02", wrong)

    def test_main_selection_rule_is_shared_while_selected_epochs_can_differ(self):
        item = candidate("N02-02")
        item["epochs"]["main"] = {"0": 9, "1": 16, "2": 31}
        comparison.validate_candidate("N02-02", item)
        item["main_policy"] = "final"
        with self.assertRaisesRegex(ValueError, "selection policy"):
            comparison.validate_candidate("N02-02", item)

    def test_new_winner_and_alpha_flow_into_every_selected_stage(self):
        selection = {"classical": "C08", "dnn": "N02-02", "alpha": .7, "alpha_index": 7}
        catalog = analysis.catalog_rows(source_metrics(), selection)
        self.assertEqual(len(catalog["row_order"]), 45)
        rows = catalog["rows"]
        self.assertEqual(sum(row["kind"] == "raw_neural_main" for row in rows.values()), 10)
        self.assertEqual(sum(row["kind"] == "raw_neural_final" for row in rows.values()), 10)
        for stage in analysis.STAGES:
            self.assertEqual(rows["selected_classical_" + stage]["method_id"], "C08")
            self.assertEqual(rows["selected_neural_" + stage]["source_key"], "N02-02__main__{partition}")
            self.assertEqual(rows["selected_hybrid_" + stage]["method_id"], "C08+N02-02_alpha0.7")
            self.assertEqual(rows["selected_hybrid_" + stage]["source_key"], "hybrid__alpha7__{partition}")
        self.assertTrue(all(row["left"] in rows and row["right"] in rows for row in analysis.contrast_rows().values()))
        arrays = {"C08_ensemble_validation": np.array([[100., 60.], [120., 70.]]),
                  "N02-02__main__validation": np.array([[110., 80.], [130., 90.]]),
                  "hybrid__alpha7__validation": np.array([[107., 74.], [127., 84.]])}
        output = analysis.selected_predictions(arrays, selection, "validation", [])
        np.testing.assert_allclose(output["hybrid"], [[107., 74.], [127., 84.]], rtol=0, atol=1e-12)

    def test_arithmetic_noise_warns_but_material_prediction_difference_fails(self):
        warnings = []
        comparison.diagnostic_close([1., 2.], [1. + 1e-10, 2.], "small", warnings)
        self.assertEqual(len(warnings), 1)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            comparison.diagnostic_close([1., 2.], [1. + 1e-5, 2.], "large", warnings)
        with self.assertRaisesRegex(ValueError, "Invalid numeric"):
            comparison.diagnostic_close([1., np.nan], [1., 2.], "nonfinite", warnings)

    def test_population_identity_mismatch_is_not_treated_as_numeric_noise(self):
        arrays = {part + "_" + suffix: np.array(["a", "b"]) for part in ("train", "validation")
                  for suffix in ("ids", "subjects", "targets", "rounds")}
        changed = deepcopy(arrays)
        changed["validation_ids"] = np.array(["b", "a"])
        with self.assertRaisesRegex(ValueError, "identity/order"):
            comparison.check_identity(changed, arrays)

    def test_existing_analysis_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as output, patch.object(analysis, "accepted_export") as read:
            with self.assertRaisesRegex(ValueError, "fresh final"):
                analysis.analyze("unused.json", Path(output), "unused-run", "unused-receipt")
            read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
