"""Report semantics, numerical consistency, and small end-to-end rendering."""
from pathlib import Path
import csv
import json
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bp_monitor.experiments.classical_reporting import (
    build_classical_report, _comparison_deltas, _control_comparisons,
    _prediction_diagnostics,
)


def trial(trial_id, group, model, validation=2., training=1.):
    return {"trial_id": trial_id, "feature_group": group, "model": model,
            "params": {"alpha": 1}, "status": "complete", "feature_count": 1424,
            "elapsed_seconds": .01,
            "train_metrics": {"sbp_mae": training, "dbp_mae": training, "weighted_mae": training},
            "validation_metrics": {"sbp_mae": validation, "dbp_mae": validation, "weighted_mae": validation}}


def predictions():
    return [{"ID": f"r{i}", "subject_id": "heldout", "SBP": sbp, "DBP": dbp,
             "Predicted_SBP": sbp + se, "Predicted_DBP": dbp + de}
            for i, (sbp, dbp, se, de) in enumerate(((110, 70, 1, 3), (120, 80, 2, 2), (130, 90, 3, 1)))]


class ComparisonSemanticsTests(unittest.TestCase):
    def test_additive_delta_is_before_minus_after_with_same_model(self):
        best = [trial("p", "ppg", "ridge", validation=7),
                trial("e", "ppg_ecg", "ridge", validation=6),
                trial("s", "ppg", "svr", validation=5)]
        rows = _comparison_deltas(best, ["ppg", "ppg_ecg"], ["ridge", "svr"])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["model"], "ridge")
        self.assertEqual(rows[0]["improvement_mmHg"], 1)

    def test_controls_compare_demographics_ppg_and_later_modalities(self):
        best = [trial("d", "demo", "ridge", 9), trial("p", "ppg", "ridge", 10),
                trial("pd", "ppg_demo", "ridge", 7), trial("all", "all", "ridge", 8)]
        rows = _control_comparisons(best, ["ridge"])
        scores = {(row["from_group"], row["to_group"]): row["improvement_mmHg"] for row in rows}
        self.assertEqual(scores[("demo", "ppg_demo")], 2)
        self.assertEqual(scores[("ppg", "ppg_demo")], 3)
        self.assertEqual(scores[("ppg_demo", "all")], -1)

    def test_predictions_reject_duplicate_ids_and_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = predictions()
            rows[1]["ID"] = rows[0]["ID"]
            with self.assertRaisesRegex(ValueError, "not unique"):
                _prediction_diagnostics(rows, Path(directory) / "test.png")
            rows = predictions()
            rows[0]["Predicted_DBP"] = np.nan
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                _prediction_diagnostics(rows, Path(directory) / "test.png")

    def test_duplicate_selected_comparisons_are_rejected(self):
        row = trial("a", "ppg", "ridge")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "More than one"):
                build_classical_report(directory, [row], [row, row], [], {})


class ReportIntegrationTests(unittest.TestCase):
    def test_tables_plots_metrics_and_honest_evaluation_scope(self):
        best = [trial("ppg-ridge", "ppg", "ridge", 3), trial("ppg-svr", "ppg", "svr", 4),
                trial("ecg-ridge", "ppg_ecg", "ridge", 2), trial("ecg-svr", "ppg_ecg", "svr", 3.5),
                trial("demo-ridge", "demo", "ridge", 5), trial("demo-svr", "demo", "svr", 6),
                trial("pd-ridge", "ppg_demo", "ridge", 2.5), trial("pd-svr", "ppg_demo", "svr", 3)]
        failed = {"trial_id": "failed", "feature_group": "ppg", "model": "ridge", "status": "failed", "error": "fixture failure"}
        metadata = {"run_id": "fixture", "pilot": False, "feature_fingerprint": "abc123",
                    "feature_groups": ["ppg", "ppg_ecg", "demo", "ppg_demo"], "models": ["ridge", "svr"],
                    "winner_trial_id": "ecg-ridge", "trial_count_expected": 9,
                    "development_train_subjects": 10, "development_train_records": 40,
                    "development_validation_subjects": 1, "development_validation_records": 3,
                    "reference_metrics": {"weighted_mae": 8},
                    "refit": {"status": "complete", "records": 401, "training_records": 43, "model_path": "/tmp/model.joblib", "submission_path": "/tmp/final_submission.csv"}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_predictions = [{key: str(value) for key, value in row.items()} for row in predictions()]
            summary = build_classical_report(root, best + [failed], best, csv_predictions, metadata)
            self.assertEqual(summary["trial_count"], 9)
            self.assertEqual(summary["successful_trial_count"], 8)
            self.assertEqual(summary["failed_or_incomplete_trial_count"], 1)
            self.assertEqual(summary["comparison_count"], 8)
            self.assertEqual(summary["winner"]["trial_id"], "ecg-ridge")
            self.assertEqual(summary["winner_prediction_metrics"]["weighted_mae"], 2)
            self.assertEqual(summary["winner_prediction_metrics"]["sbp_mean_signed_error"], 2)
            self.assertEqual(json.loads((root / "summary.json").read_text()), summary)
            with (root / "all_trials.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 9)
            self.assertEqual(rows[-1]["error"], "fixture failure")
            with (root / "comparison.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 8)
            self.assertEqual(float(rows[0]["validation_minus_train_weighted_mae"]), 2)
            for name in ("weighted_mae_heatmap", "train_validation_gap", "additive_deltas", "winner_validation_predictions"):
                self.assertGreater((root / (name + ".png")).stat().st_size, 1000)
            report = (root / "report.md").read_text()
            self.assertIn("not an untouched test estimate or a Kaggle score", report)
            self.assertIn("final refitted model differs from the development model", report)
            self.assertIn("no locally measured test MAE", report)
            self.assertIn("all labeled training records (43 recordings)", report)
            self.assertNotIn("all labeled training records (401 recordings)", report)
            self.assertIn("Demographics only", report)

    def test_prediction_metrics_must_match_declared_winner(self):
        best = [trial("bad", "ppg", "ridge", validation=100)]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "do not reproduce stored"):
                build_classical_report(directory, best, best, predictions(),
                                       {"feature_groups": ["ppg"], "models": ["ridge"]})


if __name__ == "__main__":
    unittest.main()
