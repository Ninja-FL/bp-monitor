"""Contract and preservation checks for the Phase 2 aggregate renderer."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from bp_monitor_report.classical_reporting import report, validate_metrics


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def metric(sbp, dbp):
    return {"SBP_MAE": sbp, "DBP_MAE": dbp, "weighted_MAE": 0.6 * sbp + 0.4 * dbp}


def fixture():
    methods = {}
    counts = (0, 9, 153, 125, 37, 17, 153, 161, 171, 175)
    for index in reversed(range(10)):
        methods[f"C{index:02d}"] = {
            "name": f"Configuration {index}", "features_sbp": counts[index],
            "features_dbp": counts[index] + int(index == 9),
            "per_seed": {} if index == 0 else {
                str(seed): {"train": metric(3 + seed / 2, 2 + seed / 2),
                            "validation": metric(6 + seed, 4 + seed)}
                for seed in reversed(range(3))},
            "ensemble": {"train": metric(3, 2), "validation": metric(6, 4)},
        }
    return {
        "schema_version": 1, "study": "report_classical_v1",
        "metric": "raw recording-weighted 0.6SBP+0.4DBP MAE", "target_order": ["SBP", "DBP"],
        "methods": methods, "selection_performed": False,
        "fit_counts": {"new_models": 142, "reused_models": 2, "new_bp_models": 64,
                       "new_age_models": 78, "primary_configuration_seed_jobs": 27,
                       "new_primary_jobs": 26, "reused_primary_jobs": 1,
                       "total_model_records": 144, "final_bp_models": 54,
                       "sbp_oof_models": 12, "standard_bp_models": 48,
                       "age_oof_models": 65, "age_full_models": 13},
    }


class ClassicalReportingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.run = self.root / "run"
        self.run.mkdir()
        self.verification = self.root / "verification.json"
        self.output = self.root / "report"
        self.metrics = fixture()
        self.seal()

    def seal(self):
        write_json(self.run / "metrics.json", self.metrics)
        complete = {"schema_version": 1, "study": "report_classical_v1",
                    "status": "training_complete", "fit_counts": self.metrics["fit_counts"],
                    "files": {"metrics.json": digest(self.run / "metrics.json")}}
        write_json(self.run / "complete.json", complete)
        receipt = {"status": "passed", "run": str(self.run.resolve()),
                   "complete_sha256": digest(self.run / "complete.json"),
                   "fit_counts": self.metrics["fit_counts"], "checks": {},
                   "max_prediction_difference": 0.0, "source_files": {}}
        write_json(self.verification, receipt)

    def test_report_preserves_ensembles_canonical_order_and_control_without_selection(self):
        originals = {path: path.read_bytes() for path in
                     (self.run / "metrics.json", self.run / "complete.json", self.verification)}
        result = report(self.run, self.verification, self.output)
        self.assertEqual(result["metric_rows"], 74)
        self.assertEqual(result["seed_spread_rows"], 54)
        summary = json.loads((self.output / "summary.json").read_text())
        self.assertEqual(summary["methods"], self.metrics["methods"])
        self.assertEqual(summary["fit_counts"], self.metrics["fit_counts"])
        self.assertIs(summary["selection_performed"], False)
        self.assertIs(summary["postprocessing_performed"], False)
        with (self.output / "raw_metrics.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(list(dict.fromkeys(row["method"] for row in rows)),
                         [f"C{index:02d}" for index in range(10)])
        control = [row for row in rows if row["method"] == "C00"]
        self.assertEqual(len(control), 2)
        self.assertTrue(all(row["aggregation"] == "reference" and row["seed"] == "" for row in control))
        ensemble = next(row for row in rows if row["method"] == "C01"
                        and row["partition"] == "validation" and row["aggregation"] == "ensemble")
        self.assertAlmostEqual(float(ensemble["weighted_MAE"]), 5.2)
        spread = next(row for row in summary["seed_spread"] if row["method"] == "C01"
                      and row["partition"] == "validation" and row["metric"] == "weighted_MAE")
        self.assertAlmostEqual(spread["seed_mae_mean"], 6.2)
        self.assertNotEqual(float(ensemble["weighted_MAE"]), spread["seed_mae_mean"])
        manifest = json.loads((self.output / "manifest.json").read_text())
        for name, expected in manifest["files"].items():
            self.assertEqual(digest(self.output / name), expected)
        for path, contents in originals.items():
            self.assertEqual(path.read_bytes(), contents)
        markdown = (self.output / "README.md").read_text()
        self.assertIn("No model selection has been performed", markdown)
        self.assertIn("142 new LightGBM fits", markdown)
        self.assertIn("two reused models", markdown)
        self.assertIn("not independent test estimates", markdown)

    def test_rejects_changed_metrics_and_stale_or_foreign_verification(self):
        with (self.run / "metrics.json").open("a") as handle:
            handle.write(" ")
        with self.assertRaisesRegex(ValueError, "checksum"):
            report(self.run, self.verification, self.output)
        self.assertFalse(self.output.exists())
        self.seal()
        receipt = json.loads(self.verification.read_text())
        for field, replacement in (("status", "failed"), ("run", str(self.root / "other")),
                                   ("complete_sha256", "0" * 64)):
            changed = {**receipt, field: replacement}
            write_json(self.verification, changed)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "verification"):
                report(self.run, self.verification, self.output)
        self.assertFalse(self.output.exists())

    def test_rejects_incomplete_seed_features_counts_and_metric_arithmetic(self):
        alterations = [
            lambda value: value["methods"]["C01"]["per_seed"].pop("2"),
            lambda value: value["methods"]["C00"]["per_seed"].update({"0": {}}),
            lambda value: value["methods"]["C09"].update(features_dbp=175),
            lambda value: value["fit_counts"].update(new_age_models=6),
            lambda value: value["methods"]["C01"]["ensemble"]["validation"].update(weighted_MAE=999),
            lambda value: value["methods"]["C01"]["ensemble"]["validation"].update(SBP_MAE=float("nan")),
            lambda value: value.update(selection_performed=True),
            lambda value: value.update(target_order=["DBP", "SBP"]),
        ]
        for index, alter in enumerate(alterations):
            changed = copy.deepcopy(self.metrics)
            alter(changed)
            with self.subTest(index=index), self.assertRaises(ValueError):
                validate_metrics(changed)

    def test_rejects_count_disagreement_and_incomplete_run_before_output_creation(self):
        receipt = json.loads(self.verification.read_text())
        receipt["fit_counts"]["new_models"] = 144
        write_json(self.verification, receipt)
        with self.assertRaisesRegex(ValueError, "inventories differ"):
            report(self.run, self.verification, self.output)
        self.assertFalse(self.output.exists())
        self.seal()
        complete = json.loads((self.run / "complete.json").read_text())
        complete["status"] = "running"
        write_json(self.run / "complete.json", complete)
        with self.assertRaisesRegex(ValueError, "complete Phase 2"):
            report(self.run, self.verification, self.output)
        self.assertFalse(self.output.exists())

    def test_preserves_existing_outputs_and_refuses_input_overlaps(self):
        self.output.mkdir()
        marker = self.output / "keep.txt"
        marker.write_text("preserve", encoding="utf-8")
        for destination in (self.output, self.run / "report", self.root):
            with self.subTest(destination=destination), self.assertRaisesRegex(ValueError, "new and separate"):
                report(self.run, self.verification, destination)
        self.assertEqual(marker.read_text(), "preserve")


if __name__ == "__main__":
    unittest.main()
