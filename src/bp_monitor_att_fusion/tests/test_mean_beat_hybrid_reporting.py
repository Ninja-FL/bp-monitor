"""Report integrity checks using synthetic metrics; no model or study execution."""
from __future__ import annotations

import copy
import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("mean_beat_hybrid_reporting", ROOT / "scripts/report_track1_att_fusion_mean_beat_hybrid.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def scores(value):
    return dict(zip(report.METRICS, (value+1., value-1.5, value)))


def fixture():
    summary = {"counts": {"validation_recordings": 724, "validation_subjects": 180}, "arms": {}, "contrasts": {}}
    for arm, value, selected in (("original", 7., 6), ("candidate", 6.8, 4)):
        ensemble = {stage: scores(value) for stage in report.STAGES}
        for stage in ("gbm_raw", "gbm_subject_average"):
            ensemble[stage] = scores(7.1)
        summary["arms"][arm] = {
            "ensemble": ensemble,
            "per_seed": {str(seed): copy.deepcopy(ensemble) for seed in range(3)},
            "selection": {"weight": float(np.arange(0, 1.01, .1)[selected]),
                "candidates": [{"weight": float(weight), **scores(value+abs(index-selected)/10)}
                               for index, weight in enumerate(np.arange(0, 1.01, .1))]},
        }
    for stage in report.CONTRAST_STAGES:
        difference = {key: summary["arms"]["candidate"]["ensemble"][stage][key] -
                      summary["arms"]["original"]["ensemble"][stage][key] for key in report.METRICS}
        summary["contrasts"][stage] = {"difference": difference,
            "interval95": {key: [value-.3, value+.3] for key, value in difference.items()}}
    return summary


class MeanBeatHybridReportingTests(unittest.TestCase):
    def test_accepts_complete_declared_protocol_and_rejects_missing_stages_or_seeds(self):
        summary = fixture()
        report.validate_metrics(summary)
        for mutate in (
            lambda s: s["arms"]["candidate"]["ensemble"].pop("blend_high_bp"),
            lambda s: s["arms"]["original"]["per_seed"].pop("2"),
            lambda s: s["contrasts"].pop("fusion_raw"),
            lambda s: s["counts"].update(validation_recordings=723),
        ):
            changed = copy.deepcopy(summary)
            mutate(changed)
            with self.assertRaises(ValueError):
                report.validate_metrics(changed)

    def test_rejects_reversed_contrast_and_inconsistent_weighted_metric(self):
        summary = fixture()
        changed = copy.deepcopy(summary)
        changed["contrasts"][report.PRIMARY_STAGE]["difference"] = {
            key: -value for key, value in changed["contrasts"][report.PRIMARY_STAGE]["difference"].items()}
        with self.assertRaisesRegex(ValueError, "direction"):
            report.validate_metrics(changed)
        changed = copy.deepcopy(summary)
        changed["arms"]["original"]["per_seed"]["0"]["fusion_raw"]["weighted_MAE"] += .5
        with self.assertRaisesRegex(ValueError, "Weighted metric"):
            report.validate_metrics(changed)

    def test_rejects_postcorrection_selection_and_higher_weight_on_tie(self):
        summary = fixture()
        cell = summary["arms"]["candidate"]
        cell["selection"]["candidates"][4].update(scores(6.7))
        with self.assertRaisesRegex(ValueError, "pre-correction"):
            report.validate_metrics(summary)
        summary = fixture()
        selection = summary["arms"]["candidate"]["selection"]
        selection["candidates"][3].update(scores(6.8))
        with self.assertRaisesRegex(ValueError, "tie rule"):
            report.validate_metrics(summary)

    def test_rejects_nonfinite_values_reversed_interval_and_changed_shared_gbm(self):
        for mutate in (
            lambda s: s["arms"]["candidate"]["ensemble"]["fusion_raw"].update(SBP_MAE=float("nan")),
            lambda s: s["contrasts"][report.PRIMARY_STAGE]["interval95"].update(weighted_MAE=[1., -1.]),
            lambda s: s["arms"]["candidate"]["ensemble"].update(gbm_raw=scores(7.2)),
        ):
            summary = fixture()
            mutate(summary)
            with self.assertRaises(ValueError):
                report.validate_metrics(summary)

    def test_tables_keep_ensemble_separate_from_seeds_and_preserve_full_precision(self):
        summary = fixture()
        value = 8.123456789012345
        summary["arms"]["candidate"]["per_seed"]["2"]["fusion_raw"] = scores(value)
        with tempfile.TemporaryDirectory() as directory:
            report._tables(summary, Path(directory))
            with (Path(directory)/"stage_metrics.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 64)
            row = next(row for row in rows if row["arm"] == "candidate" and row["seed"] == "2" and row["stage"] == "fusion_raw")
            self.assertEqual(float(row["weighted_MAE"]), value)
            with (Path(directory)/"stage_differences.csv").open() as handle:
                differences = list(csv.DictReader(handle))
            self.assertEqual(len(differences), 32)
            row = next(row for row in differences if row["seed"] == "2" and row["stage"] == "fusion_raw")
            self.assertEqual(float(row["weighted_MAE"]), value-7.)
            row = next(row for row in differences if row["scope"] == "ensemble" and row["stage"] == "fusion_raw")
            self.assertEqual(float(row["weighted_MAE"]), 6.8-7.)

    def test_markdown_explicitly_preserves_primary_and_selection_limits(self):
        summary = fixture()
        with tempfile.TemporaryDirectory() as directory:
            study = Path(directory)/"study"
            study.mkdir()
            (study/"manifest.json").write_text("{}")
            text = report.markdown(summary, study, Path(directory)/"report", {})
        for phrase in ("Primary weighted MAE; targets secondary", "**11, 23, 9**",
                       "eight fixed epochs on CPU", "ensemble-selected", "same validation cohort",
                       "no fixed-0.6 ablation", "not an independent test result", "no model inference",
                       "Unrounded ensemble and per-seed stage predictions"):
            self.assertIn(phrase, text)
        self.assertEqual(text.count("| Secondary descriptive |"), 5)

    def test_existing_or_outside_report_directory_refused_before_loading_study(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/"reports"
            root.mkdir()
            existing = root/"complete"
            existing.mkdir()
            marker = existing/"README.md"
            marker.write_text("preserved")
            with patch.object(report, "REPORT_ROOT", root):
                for output in (existing, root, Path(directory)/"elsewhere"):
                    with self.assertRaises(ValueError):
                        report.render(Path(directory)/"absent_study", output)
            self.assertEqual(marker.read_text(), "preserved")


if __name__ == "__main__":
    unittest.main()
