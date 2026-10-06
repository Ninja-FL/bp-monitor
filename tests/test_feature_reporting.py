"""Quality reports must remain useful when waveform extraction is unavailable."""

import copy
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import savemat
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor.data.track1 import ACC_CHANNELS, PPG_CHANNELS, load_subject
from bp_monitor.experiments import reporting
from bp_monitor.experiments.provenance import atomic_json, file_hash, open_text
from bp_monitor.features.pipeline import extract_record, feature_schema


class FeatureReportingTests(unittest.TestCase):
    def test_examples_are_twelve_distinct_training_records_and_order_independent(self):
        diagnostics = []
        for index in range(20):
            diagnostics.append({
                "split": "train", "ID": f"subject_{index:04d}_1", "subject_id": f"{index:04d}",
                "channels": {channel: {"valid_fraction": None if index == 0 else index / 20,
                                        "pat": {"match_coverage": (19 - index) / 20}}
                             for channel in PPG_CHANNELS},
            })
        test = copy.deepcopy(diagnostics[0])
        test.update(split="test", ID="subject_hidden_1", subject_id="hidden")
        diagnostics.append(test)
        selected = reporting.choose_examples(diagnostics, seed=42)
        self.assertEqual(selected, reporting.choose_examples(list(reversed(diagnostics)), seed=42))
        self.assertEqual(len(selected), 12)
        self.assertEqual(len({row["ID"] for row in selected}), 12)
        self.assertNotIn("subject_hidden_1", {row["ID"] for row in selected})
        for group in ("seeded", "weakest_ppg_coverage", "weakest_pat_coverage"):
            self.assertEqual(sum(row["selection"] == group for row in selected), 4)
        self.assertTrue(all(np.isfinite(row["mean_ppg_valid_fraction"]) for row in selected))

    def _unavailable_waveform_cache(self, root):
        data = root / "data"
        (data / "train").mkdir(parents=True)
        subject = data / "train/0001.mat"
        # No PPG channels, constant ECG, and the released all-zero-acceleration
        # condition exercise genuine missing diagnostics rather than fake values.
        signals = {"ECG": np.zeros(30000)}
        signals.update({name: np.zeros(6000) for name in ACC_CHANNELS})
        savemat(subject, {"data": {"round1": signals},
                          "DemoInfo": {"age": "45", "sex": "female", "height": "170", "weight": "65"}})
        cfg = yaml.safe_load((ROOT / "configs/features/track1_core_v1.yaml").read_text())
        cfg["data_root"] = str(data)
        scientific = {key: cfg[key] for key in ("feature_set", "schema_version", "sampling_rates", "processing")}
        record = load_subject(subject)[0]
        row, quality, _ = extract_record(record, scientific)
        schema = feature_schema()
        cache = root / "feature_cache"
        cache.mkdir()
        atomic_json(cache / "feature_schema.json", schema)
        atomic_json(cache / "input_manifest.json", [{"split": "train", "subject_id": "0001", "sha256": file_hash(subject)}])
        for split in ("train", "test"):
            with open_text(cache / f"features_{split}.csv.gz", "wt") as stream:
                writer = csv.DictWriter(stream, schema["index_columns"] + [entry["name"] for entry in schema["features"]])
                writer.writeheader()
                if split == "train":
                    writer.writerow(row)
        with open_text(cache / "quality_diagnostics.jsonl.gz", "wt") as stream:
            stream.write(json.dumps({"split": "train", **quality}, allow_nan=False) + "\n")
        return cache, cfg, scientific, subject

    def test_report_and_overlay_retain_record_with_all_waveforms_unavailable(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cache, cfg, scientific, _ = self._unavailable_waveform_cache(root)
            destination = root / "report"
            summary = reporting.build_report(cache, destination, cfg, scientific, 0.25)
            self.assertEqual(summary["splits"]["train"]["records"], 1)
            self.assertEqual(summary["splits"]["test"]["records"], 0)
            self.assertEqual(summary["splits"]["train"]["mean_ppg_valid_fraction"], 0.0)
            self.assertEqual(summary["splits"]["train"]["mean_complete_apg_coverage"], 0.0)
            self.assertEqual(summary["splits"]["train"]["motion_unavailable_records"], 1)
            self.assertEqual(sum(summary["splits"]["train"]["channel_failure_reasons"].values()), 16)
            self.assertIsNone(summary["splits"]["test"]["missing_feature_fraction"])
            selected = json.loads((destination / "selected_examples.json").read_text())
            self.assertEqual([row["ID"] for row in selected], ["subject_0001_1"])
            for path in (destination / "coverage.png", destination / "annotated_examples/subject_0001_1.png"):
                self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertGreater(path.stat().st_size, 1000)
            with open_text(cache / "features_train.csv.gz") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["demo_age_years"], "45.0")
            self.assertEqual(rows[0]["ppg_ir_1__rise_time_s__median"], "")
            self.assertIn("Unavailable channels contribute zero", (destination / "report.md").read_text())

    def test_changed_raw_subject_is_rejected_before_drawing_cached_examples(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cache, cfg, scientific, subject = self._unavailable_waveform_cache(root)
            subject.write_bytes(subject.read_bytes() + b"changed after extraction")
            with patch.object(reporting, "plot_example") as draw:
                with self.assertRaisesRegex(ValueError, "Input changed before plotting"):
                    reporting.build_report(cache, root / "report", cfg, scientific, 0.25)
                draw.assert_not_called()


if __name__ == "__main__":
    unittest.main()
