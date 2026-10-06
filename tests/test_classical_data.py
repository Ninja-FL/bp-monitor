"""Frozen feature-cache integrity, exact identity joins, and shared holdout."""

import ast
import csv
from dataclasses import replace
import gzip
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor.data.classical import (
    DEFAULT_FEATURE_COUNTS,
    FEATURE_SET_GROUPS,
    REQUIRED_ARTIFACTS,
    feature_set_columns,
    feature_set_indices,
    load_feature_cache,
    load_or_create_split,
)
from bp_monitor.experiments.provenance import atomic_json, file_hash


class ClassicalDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.cache = self.root / "frozen_cache"
        self.cache.mkdir()
        self.names = ["ppg_ir_1__rise_time_s__median", "ppg_ir_1__pat_onset_s__median", "ecg_rr_s__median", "demo_age_years", "motion_available", "ppg_r_1__raw_std"]
        self.group_counts = dict(ppg=2, pat=1, ecg=1, demo=1, motion=1)
        self.inventory = dict(train_subjects=4, train_records=5, test_subjects=1, test_records=1)
        schema = {"feature_count": len(self.names), "features": [{"name": name, "role": "feature"} for name in self.names], "index_columns": ["ID", "subject_id", "round_index"], "target_columns": ["SBP", "DBP"], "target_units": "mmHg"}
        atomic_json(self.cache / "feature_schema.json", schema)
        self.rows = {"train": [
            ["subject_0001_1", "0001", 1, 0.1, 0.2, 1, 40, 1, 0.4],
            ["subject_0001_2", "0001", 2, 0.3, "", 1, 40, 0, 0.6],
            ["subject_0002_1", "0002", 1, 0.1, 0.2, 1, 30, 1, 0.4],
            ["subject_0003_1", "0003", 1, 0.1, 0.2, 1, 50, 1, 0.4],
            ["subject_0004_1", "0004", 1, 0.1, 0.2, 1, 60, 1, 0.4],
        ], "test": [["subject_0099_1", "0099", 1, 0.2, 0.1, 1, 45, 1, 0.4]]}
        for split in self.rows:
            self._write_features(split)
        self.target_rows = [[row[0], 110 + i, 70 + i] for i, row in enumerate(self.rows["train"])]
        self._write_targets(list(reversed(self.target_rows)))
        manifest = []
        for split, rows in self.rows.items():
            for subject in sorted({row[1] for row in rows}):
                manifest.append({"split": split, "subject_id": subject, "record_ids": [row[0] for row in rows if row[1] == subject]})
        atomic_json(self.cache / "input_manifest.json", manifest)
        atomic_json(self.cache / "provenance.json", {"fingerprint": "a" * 64, "sources": {"historical_extractor.py": "historical-source"}})
        atomic_json(self.cache / "scientific_config.json", {"feature_set": "fixture"})
        with gzip.open(self.cache / "quality_diagnostics.jsonl.gz", "wt") as stream:
            stream.write("{}\n")
        self._refresh_completion()

    def _write_features(self, split):
        with gzip.open(self.cache / f"features_{split}.csv.gz", "wt", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["ID", "subject_id", "round_index", *self.names])
            writer.writerows(self.rows[split])

    def _write_targets(self, rows):
        with (self.cache / "targets_train.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["ID", "SBP", "DBP"])
            writer.writerows(rows)

    def _refresh_completion(self):
        atomic_json(self.cache / "completion.json", {
            "fingerprint": "a" * 64,
            "feature_count": len(self.names),
            "record_counts": {"train": 5, "test": 1},
            "file_sha256": {name: file_hash(self.cache / name) for name in REQUIRED_ARTIFACTS},
        })

    def _load(self):
        return load_feature_cache(self.cache, self.inventory, self.group_counts)

    def test_exact_string_join_and_disjoint_feature_groups(self):
        cache = self._load()
        self.assertEqual(cache.train_subjects.tolist(), ["0001", "0001", "0002", "0003", "0004"])
        np.testing.assert_array_equal(cache.y_train, np.array([row[1:] for row in self.target_rows]))
        self.assertTrue(np.isnan(cache.x_train[1, 1]))
        self.assertEqual(cache.x_train.dtype, np.float64)
        self.assertFalse(cache.x_train.flags.writeable)
        self.assertEqual(feature_set_columns(cache, "ppg"), (self.names[0], self.names[5]))
        self.assertEqual(feature_set_columns(cache, "ppg_ecg"), (self.names[0], self.names[2], self.names[5]))
        self.assertNotIn(self.names[1], feature_set_columns(cache, "ppg"))
        self.assertIn(self.names[1], feature_set_columns(cache, "ppg_ecg_pat"))
        self.assertEqual(feature_set_columns(cache, "all"), tuple(self.names))
        for name in FEATURE_SET_GROUPS:
            self.assertEqual(tuple(cache.feature_names[i] for i in feature_set_indices(cache, name)), feature_set_columns(cache, name))
        with self.assertRaisesRegex(ValueError, "Unknown feature set"):
            feature_set_columns(cache, "PPG")

    def test_checksums_and_completed_metadata_are_required(self):
        (self.cache / "targets_train.csv").write_text("changed")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self._load()
        self._write_targets(self.target_rows)
        self._refresh_completion()
        completion = json.loads((self.cache / "completion.json").read_text())
        completion["file_sha256"].pop("feature_schema.json")
        atomic_json(self.cache / "completion.json", completion)
        with self.assertRaisesRegex(ValueError, "all required"):
            self._load()

    def test_missing_duplicate_and_nonfinite_targets_rejected(self):
        invalid_rows = [
            self.target_rows[:-1],
            self.target_rows + [self.target_rows[0]],
            [[self.target_rows[0][0], "nan", 70]] + self.target_rows[1:],
            [[self.target_rows[0][0], "", 70]] + self.target_rows[1:],
        ]
        for rows in invalid_rows:
            with self.subTest(rows=rows):
                self._write_targets(rows)
                self._refresh_completion()
                with self.assertRaises(ValueError):
                    self._load()

    def test_duplicate_nonfinite_and_inconsistent_feature_rows_rejected(self):
        original = self.rows["train"][0][:]
        for invalid in ("nan", "inf", "-inf", "not-a-number"):
            self.rows["train"][0][3] = invalid
            self._write_features("train")
            self._refresh_completion()
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self._load()
        self.rows["train"][0] = self.rows["train"][1][:]
        self._write_features("train")
        self._refresh_completion()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self._load()
        self.rows["train"][0] = original
        self.rows["train"][0][1] = "1"
        self._write_features("train")
        self._refresh_completion()
        with self.assertRaisesRegex(ValueError, "identity"):
            self._load()

    def test_schema_and_inventory_are_authoritative(self):
        with self.assertRaisesRegex(ValueError, "feature-group counts"):
            load_feature_cache(self.cache, self.inventory, DEFAULT_FEATURE_COUNTS)
        with self.assertRaisesRegex(ValueError, "Feature inventory differs"):
            load_feature_cache(self.cache, expected_feature_counts=self.group_counts)
        manifest = json.loads((self.cache / "input_manifest.json").read_text())
        manifest[0]["record_ids"].reverse()
        atomic_json(self.cache / "input_manifest.json", manifest)
        self._refresh_completion()
        with self.assertRaisesRegex(ValueError, "inconsistent recording"):
            self._load()

    def test_shared_split_is_subject_disjoint_reproducible_and_immutable(self):
        cache = self._load()
        path = self.root / "splits/fixed.json"
        split = load_or_create_split(cache, path, seed=42, validation_subjects=1)
        expected_subject = np.random.default_rng(42).permutation(sorted(set(cache.train_subjects)))[0]
        self.assertEqual(set(cache.train_subjects[split.validation_indices]), {expected_subject})
        self.assertFalse(set(cache.train_subjects[split.train_indices]) & set(cache.train_subjects[split.validation_indices]))
        self.assertEqual(sorted(np.r_[split.train_indices, split.validation_indices].tolist()), list(range(5)))
        before = path.read_bytes()
        again = load_or_create_split(cache, path, seed=42, validation_subjects=1)
        elsewhere = load_or_create_split(cache, self.root / "elsewhere.json", seed=42, validation_subjects=1)
        self.assertEqual(split.manifest_sha256, again.manifest_sha256)
        self.assertEqual(split.manifest_sha256, elsewhere.manifest_sha256)
        for altered_cache, seed, count in ((cache, 43, 1), (cache, 42, 2), (replace(cache, fingerprint="b" * 64), 42, 1)):
            with self.assertRaisesRegex(ValueError, "immutable and incompatible"):
                load_or_create_split(altered_cache, path, seed=seed, validation_subjects=count)
            self.assertEqual(path.read_bytes(), before)
        manifest = json.loads(before)
        manifest["validation_ids"] = []
        atomic_json(path, manifest)
        with self.assertRaisesRegex(ValueError, "immutable and incompatible"):
            load_or_create_split(cache, path, seed=42, validation_subjects=1)


class RealClassicalCacheTests(unittest.TestCase):
    def test_completed_cache_counts_and_existing_baseline_split_parity(self):
        path = ROOT / "data/processed/track1/features/track1_core_v1/843b0c19b5680d8786932e240bdd7b126496ba76914e305256b54c967961032e"
        if not path.exists():
            self.skipTest("Full frozen feature artifact is not installed")
        cache = load_feature_cache(path)
        self.assertEqual(cache.x_train.shape, (3620, 1576))
        self.assertEqual(cache.x_test.shape, (401, 1576))
        expected_counts = {"ppg": 1424, "ppg_ecg": 1433, "ppg_ecg_pat": 1561, "ppg_ecg_pat_demo": 1566, "all": 1576, "demo": 5, "ppg_demo": 1429}
        self.assertEqual({name: len(feature_set_columns(cache, name)) for name in FEATURE_SET_GROUPS}, expected_counts)
        # Compile only the existing pure split helper, avoiding its unrelated
        # Torch dependency while testing actual baseline implementation parity.
        parsed = ast.parse((ROOT / "scripts/run_track1_baseline.py").read_text())
        function = next(node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name == "split_subjects")
        namespace = {"np": np, "math": math}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "baseline_split_helper", "exec"), namespace)
        subjects = sorted(set(cache.train_subjects.tolist()))
        baseline_train, baseline_val = namespace["split_subjects"](subjects, 0.2, 42)
        with tempfile.TemporaryDirectory() as directory:
            split = load_or_create_split(cache, Path(directory) / "fixed.json")
        self.assertEqual(split.manifest["train_subjects"], baseline_train)
        self.assertEqual(split.manifest["validation_subjects"], baseline_val)
        self.assertEqual(len(split.train_indices), 2896)
        self.assertEqual(len(split.validation_indices), 724)
        with (ROOT / "data/bhi-2026-data-challenge-competition-track1/Sample_Submission.csv").open() as stream:
            official_test_ids = [row["ID"] for row in csv.DictReader(stream)]
        self.assertEqual(cache.test_ids.tolist(), official_test_ids)


if __name__ == "__main__":
    unittest.main()
