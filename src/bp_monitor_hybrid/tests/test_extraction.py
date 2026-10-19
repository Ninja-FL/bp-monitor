"""Cache identity and numerical-format parity with the unchanged extractor."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from bp_monitor_hybrid import extraction
from bp_monitor_hybrid.runtime import UPSTREAM, atomic_json, hash_file, read_json


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.manifests = self.root / "manifests"
        self.manifests.mkdir()
        self.inventory = []
        for split, subjects in (("train", (("0001", 2), ("0002", 1))),
                                ("test", (("0003", 1), ("0004", 2)))):
            (self.data / split).mkdir(parents=True)
            for subject, count in subjects:
                path = self.data / split / f"{subject}.mat"
                path.write_bytes(f"synthetic {split} {subject}".encode())
                self.inventory.append({"path": f"{split}/{subject}.mat", "subject_id": subject,
                    "split": split, "record_ids": [f"subject_{subject}_{i}" for i in range(1, count + 1)],
                    "sha256": hash_file(path), "size_bytes": path.stat().st_size})
        external = {}
        for name in ("Data_Loader.py", "Baseline.py", "Sample_Submission.csv"):
            path = self.data / name
            path.write_text("synthetic external input\n")
            external[name] = {"sha256": hash_file(path), "size_bytes": path.stat().st_size}
        atomic_json(self.manifests / "input_manifest.json", self.inventory)
        atomic_json(self.manifests / "external_files.json", external)
        self.config = {"manifest_dir": str(self.manifests), "extraction": {"method": "pinned"}}
        self.cache_root = self.root / "cache"
        self.common = _module(UPSTREAM / "t1_common.py", "test_hybrid_common")
        loader = ModuleType("Data_Loader")
        loader.PPG_CHANNELS = [f"PPG_{c}_{i}" for c in ("IR", "R", "G", "B") for i in (1, 2, 3, 4)]
        loader.ACC_CHANNELS = ["Acc_x", "Acc_y", "Acc_z"]
        loader.load_subject_segments = self.segments
        prior_loader = sys.modules.get("Data_Loader")
        sys.modules["Data_Loader"] = loader
        try:
            self.up_extract = _module(UPSTREAM / "01_extract.py", "test_hybrid_extract")
        finally:
            if prior_loader is None:
                sys.modules.pop("Data_Loader", None)
            else:
                sys.modules["Data_Loader"] = prior_loader
        self.up_extract.process_round = self.round_arrays
        self.upstream = SimpleNamespace(common=self.common, extract=self.up_extract)
        self.calls = []
        for name, value in (("load_upstream", lambda _: self.upstream),
                            ("_sources", lambda: {"pinned.py": "stable-source"}),
                            ("_numerical_environment", lambda: {"numpy": np.__version__, "pandas": pd.__version__})):
            mock = patch.object(extraction, name, value)
            mock.start()
            self.addCleanup(mock.stop)
        verifier = patch.object(extraction, "_verify_inputs", return_value={"status": "passed",
            "provenance_sha256": "verified-fixture", "verified_mat_files": 4})
        self.verify = verifier.start()
        self.addCleanup(verifier.stop)
        target_reader = patch("bp_monitor.data.track1.load_targets", side_effect=self.targets)
        self.target_reader = target_reader.start()
        self.addCleanup(target_reader.stop)

    def segments(self, path, channels, with_target):
        path = Path(path)
        entry = next(row for row in self.inventory if row["path"] == f"{path.parent.name}/{path.name}")
        self.assertEqual(with_target, entry["split"] == "train")
        self.calls.append((entry["subject_id"], with_target))
        return [{"file_id": rid, "sbp": 120.5 + i if with_target else np.nan,
                 "dbp": 70.5 + i if with_target else np.nan, "age": 40, "height": 170,
                 "weight": 65, "sex": "Male", "medicationHis": "No", "medicationToday": "No",
                 "medicationType": "", "signal_map": {"index": i}}
                for i, rid in enumerate(entry["record_ids"])]

    def targets(self, path, count):
        self.assertEqual(Path(path).parent.name, "train", "Must never read test BP labels")
        return [{"SBP": 120.5 + i, "DBP": 70.5 + i} for i in range(count)]

    def round_arrays(self, signal):
        features = {name: 0.25 + i for i, name in enumerate(self.common.SIGNAL)}
        features["IR_rise"] = np.nan
        arrays = [np.full((5, count, 120), 0.1234567 + signal["index"], dtype=np.float32)
                  for count in (16, 5, 3)]
        return features, *arrays

    def extract(self, **kwargs):
        return extraction.extract_cache(self.config, data_root=self.data, cache_root=self.cache_root,
                                        workers=1, **kwargs)

    def test_original_merge_parity_float16_and_derived_metadata(self):
        cache = self.extract()
        df, templates, manifest = extraction.load_cache(cache, data_root=self.data)
        self.assertEqual(df["split"].tolist(), ["test"] * 3 + ["train"] * 3)
        self.assertEqual(manifest["feature_count"], 161)
        self.assertEqual(manifest["record_counts"], {"train": 3, "test": 3})
        self.assertEqual(manifest["subject_counts"], {"train": 2, "test": 2})
        self.assertEqual(df["pid"].tolist(), ["0003", "0004", "0004", "0001", "0001", "0002"])
        self.assertTrue(df["med_type_num"].isna().all())
        self.assertTrue((df["male"] == 1).all())
        self.assertEqual(self.target_reader.call_count, 2)
        self.verify.assert_called_once_with(self.data, self.manifests)
        reference = self.root / "reference"
        self.up_extract.CACHE, self.up_extract.PARTS = reference, reference / "parts"
        for entry in self.inventory:
            self.up_extract.process_subject((str(self.data / entry["path"]), entry["split"], str(reference / "parts")))
        self.up_extract.merge()
        self.common.CACHE = reference
        expected_df, expected_templates = self.common.load_data(templates=True)
        pd.testing.assert_frame_equal(df, expected_df)
        self.assertEqual((reference / "features.csv").read_bytes(), (cache / "features.csv").read_bytes())
        with np.load(cache / "templates.npz") as z:
            for name in templates:
                self.assertEqual(z[name].dtype, np.float16)
                self.assertEqual(templates[name].dtype, np.float32)
                np.testing.assert_array_equal(templates[name], expected_templates[name])
        self.assertNotEqual(float(templates["ppg"][0, 0, 0, 0]), float(np.float32(0.1234567)))

    def test_resume_reuses_completed_shards_and_refuses_silent_overwrite(self):
        cache = self.extract()
        original_calls = list(self.calls)
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.extract()
        self.assertEqual(cache, self.extract(resume=True))
        self.assertEqual(self.calls, original_calls)
        # An interrupted merge can resume from the committed per-subject pieces.
        (cache / "manifest.json").unlink()
        (cache / "templates.npz").unlink()
        self.assertEqual(cache, self.extract(resume=True))
        self.assertEqual(self.calls, original_calls)

    def test_corrupt_artifact_or_shard_is_rejected(self):
        cache = self.extract()
        raw = (cache / "features.csv").read_bytes()
        (cache / "features.csv").write_bytes(raw + b"bad\n")
        with self.assertRaisesRegex(ValueError, "Corrupted extraction artifact"):
            extraction.load_cache(cache, data_root=self.data)
        (cache / "features.csv").write_bytes(raw)
        shard = next((cache / "parts").glob("*.npz"))
        shard.write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "corrupted extraction shard"):
            self.extract(resume=True)

    def test_pilot_and_scientific_changes_get_separate_fingerprints(self):
        full = self.extract()
        pilot = self.extract(pilot=1)
        self.assertNotEqual(full, pilot)
        df, _, manifest = extraction.load_cache(pilot, data_root=self.data)
        self.assertEqual(manifest["pilot"], 1)
        self.assertEqual(manifest["subject_counts"], {"train": 1, "test": 1})
        self.assertEqual(len(df), 3)
        self.config["extraction"] = {"method": "separately-identified"}
        self.assertNotEqual(full, self.extract())
        with patch.object(extraction, "_sources", return_value={"pinned.py": "changed"}):
            with self.assertRaisesRegex(ValueError, "source identity"):
                extraction.load_cache(full, data_root=self.data)

    def test_uncommitted_shard_is_not_adopted(self):
        cache = self.extract()
        (cache / "manifest.json").unlink()
        next((cache / "parts").glob("*.json")).unlink()
        with self.assertRaisesRegex(ValueError, "Uncommitted extraction shard"):
            self.extract(resume=True)

    def test_manifest_pilot_flag_and_raw_input_mutations_are_rejected(self):
        cache = self.extract(pilot=1)
        manifest = read_json(cache / "manifest.json")
        manifest["pilot"] = 0
        atomic_json(cache / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "identity/completion"):
            extraction.load_cache(cache, data_root=self.data)
        manifest["pilot"] = 1
        atomic_json(cache / "manifest.json", manifest)
        (self.data / "train/0001.mat").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "input content mismatch"):
            extraction.load_cache(cache, data_root=self.data)

    def test_target_alignment_and_preflight_fail_closed(self):
        self.verify.side_effect = ValueError("Official input mismatch")
        with self.assertRaisesRegex(ValueError, "Official input mismatch"):
            self.extract()
        self.assertFalse(self.cache_root.exists())
        self.assertFalse(self.calls)
        self.verify.side_effect = None
        self.target_reader.side_effect = lambda path, count: [{"SBP": 999., "DBP": 1.}] * count
        with self.assertRaisesRegex(ValueError, "independently averaged cuffs"):
            self.extract()

    def test_upstream_failed_record_fallback_preserves_rows(self):
        normal = self.up_extract.process_round
        def failed_one(signal):
            if signal["index"]:
                raise ValueError("synthetic bad signal")
            return normal(signal)
        self.up_extract.process_round = failed_one
        cache = self.extract()
        df, templates, manifest = extraction.load_cache(cache, data_root=self.data)
        self.assertEqual(len(df), 6)
        self.assertEqual(manifest["failed_recordings"], 2)
        for name in templates:
            self.assertTrue((templates[name][df["failed"].to_numpy() == 1] == 0).all())


if __name__ == "__main__":
    unittest.main()
