"""Input verification must catch corrupt downloads and inconsistent inventories."""

import copy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("verify_inputs", ROOT / "scripts/verify_track1_inputs.py")
verifier = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verifier)


class InputVerificationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "relocated_download"
        self.manifests = self.root / "manifests"
        self.data.mkdir()
        self.manifests.mkdir()
        entries = []
        for group, subject in [("train", "0001"), ("train", "0002"), ("test", "0003")]:
            path = self.data / group / f"{subject}.mat"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(subject.encode())
            entries.append({"path": str(path.relative_to(self.data)), "split": group, "subject_id": subject,
                            "record_ids": [f"subject_{subject}_1"], "size_bytes": path.stat().st_size,
                            "sha256": verifier.file_hash(path)})
        for name in ("Baseline.py", "Data_Loader.py"):
            (self.data / name).write_text("# supplied source\n")
        with (self.data / "Sample_Submission.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["ID", "Predicted_SBP", "Predicted_DBP"])
            writer.writerow(["subject_0003_1", 0, 0])
        self.split = {"seed": 42, "cache_fingerprint": "frozen", "train_subjects": ["0001"],
                      "validation_subjects": ["0002"], "train_ids": ["subject_0001_1"],
                      "validation_ids": ["subject_0002_1"]}
        self.write("subject_holdout_80_20_seed42.json", self.split)
        self.write("input_manifest.json", entries)
        self.write("external_files.json", {name: {"sha256": verifier.file_hash(self.data / name),
            "size_bytes": (self.data / name).stat().st_size} for name in
            ("Baseline.py", "Data_Loader.py", "Sample_Submission.csv")})
        self.write("feature_artifact.json", {"fingerprint": "frozen"})
        self.refresh_lock()

    def write(self, name, value):
        (self.manifests / name).write_text(json.dumps(value))

    def refresh_lock(self):
        split = json.loads((self.manifests / "subject_holdout_80_20_seed42.json").read_text())
        canonical = json.dumps(split, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        self.write("provenance.json", {"schema_version": 1, "feature_fingerprint": "frozen",
            "split_canonical_sha256": hashlib.sha256(canonical).hexdigest(),
            "file_sha256": {p.name: verifier.file_hash(p) for p in self.manifests.glob("*.json")
                            if p.name != "provenance.json"},
            "expected_inventory": {"train_subjects": 2, "test_subjects": 1, "train_records": 2,
                "test_records": 1, "development_train_subjects": 1, "development_validation_subjects": 1,
                "development_train_records": 1, "development_validation_records": 1}})

    def test_relocated_input_inventory_passes_without_loading_mat(self):
        result = verifier.verify_inputs(self.data, self.manifests)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["verified_mat_files"], 3)

    def test_changed_mat_bytes_and_missing_external_code_fail(self):
        (self.data / "train/0001.mat").write_bytes(b"0009")
        (self.data / "Baseline.py").unlink()
        with self.assertRaisesRegex(ValueError, r"content mismatch train/0001.mat[\s\S]*missing Baseline.py"):
            verifier.verify_inputs(self.data, self.manifests)

    def test_extra_file_and_mutated_manifest_fail(self):
        (self.data / "train/9999.mat").write_bytes(b"extra")
        with self.assertRaisesRegex(ValueError, "unexpected MAT"):
            verifier.verify_inputs(self.data, self.manifests)
        self.write("input_manifest.json", [])
        with self.assertRaisesRegex(ValueError, "manifest checksum"):
            verifier.verify_inputs(self.data, self.manifests)

    def test_overlapping_or_misaligned_frozen_split_fails(self):
        for field, value in [("validation_subjects", ["0001"]), ("train_ids", ["subject_0002_1"])]:
            with self.subTest(field=field):
                changed = copy.deepcopy(self.split)
                changed[field] = value
                self.write("subject_holdout_80_20_seed42.json", changed)
                self.refresh_lock()
                with self.assertRaisesRegex(ValueError, "partition|recording split"):
                    verifier.verify_inputs(self.data, self.manifests)

    def test_duplicate_and_escaping_paths_fail_even_with_matching_lock(self):
        entries = json.loads((self.manifests / "input_manifest.json").read_text())
        for altered in [entries + [entries[0]], [{**entries[0], "path": "../escape.mat"}, *entries[1:]]]:
            with self.subTest(altered=altered[0]["path"]):
                self.write("input_manifest.json", altered)
                self.refresh_lock()
                with self.assertRaisesRegex(ValueError, "Duplicate|contained"):
                    verifier.verify_inputs(self.data, self.manifests)


if __name__ == "__main__":
    unittest.main()
