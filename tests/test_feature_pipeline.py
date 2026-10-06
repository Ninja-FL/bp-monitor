"""End-to-end feature isolation, worker reproducibility, and resume contracts."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import copy
import csv
import io
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import savemat
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor.data.track1 import ACC_CHANNELS, PPG_CHANNELS, load_subject
from bp_monitor.experiments import extract as experiment
from bp_monitor.experiments.provenance import (
    atomic_json,
    environment,
    file_hash,
    fingerprint,
    open_text,
    read_shard,
    write_shard,
)
from bp_monitor.features.pipeline import extract_record, feature_schema


def synthetic_subject(with_targets=True, missing_demographics=False):
    fs = 500
    time = np.arange(12 * fs) / fs
    r_times = np.arange(0.5, 12, 1)
    ecg = np.sum(np.exp(-0.5 * ((time[:, None] - r_times[None, :]) / 0.012) ** 2), axis=1)
    phase = (time - 0.68) % 1.0
    pulse = phase**2 * np.exp(-phase / 0.09)
    pulse = pulse / pulse.max()
    signals = {name: pulse * (1 + index / 20) for index, name in enumerate(PPG_CHANNELS)}
    signals["ECG"] = ecg
    signals.update({name: np.zeros(1200) for name in ACC_CHANNELS})
    mat = {"data": {"round1": signals}, "DemoInfo": {"sex": "unknown"} if missing_demographics else {"age": "46", "sex": "female", "height": "172", "weight": "64"}}
    if with_targets:
        mat["sbpdbp"] = np.array([[140, 90], [150, 100]], dtype=np.uint8)
    return mat


class FeaturePipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "input_data"
        (self.data / "train").mkdir(parents=True)
        (self.data / "test").mkdir()
        savemat(self.data / "train/0007.mat", synthetic_subject())
        savemat(self.data / "train/0008.mat", synthetic_subject(missing_demographics=True))
        savemat(self.data / "test/0099.mat", synthetic_subject(with_targets=False))
        (self.data / "Sample_Submission.csv").write_text("ID,Predicted_SBP,Predicted_DBP\nsubject_0099_1,0,0\n")
        self.cfg = yaml.safe_load((ROOT / "configs/features/track1_core_v1.yaml").read_text())
        self.cfg["data_root"] = str(self.data)
        self.cfg["execution"].update(workers=1, progress=False, resume=False, train_only=False, limit_train_subjects=None)
        self.cfg["expected_inventory"] = dict(train_subjects=2, train_records=2, test_subjects=1, test_records=1)
        self.scientific = {key: copy.deepcopy(self.cfg[key]) for key in ("feature_set", "schema_version", "sampling_rates", "processing")}
        self.inputs = experiment.collect_inputs(self.cfg)
        self.schema = feature_schema()

    def _subject(self, item):
        return experiment.process_subject(str(self.data / item["path"]), item, self.scientific)

    def test_individual_and_batch_features_agree_and_labels_are_isolated(self):
        item = self.inputs[0]
        record = load_subject(self.data / item["path"])[0]
        individual, _, _ = extract_record(record, self.scientific)
        original = self._subject(item)
        self.assertEqual(individual, original["rows"][0])
        self.assertNotIn("SBP", individual)
        self.assertNotIn("DBP", individual)
        changed = synthetic_subject()
        changed["sbpdbp"] = np.array([[100, 50], [110, 60]], dtype=np.uint8)
        savemat(self.data / item["path"], changed)
        with self.assertRaisesRegex(ValueError, "Input changed"):
            self._subject(item)
        new_item = {**item, "sha256": file_hash(self.data / item["path"])}
        altered = self._subject(new_item)
        self.assertEqual(original["rows"], altered["rows"])
        self.assertNotEqual(original["targets"], altered["targets"])
        self.assertEqual(altered["targets"][0]["SBP"], 105.0)
        missing = self._subject(self.inputs[1])["rows"][0]
        self.assertIsNone(missing["demo_age_years"])
        self.assertIsNone(missing["demo_sex_male"])
        self.assertEqual(missing["motion_available"], 0)
        self.assertIsNone(missing["motion_x_std"])
        self.assertEqual(len(missing), self.schema["feature_count"] + len(self.schema["index_columns"]))

    def test_spawn_two_workers_matches_serial_features(self):
        serial = [self._subject(item) for item in self.inputs]
        with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(experiment.process_subject, str(self.data / item["path"]), item, self.scientific) for item in self.inputs]
            parallel = [future.result(timeout=60) for future in futures]
        for expected, actual in zip(serial, parallel):
            self.assertEqual(expected["rows"], actual["rows"])
            self.assertEqual(expected["targets"], actual["targets"])
            self.assertEqual(expected["input_sha256"], actual["input_sha256"])
            for first, second in zip(expected["diagnostics"], actual["diagnostics"]):
                self.assertEqual({k: v for k, v in first.items() if k != "elapsed_seconds"}, {k: v for k, v in second.items() if k != "elapsed_seconds"})

    def test_resume_reuses_subject_checkpoint_and_verifies_finished_artifact(self):
        env = environment()
        sources = {"fixture.py": "fixed-test-source-hash"}
        (self.root / "fixture.py").write_text("# Isolated extraction test source snapshot\n")
        identity = fingerprint(self.scientific, self.schema, sources, self.inputs, env)
        cache = self.root / "data/processed/track1/features" / self.cfg["feature_set"] / identity
        first = self._subject(self.inputs[0])
        write_shard(experiment.shard_path(cache, self.inputs[0]), first, identity)
        self.cfg["execution"]["resume"] = True
        # Report rendering is covered by the full-data acceptance run. Here the
        # actual scheduler, checkpoints, tables, and completion checks all run.
        with patch.object(experiment, "PROJECT_ROOT", self.root), patch.object(experiment, "source_manifest", return_value=sources), patch("bp_monitor.experiments.reporting.build_report", return_value={}), redirect_stdout(io.StringIO()):
            with patch.object(experiment, "process_subject", wraps=experiment.process_subject) as processed:
                status = experiment.run(self.cfg)
                self.assertEqual(processed.call_count, len(self.inputs) - 1)
            self.assertEqual(status["record_counts"], {"train": 2, "test": 1})
            self.assertEqual(status["fingerprint"], identity)
            files_before = {path.name: file_hash(path) for path in cache.iterdir() if path.is_file()}
            # Execution-only changes may reuse the same artifact. No new
            # processes or signal extraction should be launched for a cache hit.
            self.cfg["execution"]["workers"] = 2
            with patch.object(experiment, "process_subject", side_effect=AssertionError("Completed cache unexpectedly recomputed")):
                resumed = experiment.run(self.cfg)
            self.assertEqual(resumed["fingerprint"], identity)
            self.assertEqual(files_before, {path.name: file_hash(path) for path in cache.iterdir() if path.is_file()})
        with open_text(cache / "features_train.csv.gz") as stream:
            train = list(csv.DictReader(stream))
        with open_text(cache / "features_test.csv.gz") as stream:
            test = list(csv.DictReader(stream))
        self.assertEqual([row["ID"] for row in train], ["subject_0007_1", "subject_0008_1"])
        self.assertEqual([row["ID"] for row in test], ["subject_0099_1"])
        self.assertEqual(set(train[0]), set(test[0]))
        self.assertEqual(train[1]["demo_age_years"], "")
        with (cache / "targets_train.csv").open() as stream:
            targets = list(csv.DictReader(stream))
        self.assertEqual([row["ID"] for row in targets], [row["ID"] for row in train])
        self.assertEqual(targets[0]["SBP"], "145.0")
        # Completed artifacts must not be trusted after on-disk corruption.
        with (cache / "features_test.csv.gz").open("ab") as stream:
            stream.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            experiment.verify_completed(cache, identity)

    def test_corrupt_incompatible_and_structurally_invalid_shards_are_rejected(self):
        item = self.inputs[0]
        payload = self._subject(item)
        path = self.root / "checkpoint.json"
        write_shard(path, payload, "expected-fingerprint")
        restored = read_shard(path, "expected-fingerprint", item["sha256"])
        experiment.validate_payload(restored, item, self.schema)
        self.assertEqual(restored["rows"], payload["rows"])
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            read_shard(path, "different-fingerprint", item["sha256"])
        with self.assertRaisesRegex(ValueError, "Input changed"):
            read_shard(path, "expected-fingerprint", "new-input-hash")
        serialized = json.loads(path.read_text())
        serialized["payload"]["rows"][0]["demo_age_years"] = 900
        atomic_json(path, serialized)
        with self.assertRaisesRegex(ValueError, "corrupted"):
            read_shard(path, "expected-fingerprint", item["sha256"])
        broken = copy.deepcopy(payload)
        broken["rows"][0]["ID"] = "subject_other_1"
        # A correctly checksummed but incompatible recording inventory also fails.
        write_shard(path, broken, "expected-fingerprint")
        with self.assertRaisesRegex(ValueError, "recording inventory"):
            experiment.validate_payload(read_shard(path, "expected-fingerprint", item["sha256"]), item, self.schema)
        broken = copy.deepcopy(payload)
        broken["rows"][0].pop("demo_age_years")
        write_shard(path, broken, "expected-fingerprint")
        with self.assertRaisesRegex(ValueError, "schema"):
            experiment.validate_payload(read_shard(path, "expected-fingerprint", item["sha256"]), item, self.schema)

    def test_fingerprint_tracks_scientific_dependencies_not_locations(self):
        env = environment()
        sources = {"extractor.py": "source-hash"}
        base = fingerprint(self.scientific, self.schema, sources, self.inputs, env)
        moved_data = self.root / "relocated_inputs"
        shutil.copytree(self.data, moved_data)
        relocated = copy.deepcopy(self.cfg)
        relocated["data_root"] = str(moved_data)
        relocated["execution"]["workers"] = 2
        moved_inputs = experiment.collect_inputs(relocated)
        relocated_scientific = {key: relocated[key] for key in self.scientific}
        self.assertEqual(base, fingerprint(relocated_scientific, self.schema, sources, moved_inputs, env))
        for dependency in ("configuration", "schema", "sources", "inputs", "numpy", "scipy"):
            scientific, schema, altered_sources, inputs, altered_env = copy.deepcopy((self.scientific, self.schema, sources, self.inputs, env))
            if dependency == "configuration":
                scientific["processing"]["peak_prominence_fraction"] = 0.3
            elif dependency == "schema":
                schema["features"][0]["units"] = "modified-units"
            elif dependency == "sources":
                altered_sources["extractor.py"] = "modified-source-hash"
            elif dependency == "inputs":
                inputs[0]["sha256"] = "modified-input-hash"
            else:
                altered_env["packages"][dependency] = "future-version"
            with self.subTest(dependency=dependency):
                self.assertNotEqual(base, fingerprint(scientific, schema, altered_sources, inputs, altered_env))

    def test_completed_inventory_rechecks_current_submission_order_and_counts(self):
        cache = self.root / "inventory_cache"
        cache.mkdir()
        cfg = copy.deepcopy(self.cfg)
        cfg["expected_inventory"]["test_records"] = 2
        rows = {"train": [("subject_0007_1", "0007"), ("subject_0008_1", "0008")], "test": [("subject_0099_1", "0099"), ("subject_0099_2", "0099")]}
        for split, identities in rows.items():
            with open_text(cache / f"features_{split}.csv.gz", "wt") as stream:
                writer = csv.writer(stream)
                writer.writerow(["ID", "subject_id", "round_index", "example_feature"])
                writer.writerows((record_id, subject, index + 1, "") for index, (record_id, subject) in enumerate(identities))
        sample = self.data / "Sample_Submission.csv"
        expected_sample = "ID,Predicted_SBP,Predicted_DBP\nsubject_0099_1,0,0\nsubject_0099_2,0,0\n"
        sample.write_text(expected_sample)
        self.assertEqual(experiment.verify_completed_inventory(cache, cfg), {"train": 2, "test": 2})
        sample.write_text("ID,Predicted_SBP,Predicted_DBP\nsubject_0099_2,0,0\nsubject_0099_1,0,0\n")
        with self.assertRaisesRegex(ValueError, "current sample submission"):
            experiment.verify_completed_inventory(cache, cfg)
        sample.write_text(expected_sample)
        cfg["expected_inventory"]["train_records"] = 3
        with self.assertRaisesRegex(ValueError, "training recording inventory"):
            experiment.verify_completed_inventory(cache, cfg)

    def test_extraction_imports_no_torch_or_lightning(self):
        script = "import sys; import bp_monitor.experiments.extract; assert not any(k == 'torch' or k.startswith('torch.') or 'lightning' in k for k in sys.modules)"
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
