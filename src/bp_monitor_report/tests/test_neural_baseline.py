"""No-fit tests for N01 seed extension and frozen checkpoint policy."""
import copy
import json
from pathlib import Path
import random
import tempfile
import unittest
import zlib
from unittest.mock import patch

import numpy as np
import torch

from bp_monitor_report import neural_baseline as baseline


class DecodeFixture:
    index = [("/unchanged/0001.mat", 1)]

    def __init__(self, errors):
        self.errors, self.calls = list(errors), []
        self.value = (torch.tensor([1., 2.]), "original sample")

    def __len__(self):
        return 1

    def __getitem__(self, index):
        self.calls.append(index)
        if self.errors:
            raise self.errors.pop(0)
        return self.value


class NeuralBaselineTests(unittest.TestCase):
    def test_decode_retry_recovers_same_index_without_consuming_rng(self):
        data = DecodeFixture([TypeError("Expecting matrix here"), TypeError("Expecting matrix here")])
        with tempfile.TemporaryDirectory() as temporary:
            wrapped = baseline.DecodeRetryDataset(data, temporary, "test")
            python_rng, numpy_rng, torch_rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
            self.assertIs(wrapped[0], data.value)
            self.assertEqual(data.calls, [0, 0, 0])
            self.assertEqual(random.getstate(), python_rng)
            self.assertEqual(np.random.get_state()[0], numpy_rng[0])
            np.testing.assert_array_equal(np.random.get_state()[1], numpy_rng[1])
            self.assertEqual(np.random.get_state()[2:], numpy_rng[2:])
            self.assertTrue(torch.equal(torch.get_rng_state(), torch_rng))
            events = [json.loads(line) for line in (Path(temporary) / "worker_-1.jsonl").read_text().splitlines()]
            self.assertEqual([row["event"] for row in events], ["decode_retry", "decode_retry", "decode_recovered"])
            self.assertTrue(all(row["record_id"] == "subject_0001_1" and row["path"] == "/unchanged/0001.mat" for row in events))

    def test_decode_retry_exhausts_after_exactly_three_identical_reads(self):
        data = DecodeFixture([TypeError("Expecting matrix here")] * 4)
        with tempfile.TemporaryDirectory() as temporary:
            wrapped = baseline.DecodeRetryDataset(data, temporary, "test")
            with self.assertRaisesRegex(TypeError, "Expecting matrix here"):
                wrapped[0]
            self.assertEqual(data.calls, [0, 0, 0])
            events = [json.loads(line) for line in (Path(temporary) / "worker_-1.jsonl").read_text().splitlines()]
            self.assertEqual(events[-1]["event"], "decode_retry_exhausted")
            self.assertEqual(events[-1]["attempt"], 3)

    def test_zlib_retry_records_actual_exception_and_preserves_same_sample(self):
        error = zlib.error("Error -3 while decompressing data: incorrect data check")
        data = DecodeFixture([error])
        with tempfile.TemporaryDirectory() as temporary:
            wrapped = baseline.DecodeRetryDataset(data, temporary, "test")
            self.assertIs(wrapped[0], data.value)
            self.assertEqual(data.calls, [0, 0])
            events = [json.loads(line) for line in (Path(temporary) / "worker_-1.jsonl").read_text().splitlines()]
            self.assertEqual([row["event"] for row in events], ["decode_retry", "decode_recovered"])
            self.assertTrue(all(row["exception"] == repr(error) and row["exception_type"] == "zlib.error" for row in events))

    def test_unrelated_decode_errors_are_never_retried(self):
        for error in (TypeError("different problem"), OSError("read failed"), ValueError("invalid data")):
            data = DecodeFixture([error])
            with self.subTest(error=repr(error)), tempfile.TemporaryDirectory() as temporary:
                wrapped = baseline.DecodeRetryDataset(data, temporary, "test")
                with self.assertRaises(type(error)):
                    wrapped[0]
                self.assertEqual(data.calls, [0])
                self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_training_seed_does_not_change_frozen_partition(self):
        manifest = baseline.read_json(baseline.SPLIT)
        original = baseline.read_json(baseline.HISTORICAL / "config.json")
        splits = {"seed": 42, "train": manifest["train_subjects"], "val": manifest["validation_subjects"], "test": []}
        original_ids = copy.deepcopy(manifest)
        for seed in (42, 43, 44):
            config = dict(original, seed=seed, training_seed=seed, split_seed=42)
            baseline.validate_seed_split(config, splits, manifest)
            self.assertEqual(manifest, original_ids)
        for changes in ({"split_seed": 43}, {"training_seed": 42}, {"seed": 45, "training_seed": 45}):
            config = dict(original, seed=43, training_seed=43, split_seed=42)
            config.update(changes)
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "independent"):
                baseline.validate_seed_split(config, splits, manifest)

    def test_mutated_subject_split_is_rejected(self):
        manifest = baseline.read_json(baseline.SPLIT)
        config = dict(baseline.read_json(baseline.HISTORICAL / "config.json"), seed=43, training_seed=43, split_seed=42)
        splits = {"seed": 42, "train": manifest["train_subjects"].copy(), "val": manifest["validation_subjects"].copy()}
        splits["train"][0], splits["val"][0] = splits["val"][0], splits["train"][0]
        with self.assertRaisesRegex(ValueError, "Subject split mismatch"):
            baseline.validate_seed_split(config, splits, manifest)

    def test_selection_preserves_exact_ties_but_accepts_sub_nanomm_improvement(self):
        rows = [{"epoch": 1, "val_weighted_mae": 8.}, {"epoch": 2, "val_weighted_mae": 7.},
                {"epoch": 3, "val_weighted_mae": 7.}, {"epoch": 4, "val_weighted_mae": 7. - 1e-10}]
        self.assertEqual(baseline.selected_epoch(rows[:3]), 2)
        self.assertEqual(baseline.selected_epoch(rows), 4)
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            baseline.selected_epoch([{"epoch": 1, "val_weighted_mae": np.nan}])

    def test_dataset_indices_follow_manifest_order_and_reject_duplicates(self):
        class Dataset:
            index = [("/data/0002.mat", 1), ("/data/0001.mat", 1), ("/data/0001.mat", 2)]
        manifest = {"train_ids": ["subject_0001_1", "subject_0001_2"], "validation_ids": ["subject_0002_1"]}
        self.assertEqual(baseline.partition_indices(Dataset(), manifest), {"train": [1, 2], "validation": [0]})
        invalid = Dataset()
        invalid.index = invalid.index + [invalid.index[0]]
        with self.assertRaisesRegex(ValueError, "inventory differs"):
            baseline.partition_indices(invalid, manifest)

    def test_only_new_seeds_43_and_44_can_reach_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            for seed in (0, 42, 45):
                destination = Path(temporary) / str(seed)
                with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "Only fresh seeds"):
                    baseline.train_seed(seed, destination, {}, {}, None)
                self.assertFalse(destination.exists())
            existing = Path(temporary) / "existing"
            existing.mkdir()
            with self.assertRaisesRegex(ValueError, "Only fresh seeds"):
                baseline.train_seed(43, existing, {}, {}, None)

    def test_existing_run_refused_before_preflight_or_device_use(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(baseline, "preflight") as preflight:
            with self.assertRaisesRegex(ValueError, "fresh baseline run"):
                baseline.run(temporary)
            preflight.assert_not_called()

    def test_startup_failure_is_preserved_with_zero_fits_and_explicit_input_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "fresh"
            inputs = Path(temporary) / "recovered_inputs"
            with patch.object(baseline, "_run_precreated", side_effect=ValueError("Raw training MATs changed")) as execute:
                with self.assertRaisesRegex(ValueError, "MATs changed"):
                    baseline.run(destination, data_root=inputs)
                execute.assert_called_once_with(destination.resolve(), "cuda", inputs.resolve())
            failure = json.loads((destination / "failure.json").read_text())
            launch = json.loads((destination / "launch.json").read_text())
            self.assertEqual(failure["fit_events"], [])
            self.assertEqual(failure["optimizer_updates"], 0)
            self.assertFalse(failure["automatic_retry"])
            self.assertEqual(launch["data_root"], str(inputs.resolve()))
            self.assertEqual(launch["new_fit_starts"], 0)

    def test_archive_context_rejects_unverified_sources_before_import(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            (path / "Baseline.py").write_text("raise AssertionError('must not import')\n")
            with self.assertRaisesRegex(ValueError, "Unverified source snapshot"):
                with baseline.archived_modules(path):
                    self.fail("Imported an unverified model")


if __name__ == "__main__":
    unittest.main()
