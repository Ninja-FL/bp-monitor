"""Execution-v2 data integrity, diagnostic isolation and replay contracts."""
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bp_monitor_att_fusion import mean_beat_final as legacy
from bp_monitor_att_fusion import mean_beat_final_v2 as pipeline
from bp_monitor_att_fusion import mean_beat_final_v2_data as data
from bp_monitor_att_fusion.beat_data import prepare_beat_partition
from bp_monitor_att_fusion.beat_runtime import seal_manifest
from bp_monitor_att_fusion.runtime import atomic_json, read_json
from bp_monitor_att_fusion.tests.test_beat_data import context, record


def partition(role="train"):
    ctx = context(3, "train" if role == "train" else "validation")
    if role == "test":
        ctx.arrays.pop("y")
    part = prepare_beat_partition(ctx, {f"r{i}": record(i, n) for i, n in enumerate((0, 3, 40))})
    return replace(part, context=replace(part.context, name=role))


class OrdinaryPreparedInputTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.part = partition()
        legacy.data._save_partition(self.root, "train", self.part)

    def tearDown(self):
        self.temporary.cleanup()

    def mutate_archive(self, change, role="train"):
        path = self.root / f"{role}.npz"
        with np.load(path, allow_pickle=False) as values:
            arrays = {key: values[key].copy() for key in values.files}
        change(arrays)
        legacy.data._atomic_npz(path, arrays)

    def test_saved_values_loaded_without_reconstructed_tensor_hashes(self):
        metadata = read_json(self.root / "train_metadata.json")
        metadata["record"] = {"diagnostic_only": "deliberately not a numerical reference"}
        atomic_json(self.root / "train_metadata.json", metadata)
        with patch.object(legacy.data, "_partition_record", side_effect=AssertionError("No replay")), \
             patch.object(legacy.data, "_load_partition", side_effect=AssertionError("No legacy loader")):
            loaded = data.load_partition(self.root, "train")
        self.assertEqual(loaded.ids, self.part.ids)
        self.assertEqual([len(w) for w in loaded.waveforms], [0, 3, 40])
        self.assertEqual(loaded.availability.tolist(), [False, True, True])
        for key in self.part.context.arrays:
            self.assertTrue(torch.equal(loaded.context.arrays[key], self.part.context.arrays[key]))
        for a, b in zip(loaded.waveforms, self.part.waveforms):
            np.testing.assert_array_equal(a, b)
            self.assertFalse(a.flags.writeable)

    def test_test_partition_remains_target_free_with_unavailable_rows(self):
        part = partition("test")
        legacy.data._save_partition(self.root, "test", part)
        loaded = data.load_partition(self.root, "test")
        self.assertEqual(loaded.name, "test")
        self.assertNotIn("y", loaded.context.arrays)
        self.assertEqual(len(loaded.ids), 3)
        self.assertFalse(loaded.availability[0])

    def test_new_test_target_field_rejected(self):
        legacy.data._save_partition(self.root, "test", partition("test"))
        self.mutate_archive(lambda a: a.update(context__y=np.zeros((3, 2), np.float32)), "test")
        with self.assertRaisesRegex(ValueError, "test target policy"):
            data.load_partition(self.root, "test")

    def test_nonfinite_waveform_is_invalid_even_without_replay(self):
        self.mutate_archive(lambda a: a["waveforms"].__setitem__((0, 0, 0), np.nan))
        with self.assertRaisesRegex(ValueError, "waveform"):
            data.load_partition(self.root, "train")

    def test_nonfinite_context_rejected(self):
        self.mutate_archive(lambda a: a["context__tab"].__setitem__((0, 0), np.inf))
        with self.assertRaisesRegex(ValueError, "context tab"):
            data.load_partition(self.root, "train")

    def test_ecg_availability_is_binary(self):
        self.mutate_archive(lambda a: a["context__ecg_ok"].__setitem__((0, 0), 0.5))
        with self.assertRaisesRegex(ValueError, "ECG availability"):
            data.load_partition(self.root, "train")

    def test_context_shape_and_precision_rejected(self):
        for change in (lambda a: a.update(context__tab=a["context__tab"][:, :-1]),
                       lambda a: a.update(context__tab=a["context__tab"].astype(np.float64))):
            legacy.data._save_partition(self.root, "train", self.part)
            self.mutate_archive(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "context"):
                data.load_partition(self.root, "train")

    def test_duplicate_ids_rejected(self):
        self.mutate_archive(lambda a: a["ids"].__setitem__(1, a["ids"][0]))
        with self.assertRaisesRegex(ValueError, "identity"):
            data.load_partition(self.root, "train")

    def test_offsets_and_availability_cannot_claim_missing_beats_exist(self):
        for change in (lambda a: a["availability"].__setitem__(0, True),
                       lambda a: a["offsets"].__setitem__(1, -1)):
            legacy.data._save_partition(self.root, "train", self.part)
            self.mutate_archive(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                data.load_partition(self.root, "train")

    def test_tiny_timestamp_roundoff_preserves_original_sample_reference(self):
        self.mutate_archive(lambda a: a["timestamps"].__setitem__(0, a["timestamps"][0] + 1e-10))
        loaded = data.load_partition(self.root, "train")
        np.testing.assert_array_equal(loaded.centers[1], self.part.centers[1])
        self.assertAlmostEqual(loaded.timestamps[1][0], self.part.timestamps[1][0] + 1e-10)

    def test_timestamp_sample_reference_and_beat_order_remain_exact(self):
        for change in (lambda a: a["timestamps"].__setitem__(0, a["timestamps"][0] + 0.002),
                       lambda a: a["centers"].__setitem__(1, a["centers"][0]),
                       lambda a: a["cache_indices"].__setitem__(0, -1)):
            legacy.data._save_partition(self.root, "train", self.part)
            self.mutate_archive(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "ordering|alignment"):
                data.load_partition(self.root, "train")

    def test_wrong_metadata_partition_role_rejected(self):
        metadata = read_json(self.root / "train_metadata.json")
        metadata["role"] = "test"
        atomic_json(self.root / "train_metadata.json", metadata)
        with self.assertRaisesRegex(ValueError, "role"):
            data.load_partition(self.root, "train")

    def test_saved_file_corruption_still_stops_before_tensor_loading(self):
        seal_manifest(self.root, {"kind": legacy.data.KIND, "schema_version": 1, "status": "complete"},
                      ["train.npz", "train_metadata.json"])
        with (self.root / "train.npz").open("ab") as handle:
            handle.write(b"corrupt")
        with patch.object(data, "load_partition") as load:
            with self.assertRaisesRegex(ValueError, "checksum"):
                data.load_prepared(self.root)
        load.assert_not_called()


class ExecutionPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.config = {"protocol_sha256": "protocol", "settings": {"epochs": 11},
            "execution": {"canonical_batch_hash_checks": False},
            "paths": {"prepared_bundle": str(self.root / "prepared")},
            "verification": {"prediction_rtol": 1e-6, "prediction_atol_mmHg": 1e-5}}
        self.backend = {"device": "cpu", "precision": "float32"}
        (self.root / "prepared").mkdir()
        (self.root / "prepared/manifest.json").write_text("{}")

    def tearDown(self):
        self.temporary.cleanup()

    def open(self, run, resume=False):
        with patch.object(pipeline.engine, "configure_backend", return_value=self.backend), \
             patch.object(pipeline, "sources", return_value={"new_runner.py": "source"}):
            return pipeline._open_run(run, self.config, resume=resume, device="cpu")

    def test_completed_output_refused(self):
        run = self.root / "run"
        run.mkdir()
        (run / "complete.json").write_text("{}")
        with self.assertRaisesRegex(FileExistsError, "Completed"):
            self.open(run, resume=True)

    def test_resume_requires_explicit_matching_provenance(self):
        run = self.root / "run"
        self.open(run)
        before = pipeline.inventory(run)
        with self.assertRaisesRegex(ValueError, "Explicit resume"):
            self.open(run)
        self.open(run, resume=True)
        self.config["execution"]["canonical_batch_hash_checks"] = True
        with self.assertRaisesRegex(ValueError, "matching v2 provenance"):
            self.open(run, resume=True)
        self.assertEqual(before, pipeline.inventory(run))

    def test_foreign_nonempty_output_refused(self):
        run = self.root / "run"
        run.mkdir()
        (run / "user-file.txt").write_text("preserve")
        with self.assertRaisesRegex(ValueError, "Unrecognized"):
            self.open(run, resume=True)

    def test_diagnostic_failure_reports_separately_without_fitting_or_run_mutation(self):
        run, output = self.root / "run", self.root / "diagnostic"
        run.mkdir()
        (run / "retained.pt").write_bytes(b"unchanged checkpoint")
        before = pipeline.inventory(run)
        with patch.object(pipeline, "configuration", return_value=self.config), \
             patch.object(pipeline, "sources", return_value={"runner": "source"}), \
             patch.object(legacy.data, "load_prepared", side_effect=ValueError("numerical replay differs")), \
             patch.object(pipeline.training, "fit_run", side_effect=AssertionError("Must not fit")) as fit:
            receipt = pipeline.diagnose(run, output)
        self.assertEqual(receipt["status"], "failed")
        self.assertIn("numerical replay differs", receipt["error"])
        self.assertEqual(receipt["new_training_updates"], 0)
        self.assertFalse(receipt["training_status_modified"])
        self.assertEqual(before, pipeline.inventory(run))
        self.assertEqual(pipeline.sealed(output / "diagnostic.json"), receipt)
        fit.assert_not_called()

    def test_diagnostic_cannot_write_inside_training_or_reuse_output(self):
        run = self.root / "run"
        run.mkdir()
        for output in (run, run / "diagnostic", self.root):
            with self.subTest(output=output), \
                 patch.object(pipeline, "configuration", return_value=self.config), \
                 self.assertRaisesRegex(ValueError, "fresh separate"):
                pipeline.diagnose(run, output)

    def test_diagnostic_quantifies_mismatch_without_changing_training_state(self):
        run, output = self.root / "run", self.root / "diagnostic"
        run.mkdir()
        atomic_json(run / "run.json", pipeline.seal({"identity": "preserved"}))
        before = pipeline.inventory(run)
        left = {"waveforms": torch.zeros((1, 1, 5, 120), dtype=torch.float32)}
        right = {"waveforms": left["waveforms"].clone()}
        right["waveforms"][0, 0, 0, 0] = 0.0000019
        with patch.object(pipeline, "configuration", return_value=self.config), \
             patch.object(pipeline, "sources", return_value={"runner": "source"}), \
             patch.object(legacy.data, "load_prepared", return_value={"train": partition()}), \
             patch("bp_monitor_att_fusion.beat_data.sample_beat_batch", side_effect=[left, right]):
            receipt = pipeline.diagnose(run, output)
        self.assertEqual(receipt["status"], "mismatch")
        self.assertEqual(receipt["differences"]["waveforms"]["different_values"], 1)
        self.assertAlmostEqual(receipt["differences"]["waveforms"]["max_absolute_difference"], 0.0000019)
        self.assertEqual(receipt["new_training_updates"], 0)
        self.assertFalse(receipt["training_status_modified"])
        self.assertEqual(before, pipeline.inventory(run))
        self.assertEqual(receipt["run_identity_sha256"], before["run.json"])

    def test_numerical_replay_accepts_small_finite_difference_and_reports_it(self):
        reference = np.array([[100., 70.]], np.float64)
        actual = reference + np.array([[0.0001, 0.00007]])
        result = pipeline.numerical_match(actual, reference, self.config)
        self.assertTrue(result["numerical_match"])
        self.assertFalse(result["exact"])
        self.assertGreater(result["max_absolute_difference_mmHg"], 0)
        self.assertTrue(pipeline.numerical_match(reference, reference, self.config)["exact"])

    def test_absolute_tolerance_boundary_is_fixed(self):
        reference = np.zeros((1, 2), np.float64)
        actual = np.full((1, 2), 1e-5, np.float64)
        self.assertTrue(pipeline.numerical_match(actual, reference, self.config)["numerical_match"])
        actual[0, 0] = np.nextafter(actual[0, 0], np.inf)
        with self.assertRaisesRegex(ValueError, "declared tolerance"):
            pipeline.numerical_match(actual, reference, self.config)

    def test_prediction_mismatch_shape_and_nonfinite_rejected(self):
        reference = np.array([[100., 70.]])
        for actual in (reference + 0.01, reference.reshape(2), np.array([[np.nan, 70.]]),
                       np.array([[np.inf, 70.]])):
            with self.subTest(actual=actual), self.assertRaisesRegex(ValueError, "declared tolerance"):
                pipeline.numerical_match(actual, reference, self.config)

    def test_existing_prediction_output_refused_before_inference(self):
        output = self.root / "replay"
        output.mkdir()
        with patch.object(pipeline, "configuration", return_value=self.config), \
             patch.object(pipeline, "verify_completed"), \
             patch.object(pipeline, "_predict_models") as inference:
            with self.assertRaisesRegex(FileExistsError, "fresh"):
                pipeline.predict(self.root / "run", output, device="cpu")
        inference.assert_not_called()


if __name__ == "__main__":
    unittest.main()
