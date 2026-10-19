"""Target-free final preparation, guarded extraction and persistence contracts."""
from dataclasses import replace
from concurrent.futures import Future
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bp_monitor_att_fusion import mean_beat_final_data as final
from bp_monitor_att_fusion.beat_data import prepare_beat_partition, sample_beat_batch
from bp_monitor_att_fusion.beat_extraction import extract_recording
from bp_monitor_att_fusion.beat_guard import GuardedExtractionError
from bp_monitor_att_fusion.tests import test_data as data_fixtures
from bp_monitor_att_fusion.tests.test_beat_data import context, record
from bp_monitor_att_fusion.tests.test_beat_extraction import paired_signal, synthetic_extractor


class FinalPartitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data_fixtures.DataAdapterTests.setUpClass()
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        data_fixtures.DataAdapterTests.tearDownClass()
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        self.fixture = data_fixtures.DataAdapterTests()
        self.fixture.setUp()
        self.counts = {"train": (6, 3), "test": (1, 1)}

    def full(self):
        with patch.object(final, "EXPECTED_COUNTS", self.counts):
            return final._full_inputs(self.fixture.inputs)

    def test_full_refit_uses_former_validation_rows_and_keeps_test_out(self):
        inputs = self.full()
        state = final.fit_preprocessing(inputs)
        train = self.fixture.frame.iloc[:6]
        self.assertEqual(state["training_rows"], 6)
        self.assertEqual(state["training_subjects"], 3)
        self.assertEqual(state["bp_center"], train[["sbp", "dbp"]].mean().to_numpy(np.float32).astype(float).tolist())
        col = state["columns"]["tab"].index("age")
        self.assertEqual(state["stats"]["tab"]["mean"][col], train.age.mean())
        self.assertEqual(state["stats"]["tab"]["std_plus_epsilon"][col], train.age.std(ddof=1) + 1e-6)
        self.fixture.frame.loc[6, state["columns"]["tab"]] = 99999
        self.assertEqual(state, final.fit_preprocessing(self.full()))

    def test_any_finite_test_target_is_rejected(self):
        self.fixture.frame.loc[6, "sbp"] = 125
        with self.assertRaisesRegex(ValueError, "no targets"):
            self.full()

    def test_no_population_omissions(self):
        with self.assertRaisesRegex(ValueError, "counts"):
            final._full_inputs(self.fixture.inputs)

    def test_full_preparation_test_has_no_targets_and_cannot_augment(self):
        inputs = self.full()
        records = {}
        for index, row in self.fixture.frame.iterrows():
            value = record(index, 2 if row.ecg_ok else 0)
            records[row.ID] = replace(value, recording_id=row.ID, subject_id=row.pid)
        partitions, frames = final._prepared_partitions(inputs, records, final.fit_preprocessing(inputs))
        self.assertEqual(len(partitions["train"].ids), 6)
        self.assertEqual(partitions["test"].name, "test")
        self.assertNotIn("y", partitions["test"].context.arrays)
        self.assertNotIn("sbp", frames["test"])
        inference_alias = replace(partitions["test"], context=replace(partitions["test"].context, name="validation"))
        batch = sample_beat_batch(inference_alias, [0], training=False, view=0)
        self.assertNotIn("y", batch)
        self.assertEqual(batch["beat_valid_mask"].sum().item(), 0)
        with self.assertRaises(ValueError):
            sample_beat_batch(partitions["test"], [0], training=True)

    def test_partition_roundtrip_retains_missing_partial_full_pools(self):
        for role in ("train", "test"):
            ctx = context(3, "train" if role == "train" else "validation")
            if role == "test":
                ctx.arrays.pop("y")
            part = prepare_beat_partition(ctx, {f"r{i}": record(i, n) for i, n in enumerate((0, 3, 40))})
            part = replace(part, context=replace(part.context, name=role))
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                final._save_partition(root, role, part)
                replay = final._load_partition(root, role)
                self.assertEqual(final._partition_record(part), final._partition_record(replay))
                self.assertEqual(replay.ids, part.ids)
                self.assertEqual([len(x) for x in replay.waveforms], [0, 3, 40])
                self.assertEqual("y" in replay.context.arrays, role == "train")

    def test_serialized_test_target_and_corrupt_pool_rejected(self):
        ctx = context(1, "validation")
        ctx.arrays.pop("y")
        part = prepare_beat_partition(ctx, {"r0": record(0, 3)})
        part = replace(part, context=replace(part.context, name="test"))
        for mutate in (lambda a: a.update(context__y=np.ones((1, 2), np.float32)),
                       lambda a: a["waveforms"].__setitem__((0, 0, 0), 999.)):
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                final._save_partition(root, "test", part)
                with np.load(root / "test.npz", allow_pickle=False) as archive:
                    arrays = {key: archive[key].copy() for key in archive.files}
                mutate(arrays)
                final._atomic_npz(root / "test.npz", arrays)
                with self.assertRaises(ValueError):
                    final._load_partition(root, "test")

    def test_packed_arrays_decompressed_once_for_multiple_recordings(self):
        ctx = context(3, "train")
        part = prepare_beat_partition(ctx, {f"r{i}": record(i, n) for i, n in enumerate((0, 3, 40))})
        original_load, reads = np.load, {}

        class TrackedArchive:
            def __init__(self, *args, **kwargs):
                self.archive = original_load(*args, **kwargs)
                self.files = self.archive.files

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.archive.close()

            def __getitem__(self, key):
                reads[key] = reads.get(key, 0) + 1
                return self.archive[key]

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            final._save_partition(root, "train", part)
            with patch.object(final.np, "load", side_effect=TrackedArchive):
                replay = final._load_partition(root, "train")
        self.assertEqual(final._partition_record(part), final._partition_record(replay))
        for key in ("waveforms", "centers", "timestamps", "cache_indices"):
            self.assertEqual(reads[key], 1)

    def test_completed_preparation_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "manifest.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "overwrite"):
                final.prepare(root, labelled_cache=root / "unused", final_identity={"protocol": "fixed"})


class FinalGuardTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.raw = self.root / "raw"
        (self.raw / "test").mkdir(parents=True)
        raw_file = self.raw / "test/0001.mat"
        raw_file.write_bytes(b"synthetic test source")
        self.entry = {"path": "test/0001.mat", "split": "test", "subject_id": "0001",
            "record_ids": ["subject_0001_1"], "size_bytes": raw_file.stat().st_size,
            "sha256": final.hash_file(raw_file)}
        self.parent = self.root / "parent"
        (self.parent / "parts").mkdir(parents=True)
        self.output = self.root / "output"
        self.parts = self.output / "parts"
        self.parts.mkdir(parents=True)
        self.signal, centers = paired_signal()
        self.extract = synthetic_extractor(self.signal, centers)
        self.extract.CHANNELS = ["ECG", "PPG_IR_1"]
        self.set_parent()
        def load(*args, **kwargs):
            self.assertIs(kwargs["with_target"], False)
            return [{"file_id": "subject_0001_1", "sbp": np.nan, "dbp": np.nan,
                     "signal_map": {"ECG": np.zeros(30000, np.float32), "PPG_IR_1": np.ones(30000, np.float32)}}]
        self.loader = Mock(side_effect=load)
        self.upstream = SimpleNamespace(extract=self.extract, loader=SimpleNamespace(load_subject_segments=self.loader))

    def set_parent(self):
        result = extract_recording(self.extract, {})
        row = {**result.features, "ID": "subject_0001_1", "pid": "0001", "split": "test", "round": 1,
               "n_rounds": 1, "sbp": None, "dbp": None}
        path = self.parent / "parts/test_0001.npz"
        final._atomic_npz(path, {"rows": np.asarray([json.dumps(row)]),
                                 **{key: value[None] for key, value in result.templates.items()}})
        self.parent_digest = final.hash_file(path)

    def tearDown(self):
        self.temporary.cleanup()

    def job(self):
        return (self.entry, str(self.raw), str(self.parent), self.parent_digest, str(self.parts), "synthetic-fingerprint")

    def run_extract(self):
        with patch.object(final, "load_upstream", return_value=self.upstream):
            return final._extract_test_subject(self.job())

    def test_dual_load_guard_proof_targets_absent_and_verified_resume(self):
        name, marker = self.run_extract()
        self.assertEqual(self.loader.call_count, 2)
        records, rows = final._read_test_part(self.parts / name, self.entry)
        self.assertEqual(len(records["subject_0001_1"].windows), 3)
        self.assertNotIn("sbp", rows[0])
        self.assertNotIn("dbp", rows[0])
        self.assertEqual(rows[0]["guard_proof"]["pass_count"], 2)
        self.assertEqual(final._resume_test_part(self.parts, self.entry, "synthetic-fingerprint"), marker)

    def test_unavailable_r_keeps_record(self):
        self.extract = synthetic_extractor(self.signal, np.array([1000, 2000, 3000]), available=False)
        self.extract.CHANNELS = ["ECG", "PPG_IR_1"]
        self.upstream.extract = self.extract
        self.set_parent()
        name, _ = self.run_extract()
        records, _ = final._read_test_part(self.parts / name, self.entry)
        self.assertEqual(list(records), self.entry["record_ids"])
        self.assertEqual(len(records["subject_0001_1"].windows), 0)
        self.assertEqual(records["subject_0001_1"].failure_reason, "unavailable_r_reference")

    def test_rejected_guard_retains_incident_and_no_retry(self):
        error = GuardedExtractionError("synthetic mismatch", {"raw_original": np.arange(3)}, {"test": "original calls"})
        with patch("bp_monitor_att_fusion.beat_guard.guarded_extract", side_effect=error) as call:
            with self.assertRaises(GuardedExtractionError):
                self.run_extract()
        self.assertEqual(call.call_count, 1)
        self.assertEqual(self.loader.call_count, 2)
        self.assertFalse(list(self.parts.glob("*.npz")))
        evidence = self.output / "incidents/subject_0001_1_1.npz"
        receipt = final.read_json(evidence.with_suffix(".json"))
        self.assertEqual(receipt["original_call_evidence_sha256"], final.hash_file(evidence))
        with self.assertRaisesRegex(ValueError, "Unreviewed"):
            final._review_incidents(self.output, "synthetic-fingerprint", resume=True)

    def test_nonmissing_test_loader_target_rejected_before_extract(self):
        self.loader.side_effect = lambda *args, **kwargs: [{"file_id": "subject_0001_1", "sbp": 120, "dbp": np.nan}]
        with self.assertRaisesRegex(ValueError, "nonmissing targets"):
            self.run_extract()

    def test_corrupt_incompatible_or_uncommitted_shard_cannot_resume(self):
        name, _ = self.run_extract()
        with self.assertRaisesRegex(ValueError, "incompatible"):
            final._resume_test_part(self.parts, self.entry, "different-fingerprint")
        path = self.parts / name
        path.write_bytes(path.read_bytes() + b"corrupt")
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            final._resume_test_part(self.parts, self.entry, "synthetic-fingerprint")
        path.with_suffix(".json").unlink()
        with self.assertRaisesRegex(ValueError, "Uncommitted"):
            final._resume_test_part(self.parts, self.entry, "synthetic-fingerprint")

    def test_parent_checksum_failure_stops_before_official_load(self):
        self.parent_digest = "0" * 64
        with self.assertRaisesRegex(ValueError, "Parent test shard"):
            self.run_extract()
        self.assertEqual(self.loader.call_count, 0)

    def test_native_worker_failure_stops_scheduling_and_requires_review(self):
        entries = [{**self.entry, "subject_id": f"{i:04d}", "record_ids": [f"subject_{i:04d}_1"]}
                   for i in (1, 2, 3)]
        identity = {"raw_inputs": entries, "purpose": "synthetic bounded scheduling"}
        parent = {"shards": {final._part_name(entry): {"sha256": self.parent_digest} for entry in entries}}
        future = Future()
        future.set_exception(RuntimeError("synthetic native worker termination"))
        pool = Mock()
        pool.submit.return_value = future
        pool.__enter__ = Mock(return_value=pool)
        pool.__exit__ = Mock(return_value=False)
        output = self.root / "native_failure"
        with patch.object(final, "_test_identity", return_value=identity), \
             patch.object(final, "_check_input"), \
             patch.object(final, "_resume_test_part", return_value=None), \
             patch.object(final, "ProcessPoolExecutor", return_value=pool):
            with self.assertRaisesRegex(RuntimeError, "native worker"):
                final._extract_test_cache(output, {"data_root": self.raw, "parent_cache": self.parent}, parent,
                    resume=False, workers=1, incident_review=None)
        self.assertEqual(pool.submit.call_count, 1)
        receipt = final.read_json(output / "incidents/supervisor_failure_1.json")
        self.assertIs(receipt["review_required_before_resume"], True)
        self.assertIs(receipt["automatic_retry"], False)
        with self.assertRaisesRegex(ValueError, "Unreviewed"):
            final._review_incidents(output, final.hash_json(identity), resume=True)


if __name__ == "__main__":
    unittest.main()
