"""Synthetic BS2 shard serialization, cache provenance and recovery tests."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_att_fusion import beat_cache as cache
from bp_monitor_att_fusion import beat_runtime as runtime
from bp_monitor_att_fusion import beat_guard
from bp_monitor_att_fusion.beat_extraction import BeatExtraction


class BeatCacheTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = self.root / "cache"
        self.parts = self.directory / "parts"
        self.parts.mkdir(parents=True)
        self.path = self.parts / "subject_0001.npz"
        self.entry = {"subject_id": "0001", "record_ids": ["subject_0001_1", "subject_0001_2"],
                      "sha256": "fixture-raw-hash", "split": "train"}
        self.membership = {rid: "train" for rid in self.entry["record_ids"]}
        self.rows = [
            {"ID": "subject_0001_1", "subject_id": "0001", "partition": "train", "sbp": 123.5,
             "dbp": 75.25, "available": True, "reference_mode": "direct", "fallback": False,
             "failure_reason": None, "parent_scalar_differences": [], "evidence_hashes": {}},
            {"ID": "subject_0001_2", "subject_id": "0001", "partition": "train", "sbp": 129.75,
             "dbp": 78.5, "available": False, "reference_mode": "unavailable", "fallback": False,
             "failure_reason": "no_usable_r_reference", "parent_scalar_differences": [], "evidence_hashes": {}},
        ]
        centers = np.array([103, 576, 1049], np.int64)
        self.arrays = {
            "rows": np.asarray([json.dumps(row) for row in self.rows]),
            "offsets": np.array([0, 3, 3], np.int64),
            "candidate_offsets": np.array([0, 5, 5], np.int64),
            "windows": np.arange(3 * 5 * 120, dtype=np.float16).reshape(3, 5, 120),
            "centers": centers, "source_order": np.array([1, 2, 3], np.int64),
            "candidate_centers": np.array([30, 103, 576, 1049, 29990], np.int64),
            "quality_scores": np.array([0.9, 0.95, 0.8], np.float64),
            "quality_pass": np.ones(3, bool), "effective_mask": np.ones(3, bool),
            "timestamps": centers.astype(np.float64) / 500,
        }
        self.results = []
        for i, row in enumerate(self.rows):
            sl = slice(self.arrays["offsets"][i], self.arrays["offsets"][i + 1])
            candidate_sl = slice(self.arrays["candidate_offsets"][i], self.arrays["candidate_offsets"][i + 1])
            result = BeatExtraction(self.arrays["windows"][sl].copy(), self.arrays["centers"][sl].copy(),
                self.arrays["source_order"][sl].copy(), self.arrays["candidate_centers"][candidate_sl].copy(),
                self.arrays["quality_scores"][sl].copy(), self.arrays["quality_pass"][sl].copy(),
                self.arrays["effective_mask"][sl].copy(), row["reference_mode"], row["failure_reason"],
                {"ecg_ok": float(row["available"])}, {},
                {"paired_windows": self.arrays["windows"][sl].astype(np.float64),
                 "r_samples": self.arrays["centers"][sl].copy()})
            with patch.object(beat_guard, "extract_recording", return_value=result):
                _, proof = beat_guard.guarded_extract(object(), {"synthetic": np.arange(10.)},
                    {"synthetic": np.arange(10.)}, {"ecg_ok": float(row["available"])}, {})
            row["guard_proof"] = proof
            row["evidence_hashes"] = proof["evidence_hashes"]["a"]
            self.results.append(result)
        self.arrays["rows"] = np.asarray([json.dumps(row) for row in self.rows])
        self.fingerprint = "fixture-scientific-identity"

    def write_part(self, arrays=None, marker=True):
        cache._atomic_npz(self.path, self.arrays if arrays is None else arrays)
        receipt = {"fingerprint": self.fingerprint, "input_sha256": self.entry["sha256"],
                   "record_ids": self.entry["record_ids"], "sha256": runtime.hash_file(self.path)}
        if marker:
            runtime.atomic_json(self.path.with_suffix(".json"), receipt)
        return receipt

    def complete_cache(self):
        receipt = self.write_part()
        self.frozen = {"train_ids": self.entry["record_ids"], "train_subjects": ["0001"],
                       "validation_ids": [], "validation_subjects": []}
        self.split = self.root / "split.json"
        runtime.atomic_json(self.split, self.frozen)
        self.identity = {"fixture": "unchanged", "raw_inputs": [self.entry], "pilot_subjects": 0}
        self.fingerprint = runtime.hash_json(self.identity)
        receipt["fingerprint"] = self.fingerprint
        runtime.atomic_json(self.path.with_suffix(".json"), receipt)
        runtime.atomic_json(self.directory / "provenance.json",
                            {"identity": self.identity, "fingerprint": self.fingerprint})
        runtime.atomic_json(self.directory / "inventory.json", {
            "record_ids": self.entry["record_ids"], "rows": self.rows,
            "partitions": {"train": self.entry["record_ids"], "validation": []}})
        runtime.atomic_json(self.directory / "config.json", {"fixture": "config"})
        files = [str(path.relative_to(self.directory)) for path in self.directory.rglob("*") if path.is_file()]
        self.manifest = runtime.seal_manifest(self.directory, {
            "schema_version": 1, "kind": cache.KIND, "status": "complete", "identity": self.identity,
            "fingerprint": self.fingerprint, "pilot_subjects": 0, "subjects": 1, "recordings": 2,
            "shards": {self.path.name: receipt}, "training_performed": False,
            "diagnostic_only": False, "production_accepted": True}, files)
        inputs = SimpleNamespace(identity={"fixture": "input"}, _frame=pd.DataFrame(self.rows))
        self.checked = ({}, {"split_manifest": self.split}, inputs, {})
        return self.manifest

    def read_complete(self):
        with patch.object(cache, "_identity", return_value=self.identity):
            return cache.load_beat_cache(self.directory, _checked_context=self.checked)

    def reseal(self):
        payload = {key: value for key, value in self.manifest.items()
                   if key not in ("files", "manifest_sha256")}
        files = [str(path.relative_to(self.directory)) for path in self.directory.rglob("*")
                 if path.is_file() and path.name != "manifest.json"]
        self.manifest = runtime.seal_manifest(self.directory, payload, files)

    def test_npz_round_trip_preserves_all_precision_quality_and_missing_rows(self):
        self.write_part()
        records, rows = cache._read_part(self.path, self.entry, self.membership)
        self.assertEqual(rows, self.rows)
        self.assertEqual(list(records), self.entry["record_ids"])
        first, empty = records.values()
        np.testing.assert_array_equal(first.windows, self.arrays["windows"])
        self.assertEqual(first.windows.dtype, np.float16)
        self.assertEqual(first.centers.dtype, np.int64)
        self.assertEqual(first.quality_scores.dtype, np.float64)
        self.assertEqual(empty.windows.shape, (0, 5, 120))
        self.assertEqual(empty.failure_reason, "no_usable_r_reference")
        self.assertFalse(empty.available)
        self.assertEqual(rows[0]["guard_proof"]["pass_count"], 2)
        self.assertTrue(rows[0]["guard_proof"]["raw_arrays_unchanged"])

    def test_missing_malformed_or_array_inconsistent_guard_proofs_are_rejected(self):
        for field, value in (("status", "failed"), ("call_count", 1), ("raw_arrays_unchanged", False),
                              ("stored_array_hashes", {}), ("evidence_hashes", {"a": {}, "b": {}})):
            rows = copy.deepcopy(self.rows)
            rows[0]["guard_proof"][field] = value
            self.write_part(dict(self.arrays, rows=np.asarray([json.dumps(row) for row in rows])))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "guarded extraction proof"):
                cache._read_part(self.path, self.entry, self.membership)
        rows = copy.deepcopy(self.rows)
        del rows[0]["guard_proof"]
        self.write_part(dict(self.arrays, rows=np.asarray([json.dumps(row) for row in rows])))
        with self.assertRaisesRegex(ValueError, "guarded extraction proof"):
            cache._read_part(self.path, self.entry, self.membership)
        changed = self.arrays["windows"].copy()
        changed[0, 0, 0] += 1
        self.write_part(dict(self.arrays, windows=changed))
        with self.assertRaisesRegex(ValueError, "serialized array hashes"):
            cache._read_part(self.path, self.entry, self.membership)

    def test_guard_proof_binds_reference_and_missing_reason_metadata(self):
        for row_index, field, value in ((0, "reference_mode", "guided"),
                                       (1, "failure_reason", "different unavailable reason"),
                                       (0, "parent_scalar_differences", [{"unrecorded": "difference"}])):
            rows = copy.deepcopy(self.rows)
            rows[row_index][field] = value
            self.write_part(dict(self.arrays, rows=np.asarray([json.dumps(row) for row in rows])))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "proof|guard"):
                cache._read_part(self.path, self.entry, self.membership)

    def test_ragged_offset_corruption_is_rejected(self):
        for name, changed in (("offsets", [1, 3, 3]), ("offsets", [0, 4, 3]),
                              ("offsets", [0, 2, 4]), ("candidate_offsets", [0, 6, 5])):
            arrays = dict(self.arrays, **{name: np.array(changed, np.int64)})
            self.write_part(arrays)
            with self.subTest(name=name, changed=changed), self.assertRaisesRegex(ValueError, "offsets"):
                cache._read_part(self.path, self.entry, self.membership)

    def test_original_candidate_order_and_timestamp_resolution_are_enforced(self):
        for name, changed in (("source_order", [1, 3, 2]), ("source_order", [1, 2, 8]),
                              ("candidate_centers", [30, 103, 576, 1049, 1049])):
            self.write_part(dict(self.arrays, **{name: np.array(changed, np.int64)}))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "source order"):
                cache._read_part(self.path, self.entry, self.membership)
        self.write_part(dict(self.arrays, timestamps=np.round(self.arrays["timestamps"], 2)))
        with self.assertRaisesRegex(ValueError, "timestamp resolution"):
            cache._read_part(self.path, self.entry, self.membership)

    def test_record_subject_partition_target_and_quality_tamper_is_rejected(self):
        for field, changed in (("ID", "different"), ("subject_id", "0002"),
                               ("partition", "validation"), ("sbp", float("nan")),
                               ("available", False), ("fallback", True)):
            rows = copy.deepcopy(self.rows)
            rows[0][field] = changed
            self.write_part(dict(self.arrays, rows=np.asarray([json.dumps(row) for row in rows])))
            with self.subTest(field=field), self.assertRaises(ValueError):
                cache._read_part(self.path, self.entry, self.membership)
        self.write_part(dict(self.arrays, quality_scores=np.zeros(3, np.float64)))
        with self.assertRaisesRegex(ValueError, "quality"):
            cache._read_part(self.path, self.entry, self.membership)

    def test_resume_requires_complete_matching_checksum_receipt(self):
        self.assertIsNone(cache._resume_part(self.parts, self.entry, self.fingerprint, self.membership))
        marker = self.write_part()
        self.assertEqual(cache._resume_part(self.parts, self.entry, self.fingerprint, self.membership), marker)
        with self.path.open("ab") as handle:
            handle.write(b"corruption")
        with self.assertRaisesRegex(ValueError, "Corrupt or incompatible"):
            cache._resume_part(self.parts, self.entry, self.fingerprint, self.membership)

    def test_resume_rejects_orphan_data_or_marker(self):
        self.write_part(marker=False)
        with self.assertRaisesRegex(ValueError, "Uncommitted"):
            cache._resume_part(self.parts, self.entry, self.fingerprint, self.membership)
        marker = self.write_part()
        self.path.unlink()
        with self.assertRaisesRegex(ValueError, "Uncommitted"):
            cache._resume_part(self.parts, self.entry, self.fingerprint, self.membership)

    def test_resume_rejects_changed_input_record_inventory_or_fingerprint(self):
        self.write_part()
        for entry, fingerprint in ((dict(self.entry, sha256="other"), self.fingerprint),
                                    (dict(self.entry, record_ids=list(reversed(self.entry["record_ids"]))), self.fingerprint),
                                    (self.entry, "new-configuration")):
            with self.subTest(entry=entry), self.assertRaisesRegex(ValueError, "Corrupt or incompatible"):
                cache._resume_part(self.parts, entry, fingerprint, self.membership)

    def test_completed_cache_load_verifies_parent_targets_and_assignments(self):
        expected = self.complete_cache()
        actual, records = self.read_complete()
        self.assertEqual(expected, actual)
        self.assertEqual(list(records), self.entry["record_ids"])
        # Even a checksummed shard cannot substitute a target from a different parent row.
        self.checked[2]._frame.loc[0, "sbp"] += 1
        with self.assertRaisesRegex(ValueError, "targets differ"):
            self.read_complete()

    def test_completed_cache_frozen_partition_order_is_checked(self):
        self.complete_cache()
        inventory = runtime.read_json(self.directory / "inventory.json")
        inventory["partitions"]["train"].reverse()
        runtime.atomic_json(self.directory / "inventory.json", inventory)
        self.reseal()
        with self.assertRaisesRegex(ValueError, "partition ordering"):
            self.read_complete()

    def test_completed_manifest_rejects_corruption_extra_files_and_external_symlinks(self):
        self.complete_cache()
        extra = self.directory / "untracked.json"
        extra.write_text("{}")
        with self.assertRaisesRegex(ValueError, "file inventory"):
            self.read_complete()
        extra.unlink()
        external = self.root / "external.json"
        external.write_bytes((self.directory / "config.json").read_bytes())
        (self.directory / "config.json").unlink()
        (self.directory / "config.json").symlink_to(external)
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.read_complete()

    def test_diagnostic_cache_is_quarantined_from_default_production_loader(self):
        self.complete_cache()
        self.manifest.update(diagnostic_only=True, production_accepted=False)
        self.reseal()
        with self.assertRaisesRegex(ValueError, "Diagnostic cache"):
            self.read_complete()
        with patch.object(cache, "_identity", return_value=self.identity):
            manifest, records = cache.load_beat_cache(self.directory,
                _checked_context=self.checked, diagnostic_only=True)
        self.assertFalse(manifest["production_accepted"])
        self.assertEqual(list(records), self.entry["record_ids"])

    def test_failed_parent_replay_retains_actual_evidence_without_committing_a_shard(self):
        parent = self.root / "parent"
        (parent / "parts").mkdir(parents=True)
        parent_path = parent / "parts/train_0001.npz"
        parent_arrays = {"rows": self.arrays["rows"], **{
            name: np.zeros((2, 5, channels, 120), np.float16)
            for name, channels in (("ppg", 16), ("ecg", 5), ("acc", 3))}}
        cache._atomic_npz(parent_path, parent_arrays)
        original_parent = runtime.hash_file(parent_path)
        segments = [{"file_id": row["ID"], "sbp": row["sbp"], "dbp": row["dbp"],
                     "signal_map": {"fixture": i}} for i, row in enumerate(self.rows)]
        evidence = {"candidate_r_samples": self.arrays["candidate_centers"],
                    "actual_beat_windows": self.arrays["windows"].astype(np.float64),
                    "quality_scores": self.arrays["quality_scores"],
                    "quality_mask": self.arrays["quality_pass"]}
        upstream = SimpleNamespace(extract=SimpleNamespace(CHANNELS=[]),
            loader=SimpleNamespace(load_subject_segments=lambda *args, **kwargs: segments))
        differences = [{"feature": "ppg_regular", "absolute_difference": 3.6e-7}]
        details = {"parent_errors": {"a": {"differences": differences}}, "accepted": False}
        error = beat_guard.GuardedExtractionError("Synthetic original-call discrepancy", evidence, details)
        job = (self.entry, str(self.root / "raw"), str(parent), original_parent,
               str(self.parts), self.fingerprint, self.membership)
        with patch.object(cache, "_UPSTREAM", upstream), \
             patch.object(cache, "_check_input", return_value=self.root / "raw.mat"), \
             patch.object(cache, "_validate_rows"), \
             patch.object(beat_guard, "guarded_extract", side_effect=error):
            with self.assertRaisesRegex(ValueError, "original-call discrepancy"):
                cache._extract_subject(job)
            incident = self.directory / "incidents/subject_0001_1_1.npz"
            self.assertTrue(incident.is_file())
            with np.load(incident, allow_pickle=False) as saved:
                self.assertEqual(set(saved.files), set(evidence))
                for key, value in evidence.items():
                    np.testing.assert_array_equal(saved[key], value)
            receipt = runtime.read_json(incident.with_suffix(".json"))
            self.assertFalse(receipt["accepted"])
            self.assertEqual(receipt["details"], details)
            self.assertEqual(receipt["original_call_evidence_sha256"], runtime.hash_file(incident))
            before = runtime.hash_file(incident)
            with self.assertRaisesRegex(ValueError, "original-call discrepancy"):
                cache._extract_subject(job)
            self.assertEqual(runtime.hash_file(incident), before)
            self.assertTrue((self.directory / "incidents/subject_0001_1_2.npz").is_file())
        self.assertFalse(self.path.exists())
        self.assertFalse(self.path.with_suffix(".json").exists())
        self.assertEqual(runtime.hash_file(parent_path), original_parent)

    def test_positive_subject_extraction_loads_twice_and_commits_proof_for_every_row(self):
        parent = self.root / "parent"
        (parent / "parts").mkdir(parents=True)
        parent_path = parent / "parts/train_0001.npz"
        cache._atomic_npz(parent_path, {"rows": self.arrays["rows"], **{
            name: np.zeros((2, 5, channels, 120), np.float16)
            for name, channels in (("ppg", 16), ("ecg", 5), ("acc", 3))}})
        original = runtime.hash_file(parent_path)
        load_calls = []
        def load(*args, **kwargs):
            segments = [{"file_id": row["ID"], "sbp": row["sbp"], "dbp": row["dbp"],
                         "signal_map": {"synthetic": np.arange(10.)}}
                        for row in self.rows]
            load_calls.append(segments)
            return segments
        upstream = SimpleNamespace(extract=SimpleNamespace(CHANNELS=[]),
                                    loader=SimpleNamespace(load_subject_segments=load))
        job = (self.entry, str(self.root / "raw"), str(parent), original,
               str(self.parts), self.fingerprint, self.membership)
        with patch.object(cache, "_UPSTREAM", upstream), \
             patch.object(cache, "_check_input", return_value=self.root / "raw.mat") as check_raw, \
             patch.object(cache, "_validate_rows"), \
             patch.object(beat_guard, "guarded_extract", side_effect=[
                 (result, row["guard_proof"]) for result, row in zip(self.results, self.rows)]) as guard:
            name, marker = cache._extract_subject(job)
        self.assertEqual(len(load_calls), 2)
        self.assertEqual(check_raw.call_count, 3)
        self.assertEqual(guard.call_count, 2)
        for i, call in enumerate(guard.call_args_list):
            self.assertIs(call.args[1], load_calls[0][i]["signal_map"])
            self.assertIs(call.args[2], load_calls[1][i]["signal_map"])
            self.assertFalse(np.shares_memory(call.args[1]["synthetic"], call.args[2]["synthetic"]))
        self.assertEqual(name, self.path.name)
        self.assertEqual(marker["sha256"], runtime.hash_file(self.path))
        records, rows = cache._read_part(self.path, self.entry, self.membership)
        self.assertEqual(list(records), self.entry["record_ids"])
        self.assertEqual([row["guard_proof"] for row in rows], [row["guard_proof"] for row in self.rows])
        self.assertEqual(runtime.hash_file(parent_path), original)

    def incident_review_fixture(self):
        incident = self.directory / "incidents"
        incident.mkdir(exist_ok=True)
        cache._atomic_npz(incident / "failure_1.npz", {"actual": np.arange(4.)})
        runtime.atomic_json(incident / "failure_1.json", {"accepted": False, "reason": "original discrepancy"})
        files = {str(path.relative_to(self.directory)): runtime.hash_file(path) for path in incident.iterdir()}
        review = {"status": "reviewed_for_guarded_reexecution", "fingerprint": self.fingerprint,
                  "reason": "Inspected original rejected arrays; retain evidence and rerun unchanged two-load guard",
                  "underlying_cause_resolved": False, "files": files}
        path = self.root / "manual_review.json"
        runtime.atomic_json(path, review)
        return review, path

    def test_incident_review_is_required_and_hash_bound_before_explicit_resume(self):
        review, path = self.incident_review_fixture()
        with self.assertRaisesRegex(ValueError, "Unreviewed"):
            cache._review_incidents(self.directory, self.fingerprint, resume=True)
        with self.assertRaisesRegex(ValueError, "explicit resume"):
            cache._review_incidents(self.directory, self.fingerprint, path, resume=False)
        before = dict(review["files"])
        cache._review_incidents(self.directory, self.fingerprint, path, resume=True)
        saved = self.directory / "incident_reviews" / (runtime.hash_json(review) + ".json")
        self.assertEqual(runtime.read_json(saved), review)
        cache._review_incidents(self.directory, self.fingerprint, resume=True)
        self.assertEqual(before, {name: runtime.hash_file(self.directory / name) for name in before})

    def test_incident_review_rejects_wrong_identity_changed_bytes_and_incomplete_coverage(self):
        review, path = self.incident_review_fixture()
        for field, value in (("fingerprint", "other"), ("status", "accepted"),
                              ("underlying_cause_resolved", True), ("reason", "")):
            wrong = dict(review, **{field: value})
            runtime.atomic_json(path, wrong)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Invalid technical"):
                cache._review_incidents(self.directory, self.fingerprint, path, resume=True)
        partial = dict(review, files={next(iter(review["files"])): next(iter(review["files"].values()))})
        runtime.atomic_json(path, partial)
        with self.assertRaisesRegex(ValueError, "Unreviewed"):
            cache._review_incidents(self.directory, self.fingerprint, path, resume=True)
        runtime.atomic_json(path, review)
        (self.directory / "incidents/failure_1.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "checksum differs"):
            cache._review_incidents(self.directory, self.fingerprint, path, resume=True)

    def test_new_failure_after_review_requires_additional_review_and_preserves_old_one(self):
        review, path = self.incident_review_fixture()
        cache._review_incidents(self.directory, self.fingerprint, path, resume=True)
        old = self.directory / "incident_reviews" / (runtime.hash_json(review) + ".json")
        old_hash = runtime.hash_file(old)
        new_incident = self.directory / "incidents/failure_2.json"
        runtime.atomic_json(new_incident, {"accepted": False, "reason": "new rejected execution"})
        with self.assertRaisesRegex(ValueError, "Unreviewed"):
            cache._review_incidents(self.directory, self.fingerprint, resume=True)
        additional = dict(review, reason="Reviewed the additional original execution",
                          files={str(new_incident.relative_to(self.directory)): runtime.hash_file(new_incident)})
        runtime.atomic_json(path, additional)
        cache._review_incidents(self.directory, self.fingerprint, path, resume=True)
        self.assertEqual(runtime.hash_file(old), old_hash)
        self.assertEqual(len(list((self.directory / "incident_reviews").glob("*.json"))), 2)

    def test_review_cannot_authorize_absent_incidents_or_follow_incident_symlinks(self):
        review, path = self.incident_review_fixture()
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaisesRegex(ValueError, "failed extraction"):
            cache._review_incidents(empty, self.fingerprint, path, resume=True)
        outside = self.root / "external-incident.json"
        outside.write_text("{}")
        (self.directory / "incidents/link.json").symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "Invalid extraction incident"):
            cache._review_incidents(self.directory, self.fingerprint, path, resume=True)

    def test_saved_reviews_reject_unrecognized_files_and_external_symlinks(self):
        _, path = self.incident_review_fixture()
        cache._review_incidents(self.directory, self.fingerprint, path, resume=True)
        directory = self.directory / "incident_reviews"
        unexpected = directory / "note.txt"
        unexpected.write_text("Not a review receipt")
        with self.assertRaisesRegex(ValueError, "review"):
            cache._review_incidents(self.directory, self.fingerprint, resume=True)
        unexpected.unlink()
        (directory / "linked.json").symlink_to(path)
        with self.assertRaisesRegex(ValueError, "review"):
            cache._review_incidents(self.directory, self.fingerprint, resume=True)

    def test_completed_extraction_output_refuses_overwrite_even_with_resume(self):
        self.complete_cache()
        before = runtime.hash_file(self.directory / "manifest.json")
        for resume in (False, True):
            with patch.object(cache, "_context", side_effect=AssertionError("should not inspect input")):
                with self.assertRaisesRegex(ValueError, "completed"):
                    cache.extract_cache(self.directory, resume=resume)
        self.assertEqual(runtime.hash_file(self.directory / "manifest.json"), before)

    def test_nonempty_unidentified_extraction_requires_explicit_resume(self):
        self.write_part()
        with patch.object(cache, "_context", side_effect=AssertionError("do not load")):
            with self.assertRaisesRegex(ValueError, "explicit resume"):
                cache.extract_cache(self.directory)

    def test_unresolved_gate_prevents_accepting_production_identity(self):
        gate = self.root / "missing_acceptance.json"
        inputs = SimpleNamespace(identity={"fixture": "input"})
        parent = {"identity": {"inputs": [self.entry]}}
        frozen = {"train_subjects": ["0001"]}
        with patch.object(cache, "identity_base", return_value={"fixture": "base"}), \
                patch.object(runtime, "GATE_PATH", gate):
            with self.assertRaisesRegex(ValueError, "acceptance remains open"):
                cache._identity(inputs, parent, frozen, 0)
            runtime.atomic_json(gate, {"status": "failed", "extraction_source_sha256": "wrong"})
            with self.assertRaisesRegex(ValueError, "acceptance"):
                cache._identity(inputs, parent, frozen, 0)

    def test_pilot_inventory_is_training_only_and_separately_identified(self):
        inputs = SimpleNamespace(identity={"fixture": "input"})
        parent = {"identity": {"inputs": [self.entry,
            dict(self.entry, subject_id="0002"), dict(self.entry, subject_id="9999", split="test")]}}
        frozen = {"train_subjects": ["0001"]}
        with patch.object(cache, "identity_base", return_value={"fixture": "base"}), \
                patch.object(cache, "extraction_acceptance", return_value={"fixture": "accepted"}):
            full = cache._identity(inputs, parent, frozen, 0)
            pilot = cache._identity(inputs, parent, frozen, 1)
        self.assertEqual(len(full["raw_inputs"]), 2)
        self.assertEqual(pilot["raw_inputs"], [self.entry])
        self.assertNotEqual(runtime.hash_json(full), runtime.hash_json(pilot))
        self.assertEqual(pilot["population"], "training_pilot")
        for invalid in (True, -1, 721, 1.2):
            with self.assertRaisesRegex(ValueError, "pilot_subjects"):
                cache._identity(inputs, parent, frozen, invalid)


if __name__ == "__main__":
    unittest.main()
