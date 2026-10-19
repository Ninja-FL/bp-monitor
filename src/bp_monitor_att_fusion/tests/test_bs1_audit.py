"""BS1 audit-only checks in the isolated attention-fusion suite."""
import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("bs1_audit", ROOT / "scripts/audit_track1_att_fusion_bs1.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def committed_shard(tmp_path):
    entry = {"subject_id": "0001", "sha256": "raw-sha", "record_ids": ["subject_0001_1"]}
    data = {"subject_id": "0001", "input_sha256": "raw-sha", "record_ids": entry["record_ids"],
            "records": [{"ID": "subject_0001_1"}]}
    path = tmp_path / "train_0001.json"
    audit.atomic_json(path, data)
    audit.atomic_json(path.with_suffix(".sha256.json"), {"fingerprint": "identity", "input_sha256": "raw-sha",
                      "record_ids": entry["record_ids"], "sha256": audit.hash_file(path)})
    return entry, data, path


class AuditTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="bs1_audit_test_")
        self.addCleanup(temporary.cleanup)
        self.tmp_path = Path(temporary.name)
        owner = self
        class MonkeyPatch:
            def setattr(self, target, name, value):
                active = patch.object(target, name, value)
                active.start()
                owner.addCleanup(active.stop)
        self.monkeypatch = MonkeyPatch()

    def test_scalar_parity_has_bounded_tolerance_and_exact_nan_mask(self):
        observed = 0.9024865642547751
        reference = 0.9024865642517867
        differences = audit.feature_parity({"ppg_regular": observed}, {"ppg_regular": reference}, "synthetic")
        assert len(differences) == 1
        assert differences[0]["absolute_difference"] == abs(observed-reference)
        assert audit.feature_parity({"missing": np.nan}, {"missing": np.nan}, "synthetic") == []
        for actual, stored in ((reference+1e-8, reference), (np.nan, 0.), (0., np.nan), (np.inf, 0.)):
            with self.assertRaisesRegex(AssertionError, "Parent feature parity failed"):
                audit.feature_parity({"value": actual}, {"value": stored}, "synthetic")

    def test_resume_checksum_and_provenance(self):
        tmp_path = self.tmp_path
        monkeypatch = self.monkeypatch
        entry, expected, path = committed_shard(tmp_path)
        assert audit.resume_shard(tmp_path, entry, "identity") == expected
        with self.assertRaisesRegex(AssertionError, "Corrupt/incompatible"):
            audit.resume_shard(tmp_path, entry, "different")
        path.write_text(path.read_text() + "\n")
        with self.assertRaisesRegex(AssertionError, "Corrupt/incompatible"):
            audit.resume_shard(tmp_path, entry, "identity")


    def test_partial_shard_is_not_accepted(self):
        tmp_path = self.tmp_path
        monkeypatch = self.monkeypatch
        entry = {"subject_id": "0001", "sha256": "raw", "record_ids": []}
        (tmp_path / "train_0001.json").write_text("{}")
        with self.assertRaisesRegex(AssertionError, "Incomplete audit shard"):
            audit.resume_shard(tmp_path, entry, "identity")


    def test_normalization_preserves_ratios_and_excludes_padding(self):
        tmp_path = self.tmp_path
        monkeypatch = self.monkeypatch
        wave = np.sin(np.linspace(0, 2*np.pi, 120))
        beats = np.asarray([1., 2., 4.])[:, None, None] * np.repeat(wave[None, :], 5, axis=0)[None]
        norm, mean, scale = audit.common_normalize(beats)
        assert mean[0, 0, 0] == 0.
        assert scale[0, 0, 0] == np.abs(beats[:, 0]).max()
        assert np.allclose(np.ptp(norm, axis=-1)[1] / np.ptp(norm, axis=-1)[0], 2.)
        padded = np.pad(beats, ((0, 4), (0, 0), (0, 0)), constant_values=1e8)
        assert np.array_equal(audit.common_normalize(padded[:3])[0], norm)


    def test_describe_empty_and_low_quality_do_not_fabricate_beats(self):
        tmp_path = self.tmp_path
        monkeypatch = self.monkeypatch
        trace = {"beats": np.zeros((0, 5, 120)), "centres": np.array([], dtype=int),
                 "keep": np.array([], dtype=bool), "candidate_centres": np.array([], dtype=int),
                 "correlation": np.array([]), "reference": "unavailable"}
        result = audit.describe(trace)
        assert result["effective_upstream_pool_count"] == 0
        assert result["effective_pool_k_sampling"]["32"]["padding"] == 32
        assert not result["effective_pool_uses_all_beat_fallback"]
        trace.update(beats=np.arange(3*5*120).reshape(3, 5, 120).astype(float),
                     centres=np.array([500, 1500, 3000]), candidate_centres=np.array([500, 1500, 3000]),
                     keep=np.array([False, True, False]), correlation=np.array([0.1, 0.8, 0.2]), reference="guided")
        result = audit.describe(trace)
        assert result["quality_retained"] == 1
        assert result["effective_upstream_pool_count"] == 3
        assert result["effective_pool_original_indices"] == [0, 1, 2]
        assert result["effective_pool_uses_all_beat_fallback"]
        assert result["retained_r_samples"] == [1500]


    def test_original_timestamp_duplicates_are_reported_without_repair(self):
        tmp_path = self.tmp_path
        monkeypatch = self.monkeypatch
        trace = {"beats": np.arange(4*5*120).reshape(4, 5, 120).astype(float),
                 "centres": np.array([500, 1500, 1500, 1000]), "candidate_centres": np.array([500, 1500, 1500, 1000]),
                 "keep": np.ones(4, bool), "correlation": np.ones(4), "reference": "guided"}
        result = audit.describe(trace)
        assert result["duplicate_candidate_centres"] == 1
        assert result["decreasing_candidate_steps"] == 1
        assert result["original_r_samples"] == [500, 1500, 1500, 1000]


    def test_failed_recording_identity_is_retained_and_instrumentation_restored(self):
        tmp_path = self.tmp_path
        monkeypatch = self.monkeypatch
        entry = {"subject_id": "0001", "sha256": "raw", "record_ids": ["subject_0001_1"]}
        parent = tmp_path / "cache" / "parts"
        parent.mkdir(parents=True)
        parent_path = parent / "train_0001.npz"
        np.savez(parent_path, rows=np.array([json.dumps({"ID": "subject_0001_1", "sbp": 120., "dbp": 80., "failed": 1})]))
        segment = {"file_id": "subject_0001_1", "sbp": 120., "dbp": 80., "signal_map": {}}
        original_stack = lambda *args: None
        def fail(_):
            raise ValueError("synthetic extraction failure")
        extract = SimpleNamespace(_stack=original_stack, process_round=fail, CHANNELS=[])
        worker = SimpleNamespace(extract=extract, loader=SimpleNamespace(load_subject_segments=lambda *a, **k: [segment]))
        monkeypatch.setattr(audit, "_WORKER", worker)
        monkeypatch.setattr(audit, "_check_input", lambda *args: tmp_path / "input.mat")
        monkeypatch.setattr(audit, "_validate_rows", lambda *args, **kwargs: None)
        parts = tmp_path / "new_parts"
        parts.mkdir()
        result = audit.audit_subject((entry, str(tmp_path), str(parent.parent), {"sha256": audit.hash_file(parent_path)}, "fingerprint", str(parts)))
        assert result["records"] == [{"ID": "subject_0001_1", "status": "extraction_failure", "exception_type": "ValueError"}]
        assert extract._stack is original_stack
        assert audit.resume_shard(parts, entry, "fingerprint") == result


    def test_completed_output_is_never_overwritten(self):
        tmp_path = self.tmp_path
        monkeypatch = self.monkeypatch
        output = tmp_path / "results"
        output.mkdir()
        (output / "complete.json").write_text("{}")
        monkeypatch.setattr(audit, "verify_inputs", lambda args: ({}, [], {}))
        args = argparse.Namespace(data_root=tmp_path, cache=tmp_path, split=tmp_path / "split", output=output,
                                  report_dir=tmp_path / "report", aggregate=tmp_path / "aggregate", resume=True)
        with self.assertRaisesRegex(ValueError, "Refusing to overwrite completed"):
            audit.run(args)
        assert not args.report_dir.exists() and not args.aggregate.exists()


    def test_relocated_identical_inputs_and_changed_split_rejection(self):
        tmp_path = self.tmp_path
        monkeypatch = self.monkeypatch
        cache = tmp_path / "cache"
        cache.mkdir()
        source_cache = ROOT / "data/processed/track1/hybrid_upstream/f746ab28e8401e7d538bb82906e7c9b96823f74d1fba91f52c5233b0379d5d72"
        (cache / "manifest.json").write_bytes((source_cache / "manifest.json").read_bytes())
        split = tmp_path / "split.json"
        split.write_bytes((ROOT / "reproducibility/track1/subject_holdout_80_20_seed42.json").read_bytes())
        (tmp_path / "Data_Loader.py").write_bytes((ROOT / "data/bhi-2026-data-challenge-competition-track1/Data_Loader.py").read_bytes())
        args = argparse.Namespace(cache=cache, split=split, data_root=tmp_path, pilot_subjects=0)
        _, entries, identity = audit.verify_inputs(args)
        assert len(entries) == 720 and sum(len(e["record_ids"]) for e in entries) == 2896
        assert {e["split"] for e in entries} == {"train"}
        split.write_text(split.read_text() + "\n")
        with self.assertRaisesRegex(AssertionError, "Frozen split bytes changed"):
            audit.verify_inputs(args)

if __name__ == "__main__":
    unittest.main()
