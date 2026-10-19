"""BS4 orchestration checks; no neural fits or optimizer updates."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from bp_monitor_att_fusion import beat_study as study


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "study"
        self.prepared = self.root / "prepared"
        self.prepared.mkdir()
        self.expected = {"status": "passed", "value": "expected"}
        study.atomic_json(self.prepared / "verification.json", self.expected)
        study.atomic_json(self.prepared / "normalization.json", {})
        self.config, self.acceptance, self.preservation = (self.root / name for name in
                                                        ("config", "acceptance", "preservation"))
        for path in (self.config, self.acceptance, self.preservation):
            path.write_text("{}")

    def context(self):
        partitions = {}
        targets = {}
        for name in ("train", "validation"):
            partitions[name] = SimpleNamespace(ids=(name + "0", name + "1", name + "2"),
                subjects=(name + "s0", name + "s1", name + "s2"),
                waveforms=(np.zeros((32, 5, 120)), np.zeros((9, 5, 120)), np.zeros((0, 5, 120))),
                metadata=({"reference_mode": "ecg"}, {"reference_mode": "ecg"},
                          {"reference_mode": "unavailable"}))
            targets[name] = np.asarray([[120, 80], [130, 75], [110, 70]], dtype=np.float64)
        return {"identity": {"input": "frozen", "backend": {"device_type": "cuda"}},
            "backend": {"device_type": "cuda"}, "partitions": partitions,
            "targets_by_partition": targets, "preprocessing": {"bp_scale": 12.0}}

    def run_mocked(self, *, fail=False):
        context = self.context()
        calls = []
        canonical = []

        def hashes(partition, *, seed, epochs):
            canonical.append((seed, epochs))
            return [str(seed) * 64] * 1472

        def fit(output, **kwargs):
            calls.append(kwargs)
            if fail:
                raise ValueError("Retained synthetic input mismatch")
            output.mkdir(parents=True)
            manifest = {"completed_steps": 1472, "best_epoch": 7, "resources": {"seconds": 1}}
            study.atomic_json(output / "manifest.json", manifest)
            return manifest

        with ExitStack() as stack:
            stack.enter_context(patch.object(study, "_safe_output"))
            stack.enter_context(patch.object(study, "load_context_observed", return_value=context))
            stack.enter_context(patch.object(study.runs, "guard_output"))
            stack.enter_context(patch.object(study.runs, "check_development_acceptance"))
            stack.enter_context(patch.object(study.beat_engine, "canonical_batch_hashes", side_effect=hashes))
            stack.enter_context(patch.object(study.beat_engine, "fit_run", side_effect=fit))
            result = study.run_study(self.output, preservation_before=self.preservation,
                prepared=self.prepared, config_path=self.config, acceptance=self.acceptance)
        return result, calls, canonical

    def test_frozen_twelve_fit_budget_and_canonical_once_per_seed(self):
        result, calls, canonical = self.run_mocked()
        self.assertEqual((result["fit_count"], result["optimizer_updates"]), (12, 17664))
        self.assertEqual(canonical, [(0, 32), (1, 32), (2, 32)])
        self.assertEqual({(c["variant"], c["seed"]) for c in calls},
                         {(v, s) for v in study.VARIANTS for s in study.SEEDS})
        self.assertTrue(all(c["epochs"] == 32 and c["max_lr"] == .002 and not c["qa"] for c in calls))
        self.assertTrue(all(c["identity"]["mode"] == "development" for c in calls))
        self.assertFalse((self.output / "manifest.json").exists())
        self.assertEqual(study.read_sealed(self.output / "study_manifest.json"), result)
        self.assertNotIn("study_manifest.json", result["files"])
        with np.load(self.output / "inputs.npz", allow_pickle=False) as inputs:
            self.assertEqual(inputs["train_targets"].dtype, np.float64)
            self.assertEqual(inputs["validation_beat_counts"].tolist(), [32, 9, 0])

    def test_failure_stops_after_first_attempt_and_retains_incident(self):
        with self.assertRaisesRegex(ValueError, "synthetic input mismatch"):
            self.run_mocked(fail=True)
        incidents = list((self.output / "incidents").glob("*.json"))
        self.assertEqual(len(incidents), 1)
        record = study.read_sealed(incidents[0])
        self.assertFalse(record["automatic_retry"])
        self.assertEqual(record["stage"], "fit_average_waveform_seed0")
        self.assertFalse((self.output / "study_manifest.json").exists())
        with self.assertRaisesRegex(ValueError, "requires --review"):
            study.validate_review(self.output, None)

    def test_sealed_records_reject_corruption(self):
        path = self.root / "sealed.json"
        study.atomic_json(path, study.seal({"value": 4}))
        record = study.read_json(path)
        record["value"] = 5
        study.atomic_json(path, record)
        with self.assertRaisesRegex(ValueError, "checksum differs"):
            study.read_sealed(path)

    def test_preparation_observer_captures_same_call_arrays_and_preserves_return(self):
        actual = {"status": "passed", "value": "different"}
        partitions = {"train": {"waveforms": torch.tensor([1., 3.])}}
        destination = self.root / "diagnostic"
        with patch.object(study.beat_preparation, "_verification", return_value=actual) as original:
            with study.observe_preparation(self.prepared, destination):
                result = study.beat_preparation._verification(partitions)
            self.assertIs(study.beat_preparation._verification, original)
            original.assert_called_once_with(partitions)
        self.assertIs(result, actual)
        record = study.read_sealed(destination / "verification_rejection.json")
        self.assertEqual(record["expected"], self.expected)
        self.assertEqual(record["actual"], actual)
        retained = torch.load(destination / record["actual_arrays"], weights_only=False)
        self.assertTrue(torch.equal(retained["train"]["waveforms"], partitions["train"]["waveforms"]))

    def test_observer_pass_and_exception_are_not_retried(self):
        destination = self.root / "diagnostic"
        with patch.object(study.beat_preparation, "_verification", return_value=self.expected) as original:
            with study.observe_preparation(self.prepared, destination):
                study.beat_preparation._verification({})
            original.assert_called_once()
        self.assertFalse(destination.exists())
        with patch.object(study.beat_preparation, "_verification", side_effect=ValueError("input replay")) as original:
            with self.assertRaisesRegex(ValueError, "input replay"):
                with study.observe_preparation(self.prepared, destination):
                    study.beat_preparation._verification({})
            original.assert_called_once()
        self.assertTrue((destination / "verification_rejection.json").exists())

    def test_saved_inputs_reject_changed_targets_and_corrupt_archive(self):
        self.output.mkdir()
        context = self.context()
        study._save_inputs(self.output, context)
        study._save_inputs(self.output, context)
        context["targets_by_partition"]["train"][0, 0] += 1
        with self.assertRaisesRegex(ValueError, "inputs differ"):
            study._save_inputs(self.output, context)
        with (self.output / "inputs.npz").open("ab") as handle:
            handle.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum differs"):
            study._save_inputs(self.output, context)

    def test_canonical_rejects_wrong_study_and_wrong_budget(self):
        self.output.mkdir()
        context = self.context()
        with patch.object(study.beat_engine, "canonical_batch_hashes", return_value=["a" * 64] * 1472):
            study._canonical(self.output, context, 0, {"identity": 1})
        with self.assertRaisesRegex(ValueError, "different study"):
            study._canonical(self.output, context, 0, {"identity": 2})
        path = self.output / "canonical/seed0.json"
        record = study.read_sealed(path)
        record.pop("sha256")
        record["batch_hashes"] = ["a" * 64]
        record["batch_hashes_sha256"] = study.hash_json(record["batch_hashes"])
        study.atomic_json(path, study.seal(record))
        with self.assertRaisesRegex(ValueError, "1472"):
            study._canonical(self.output, context, 0, {"identity": 1})

    def test_completed_study_is_not_resumed(self):
        self.output.mkdir()
        (self.output / "study_manifest.json").write_text("{}")
        with patch.object(study, "_safe_output"):
            with self.assertRaisesRegex(FileExistsError, "completed BS4"):
                study.run_study(self.output, preservation_before=self.preservation,
                    prepared=self.prepared, config_path=self.config, acceptance=self.acceptance, resume=True)

    def test_review_binds_incident_and_files(self):
        self.output.mkdir()
        (self.output / "attempts").mkdir()
        started = self.output / "attempts/attempt_0001_started.json"
        started.write_text("{}")
        incident = study.record_incident(self.output, "Native process exit recorded independently")
        review = self.root / "review.json"
        study.atomic_json(review, {"action": "resume_bs4", "reviewed": True,
            "study_path": str(self.output), "incident_sha256": study.hash_file(incident),
            "reason": "Recorded and reviewed; source and input guards remain enabled"})
        self.assertEqual(study.validate_review(self.output, review)["incident_sha256"], study.hash_file(incident))
        started.write_text('{"changed": true}')
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            study.validate_review(self.output, review)


if __name__ == "__main__":
    unittest.main()
