"""M4 orchestration/recovery checks; all neural fits and GPU calls are mocked."""
from __future__ import annotations

from contextlib import ExitStack
import copy
import csv
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_att_fusion import study
from bp_monitor_att_fusion.runtime import atomic_json, hash_file, hash_json, read_json


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.output = self.base / "study"
        self.prepared = self.base / "prepared"
        self.prepared.mkdir()
        self.ids = tuple(f"record_{index}" for index in range(4))
        self.subjects = ("a", "a", "b", "b")
        self.targets = np.array([[121., 81.], [122., 82.], [123., 83.], [124., 84.]])
        self.backend = {"device": "cuda:0", "device_type": "cuda", "precision": "float32"}
        self.context = {
            "ids": self.ids, "subjects": self.subjects, "targets": self.targets,
            "historical": (self.targets + 2).astype(np.float32), "backend": self.backend,
            "config": {"study": "temporal_patch_v1"}, "paths": {},
            "preprocessing": {"bp_center": [120., 80.], "bp_scale": 12.},
            "partitions": {"validation": object()},
            "study_identity": {"version": "fixture", "gpu_inventory": [{"uuid": "fixture-gpu"}],
                               "installed_distributions": {"torch": "fixture"}},
        }
        self.fit_calls = []
        self.prediction_calls = []
        self.load_calls = []
        self.analyze_calls = []
        self.fail_fit_once = None
        self.fail_prediction_once = None
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(study, "_context", side_effect=lambda *args, **kwargs: self.context))
        self.stack.enter_context(patch.object(study.model_runs, "_guard_output"))
        self.stack.enter_context(patch.object(study.model_runs, "fit_run", side_effect=self.fit))
        self.stack.enter_context(patch.object(study.model_runs, "load_run", side_effect=self.load))
        self.stack.enter_context(patch.object(study.model_runs, "predict_run", side_effect=self.prediction))
        self.stack.enter_context(patch.object(study.engine, "predict", side_effect=lambda model, *args, **kwargs: self.values(model)))
        self.stack.enter_context(patch.object(study.comparison, "analyze", side_effect=self.analyze))

    def values(self, model):
        shift = model["seed"] + (0.25 if model["variant"] == "temporal_patch_v1" else 0.5)
        return (self.targets + shift).astype(np.float32)

    def fit(self, output, *, variant, seed, mode, **options):
        self.assertEqual(mode, "development")
        self.assertEqual(options["device"], "cuda:0")
        self.fit_calls.append((variant, seed))
        output.mkdir(parents=True, exist_ok=True)
        if self.fail_fit_once == (variant, seed):
            self.fail_fit_once = None
            atomic_json(output / "started.json", {"seed": seed})
            raise RuntimeError("technical synthetic interruption")
        history = {"initial_state_sha256": f"initial{seed}", "final_state_sha256": f"trained{variant}{seed}",
            "sampled_data_sha256": [f"seed{seed}-batch{index}" for index in range(368)],
            "final_data_generator_sha256": f"data{seed}", "elapsed_seconds": 1.0 + seed,
            "peak_cuda_allocated_bytes": 1000000 + seed}
        atomic_json(output / "history.json", history)
        (output / "model.pt").write_bytes(b"synthetic checkpoint")
        manifest = {"identity": {"variant": variant, "seed": seed, "run_kind": "development", "backend": self.backend},
            "completed_updates": 368, "final_epoch_checkpoint": True,
            "files": {"history.json": hash_file(output / "history.json"), "model.pt": hash_file(output / "model.pt")}}
        atomic_json(output / "manifest.json", manifest)
        return manifest

    def load(self, bundle, **options):
        self.load_calls.append(str(bundle))
        manifest = read_json(bundle / "manifest.json")
        for name, expected in manifest["files"].items():
            if hash_file(bundle / name) != expected:
                raise ValueError("synthetic model checksum mismatch")
        return manifest["identity"], manifest, self.context

    def prediction(self, bundle, output, *, partition, **options):
        self.assertEqual(partition, "validation")
        model, _, _ = self.load(bundle, **options)
        key = (model["variant"], model["seed"])
        self.prediction_calls.append(key)
        if self.fail_prediction_once == key:
            self.fail_prediction_once = None
            (output / "partial.txt").write_text("interrupted inference")
            raise RuntimeError("synthetic inference interruption")
        values = self.values(model)
        study._save_array(output / "predictions.npy", values)
        study._save_predictions(output / "predictions.csv", self.ids, values)
        receipt = {"status": "complete", "partition": "validation", "ids_sha256": hash_json(list(self.ids)),
            "rows": len(self.ids), "model_manifest_sha256": hash_file(bundle / "manifest.json"),
            "files": {name: hash_file(output / name) for name in ("predictions.npy", "predictions.csv")}}
        atomic_json(output / "prediction.json", receipt)
        return receipt

    def analyze(self, predictions, targets, subjects, historical=None):
        self.assertEqual(set(predictions), set(study.VARIANTS))
        self.assertTrue(all(set(value) == set(study.SEEDS) for value in predictions.values()))
        # No development scoring until every final fit has committed.
        self.assertEqual(len(list(self.output.glob("models/*/seed*/attempt_*/manifest.json"))), 6)
        self.analyze_calls.append(len(self.fit_calls))
        return {"status": "synthetic statistics", "rows": len(targets)}, np.arange(10000, dtype=np.float64) / 10000

    def run_study(self, **options):
        return study.run_study(self.output, prepared=self.prepared, **options)

    def test_six_fixed_fits_then_metrics_and_saved_model_verification(self):
        manifest = self.run_study()
        expected = [(variant, seed) for variant in study.VARIANTS for seed in study.SEEDS]
        self.assertEqual(self.fit_calls, expected)
        self.assertEqual(self.prediction_calls, expected)
        self.assertEqual(self.analyze_calls, [6])
        self.assertEqual(manifest["status"], "complete")
        self.assertEqual(len(manifest["stages"]), 6)
        study._read_manifest(self.output, self.context["study_identity"])
        for variant in study.VARIANTS:
            values = np.load(self.output / "ensembles" / f"{variant}.npy", allow_pickle=False)
            expected_values = np.stack([self.values({"variant": variant, "seed": seed}).astype(np.float64) for seed in study.SEEDS]).mean(0)
            np.testing.assert_array_equal(values, expected_values)
            self.assertEqual(values.dtype, np.float64)
        before = study._files(self.output)
        receipt = study.verify_study(self.output, self.base / "verification", prepared=self.prepared)
        self.assertTrue(receipt["model_validation_replay_exact"])
        self.assertFalse(receipt["training_performed"])
        self.assertEqual(before, study._files(self.output))
        self.assertEqual(len(self.fit_calls), 6)

    def test_completed_resume_verifies_without_fitting_or_writes(self):
        manifest = self.run_study()
        before = study._files(self.output)
        self.assertEqual(self.run_study(resume=True), manifest)
        self.assertEqual(len(self.fit_calls), 6)
        self.assertEqual(before, study._files(self.output))
        with self.assertRaisesRegex(ValueError, "exists"):
            self.run_study()

    def test_interrupted_fit_retained_and_same_seed_restarted_only_on_resume(self):
        self.fail_fit_once = (study.VARIANTS[0], 1)
        with self.assertRaisesRegex(RuntimeError, "technical"):
            self.run_study()
        self.assertEqual(self.analyze_calls, [])
        old = self.output / "models" / study.VARIANTS[0] / "seed1/attempt_0001"
        retained = study._files(old)
        manifest = self.run_study(resume=True)
        self.assertEqual(study._files(old), retained)
        self.assertEqual(self.fit_calls.count((study.VARIANTS[0], 0)), 1)
        self.assertEqual(self.fit_calls.count((study.VARIANTS[0], 1)), 2)
        self.assertEqual(len(self.fit_calls), 7)
        self.assertTrue(manifest["stages"][f"{study.VARIANTS[0]}/seed1"]["model_path"].endswith("attempt_0002"))
        self.assertEqual(len(list((self.output / "failures").glob("failure_*.json"))), 2)

    def test_interrupted_prediction_reuses_completed_fit(self):
        self.fail_prediction_once = (study.VARIANTS[0], 0)
        with self.assertRaisesRegex(RuntimeError, "inference"):
            self.run_study()
        self.run_study(resume=True)
        self.assertEqual(len(self.fit_calls), 6)
        self.assertEqual(self.prediction_calls.count((study.VARIANTS[0], 0)), 2)
        old = self.output / "validation" / study.VARIANTS[0] / "seed0/attempt_0001/partial.txt"
        self.assertEqual(old.read_text(), "interrupted inference")

    def test_changed_identity_and_corrupted_completed_stage_refuse_resume(self):
        self.fail_fit_once = (study.VARIANTS[0], 1)
        with self.assertRaises(RuntimeError):
            self.run_study()
        self.context["study_identity"]["version"] = "different-source"
        with self.assertRaisesRegex(ValueError, "identity"):
            self.run_study(resume=True)
        self.context["study_identity"]["version"] = "fixture"
        completed = self.output / "models" / study.VARIANTS[0] / "seed0/attempt_0001/model.pt"
        completed.write_bytes(b"corrupt completed checkpoint")
        before = len(self.fit_calls)
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.run_study(resume=True)
        self.assertEqual(len(self.fit_calls), before)

    def test_partial_analysis_resumes_without_refitting_or_replacing_existing_files(self):
        original = study._save_array
        failed = False
        def interrupted(path, values):
            nonlocal failed
            if path.name == "historical_fusion.npy" and not failed:
                failed = True
                raise RuntimeError("analysis interrupted")
            return original(path, values)
        with patch.object(study, "_save_array", side_effect=interrupted), self.assertRaisesRegex(RuntimeError, "analysis"):
            self.run_study()
        old_bytes = (self.output / "targets.npy").read_bytes()
        old_mtime = (self.output / "targets.npy").stat().st_mtime_ns
        self.run_study(resume=True)
        self.assertEqual(len(self.fit_calls), 6)
        self.assertEqual((self.output / "targets.npy").read_bytes(), old_bytes)
        self.assertEqual((self.output / "targets.npy").stat().st_mtime_ns, old_mtime)

    def test_interrupted_initial_metadata_can_be_completed(self):
        self.output.mkdir()
        atomic_json(self.output / "started.json", study._sealed({"created_utc": "fixture", "identity": self.context["study_identity"]}))
        self.run_study(resume=True)
        for name in ("config.json", "environment.json", "locations.json"):
            self.assertTrue((self.output / name).is_file())

    def test_corrupt_analysis_and_undeclared_prediction_ids_are_rejected(self):
        path = self.base / "array.npy"
        study._save_array(path, np.ones((2, 2), dtype=np.float64))
        with self.assertRaisesRegex(ValueError, "corrupt"):
            study._save_array(path, np.zeros((2, 2), dtype=np.float64))
        self.run_study()
        stage = read_json(study._stage_path(self.output, study.VARIANTS[0], 0))
        directory = self.output / stage["prediction_path"]
        frame = (directory / "predictions.csv").read_text().replace("record_0", "wrong_record")
        (directory / "predictions.csv").write_text(frame)
        with self.assertRaisesRegex(ValueError, "checksum"):
            study._prediction(directory, self.ids, stage["model_manifest_sha256"])

    def test_missing_final_artifact_or_extra_file_rejects_complete_manifest(self):
        self.run_study()
        (self.output / "unexpected.txt").write_text("not part of the study")
        with self.assertRaisesRegex(ValueError, "inventory"):
            study._read_manifest(self.output, self.context["study_identity"])

    def test_mismatched_model_data_randomness_stops_comparison(self):
        stage = {f"{variant}/seed{seed}": {"variant": variant, "seed": seed} for variant in study.VARIANTS for seed in study.SEEDS}
        def read(root, receipt, context, options, replay):
            seed = receipt["seed"]
            return np.zeros((4, 2), dtype=np.float32), {"initial_state_sha256": f"i{seed}",
                "sampled_data_sha256": receipt["variant"], "final_data_generator_sha256": f"g{seed}"}
        with patch.object(study, "_read_stage", side_effect=read), self.assertRaisesRegex(ValueError, "sampled"):
            study._all_predictions(self.output, stage, self.context, {}, replay=False)


class StudyInputTests(unittest.TestCase):
    def test_cpu_device_is_rejected_before_loading_or_fitting(self):
        for device in ("cpu", "auto", "mps"):
            with patch.object(study.model_runs, "_context") as context, self.assertRaisesRegex(ValueError, "explicit CUDA"):
                study._context("unused", device=device)
            context.assert_not_called()

    def test_original_fractional_targets_preserved_and_m2_float32_check_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            subjects = tuple(f"{index % 180:04d}" for index in range(724))
            ids = tuple(f"record{index:04d}" for index in range(724))
            targets = np.array([[120 + index / 3, 80 + index / 7] for index in range(724)], dtype=np.float64)
            center = np.array([115.96, 75.62], dtype=np.float32)
            standardized = ((targets - center) / 12).astype(np.float32)
            with (path / "features.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["ID", "pid", "sbp", "dbp"])
                writer.writerows((rid, pid, *row) for rid, pid, row in zip(ids, subjects, targets))
            context = {"paths": {"parent_cache": path}, "preprocessing": {"bp_center": center.tolist(), "bp_scale": 12.},
                "partitions": {"validation": SimpleNamespace(ids=ids, subjects=subjects, arrays={"y": torch.from_numpy(standardized)})}}
            actual_ids, actual_subjects, original = study._target_inventory(context)
            self.assertEqual(actual_ids, ids)
            self.assertEqual(actual_subjects, subjects)
            np.testing.assert_array_equal(original, targets)
            self.assertFalse(np.array_equal(original, standardized.astype(np.float64) * 12 + center))
            context["partitions"]["validation"].arrays["y"][0, 0] += 1
            with self.assertRaisesRegex(ValueError, "targets"):
                study._target_inventory(context)

    def test_gpu_inventory_records_driver_uuid_and_memory(self):
        result = SimpleNamespace(stdout="0, NVIDIA GeForce RTX 4090, GPU-fixture, 580.178.04, 24564\n")
        with patch.object(study.subprocess, "run", return_value=result) as call:
            values = study._gpu_inventory()
        self.assertEqual(values[0]["uuid"], "GPU-fixture")
        self.assertEqual(values[0]["driver_version"], "580.178.04")
        self.assertEqual(values[0]["memory_total_mib"], 24564)
        self.assertTrue(call.call_args.kwargs["check"])


if __name__ == "__main__":
    unittest.main()
