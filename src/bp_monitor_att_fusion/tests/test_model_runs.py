"""Model artifact lifecycle without participant data or development fitting."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_att_fusion import model_runs, runtime
from bp_monitor_att_fusion.data import PreparedPartition


class TinyModel(torch.nn.Module):
    """Tensor-only checkpoint fixture; model mathematics have separate tests."""

    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.offset = torch.nn.Parameter(torch.tensor([1.25, -0.75], dtype=torch.float32))


class ModelRunLifecycleTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.prepared = self.root / "prepared"
        self.prepared.mkdir()
        self.prepared_manifest = {"identity": {"fixture": "verified-input-identity"}}
        runtime.atomic_json(self.prepared / "manifest.json", self.prepared_manifest)
        self.paths = {"data_root": self.root / "raw", "parent_cache": self.root / "cache",
                      "split_manifest": self.root / "split.json"}
        self.paths["data_root"].mkdir()
        self.paths["parent_cache"].mkdir()
        runtime.atomic_json(self.paths["split_manifest"], {"fixture": "split"})
        self.train = self.partition("train", 64)
        self.validation = self.partition("validation", 3)
        self.context = {
            "config": {"fixture": "frozen-config"}, "paths": self.paths,
            "backend": {"device": "cpu", "deterministic_algorithms": True},
            "prepared_manifest": self.prepared_manifest,
            "preprocessing": {"state_sha256": "fixture-state", "bp_center": [120.0, 80.0], "bp_scale": 12.0},
            "partitions": {"train": self.train, "validation": self.validation},
            "prepared": self.prepared,
        }
        self.bundle = self.root / "model"
        self.model = TinyModel("matched_global_v1")
        self.history = {
            "variant": "matched_global_v1", "seed": 0, "partition": "train",
            "completed_steps": 4, "scheduled_steps": 368, "smoke": True,
            "full_training_complete": False, "checkpoint": "smoke_incomplete",
            "validation_used": False, "steps": [{"step": step} for step in range(1, 5)],
            "final_state_sha256": model_runs.engine.state_dict_sha256(self.model.state_dict()),
        }
        self.context_mock = self.patch(model_runs, "_context", return_value=self.context)
        self.patch(model_runs, "model_sources", return_value={"fixture-source.py": "source-sha"})
        self.patch(model_runs, "installed_packages", return_value={"fixture": "fixed-version"})
        self.patch(model_runs, "AttFusionNet", side_effect=TinyModel)
        self.fit_mock = self.patch(model_runs.engine, "fit_model", return_value=(self.model, self.history))
        self.predict_mock = self.patch(model_runs.engine, "predict", side_effect=self.predictions)
        self.patch(model_runs.engine, "seed_everything")

    def patch(self, owner, name, **kwargs):
        patcher = patch.object(owner, name, **kwargs)
        mocked = patcher.start()
        self.addCleanup(patcher.stop)
        return mocked

    @staticmethod
    def partition(name, count):
        return PreparedPartition(name, tuple(f"{name}-{i:03d}" for i in range(count)),
                                 tuple(f"subject-{name}-{i // 4}" for i in range(count)),
                                 {"fixture": torch.arange(count, dtype=torch.float32).unsqueeze(1)})

    @staticmethod
    def predictions(model, partition, preprocessing, *, device):
        return np.repeat(model.offset.detach().cpu().numpy()[None, :], len(partition.ids), axis=0)

    def create(self, **options):
        return model_runs.fit_run(self.bundle, prepared=self.prepared,
                                  variant="matched_global_v1", seed=0, **options)

    def fingerprint(self, directory=None):
        directory = self.bundle if directory is None else directory
        return {str(path.relative_to(directory)): runtime.hash_file(path)
                for path in directory.rglob("*") if path.is_file()}

    def manifest_edit(self, edit, *, resign=True):
        path = self.bundle / "manifest.json"
        manifest = runtime.read_json(path)
        edit(manifest)
        if resign:
            manifest["manifest_sha256"] = runtime.hash_json(
                {key: value for key, value in manifest.items() if key != "manifest_sha256"})
        runtime.atomic_json(path, manifest)

    def artifact_edit(self, name, value):
        runtime.atomic_json(self.bundle / name, value)
        self.manifest_edit(lambda manifest: manifest["files"].update(
            {name: runtime.hash_file(self.bundle / name)}))

    def test_smoke_checkpoint_has_explicit_scope_and_real_tensor_round_trip(self):
        manifest = self.create()
        self.assertEqual(manifest["status"], "complete")
        self.assertEqual(manifest["identity"]["run_kind"], "smoke")
        self.assertFalse(manifest["final_epoch_checkpoint"])
        self.assertEqual(manifest["completed_updates"], 4)
        self.assertEqual(set(manifest["files"]), model_runs.RUN_FILES)
        self.assertEqual(self.fit_mock.call_args.kwargs["max_steps"], 4)
        self.assertIs(self.fit_mock.call_args.args[0], self.train)
        restored, loaded, _ = model_runs.load_run(self.bundle, prepared=self.prepared)
        self.assertEqual(loaded, manifest)
        self.assertTrue(torch.equal(restored.offset, self.model.offset))
        self.assertTrue(all(call.args[1].name == "train" for call in self.predict_mock.call_args_list))

    def test_complete_output_refuses_overwrite_before_loading_inputs(self):
        self.create()
        before = self.fingerprint()
        self.context_mock.reset_mock()
        with self.assertRaisesRegex(ValueError, "output exists"):
            self.create()
        self.context_mock.assert_not_called()
        self.assertEqual(before, self.fingerprint())

    def test_completed_resume_is_read_only_and_does_not_fit(self):
        expected = self.create()
        before = self.fingerprint()
        self.fit_mock.reset_mock()
        self.fit_mock.side_effect = AssertionError("Resume must not fit")
        actual = self.create(resume=True)
        self.assertEqual(expected, actual)
        self.fit_mock.assert_not_called()
        self.assertEqual(before, self.fingerprint())

    def test_interrupted_output_requires_fresh_seed_restart(self):
        self.bundle.mkdir()
        (self.bundle / "started.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Interrupted/incomplete"):
            self.create(resume=True)
        self.fit_mock.assert_not_called()

    def test_failed_fit_never_marks_run_complete_or_resumes_partial_state(self):
        self.fit_mock.side_effect = RuntimeError("fixture training failure")
        with self.assertRaisesRegex(RuntimeError, "training failure"):
            self.create()
        self.assertTrue((self.bundle / "started.json").is_file())
        self.assertFalse((self.bundle / "manifest.json").exists())
        self.fit_mock.reset_mock()
        with self.assertRaisesRegex(ValueError, "Interrupted/incomplete"):
            self.create(resume=True)
        self.fit_mock.assert_not_called()

    def test_incomplete_history_cannot_be_committed_as_completed_smoke(self):
        self.history["completed_steps"] = 3
        with self.assertRaisesRegex(ValueError, "checkpoint completion"):
            self.create()
        self.assertFalse((self.bundle / "manifest.json").exists())

    def test_saved_history_binds_checkpoint_weights_and_run_kind(self):
        self.create()
        original = runtime.read_json(self.bundle / "history.json")
        for update in ({"final_state_sha256": "different-weights"}, {"checkpoint": "final_epoch"},
                       {"validation_used": True}, {"steps": []}):
            with self.subTest(update=update):
                self.artifact_edit("history.json", {**original, **update})
                with self.assertRaisesRegex(ValueError, "checkpoint completion"):
                    model_runs.load_run(self.bundle, prepared=self.prepared)
                self.artifact_edit("history.json", original)

    def test_file_output_has_explicit_rejection_for_resume(self):
        self.bundle.write_text("existing file")
        with self.assertRaisesRegex(ValueError, "not a run directory"):
            self.create(resume=True)
        self.context_mock.assert_not_called()

    def test_development_stage_requires_full_history_and_is_distinct_from_smoke(self):
        self.history.update(completed_steps=368, smoke=False, full_training_complete=True,
                            checkpoint="final_epoch", steps=[{"step": step} for step in range(1, 369)],
                            epochs=[{"complete_epoch": True} for _ in range(8)])
        manifest = self.create(mode="development")
        self.assertTrue(manifest["final_epoch_checkpoint"])
        self.assertEqual(manifest["completed_updates"], 368)
        self.assertIsNone(self.fit_mock.call_args.kwargs["max_steps"])
        self.assertEqual(manifest["identity"]["run_kind"], "development")
        self.assertFalse(runtime.read_json(self.bundle / "history.json")["smoke"])
        self.history["epochs"][-1]["complete_epoch"] = False
        self.artifact_edit("history.json", self.history)
        with self.assertRaisesRegex(ValueError, "all eight"):
            model_runs.load_run(self.bundle, prepared=self.prepared)

    def test_saved_prediction_replay_is_required(self):
        self.create()
        self.predict_mock.side_effect = lambda *args, **kwargs: np.zeros((len(args[1].ids), 2), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "prediction replay differs"):
            model_runs.load_run(self.bundle, prepared=self.prepared)

    def test_resume_cannot_change_seed_variant_or_run_kind(self):
        self.create()
        self.fit_mock.reset_mock()
        for variant, seed, mode in (("temporal_patch_v1", 0, "smoke"),
                                    ("matched_global_v1", 1, "smoke"),
                                    ("matched_global_v1", 0, "development")):
            with self.subTest(variant=variant, seed=seed, mode=mode):
                with self.assertRaisesRegex(ValueError, "Resume variant, seed or run kind"):
                    model_runs.fit_run(self.bundle, prepared=self.prepared, variant=variant,
                                       seed=seed, mode=mode, resume=True)
        self.fit_mock.assert_not_called()

    def test_source_backend_preprocessing_and_input_identity_changes_reject(self):
        self.create()
        self.fit_mock.reset_mock()
        for key in ("backend", "preprocessing", "prepared_manifest", "config"):
            changed = copy.deepcopy(self.context)
            if key == "preprocessing":
                changed[key]["state_sha256"] = "different-fitted-state"
            elif key == "prepared_manifest":
                changed[key]["identity"] = {"different": "cache-or-adapter"}
            else:
                changed[key]["changed"] = "different"
            with self.subTest(identity=key):
                self.context_mock.return_value = changed
                with self.assertRaisesRegex(ValueError, "Incompatible"):
                    self.create(resume=True)
        self.context_mock.return_value = self.context
        with patch.object(model_runs, "model_sources", return_value={"changed": "source"}):
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                self.create(resume=True)
        self.fit_mock.assert_not_called()

    def test_prepared_manifest_bytes_are_bound_to_model(self):
        self.create()
        (self.prepared / "manifest.json").write_text(json.dumps(self.prepared_manifest) + "\n")
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            self.create(resume=True)

    def test_manifest_checksum_status_and_completed_epoch_claims_are_checked(self):
        self.create()
        original = (self.bundle / "manifest.json").read_bytes()
        cases = [(lambda m: m.update(created_utc="changed"), False, "checksum"),
                 (lambda m: m.update(status="incomplete"), True, "Incompatible"),
                 (lambda m: m.update(final_epoch_checkpoint=True), True, "Incompatible"),
                 (lambda m: m.update(completed_updates=368), True, "Incompatible")]
        for edit, resign, message in cases:
            with self.subTest(message=message):
                self.manifest_edit(edit, resign=resign)
                with self.assertRaisesRegex(ValueError, message):
                    model_runs.load_run(self.bundle, prepared=self.prepared)
                (self.bundle / "manifest.json").write_bytes(original)

    def test_corrupt_missing_and_unexpected_files_are_rejected_before_loading_weights(self):
        self.create()
        target = self.bundle / "model.pt"
        original = target.read_bytes()
        with patch.object(torch, "load", side_effect=AssertionError("Unverified checkpoint loaded")):
            target.write_bytes(original + b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                model_runs.load_run(self.bundle, prepared=self.prepared)
            target.unlink()
            with self.assertRaisesRegex(ValueError, "file inventory"):
                model_runs.load_run(self.bundle, prepared=self.prepared)
            target.write_bytes(original)
            (self.bundle / "unexpected.txt").write_text("unexpected")
            with self.assertRaisesRegex(ValueError, "file inventory"):
                model_runs.load_run(self.bundle, prepared=self.prepared)

    def test_replay_identity_cannot_substitute_validation_rows_or_reorder_training(self):
        self.create()
        original = runtime.read_json(self.bundle / "replay.json")
        for update in ({"partition": "validation"}, {"ids": list(reversed(self.train.ids))},
                       {"run_kind": "development"}, {"ids_sha256": "incorrect"}):
            with self.subTest(update=update):
                self.artifact_edit("replay.json", {**original, **update})
                with self.assertRaisesRegex(ValueError, "Replay identity|replay identities"):
                    model_runs.load_run(self.bundle, prepared=self.prepared)
                self.artifact_edit("replay.json", original)

    def test_smoke_cannot_predict_validation_or_test(self):
        self.create()
        self.fit_mock.reset_mock()
        for partition in ("validation", "test"):
            output = self.root / f"predictions-{partition}"
            with self.subTest(partition=partition), self.assertRaises(ValueError):
                model_runs.predict_run(self.bundle, output, prepared=self.prepared, partition=partition)
            self.assertFalse(output.exists())
        self.assertTrue(all(call.args[1].name == "train" for call in self.predict_mock.call_args_list))
        self.fit_mock.assert_not_called()

    def test_train_prediction_keeps_ids_float32_outputs_and_model_unchanged(self):
        self.create()
        before = self.fingerprint()
        output = self.root / "train-predictions"
        receipt = model_runs.predict_run(self.bundle, output, prepared=self.prepared)
        self.assertEqual(receipt["rows"], 64)
        self.assertEqual(receipt["ids_sha256"], runtime.hash_json(list(self.train.ids)))
        values = np.load(output / "predictions.npy", allow_pickle=False)
        self.assertEqual(values.dtype, np.float32)
        self.assertEqual(values.shape, (64, 2))
        self.assertEqual((output / "predictions.csv").read_text().splitlines()[0], "ID,SBP,DBP")
        self.assertEqual(before, self.fingerprint())
        with self.assertRaisesRegex(ValueError, "output exists"):
            model_runs.predict_run(self.bundle, output, prepared=self.prepared)

    def test_separate_verification_receipt_never_fits_or_changes_bundle(self):
        self.create()
        before = self.fingerprint()
        self.fit_mock.reset_mock()
        output = self.root / "verify"
        receipt = model_runs.verify_run(self.bundle, output, prepared=self.prepared)
        self.assertTrue(receipt["prediction_replay_exact"])
        self.assertFalse(receipt["training_performed"])
        self.assertFalse(receipt["preprocessing_fitted"])
        self.assertEqual(receipt["replay_partition"], "train")
        self.assertEqual(runtime.read_json(output / "verification.json"), receipt)
        self.assertEqual(before, self.fingerprint())
        self.fit_mock.assert_not_called()
        with self.assertRaisesRegex(ValueError, "output exists"):
            model_runs.verify_run(self.bundle, output, prepared=self.prepared)

    def test_output_guards_protect_inputs_ancestors_nested_bundles_and_symlinks(self):
        self.create()
        before_model, before_prepared = self.fingerprint(), self.fingerprint(self.prepared)
        linked = self.root / "linked-prepared"
        linked.symlink_to(self.prepared, target_is_directory=True)
        forbidden = [self.prepared, self.prepared / "child", linked / "child", self.bundle / "child",
                     self.paths["data_root"] / "child", self.paths["parent_cache"] / "child", self.root]
        for path in forbidden:
            with self.subTest(path=path), self.assertRaises(ValueError):
                model_runs.verify_run(self.bundle, path, prepared=self.prepared)
        self.assertEqual(before_model, self.fingerprint())
        self.assertEqual(before_prepared, self.fingerprint(self.prepared))

    def test_relocated_content_identical_bundle_and_input_paths_replay(self):
        self.create()
        moved_prepared = self.root / "relocated-prepared"
        shutil.copytree(self.prepared, moved_prepared)
        moved_bundle = self.root / "relocated-model"
        shutil.copytree(self.bundle, moved_bundle)
        moved_context = copy.deepcopy(self.context)
        moved_context["prepared"] = moved_prepared
        moved_context["paths"] = {key: self.root / f"moved-{key}" for key in self.paths}
        self.context_mock.return_value = moved_context
        self.fit_mock.reset_mock()
        _, manifest, _ = model_runs.load_run(moved_bundle, prepared=moved_prepared)
        self.assertEqual(manifest["identity"], runtime.read_json(self.bundle / "manifest.json")["identity"])
        self.fit_mock.assert_not_called()

    def test_out_of_protocol_variants_seeds_and_modes_are_rejected(self):
        for variant, seed, mode in (("other", 0, "smoke"), ("matched_global_v1", True, "smoke"),
                                    ("matched_global_v1", 3, "smoke"), ("matched_global_v1", 0, "search")):
            with self.subTest(variant=variant, seed=seed, mode=mode), self.assertRaises(ValueError):
                model_runs.fit_run(self.bundle, prepared=self.prepared, variant=variant, seed=seed, mode=mode)
        self.fit_mock.assert_not_called()
        self.assertFalse(self.bundle.exists())


if __name__ == "__main__":
    unittest.main()
