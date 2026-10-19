"""Synthetic checks for the full-data adapter; no experiment training occurs."""
from __future__ import annotations

import copy
from dataclasses import replace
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

from bp_monitor_att_fusion import mean_beat_final_engine as final, beat_engine as original, engine
from bp_monitor_att_fusion.beat_data import epoch_beat_batches, make_beat_generator
from bp_monitor_att_fusion.sampling import make_data_generator
from bp_monitor_att_fusion.tests.test_beat_engine import (
    TinyBeatModel, assert_state_equal, fixture as original_fixture, tiny_initialization,
)


def tiny_model(seed):
    return TinyBeatModel(seed=seed)


def fixture():
    train, targets, _ = original_fixture()
    target_state = {"bp_center": targets.mean(axis=0).astype(np.float32).astype(float).tolist(), "bp_scale": 12.0}
    train_arrays = dict(train.context.arrays,
        y=torch.from_numpy(((targets - np.asarray(target_state["bp_center"], np.float32)) / 12).astype(np.float32)))
    train = replace(train, context=replace(train.context, arrays=train_arrays))
    test_arrays = {key: value.clone() for key, value in train_arrays.items() if key != "y"}
    test = replace(train, context=replace(train.context, name="test", arrays=test_arrays,
        ids=tuple("test_" + value for value in train.ids), subjects=tuple("test_" + value for value in train.subjects)))
    return train, test, targets, target_state


class MeanBeatFinalEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = engine.configure_backend("cpu")
        cls.train, cls.test, cls.targets, cls.target_state = fixture()
        cls.hashes = original.canonical_batch_hashes(cls.train, seed=0, epochs=2)
        cls.inference = {name: final.canonical_inference_hashes(partition)
                         for name, partition in (("train", cls.train), ("test", cls.test))}
        cls.arguments = {"train": cls.train, "test": cls.test, "targets": cls.targets,
            "target_state": cls.target_state, "seed": 0, "epochs": 2, "schedule_epochs": 32,
            "backend": cls.backend, "identity": {"purpose": "synthetic adapter acceptance"},
            "expected_batch_hashes": cls.hashes, "expected_inference_hashes": cls.inference, "qa": True}
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        with patch.object(final, "_new_model", tiny_model), patch.object(final, "_initialization", tiny_initialization):
            cls.manifest = final.fit_run(cls.root / "baseline", **cls.arguments)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def fit(self, name, **changes):
        with patch.object(final, "_new_model", tiny_model), patch.object(final, "_initialization", tiny_initialization):
            return final.fit_run(self.root / name, **dict(self.arguments, **changes))

    def copy_fit(self, name):
        output = self.root / name
        shutil.copytree(self.root / "baseline", output)
        return output

    def test_original_training_mathematics_and_schedule_prefix_are_exact(self):
        engine.seed_everything(0)
        model = tiny_model(0)
        optimizer, scheduler = original.build_optimizer(model, max_lr=0.002, total_steps=64)
        generator, beats = make_data_generator(0), make_beat_generator(0)
        losses, rates, betas = [], [], []
        for _ in range(2):
            model.train()
            for batch in epoch_beat_batches(self.train, context_generator=generator, beat_generator=beats):
                rates.append(optimizer.param_groups[0]["lr"])
                betas.append(optimizer.param_groups[0]["betas"][0])
                loss = engine.weighted_loss(model(batch), batch["y"])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                losses.append(float(loss.detach()))
        saved = torch.load(self.root / "baseline" / "latest.pt", weights_only=False)
        assert_state_equal(self, model.state_dict(), saved["model_state"])
        assert_state_equal(self, optimizer.state_dict(), saved["optimizer_state"])
        assert_state_equal(self, scheduler.state_dict(), saved["scheduler_state"])
        assert_state_equal(self, original._rng_state(generator, beats), saved["rng_state"])
        self.assertEqual(losses, [r["weighted_loss_standardized"] for r in saved["history"]["steps"]])
        self.assertEqual(rates, [r["learning_rate_used"] for r in saved["history"]["steps"]])
        self.assertEqual(betas, [r["beta1_used"] for r in saved["history"]["steps"]])
        self.assertEqual(self.manifest["scheduled_steps"], 64)
        self.assertEqual(self.manifest["completed_steps"], 4)
        short_model = tiny_model(0)
        short_optimizer, _ = original.build_optimizer(short_model, max_lr=0.002, total_steps=4)
        self.assertNotEqual(short_optimizer.param_groups[0]["lr"], rates[0])

    def test_final_only_checkpoint_and_training_curves_have_no_validation_selection(self):
        path = self.root / "baseline"
        self.assertEqual(sorted(p.name for p in path.glob("*.pt")), ["final.pt", "latest.pt"])
        self.assertEqual(final.verify_run(path, identity=self.arguments["identity"]), self.manifest)
        history = json.loads((path / "history.json").read_text())
        self.assertEqual(len(history["epochs"]), 2)
        self.assertEqual(len(history["steps"]), 4)
        self.assertEqual(self.manifest["selection"], "fixed_epoch_no_validation")
        self.assertFalse(self.manifest["validation_labels_used"])
        self.assertFalse(self.manifest["test_labels_used"])
        self.assertTrue(all(r["validation"] is None and r["test_metrics"] is None for r in history["epochs"]))
        self.assertTrue(all(r["train"]["weighted_mae"] >= 0 for r in history["epochs"]))

    def test_test_views_exactly_match_original_inference_and_transform(self):
        with patch.object(final, "_new_model", tiny_model):
            model = final.load_checkpoint(self.root / "baseline" / "final.pt")
        actual, views = final.predict(model, self.test, self.target_state, expected_hashes=self.inference["test"], return_views=True)
        aliased = replace(self.test, context=replace(self.test.context, name="validation"))
        expected, expected_views = original.predict(model, aliased, self.target_state, return_views=True)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(views, expected_views)
        self.assertEqual(views.dtype, np.float32)
        self.assertEqual(views.shape, (5, 128, 2))
        with np.load(self.root / "baseline" / "predictions.npz") as saved:
            self.assertEqual(set(saved.files), {"train", "test", "train_views", "test_views"})
            np.testing.assert_array_equal(actual, saved["test"])
            np.testing.assert_array_equal(views, saved["test_views"])
        np.testing.assert_array_equal(actual, views.mean(axis=0) * np.float32(12) + np.asarray(self.target_state["bp_center"], np.float32))

    def test_saved_model_reload_and_monitoring_preserve_rng_and_modes(self):
        private, beats = make_data_generator(0), make_beat_generator(0)
        before = original._rng_state(private, beats)
        with patch.object(final, "_new_model", tiny_model):
            model = final.load_checkpoint(self.root / "baseline" / "final.pt")
        self.assertTrue(original._rng_equal(before, original._rng_state(private, beats)))
        model.train()
        model.dropout.eval()
        modes = [m.training for m in model.modules()]
        state_hash = engine.state_dict_sha256(model.state_dict())
        final._monitor(model, self.train, self.target_state, expected_hashes=self.inference["train"], device="cpu",
            generator=private, beat_generator=beats, output=self.root, prefix="modes")
        self.assertEqual(modes, [m.training for m in model.modules()])
        self.assertEqual(state_hash, engine.state_dict_sha256(model.state_dict()))
        self.assertTrue(original._rng_equal(before, original._rng_state(private, beats)))

    def test_epoch_resume_replays_exact_model_optimizer_schedule_and_rng(self):
        with self.assertRaises(original.QAEpochStop):
            self.fit("resume", qa_stop_after_epoch=1)
        result = self.fit("resume", resume=True)
        baseline = torch.load(self.root / "baseline" / "latest.pt", weights_only=False)
        resumed = torch.load(self.root / "resume" / "latest.pt", weights_only=False)
        for key in ("model_state", "optimizer_state", "scheduler_state", "rng_state"):
            assert_state_equal(self, baseline[key], resumed[key])
        assert_state_equal(self, baseline["history"]["steps"], resumed["history"]["steps"])
        with np.load(self.root / "baseline" / "predictions.npz") as left, np.load(self.root / "resume" / "predictions.npz") as right:
            for key in left.files:
                np.testing.assert_array_equal(left[key], right[key])
        self.assertEqual(result["resumed_from_epoch"], 1)
        self.assertEqual(result["resources"]["attempt_count"], 2)

    def test_completed_output_requires_explicit_verified_reuse(self):
        with self.assertRaises(FileExistsError):
            self.fit("baseline")
        self.assertEqual(self.fit("baseline", resume=True), self.manifest)
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.fit("baseline", resume=True, identity={"changed": True})

    def test_partial_resume_rejects_changed_recipe(self):
        with self.assertRaises(original.QAEpochStop):
            self.fit("changed_recipe", qa_stop_after_epoch=1)
        with self.assertRaisesRegex(ValueError, "provenance|configuration"):
            self.fit("changed_recipe", resume=True, epochs=1, expected_batch_hashes=self.hashes[:2])

    def test_corrupt_recovery_and_completed_checkpoints_are_rejected(self):
        with self.assertRaises(original.QAEpochStop):
            self.fit("bad_recovery", qa_stop_after_epoch=1)
        with (self.root / "bad_recovery" / "latest.pt").open("ab") as stream:
            stream.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.fit("bad_recovery", resume=True)
        destination = self.copy_fit("bad_complete")
        with (destination / "final.pt").open("ab") as stream:
            stream.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum"):
            final.load_checkpoint(destination / "final.pt")

    def test_extra_output_files_are_rejected(self):
        destination = self.copy_fit("extra")
        (destination / "extra.txt").write_text("unexpected")
        with self.assertRaisesRegex(ValueError, "inventory"):
            final.verify_run(destination)

    def test_changed_sources_are_rejected(self):
        with patch.object(final, "source_hashes", return_value={"changed": "0" * 64}), self.assertRaisesRegex(ValueError, "sources"):
            final.verify_run(self.root / "baseline")

    def test_training_mismatch_retained_before_any_update_and_blocks_resume(self):
        hashes = ["0" * 64, *self.hashes[1:]]
        with self.assertRaisesRegex(ValueError, "training input mismatch"):
            self.fit("training_mismatch", expected_batch_hashes=hashes)
        output = self.root / "training_mismatch"
        self.assertTrue((output / "mismatch_attempt1_step1.pt").exists())
        recovery = torch.load(output / "latest.pt", weights_only=False)
        self.assertEqual(recovery["completed_epochs"], 0)
        self.assertEqual(recovery["history"]["steps"], [])
        self.assertEqual(json.loads((output / "attempts.json").read_text())[0]["status"], "interrupted")
        with self.assertRaisesRegex(ValueError, "requires investigation"):
            self.fit("training_mismatch", expected_batch_hashes=hashes, resume=True)

    def test_inference_mismatch_guard_precedes_forward_and_retains_diagnostic(self):
        model = tiny_model(0)
        hashes = ["0" * 64, *self.inference["test"][1:]]
        with patch.object(model, "forward", wraps=model.forward) as forward, self.assertRaisesRegex(ValueError, "inference input mismatch"):
            final.predict(model, self.test, self.target_state, expected_hashes=hashes,
                          diagnostic_directory=self.root, diagnostic_prefix="guard")
        self.assertEqual(forward.call_count, 0)
        self.assertTrue((self.root / "mismatch_guard_test_view0_row0.pt").exists())

    def test_test_inputs_cannot_contain_targets_or_overlap_subjects(self):
        labelled = replace(self.test, context=replace(self.test.context, arrays=dict(self.test.context.arrays, y=self.train.context.arrays["y"])))
        with self.assertRaisesRegex(ValueError, "must not contain targets"):
            final.canonical_inference_hashes(labelled)
        with self.assertRaisesRegex(ValueError, "must not contain targets"):
            self.fit("labelled_test", test=labelled)
        overlap = replace(self.test, context=replace(self.test.context, subjects=self.train.subjects))
        with self.assertRaisesRegex(ValueError, "subject-disjoint"):
            self.fit("overlap", test=overlap)

    def test_full_training_target_center_and_original_targets_are_enforced(self):
        wrong_center = dict(self.target_state, bp_center=[120, 80])
        with self.assertRaisesRegex(ValueError, "all training rows"):
            self.fit("wrong_center", target_state=wrong_center)
        with self.assertRaisesRegex(ValueError, "float64"):
            self.fit("wrong_dtype", targets=self.targets.astype(np.float32))

    def test_no_test_inference_before_final_epoch(self):
        calls = []
        real = final.predict
        def record(model, partition, *args, **kwargs):
            calls.append((partition.name, kwargs.get("diagnostic_prefix")))
            return real(model, partition, *args, **kwargs)
        with patch.object(final, "predict", side_effect=record):
            self.fit("inference_timing")
        self.assertEqual(calls, [("train", "epoch1"), ("train", "epoch2"), ("train", "final"), ("test", "final")])

    def test_test_alias_never_changes_public_name_ids_or_arrays(self):
        alias = final._sampling_partition(self.test)
        self.assertEqual(self.test.name, "test")
        self.assertEqual(alias.name, "validation")
        self.assertEqual(alias.ids, self.test.ids)
        self.assertIs(alias.context.arrays, self.test.context.arrays)
        self.assertNotIn("y", alias.context.arrays)
        self.assertEqual(final.canonical_inference_hashes(self.test), self.inference["test"])
        with self.assertRaisesRegex(ValueError, "only train"):
            final._sampling_partition(alias)

    def test_backend_and_shortened_schedule_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "32-epoch schedule"):
            self.fit("short_schedule", schedule_epochs=2)
        with self.assertRaisesRegex(ValueError, "backend"):
            self.fit("backend", backend=dict(self.backend, cpu_threads=3))
        with self.assertRaisesRegex(ValueError, "3620"):
            self.fit("fake_production", qa=False)


if __name__ == "__main__":
    unittest.main()
