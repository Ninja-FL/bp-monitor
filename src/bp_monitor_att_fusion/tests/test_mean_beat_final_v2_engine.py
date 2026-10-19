"""Version 2 trains normally; strict artifact checks and diagnostics stay separate."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from bp_monitor_att_fusion import mean_beat_final_v2_engine as final, mean_beat_final_engine as v1
from bp_monitor_att_fusion import beat_engine as original, engine
from bp_monitor_att_fusion.beat_data import make_beat_generator
from bp_monitor_att_fusion.sampling import make_data_generator
from bp_monitor_att_fusion.tests.test_mean_beat_final_engine import fixture, tiny_model
from bp_monitor_att_fusion.tests.test_beat_engine import assert_state_equal, tiny_initialization


class MeanBeatFinalV2EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = engine.configure_backend("cpu")
        cls.train, cls.test, cls.targets, cls.target_state = fixture()
        cls.arguments = dict(train=cls.train, test=cls.test, targets=cls.targets, target_state=cls.target_state,
            seed=0, epochs=2, schedule_epochs=32, backend=cls.backend,
            identity={"purpose": "synthetic v2 verification", "prepared_manifest_sha256": "a" * 64}, qa=True)
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        with patch.object(final, "_new_model", tiny_model), patch.object(final, "_initialization", tiny_initialization):
            cls.baseline = final.fit_run(cls.root / "baseline", **cls.arguments)
        hashes = original.canonical_batch_hashes(cls.train, seed=0, epochs=2)
        inference = {name: v1.canonical_inference_hashes(part) for name, part in (("train", cls.train), ("test", cls.test))}
        with patch.object(v1, "_new_model", tiny_model), patch.object(v1, "_initialization", tiny_initialization):
            v1.fit_run(cls.root / "v1", **cls.arguments, expected_batch_hashes=hashes, expected_inference_hashes=inference)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def fit(self, name, **changes):
        with patch.object(final, "_new_model", tiny_model), patch.object(final, "_initialization", tiny_initialization):
            return final.fit_run(self.root / name, **dict(self.arguments, **changes))

    def state(self, name):
        return torch.load(self.root / name / "latest.pt", weights_only=False)

    def test_original_v1_model_optimizer_schedule_rng_and_losses_are_identical(self):
        old, new = self.state("v1"), self.state("baseline")
        for key in ("model_state", "optimizer_state", "scheduler_state", "rng_state"):
            assert_state_equal(self, old[key], new[key])
        old_steps = [{k: v for k, v in row.items() if k != "sampled_data_sha256"} for row in old["history"]["steps"]]
        assert_state_equal(self, old_steps, new["history"]["steps"])
        self.assertEqual(self.baseline["scheduled_steps"], 64)
        self.assertEqual(self.baseline["completed_steps"], 4)
        self.assertEqual(self.baseline["final_training_metrics"], old["history"]["epochs"][-1]["train"])

    def test_no_canonical_batch_or_partition_hash_is_required_or_called(self):
        with patch.object(engine, "batch_sha256", side_effect=AssertionError("batch diagnostic ran")), \
             patch.object(original, "partition_sha256", side_effect=AssertionError("partition diagnostic ran")), \
             patch.object(original, "canonical_batch_hashes", side_effect=AssertionError("canonical diagnostic ran")), \
             patch.object(v1, "canonical_inference_hashes", side_effect=AssertionError("inference diagnostic ran")):
            self.fit("ordinary")
        history = self.state("ordinary")["history"]
        self.assertNotIn("sampled_data_sha256", history)
        self.assertTrue(all("sampled_data_sha256" not in row for row in history["steps"]))
        self.assertFalse(self.baseline["diagnostics_required_for_training"])
        self.assertNotIn("canonical_sampled_inputs_exact", self.baseline)
        self.assertNotIn("canonical_inference_inputs_exact", self.baseline)

    def test_exact_epoch_recovery_before_monitoring_does_not_repeat_updates(self):
        with self.assertRaises(original.QAEpochStop):
            self.fit("resume", qa_stop_after_epoch=1)
        saved = self.state("resume")
        self.assertEqual(saved["completed_epochs"], 1)
        self.assertEqual(saved["scheduler_state"]["last_epoch"], 2)
        self.assertEqual(saved["history"]["epochs"][0]["monitoring_status"], "pending")
        result = self.fit("resume", resume=True)
        for key in ("model_state", "optimizer_state", "scheduler_state", "rng_state"):
            assert_state_equal(self, self.state("baseline")[key], self.state("resume")[key])
        self.assertEqual(result["resumed_from_epoch"], 1)
        self.assertEqual(result["completed_steps"], 4)
        assert_state_equal(self, self.state("baseline")["history"]["steps"], self.state("resume")["history"]["steps"])

    def test_monitoring_exception_preserves_epoch_then_resume_finishes_pending_monitor(self):
        with patch.object(final, "predict", side_effect=RuntimeError("monitor unavailable")), \
             self.assertRaisesRegex(RuntimeError, "monitor unavailable"):
            self.fit("failed_monitor")
        saved = self.state("failed_monitor")
        self.assertEqual(saved["completed_epochs"], 1)
        self.assertEqual(len(saved["history"]["steps"]), 2)
        self.assertEqual(saved["history"]["epochs"][0]["monitoring_status"], "pending")
        self.fit("failed_monitor", resume=True)
        for key in ("model_state", "optimizer_state", "scheduler_state", "rng_state"):
            assert_state_equal(self, self.state("baseline")[key], self.state("failed_monitor")[key])

    def test_final_weights_are_saved_before_final_monitoring_failure(self):
        real = final.predict
        def fail_second(*args, **kwargs):
            if failure.call_count == 2:
                self.assertTrue((self.root / "final_monitor" / "final.pt").is_file())
                raise RuntimeError("final monitoring failed")
            return real(*args, **kwargs)
        with patch.object(final, "predict", side_effect=fail_second) as failure, \
             self.assertRaisesRegex(RuntimeError, "final monitoring failed"):
            self.fit("final_monitor")
        self.assertEqual(self.state("final_monitor")["completed_epochs"], 2)
        with patch.object(final, "epoch_beat_batches", side_effect=AssertionError("repeated training")):
            self.fit("final_monitor", resume=True)
        assert_state_equal(self, self.state("baseline")["model_state"], self.state("final_monitor")["model_state"])

    def test_fit_performs_only_training_monitoring_and_no_test_prediction(self):
        real = final.predict
        seen = []
        def record(model, partition, *args, **kwargs):
            seen.append(partition.name)
            return real(model, partition, *args, **kwargs)
        with patch.object(final, "predict", side_effect=record):
            self.fit("monitor_timing")
        self.assertEqual(seen, ["train", "train"])
        self.assertFalse((self.root / "monitor_timing" / "predictions.npz").exists())
        self.assertTrue(self.baseline["predictions_delegated_to_separate_stage"])

    def test_saved_model_prediction_matches_v1_five_view_arithmetic(self):
        with patch.object(final, "_new_model", tiny_model):
            model = final.load_checkpoint(self.root / "baseline" / "final.pt")
        actual, views = final.predict(model, self.test, self.target_state, return_views=True)
        with np.load(self.root / "v1" / "predictions.npz") as reference:
            np.testing.assert_array_equal(actual, reference["test"])
            np.testing.assert_array_equal(views, reference["test_views"])
        self.assertEqual(views.shape, (5, 128, 2))

    def test_monitoring_restores_rng_and_mixed_modes_on_exception(self):
        model = tiny_model(0).train()
        model.dropout.eval()
        modes = [module.training for module in model.modules()]
        generator, beats = make_data_generator(0), make_beat_generator(0)
        before = original._rng_state(generator, beats)
        def failure(*args, **kwargs):
            torch.rand(4)
            torch.rand(4, generator=generator)
            torch.rand(4, generator=beats)
            model.eval()
            raise RuntimeError("diagnostic")
        with patch.object(final, "predict", side_effect=failure), self.assertRaisesRegex(RuntimeError, "diagnostic"):
            final._monitor(model, self.train, self.target_state, device="cpu", generator=generator, beat_generator=beats)
        self.assertTrue(original._rng_equal(before, original._rng_state(generator, beats)))
        self.assertEqual(modes, [module.training for module in model.modules()])

    def test_completed_output_requires_explicit_verified_reuse(self):
        with self.assertRaises(FileExistsError):
            self.fit("baseline")
        self.assertEqual(self.fit("baseline", resume=True), self.baseline)
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.fit("baseline", resume=True, identity={"changed": True})

    def test_corrupt_recovery_and_completed_artifacts_are_rejected(self):
        with self.assertRaises(original.QAEpochStop):
            self.fit("corrupt_resume", qa_stop_after_epoch=1)
        with (self.root / "corrupt_resume" / "latest.pt").open("ab") as stream:
            stream.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.fit("corrupt_resume", resume=True)
        shutil.copytree(self.root / "baseline", self.root / "corrupt_final")
        with (self.root / "corrupt_final" / "final.pt").open("ab") as stream:
            stream.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum"):
            final.load_checkpoint(self.root / "corrupt_final" / "final.pt")

    def test_changed_sources_and_extra_artifacts_are_rejected(self):
        with patch.object(final, "source_hashes", return_value={"changed": "0" * 64}), self.assertRaisesRegex(ValueError, "sources"):
            final.verify_run(self.root / "baseline")
        shutil.copytree(self.root / "baseline", self.root / "extra")
        (self.root / "extra" / "unexpected.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "inventory"):
            final.verify_run(self.root / "extra")

    def test_earlier_v1_completed_fit_is_not_a_v2_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "Not a completed v2"):
            final.verify_run(self.root / "v1")
        self.assertFalse(self.baseline["imported_checkpoint"])
        self.assertEqual(self.baseline["origin"], "fresh_seed_initialization")

    def test_nonfinite_input_fails_before_any_update(self):
        real = final.epoch_beat_batches
        def invalid(*args, **kwargs):
            for batch in real(*args, **kwargs):
                batch["beat_waveforms"][0, 0, 0, 0] = float("nan")
                yield batch
        with patch.object(final, "epoch_beat_batches", side_effect=invalid), self.assertRaisesRegex(ValueError, "Nonfinite sampled"):
            self.fit("nonfinite_input")
        self.assertEqual(self.state("nonfinite_input")["completed_epochs"], 0)
        self.assertEqual(self.state("nonfinite_input")["history"]["steps"], [])

    def test_nonfinite_loss_fails_before_backward(self):
        with patch.object(engine, "weighted_loss", return_value=torch.tensor(float("nan"))), \
             self.assertRaisesRegex(ValueError, "Nonfinite or nonscalar training loss"):
            self.fit("nonfinite_loss")
        self.assertEqual(self.state("nonfinite_loss")["history"]["steps"], [])

    def test_nonfinite_gradients_are_rejected_before_optimizer_step(self):
        def invalid_model(seed):
            model = tiny_model(seed)
            model.head.weight.register_hook(lambda gradient: torch.full_like(gradient, float("inf")))
            return model
        with patch.object(final, "_new_model", invalid_model), patch.object(final, "_initialization", tiny_initialization), \
             self.assertRaisesRegex(ValueError, "nonfinite gradients"):
            final.fit_run(self.root / "nonfinite_gradients", **self.arguments)
        self.assertEqual(self.state("nonfinite_gradients")["history"]["steps"], [])

    def test_malformed_input_shape_and_masks_are_rejected(self):
        batch = final.sample_beat_batch(self.train, [0, 1], training=False, view=0)
        batch["beat_timestamps"] = batch["beat_timestamps"][:, :31]
        with self.assertRaisesRegex(ValueError, "beat_timestamps"):
            final._check_batch(batch, self.train)
        batch = final.sample_beat_batch(self.train, [0, 1], training=False, view=0)
        batch["present"][0, 0] = ~batch["present"][0, 0]
        with self.assertRaisesRegex(ValueError, "masks disagree"):
            final._check_batch(batch, self.train)

    def test_identity_and_target_corruption_fails_before_update(self):
        real = final.epoch_beat_batches
        def wrong_identity(*args, **kwargs):
            for batch in real(*args, **kwargs):
                batch["ids"] = tuple(reversed(batch["ids"]))
                yield batch
        with patch.object(final, "epoch_beat_batches", side_effect=wrong_identity), self.assertRaisesRegex(ValueError, "identity mismatch"):
            self.fit("wrong_identity")
        def wrong_target(*args, **kwargs):
            for batch in real(*args, **kwargs):
                batch["y"][0, 0] += 1
                yield batch
        with patch.object(final, "epoch_beat_batches", side_effect=wrong_target), self.assertRaisesRegex(ValueError, "target/record"):
            self.fit("wrong_target")

    def test_test_targets_subject_overlap_and_short_schedule_are_rejected(self):
        labelled = replace(self.test, context=replace(self.test.context,
            arrays=dict(self.test.context.arrays, y=self.train.context.arrays["y"])))
        with self.assertRaisesRegex(ValueError, "must not contain targets"):
            self.fit("test_labels", test=labelled)
        overlap = replace(self.test, context=replace(self.test.context, subjects=self.train.subjects))
        with self.assertRaisesRegex(ValueError, "subject-disjoint"):
            self.fit("overlap", test=overlap)
        with self.assertRaisesRegex(ValueError, "32-epoch schedule"):
            self.fit("short_schedule", schedule_epochs=2)

    def test_history_tracks_monitoring_without_checkpoint_selection(self):
        history = self.state("baseline")["history"]
        self.assertTrue(all(row["monitoring_status"] == "complete" for row in history["epochs"]))
        self.assertTrue(all(row["validation"] is None and row["test_metrics"] is None for row in history["epochs"]))
        self.assertEqual(self.baseline["selection"], "fixed_epoch_no_validation")
        self.assertEqual(sorted(p.name for p in (self.root / "baseline").glob("*.pt")), ["final.pt", "latest.pt"])


if __name__ == "__main__":
    unittest.main()
