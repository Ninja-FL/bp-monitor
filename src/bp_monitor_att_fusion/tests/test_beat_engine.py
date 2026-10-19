"""BS3 engine checks; optimizer tests use tiny synthetic models, not study fits."""
from __future__ import annotations

import copy
from dataclasses import replace
import json
from pathlib import Path
import random
import shutil
import sys
import tempfile
import unittest
import warnings
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_att_fusion import beat_engine as extra, engine
from bp_monitor_att_fusion.beat_data import PreparedBeatPartition, make_beat_generator, epoch_beat_batches
from bp_monitor_att_fusion.sampling import make_data_generator
from bp_monitor_att_fusion.tests.test_readout_engine import fixture as context_fixture


class TinyBeatModel(torch.nn.Module):
    def __init__(self, variant="average_waveform", seed=0):
        super().__init__()
        self.bn = torch.nn.BatchNorm1d(2)
        self.dropout = torch.nn.Dropout(0.2)
        self.head = torch.nn.Linear(2, 2)

    def forward(self, batch):
        x = batch["tab"][:, :2] + 0.01 * batch["beat_waveforms"][:, 0, 0, :2]
        return self.head(self.dropout(self.bn(x)))


def tiny_initialization(model):
    return {"initial_state_sha256": engine.state_dict_sha256(model.state_dict())}


def fixture():
    context, targets, state = context_fixture(128)
    rng = np.random.default_rng(123)
    counts = [0 if i % 7 == 0 else (2 if i % 3 == 0 else 40) for i in range(128)]
    centers = tuple(100 + np.arange(n, dtype=np.int64) * 400 for n in counts)
    partition = PreparedBeatPartition(
        context, tuple(rng.normal(size=(n, 5, 120)).astype(np.float32) for n in counts),
        centers, tuple(value / 500 for value in centers), tuple(np.arange(n, dtype=np.int64) for n in counts),
        tuple({"pool_beats": n} for n in counts), torch.tensor([bool(n) for n in counts]),
        tuple({"effective_beats": n} for n in counts),
    )
    return partition, targets, state


def assert_state_equal(test, left, right):
    if isinstance(left, torch.Tensor):
        test.assertTrue(torch.equal(left, right))
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        test.assertEqual(set(left), set(right))
        for key in left:
            assert_state_equal(test, left[key], right[key])
    elif isinstance(left, (tuple, list)):
        test.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            assert_state_equal(test, a, b)
    else:
        test.assertEqual(left, right)


class BeatEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = engine.configure_backend("cpu")
        cls.partition, cls.targets, cls.target_state = fixture()
        cls.hashes = extra.canonical_batch_hashes(cls.partition, seed=0, epochs=2)
        cls.arguments = dict(train=cls.partition, validation=cls.partition,
            targets={"train": cls.targets, "validation": cls.targets}, target_state=cls.target_state,
            variant="average_waveform", seed=0, max_lr=0.002, backend=cls.backend,
            identity={"protocol": "synthetic engine unit test; no study training"},
            expected_batch_hashes=cls.hashes, qa=True, epochs=2)
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        with patch.object(extra, "_new_model", TinyBeatModel), patch.object(extra, "_model_initialization", tiny_initialization):
            cls.baseline = extra.fit_run(cls.root / "baseline", **cls.arguments)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def fit(self, name, **overrides):
        with patch.object(extra, "_new_model", TinyBeatModel), patch.object(extra, "_model_initialization", tiny_initialization):
            return extra.fit_run(self.root / name, **dict(self.arguments, **overrides))

    def copy_fit(self, name):
        destination = self.root / name
        shutil.copytree(self.root / "baseline", destination)
        return destination

    def test_canonical_stream_uses_both_private_generators_without_global_rng(self):
        context, beats = make_data_generator(0), make_beat_generator(0)
        before = extra._rng_state(context, beats)
        first = extra.canonical_batch_hashes(self.partition, seed=0, epochs=2)
        self.assertTrue(extra._rng_equal(before, extra._rng_state(context, beats)))
        second = [engine.batch_sha256(batch) for _ in range(2)
                  for batch in epoch_beat_batches(self.partition, context_generator=context, beat_generator=beats)]
        self.assertEqual(first, second)
        self.assertEqual(len(first), 4)
        self.assertNotEqual(first, extra.canonical_batch_hashes(self.partition, seed=1, epochs=2))

    def test_complete_fit_has_three_checkpoints_four_updates_and_per_epoch_predictions(self):
        folder = self.root / "baseline"
        self.assertEqual(sorted(path.name for path in folder.glob("*.pt")), ["best.pt", "final.pt", "latest.pt"])
        self.assertEqual(self.baseline["completed_steps"], 4)
        self.assertEqual(extra.verify_run(folder, identity=self.arguments["identity"]), self.baseline)
        history = json.loads((folder / "history.json").read_text())
        self.assertEqual(len(history["epochs"]), 2)
        self.assertEqual(history["sampled_data_sha256"], self.hashes)
        with np.load(folder / "predictions.npz") as saved:
            self.assertEqual(saved["train"].shape, (2, 128, 2))
            self.assertEqual(saved["validation"].dtype, np.float32)
        self.assertTrue(all(row["gradients"] for row in history["steps"]))

    def test_saved_model_prediction_roundtrip_preserves_rng(self):
        context, beats = make_data_generator(0), make_beat_generator(0)
        before = extra._rng_state(context, beats)
        with patch.object(extra, "_new_model", TinyBeatModel):
            model = extra.load_checkpoint(self.root / "baseline" / "final.pt")
        prediction, views = extra.predict(model, self.partition, self.target_state, return_views=True)
        with np.load(self.root / "baseline" / "predictions.npz") as saved:
            np.testing.assert_array_equal(prediction, saved["validation"][-1])
        self.assertEqual(views.shape, (5, 128, 2))
        oracle = views.mean(axis=0) * np.float32(12) + np.asarray(self.target_state["bp_center"], np.float32)
        np.testing.assert_array_equal(prediction, oracle)
        self.assertTrue(extra._rng_equal(before, extra._rng_state(context, beats)))

    def test_monitoring_preserves_mixed_module_modes_buffers_and_both_generators(self):
        engine.seed_everything(0)
        model = TinyBeatModel().train()
        model.dropout.eval()
        modes = [part.training for part in model.modules()]
        context, beats = make_data_generator(0), make_beat_generator(0)
        before = extra._rng_state(context, beats)
        state = engine.state_dict_sha256(model.state_dict())
        extra.monitored_predictions(model, {"train": self.partition}, self.target_state,
                                    device="cpu", generator=context, beat_generator=beats)
        self.assertEqual(modes, [part.training for part in model.modules()])
        self.assertEqual(state, engine.state_dict_sha256(model.state_dict()))
        self.assertTrue(extra._rng_equal(before, extra._rng_state(context, beats)))
        original = extra.predict
        def mutate(*args, **kwargs):
            value = original(*args, **kwargs)
            torch.rand(1, generator=beats)
            return value
        with patch.object(extra, "predict", side_effect=mutate), self.assertRaisesRegex(RuntimeError, "mutated"):
            extra.monitored_predictions(model, {"train": self.partition}, self.target_state,
                                        device="cpu", generator=context, beat_generator=beats)

    def test_epoch_boundary_resume_restores_optimizer_scheduler_and_every_rng_exactly(self):
        with self.assertRaises(extra.QAEpochStop):
            self.fit("resume", qa_stop_after_epoch=1)
        result = self.fit("resume", resume=True)
        baseline = torch.load(self.root / "baseline" / "latest.pt", weights_only=False)
        resumed = torch.load(self.root / "resume" / "latest.pt", weights_only=False)
        for key in ("model_state", "optimizer_state", "scheduler_state", "rng_state", "predictions"):
            assert_state_equal(self, baseline[key], resumed[key])
        self.assertEqual(result["final_state_sha256"], self.baseline["final_state_sha256"])
        self.assertEqual(result["resumed_from_epoch"], 1)
        self.assertEqual(result["resources"]["attempt_count"], 2)

    def test_monitoring_disabled_control_has_identical_training_no_fake_best(self):
        result = self.fit("unmonitored", qa_monitoring_disabled=True)
        baseline = torch.load(self.root / "baseline" / "latest.pt", weights_only=False)
        unmonitored = torch.load(self.root / "unmonitored" / "latest.pt", weights_only=False)
        for key in ("model_state", "optimizer_state", "scheduler_state", "rng_state"):
            assert_state_equal(self, baseline[key], unmonitored[key])
        self.assertIsNone(result["best_epoch"])
        self.assertFalse((self.root / "unmonitored" / "best.pt").exists())
        self.assertIsNone(result["final_metrics"]["validation"])
        with np.load(self.root / "unmonitored" / "predictions.npz") as values:
            self.assertEqual(values.files, [])

    def test_first_epoch_best_is_retained_when_every_score_ties(self):
        predictions = {"train": self.targets.astype(np.float32), "validation": self.targets.astype(np.float32)}
        with patch.object(extra, "monitored_predictions", return_value=predictions):
            result = self.fit("tied")
        self.assertEqual(result["best_epoch"], 1)
        self.assertNotEqual(result["best_state_sha256"], result["final_state_sha256"])
        checkpoint = torch.load(self.root / "tied" / "best.pt", weights_only=False)
        self.assertEqual(checkpoint["epoch"], 1)

    def test_publication_interruption_recovers_from_committed_epoch_without_repeating_updates(self):
        original = extra._publish
        def fail_publication(output, state, *, complete):
            if state["completed_epochs"] == 1:
                raise RuntimeError("interrupted publication")
            return original(output, state, complete=complete)
        with patch.object(extra, "_publish", side_effect=fail_publication), self.assertRaisesRegex(RuntimeError, "publication"):
            self.fit("publication")
        with patch.object(engine, "weighted_loss", wraps=engine.weighted_loss) as losses:
            result = self.fit("publication", resume=True)
        self.assertEqual(losses.call_count, 2)
        self.assertEqual(result["final_state_sha256"], self.baseline["final_state_sha256"])
        self.assertEqual(result["resumed_from_epoch"], 1)

    def test_frozen_recipe_schedule_without_optimizer_updates(self):
        optimizer, scheduler = extra.build_optimizer(TinyBeatModel(), max_lr=0.002, total_steps=1472)
        used = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for _ in range(1472):
                used.append(optimizer.param_groups[0]["lr"])
                scheduler.step()
        self.assertAlmostEqual(used[0], 0.002 / 25, places=15)
        self.assertAlmostEqual(used[-1], 0.002 / 25 / 10000, places=15)
        self.assertGreater(max(used), 0.002 * 0.9999)
        self.assertEqual(scheduler.last_epoch, 1472)
        self.assertEqual(optimizer.state, {})
        with self.assertRaises(ValueError):
            extra.build_optimizer(TinyBeatModel(), max_lr=0.003, total_steps=1472)

    def test_original_target_metrics_and_earliest_best_tolerance(self):
        self.assertEqual(extra.metrics(np.array([[130, 80], [100, 70]], np.float32),
                                       np.array([[120, 75], [105, 70]], np.float64)),
                         {"sbp_mae": 7.5, "dbp_mae": 2.5, "weighted_mae": 5.5})
        self.assertTrue(extra.better_validation(3, None))
        self.assertFalse(extra.better_validation(3, 3))
        self.assertFalse(extra.better_validation(3 - 1e-10, 3))
        self.assertTrue(extra.better_validation(3 - 2e-9, 3))
        with self.assertRaises(ValueError):
            extra.better_validation(float("nan"), 3)

    def test_completed_reuse_and_overwrite_refusal(self):
        self.assertEqual(self.fit("baseline", resume=True), self.baseline)
        with self.assertRaises(FileExistsError):
            self.fit("baseline")

    def test_complete_corruption_unknown_file_and_source_mismatch_rejected(self):
        folder = self.copy_fit("corrupt")
        with (folder / "best.pt").open("ab") as stream:
            stream.write(b"broken")
        with self.assertRaisesRegex(ValueError, "checksum"):
            extra.verify_run(folder)
        folder = self.copy_fit("unknown")
        (folder / "unknown.txt").write_text("unexpected artifact")
        with self.assertRaisesRegex(ValueError, "inventory"):
            extra.verify_run(folder)
        with patch.object(extra, "source_hashes", return_value={}), self.assertRaisesRegex(ValueError, "source"):
            extra.verify_run(self.root / "baseline")

    def test_changed_inputs_and_identity_refuse_completed_resume(self):
        changed = copy.deepcopy(self.partition)
        changed.waveforms[1][0, 0, 0] += 1
        with self.assertRaisesRegex(ValueError, "configuration|input"):
            self.fit("baseline", resume=True, train=changed)
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.fit("baseline", resume=True, identity={"different": True})

    def test_validation_rows_and_unregistered_qa_recipe_rejected_before_fit(self):
        validation = replace(self.partition, context=replace(self.partition.context, name="validation"))
        for change in ({"validation": validation}, {"epochs": 3}, {"qa_stop_after_epoch": 2},
                       {"seed": 4}, {"max_lr": 0.003}, {"qa": False, "qa_monitoring_disabled": True}):
            with self.subTest(change=tuple(change)), self.assertRaises(ValueError):
                self.fit("invalid_" + "_".join(change), **change)

    def test_numerical_backend_drift_rejected(self):
        modified = dict(self.backend, cudnn_deterministic=False)
        with self.assertRaisesRegex(ValueError, "backend"):
            self.fit("bad_backend", backend=modified)

    def test_pending_receipt_recovers_committed_data_without_any_update(self):
        folder = self.copy_fit("receipt")
        (folder / "latest.json").rename(folder / ".latest.pending.json")
        extra._recover_transaction(folder)
        self.assertTrue((folder / "latest.json").is_file())
        self.assertFalse((folder / ".latest.pending.json").exists())
        self.assertEqual(extra.verify_run(folder), self.baseline)

    def test_pending_transaction_rejects_unverified_next_checkpoint(self):
        folder = self.copy_fit("bad_pending")
        (folder / ".latest.next.pt").write_bytes(b"truncated")
        record = extra._seal({"file_sha256": "0" * 64, "epoch": 2, "identity_sha256": "test"})
        extra._atomic_json(folder / ".latest.pending.json", record)
        with self.assertRaisesRegex(ValueError, "Corrupt pending"):
            extra._recover_transaction(folder)

    def test_saved_checkpoint_must_be_verified_completed_weights(self):
        with self.assertRaisesRegex(ValueError, "final/best"):
            extra.load_checkpoint(self.root / "baseline" / "latest.pt")
        folder = self.copy_fit("unverified")
        (folder / "manifest.json").unlink()
        with self.assertRaises(FileNotFoundError):
            extra.load_checkpoint(folder / "final.pt")

    def test_sampler_mismatch_is_preserved_before_first_optimizer_step(self):
        hashes = ["0" * 64] + self.hashes[1:]
        with self.assertRaisesRegex(ValueError, "Canonical sampled"):
            self.fit("mismatch", expected_batch_hashes=hashes)
        folder = self.root / "mismatch"
        self.assertTrue((folder / "mismatch_attempt1_step1.pt").is_file())
        latest = torch.load(folder / "latest.pt", weights_only=False)
        self.assertEqual(latest["history"]["steps"], [])
        self.assertEqual(latest["optimizer_state"]["state"], {})
        evidence = torch.load(folder / "mismatch_attempt1_step1.pt", weights_only=False)
        self.assertIn("beat_generator_before_batch", evidence)


if __name__ == "__main__":
    unittest.main()
