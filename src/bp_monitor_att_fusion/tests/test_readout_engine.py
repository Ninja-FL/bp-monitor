"""Meaningful recovery, monitoring isolation and selection checks for M5 CLS-only."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_att_fusion import engine, readout_engine as extra
from bp_monitor_att_fusion.data import PreparedPartition
from bp_monitor_att_fusion.sampling import epoch_batches, make_data_generator


class TinyModel(torch.nn.Module):
    def __init__(self, variant="matched_global_v1", seed=0):
        super().__init__()
        self.variant = variant
        self.bn = torch.nn.BatchNorm1d(2)
        self.dropout = torch.nn.Dropout(0.2)
        self.head = torch.nn.Linear(2, 2)
        # This training-only test double treats itself as its tiny control;
        # the actual-model smoke below exercises the genuine frozen control.
        initial = engine.state_dict_sha256(self.state_dict())
        self.initialization_record = {"model_seed": seed, "head_seed": 30000 + seed,
                                      "fresh_control_state_sha256": initial,
                                      "fresh_control_shared_state_sha256": initial}

    def forward(self, batch):
        if self.training and self.variant == "temporal_patch_v1":
            torch.rand(5, device=batch["tab"].device)
        return self.head(self.dropout(self.bn(batch["tab"][:, :2])))


def fixture(n=6):
    generator = torch.Generator().manual_seed(909)
    target_state = {"bp_center": [120.0, 80.0], "bp_scale": 12.0}
    targets = (torch.randn(n, 2, generator=generator).numpy().astype(np.float64) * 12
               + np.asarray(target_state["bp_center"], dtype=np.float32))
    arrays = {
        "ppg": torch.randn(n, 5, 16, 120, generator=generator),
        "ecg": torch.randn(n, 5, 5, 120, generator=generator),
        "acc": torch.randn(n, 5, 3, 120, generator=generator),
        "tab": torch.randn(n, 309, generator=generator),
        "acc_sc": torch.randn(n, 7, generator=generator),
        "ecg_ok": (torch.arange(n) % 3 != 0).float()[:, None],
        "y": torch.from_numpy(((targets - np.asarray(target_state["bp_center"], dtype=np.float32)) / 12).astype(np.float32)),
    }
    partition = PreparedPartition("train", tuple(f"r{i}" for i in range(n)),
                                  tuple(f"s{i // 2}" for i in range(n)), arrays)
    return partition, targets, target_state


class ReadoutEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = engine.configure_backend("cpu")

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.partition, self.targets, self.target_state = fixture()
        generator = make_data_generator(0)
        hashes = [engine.batch_sha256(batch) for _ in range(2)
                  for batch in epoch_batches(self.partition, generator=generator)]
        self.arguments = dict(
            train=self.partition, validation=self.partition,
            targets={"train": self.targets, "validation": self.targets}, target_state=self.target_state,
            variant="matched_global_v1", seed=0, max_lr=0.002, backend=self.backend,
            identity={"protocol": "unit-test-training-only", "source": "synthetic"},
            expected_batch_hashes=hashes, qa=True, epochs=2,
        )

    def fit(self, name, **overrides):
        with patch.object(extra, "_new_model", TinyModel):
            return extra.fit_run(self.root / name, **dict(self.arguments, **overrides))

    def test_fixed_full_schedule_start_peak_and_terminal_rate(self):
        for maximum in extra.LEARNING_RATES:
            optimizer, scheduler = extra.build_optimizer(TinyModel(), max_lr=maximum, total_steps=1472)
            self.assertAlmostEqual(optimizer.param_groups[0]["lr"], maximum / 25, places=15)
            used = []
            for _ in range(1472):
                used.append(optimizer.param_groups[0]["lr"])
                optimizer.step()
                scheduler.step()
            self.assertEqual(scheduler.last_epoch, 1472)
            self.assertAlmostEqual(used[-1], maximum / 25 / 10000, places=15)
            self.assertGreater(max(used), maximum * 0.9999)
        with self.assertRaises(ValueError):
            extra.build_optimizer(TinyModel(), max_lr=0.003, total_steps=1472)

    def test_original_target_metrics_and_earliest_ties(self):
        prediction = np.asarray([[130, 80], [100, 70]], dtype=np.float32)
        targets = np.asarray([[120, 75], [105, 70]], dtype=np.float64)
        self.assertEqual(extra.metrics(prediction, targets), {"sbp_mae": 7.5, "dbp_mae": 2.5, "weighted_mae": 5.5})
        self.assertTrue(extra.better_validation(3, None))
        self.assertFalse(extra.better_validation(3, 3))
        self.assertFalse(extra.better_validation(3 - 1e-10, 3))
        self.assertTrue(extra.better_validation(3 - 2e-9, 3))
        self.assertFalse(extra.better_validation(4, 3))
        with self.assertRaises(ValueError):
            extra.better_validation(float("nan"), 3)

    def test_monitoring_preserves_every_rng_and_batchnorm_buffer(self):
        engine.seed_everything(0)
        model = TinyModel().train()
        generator = make_data_generator(0)
        before = extra._rng_state(generator)
        state_before = engine.state_dict_sha256(model.state_dict())
        predictions = extra.monitored_predictions(model, {"train": self.partition, "validation": self.partition},
                                                    self.target_state, device="cpu", generator=generator)
        self.assertTrue(model.training)
        self.assertTrue(extra._rng_equal(before, extra._rng_state(generator)))
        self.assertEqual(state_before, engine.state_dict_sha256(model.state_dict()))
        self.assertTrue(np.array_equal(predictions["train"], predictions["validation"]))
        real_predict = engine.predict
        def consume_randomness(*args, **kwargs):
            result = real_predict(*args, **kwargs)
            torch.rand(1)
            return result
        with patch.object(engine, "predict", side_effect=consume_randomness), self.assertRaisesRegex(RuntimeError, "mutated"):
            extra.monitored_predictions(model, {"train": self.partition}, self.target_state,
                                        device="cpu", generator=generator)

    def test_complete_qa_has_three_checkpoints_every_epoch_and_roundtrip(self):
        manifest = self.fit("complete")
        directory = self.root / "complete"
        self.assertEqual(sorted(path.name for path in directory.glob("*.pt")), ["best.pt", "final.pt", "latest.pt"])
        self.assertEqual(manifest["completed_steps"], 2)
        self.assertTrue(manifest["qa_training_only"])
        self.assertEqual(extra.verify_run(directory, identity=self.arguments["identity"]), manifest)
        history = json.loads((directory / "history.json").read_text())
        values = np.load(directory / "predictions.npz")
        self.assertEqual(values["train"].shape, (2, 6, 2))
        self.assertEqual(values["validation"].dtype, np.float32)
        self.assertEqual(len(history["epochs"]), 2)
        with patch.object(extra, "_new_model", TinyModel):
            for filename, epoch in (("final.pt", 2), ("best.pt", manifest["best_epoch"])):
                model = extra.load_checkpoint(directory / filename)
                got = engine.predict(model, self.partition, self.target_state, device="cpu")
                self.assertTrue(np.array_equal(got, values["validation"][epoch - 1]))
        self.assertEqual(manifest, self.fit("complete", resume=True))
        with self.assertRaises(FileExistsError):
            self.fit("complete")

    def test_first_epoch_best_is_retained_on_exact_tie(self):
        fixed = self.targets.astype(np.float32)
        with patch.object(extra, "monitored_predictions", return_value={"train": fixed, "validation": fixed}):
            manifest = self.fit("tie")
        self.assertEqual(manifest["best_epoch"], 1)
        checkpoint = torch.load(self.root / "tie" / "best.pt", weights_only=False)
        self.assertEqual(checkpoint["epoch"], 1)
        self.assertNotEqual(manifest["best_state_sha256"], manifest["final_state_sha256"])

    def test_interrupted_partial_epoch_resume_is_exact(self):
        train, targets, target_state = fixture(n=70)
        generator = make_data_generator(0)
        self.arguments.update(train=train, validation=train, target_state=target_state,
                              targets={"train": targets, "validation": targets},
                              expected_batch_hashes=[engine.batch_sha256(batch) for _ in range(2)
                                                     for batch in epoch_batches(train, generator=generator)])
        baseline = self.fit("baseline")
        actual_loss = engine.weighted_loss
        count = 0
        def interrupt_second_epoch(*args, **kwargs):
            nonlocal count
            count += 1
            if count == 4:
                # Mutation before failure must be discarded by restoring the
                # committed previous epoch, including its Adam moments and all
                # RNGs. Update 3 already happened in the interrupted epoch.
                random.random(); np.random.rand(); torch.rand(3)
                raise RuntimeError("simulated power loss during second epoch")
            return actual_loss(*args, **kwargs)
        with patch.object(engine, "weighted_loss", side_effect=interrupt_second_epoch), self.assertRaisesRegex(RuntimeError, "power loss"):
            self.fit("resumed")
        self.assertEqual(extra._read_sealed(self.root / "resumed" / "latest.json")["epoch"], 1)
        resumed = self.fit("resumed", resume=True)
        for key in ("initial_state_sha256", "final_state_sha256", "best_state_sha256", "best_epoch", "final_data_generator_sha256", "final_metrics"):
            self.assertEqual(baseline[key], resumed[key], key)
        first = json.loads((self.root / "baseline" / "history.json").read_text())
        second = json.loads((self.root / "resumed" / "history.json").read_text())
        self.assertEqual(first["steps"], second["steps"])
        self.assertEqual(first["sampled_data_sha256"], second["sampled_data_sha256"])
        for name in ("train", "validation"):
            self.assertTrue(np.array_equal(np.load(self.root / "baseline" / "predictions.npz")[name],
                                           np.load(self.root / "resumed" / "predictions.npz")[name]))
        self.assertEqual(resumed["resources"]["attempt_count"], 2)
        self.assertEqual(resumed["resumed_from_epoch"], 1)

    def test_public_qa_interruption_and_monitoring_off_control(self):
        baseline = self.fit("baseline")
        with self.assertRaises(extra.QAEpochStop):
            self.fit("qa_resume", qa_stop_after_epoch=1)
        resumed = self.fit("qa_resume", resume=True)
        self.assertEqual(baseline["final_state_sha256"], resumed["final_state_sha256"])
        zeros = np.zeros((len(self.partition.ids), 2), dtype=np.float32)
        with patch.object(extra, "monitored_predictions", return_value={"train": zeros, "validation": zeros}):
            unmonitored = self.fit("without_monitoring")
        self.assertEqual(baseline["final_state_sha256"], unmonitored["final_state_sha256"])
        self.assertEqual(baseline["final_data_generator_sha256"], unmonitored["final_data_generator_sha256"])
        with self.assertRaisesRegex(ValueError, "QA epoch 1"):
            self.fit("invalid_stop", qa_stop_after_epoch=2)

    def test_commit_before_sidecar_publication_recovers_without_retraining(self):
        baseline = self.fit("baseline")
        original_publish = extra._publish
        def fail_after_commit(output, state, *, complete):
            if state["completed_epochs"] == 1:
                raise RuntimeError("publication interrupted")
            return original_publish(output, state, complete=complete)
        with patch.object(extra, "_publish", side_effect=fail_after_commit), self.assertRaisesRegex(RuntimeError, "publication"):
            self.fit("partial")
        self.assertEqual(extra._read_sealed(self.root / "partial" / "latest.json")["epoch"], 1)
        with patch.object(engine, "weighted_loss", wraps=engine.weighted_loss) as losses:
            resumed = self.fit("partial", resume=True)
        self.assertEqual(losses.call_count, 1)
        self.assertEqual(resumed["final_state_sha256"], baseline["final_state_sha256"])

    def test_pending_transaction_repairs_receipt_after_data_rename(self):
        self.fit("transaction")
        directory = self.root / "transaction"
        # Exercise recovery helper on a copy of an already committed state.
        (directory / "latest.json").rename(directory / ".latest.pending.json")
        extra._recover_transaction(directory)
        self.assertTrue((directory / "latest.json").is_file())
        self.assertFalse((directory / ".latest.pending.json").exists())

    def test_pending_transaction_commits_valid_next_file(self):
        self.fit("transaction")
        directory = self.root / "transaction"
        old = torch.load(directory / "latest.pt", weights_only=False)
        old["synthetic_transaction_marker"] = 1
        torch.save(old, directory / ".latest.next.pt")
        pending = extra._seal({"schema_version": 1, "file": "latest.pt", "file_sha256": extra._hash_file(directory / ".latest.next.pt"),
                               "epoch": old["completed_epochs"], "identity_sha256": old["identity_sha256"]})
        extra._atomic_json(directory / ".latest.pending.json", pending)
        extra._recover_transaction(directory)
        self.assertEqual(torch.load(directory / "latest.pt", weights_only=False)["synthetic_transaction_marker"], 1)
        self.assertFalse((directory / ".latest.next.pt").exists())

    def test_corruption_and_incompatible_resume_are_rejected(self):
        self.fit("complete")
        with self.assertRaisesRegex(ValueError, "provenance|configuration"):
            self.fit("complete", resume=True, identity={"different": "provenance"})
        with (self.root / "complete" / "best.pt").open("ab") as stream:
            stream.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum"):
            extra.verify_run(self.root / "complete")
        with patch.object(extra, "_publish", side_effect=RuntimeError("stop")), self.assertRaises(RuntimeError):
            self.fit("partial")
        with (self.root / "partial" / "latest.pt").open("ab") as stream:
            stream.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.fit("partial", resume=True)

    def test_mismatch_retains_actual_batch_and_rng_without_training(self):
        bad = list(self.arguments["expected_batch_hashes"])
        bad[0] = "0" * 64
        with patch.object(engine, "weighted_loss", wraps=engine.weighted_loss) as loss:
            with self.assertRaisesRegex(ValueError, "mismatch at step 1"):
                self.fit("mismatch", expected_batch_hashes=bad)
        self.assertEqual(loss.call_count, 0)
        evidence = torch.load(self.root / "mismatch" / "mismatch_step1.pt", weights_only=False)
        self.assertEqual(engine.batch_sha256(evidence["batch"]), evidence["actual"])
        self.assertEqual(evidence["expected"], "0" * 64)
        self.assertFalse(torch.equal(evidence["generator_before_batch"], evidence["generator_after_batch"]))
        self.assertEqual(extra._read_sealed(self.root / "mismatch" / "latest.json")["epoch"], 0)

    def test_production_and_qa_boundaries_reject_protocol_drift(self):
        for override in ({"qa": False}, {"epochs": 3}, {"seed": 4}, {"max_lr": 0.003}, {"max_lr": 0.004}, {"max_lr": 0.008},
                         {"expected_batch_hashes": []}, {"targets": {"train": self.targets.astype(np.float32), "validation": self.targets}}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.fit("invalid", **override)
        bad_targets = self.targets.copy()
        bad_targets[0, 0] += 1
        with self.assertRaisesRegex(ValueError, "transformation"):
            self.fit("invalid", targets={"train": bad_targets, "validation": self.targets})

    def test_different_readout_checkpoints_and_recovery_are_rejected(self):
        self.fit("complete")
        path = self.root / "complete" / "final.pt"
        state = torch.load(path, weights_only=False)
        state["readout"] = "cls_plus_global"
        torch.save(state, path)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            extra.load_checkpoint(path)
        with self.assertRaises(extra.QAEpochStop):
            self.fit("partial", qa_stop_after_epoch=1)
        state = torch.load(self.root / "partial" / "latest.pt", weights_only=False)
        state["readout"] = "cls_plus_global"
        extra._commit(self.root / "partial", state)
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.fit("partial", resume=True)

    def test_real_architecture_two_epoch_training_only_smoke(self):
        # Exercise actual attention + encoders, with finite gradients and exact
        # final saved-model inference, without accessing development labels.
        manifest = extra.fit_run(self.root / "real", **self.arguments)
        self.assertEqual(manifest["parameter_count"], 361794)
        self.assertTrue(manifest["initialization"]["shared_initialization_matches_fresh_control"])
        self.assertEqual(manifest["initial_shared_state_sha256"],
                         manifest["initialization"]["fresh_control_shared_state_sha256"])
        private = make_data_generator(1)
        before = extra._rng_state(private)
        model = extra.load_checkpoint(self.root / "real" / "final.pt")
        self.assertTrue(extra._rng_equal(before, extra._rng_state(private)))
        self.assertEqual(model.initialization_record["fresh_control_state_sha256"],
                         manifest["initialization"]["fresh_control_state_sha256"])
        prediction = engine.predict(model, self.partition, self.target_state, device="cpu")
        self.assertTrue(np.array_equal(prediction, np.load(self.root / "real" / "predictions.npz")["train"][-1]))


if __name__ == "__main__":
    unittest.main()
