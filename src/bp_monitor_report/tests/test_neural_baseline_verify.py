"""No-fit tests for independent CNN replay provenance and runtime guards."""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
import zlib

import numpy as np
from scipy.io import savemat
import torch

from bp_monitor_report import neural_baseline_verify as verifier
from bp_monitor_report import neural_verify as audit


class NeuralBaselineVerifyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="bp_cnn_verify_test_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_adjacent_cuff_targets_are_rebuilt_and_raw_bytes_are_pinned(self):
        data = self.root / "data"
        (data / "train").mkdir(parents=True)
        path = data / "train/0001.mat"
        savemat(path, {"sbpdbp": [[100., 60.], [120., 80.], [140., 90.]]})
        manifest = self.root / "reproducibility/track1/input_manifest.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps([{"split": "train", "path": "train/0001.mat", "sha256": audit.hash_file(path)}]))
        split = {"train_ids": ["subject_0001_1"], "validation_ids": ["subject_0001_2"]}
        with patch.object(verifier, "ROOT", self.root):
            targets, hashes, _ = verifier.raw_targets(data, split)
            np.testing.assert_array_equal(targets["subject_0001_1"], [110., 70.])
            np.testing.assert_array_equal(targets["subject_0001_2"], [130., 85.])
            self.assertEqual(hashes, {"train/0001.mat": audit.hash_file(path)})
            savemat(path, {"sbpdbp": [[100., 60.], [121., 80.], [140., 90.]]})
            with self.assertRaisesRegex(ValueError, "Raw labelled input identity changed"):
                verifier.raw_targets(data, split)

    def test_checkpoint_order_epoch_and_training_only_buffers_are_enforced(self):
        config = {"seed": 43}
        row = {"epoch": "4", "val_weighted_mae": "7.5"}
        mean, deviation = np.array([75., 115.]), np.array([9., 14.])
        checkpoint = {"epoch": 4, "config": config.copy(), "output_order": ["DBP", "SBP"],
                      "metrics": {"epoch": 4, "val_weighted_mae": 7.5},
                      "model_state_dict": {"bp_mean": torch.tensor(mean, dtype=torch.float32),
                                           "bp_std": torch.tensor(deviation, dtype=torch.float32)}}
        verifier.verify_checkpoint(checkpoint, config, row, mean, deviation, "seed43")
        changed = copy.deepcopy(checkpoint)
        changed["model_state_dict"]["bp_mean"][0] += 1
        with self.assertRaisesRegex(ValueError, "training-only"):
            verifier.verify_checkpoint(changed, config, row, mean, deviation, "seed43")
        changed = copy.deepcopy(checkpoint)
        changed["output_order"] = ["SBP", "DBP"]
        with self.assertRaisesRegex(ValueError, "target order"):
            verifier.verify_checkpoint(changed, config, row, mean, deviation, "seed43")

    def test_effective_input_view_uses_bound_preflight_and_permits_byte_checked_relocation(self):
        recorded, relocated = self.root / "verified_view", self.root / "relocated_view"
        preflight, configuration = self.root / "preflight.json", self.root / "configuration.json"
        preflight.write_text(json.dumps({"status": "passed", "data_root": str(recorded)}))
        configuration.write_text(json.dumps({"status": "frozen_before_fit", "data_root": str(recorded)}))
        complete = {"files": {path.name: audit.hash_file(path) for path in (preflight, configuration)}}
        effective, receipt = verifier.effective_data_root(self.root, complete)
        self.assertEqual(effective, recorded)
        self.assertFalse(receipt["explicit_relocation_override"])
        self.assertEqual(verifier.effective_data_root(self.root, complete, relocated)[0], relocated)
        configuration.write_text(json.dumps({"status": "frozen_before_fit", "data_root": str(relocated)}))
        with self.assertRaisesRegex(ValueError, "not completion-bound"):
            verifier.effective_data_root(self.root, complete)
        complete["files"][configuration.name] = audit.hash_file(configuration)
        with self.assertRaisesRegex(ValueError, "locations disagree"):
            verifier.effective_data_root(self.root, complete)

    def test_runtime_guards_prevent_optimization_and_gradient_steps(self):
        entrypoints = [(torch.optim.Adam, "step"), (torch.optim.AdamW, "step"),
                       (torch.optim.SGD, "step"), (torch.Tensor, "backward"), (torch.autograd, "backward")]
        for owner, name in entrypoints:
            original = getattr(owner, name)
            with self.subTest(name=name), verifier.prohibit_training():
                with self.assertRaisesRegex(RuntimeError, "fitting is forbidden"):
                    getattr(owner, name)()
            self.assertIs(getattr(owner, name), original)

    def test_snapshot_modules_preserve_globals_and_do_not_write_bytecode(self):
        source = self.root / "source"
        source.mkdir()
        (source / "Data_Loader.py").write_text("value = 41\n")
        (source / "Baseline.py").write_text("from Data_Loader import value\nvalue += 1\n")
        original = {name: sys.modules.get(name) for name in ("Baseline", "Data_Loader")}
        with verifier.snapshot_modules(source) as (model, loader):
            self.assertEqual(model.value, 42)
            self.assertEqual(loader.value, 41)
        self.assertFalse((source / "__pycache__").exists())
        for name, value in original.items():
            self.assertIs(sys.modules.get(name), value)

    def test_exact_two_fit_ledger_rejects_retraining_seed42(self):
        events = [{"event": event, "seed": seed, "epochs": 15}
                  for seed in (43, 44) for event in ("fit_started", "fit_completed")]
        (self.root / "fit_events.jsonl").write_text("\n".join(map(json.dumps, events)) + "\n")
        manifest = {"new_training_seeds": [43, 44], "reused_training_seeds": [42], "new_fit_count": 2,
                    "per_seed": {str(seed): {} for seed in (42, 43, 44)}, "fit_events": events}
        complete = {"status": "training_complete", "new_fit_count": 2, "new_training_seeds": [43, 44],
                    "reused_training_seeds": [42], "files": {"fit_events.jsonl": "covered elsewhere"}}
        with patch.object(audit, "verify_execution_amendment", return_value={"fit_starts": 3}):
            audit.verify_baseline_fit_ledger(self.root, complete, manifest)
            changed = copy.deepcopy(manifest)
            changed["fit_events"][0]["seed"] = 42
            with self.assertRaisesRegex(ValueError, "fitting event ledger"):
                audit.verify_baseline_fit_ledger(self.root, complete, changed)

    def test_small_replay_differences_warn_but_material_or_nonfinite_values_fail(self):
        warnings = []
        self.assertEqual(verifier.replay_close([1.], [1.], .002, "exact", warnings), 0)
        self.assertFalse(warnings)
        difference = verifier.replay_close([1.001], [1.], .002, "prediction", warnings)
        self.assertEqual(warnings[0]["maximum_absolute_difference_mmHg"], difference)
        self.assertEqual(warnings[0]["allowed_tolerance_mmHg"], .002)
        with self.assertRaisesRegex(ValueError, "replay differs"):
            verifier.replay_close([1.01], [1.], .002, "material", warnings)
        with self.assertRaisesRegex(ValueError, "Malformed"):
            verifier.replay_close([float("nan")], [1.], .002, "nonfinite", warnings)
        self.assertEqual(len(warnings), 1)

    def test_amendment_binds_aborted_attempt_without_counting_it_as_completed(self):
        prior, current = self.root / "aborted", self.root / "completed"
        prior.mkdir()
        current.mkdir()
        failure = prior / "failure.json"
        failure.write_text(json.dumps({"status": "failed", "error": "TypeError('Expecting matrix here')"}))
        batch = prior / "batches.csv"
        batch.write_text("phase,epoch\n" + "train,1\n" * 25)
        config, source = prior / "configuration.json", prior / "sources.json"
        config.write_text("{}")
        source.write_text("{}")
        def reference(path):
            return {"path": str(path), "sha256": audit.hash_file(path)}
        totals = {"fit_starts": 3, "completed_fits": 2, "aborted_fits": 1, "aborted_optimizer_updates": 25}
        startup = self.root / "startup"
        startup.mkdir()
        (startup / "failure.json").write_text(json.dumps({"status": "failed", "fit_events": [], "error": "zlib.error"}))
        (startup / "configuration.json").write_text("{}")
        (startup / "sources.json").write_text("{}")
        amendment = {
            "previous_attempt": {"run": str(prior), "failure": reference(failure), "configuration": reference(config),
                "batch_log": reference(batch), "source_manifest": reference(source), "fit_starts": 1,
                "completed_fits": 0, "completed_epochs": 0, "optimizer_updates": 25,
                "training_seed": 43, "retained_checkpoints": 0},
            "current_attempt": {"new_training_seeds": [43, 44], "expected_fit_starts": 2, "expected_completed_fits": 2},
            "totals_after_completion": totals,
            "decode_retry_policy": {"exception_type": "TypeError", "exact_message": "Expecting matrix here",
                "maximum_additional_reads": 2, "same_file": True, "no_record_skipping": True,
                "additional_exception_types": ["zlib.error"]},
            "startup_failures": [{"run": str(startup), "failure": reference(startup / "failure.json"),
                "configuration": reference(startup / "configuration.json"),
                "source_manifest": reference(startup / "sources.json"), "fit_starts": 0,
                "optimizer_updates": 0, "completed_fits": 0}],
            "diagnostic_evidence": {"single": reference(config), "workers": reference(source)}}
        path = current / "execution_amendment.json"
        path.write_text(json.dumps(amendment))
        complete = {"files": {"execution_amendment.json": audit.hash_file(path)}}
        manifest = {"execution_amendment": reference(path)}
        self.assertEqual(audit.verify_execution_amendment(current, complete, manifest), totals)
        batch.write_text("phase,epoch\n" + "train,1\n" * 26)
        with self.assertRaisesRegex(ValueError, "Source identity changed"):
            audit.verify_execution_amendment(current, complete, manifest)

    def test_decoder_retries_only_same_index_and_only_two_additional_reads(self):
        class Dataset:
            def __init__(self, error, fail_count):
                self.error, self.fail_count, self.seen = error, fail_count, []
            def __len__(self):
                return 10
            def __getitem__(self, index):
                self.seen.append(index)
                if len(self.seen) <= self.fail_count:
                    raise self.error
                return index, "unchanged record"
        for error in (TypeError("Expecting matrix here"), zlib.error("incorrect data check")):
            with self.subTest(error=repr(error)), redirect_stdout(io.StringIO()):
                dataset, events = Dataset(error, 2), []
                self.assertEqual(verifier.DecodeRetryDataset(dataset, events)[7], (7, "unchanged record"))
                self.assertEqual(dataset.seen, [7, 7, 7])
                self.assertEqual(events[-1]["status"], "recovered_same_read")
                dataset, events = Dataset(error, 5), []
                with self.assertRaises(type(error)):
                    verifier.DecodeRetryDataset(dataset, events)[7]
                self.assertEqual(dataset.seen, [7, 7, 7])
                self.assertEqual(events[-1]["status"], "failed_after_bounded_retries")
        dataset, events = Dataset(TypeError("unrelated programming error"), 5), []
        with self.assertRaisesRegex(TypeError, "unrelated programming"):
            verifier.DecodeRetryDataset(dataset, events)[7]
        self.assertEqual(dataset.seen, [7])
        self.assertFalse(events)

    def test_failure_never_creates_acceptance_output(self):
        run = self.root / "run"
        run.mkdir()
        marker = run / "original.txt"
        marker.write_text("preserve")
        output = self.root / "verification"
        with patch.object(verifier, "_verify", side_effect=ValueError("wrong checkpoint")):
            with self.assertRaisesRegex(ValueError, "wrong checkpoint"):
                verifier.verify(run, output)
        self.assertFalse(output.exists())
        self.assertEqual(marker.read_text(), "preserve")


if __name__ == "__main__":
    unittest.main()
