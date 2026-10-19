"""BS3 artifact/scope checks with synthetic inputs and zero optimizer updates."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_att_fusion import beat_engine, beat_model_runs as runs, runtime
from bp_monitor_att_fusion.beat_data import PreparedBeatPartition
from bp_monitor_att_fusion.data import PreparedPartition


def partition(name="train", count=132):
    sizes = [32] * count
    if count > 4:
        sizes[2], sizes[4] = 7, 0
    context = PreparedPartition(name,
        tuple(f"{name}-{i:04d}" for i in range(count)),
        tuple(f"{name}-subject-{i // 4:04d}" for i in range(count)),
        {"fixture": torch.arange(count, dtype=torch.float32)[:, None]})
    return PreparedBeatPartition(context,
        tuple(np.full((size, 5, 120), row, dtype=np.float32) for row, size in enumerate(sizes)),
        tuple(np.arange(size, dtype=np.int64) * 500 + 100 for size in sizes),
        tuple(np.arange(size, dtype=np.float64) + 0.2 for size in sizes),
        tuple(np.arange(size, dtype=np.int64) for size in sizes),
        tuple({"row": row} for row in range(count)),
        torch.tensor([size > 0 for size in sizes], dtype=torch.bool),
        tuple({"record": rid} for rid in context.ids))


class BeatModelRunTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.prepared = self.root / "prepared"
        self.prepared.mkdir()
        runtime.atomic_json(self.prepared / "manifest.json", {"fixture": "accepted-input"})
        self.config = self.root / "configuration.yaml"
        self.config.write_text("fixture: true\n")
        self.paths = {name: self.root / name for name in ("beat_cache", "data_root", "parent_cache")}
        for value in self.paths.values():
            value.mkdir()
        self.paths["split_manifest"] = self.root / "split.json"
        runtime.atomic_json(self.paths["split_manifest"], {"fixture": "split"})
        train, validation = partition(), partition("validation", 8)
        self.backend = {"device": "cuda:0", "device_type": "cuda", "fixture": "fixed-backend"}
        self.identity = {"prepared_manifest_sha256": runtime.hash_file(self.prepared / "manifest.json"),
                         "backend": self.backend, "fixture": "source-and-input-identity"}
        self.context = {"prepared": self.prepared, "config_path": self.config,
            "paths": self.paths, "config": {"fixture": "frozen-recipe"},
            "partitions": {"train": train, "validation": validation},
            "targets_by_partition": {"train": np.arange(264, dtype=np.float64).reshape(132, 2),
                                     "validation": np.full((8, 2), -999.0)},
            "backend": self.backend, "identity": self.identity,
            "preprocessing": {"state_sha256": "frozen-preprocessing", "bp_center": [120.0, 80.0], "bp_scale": 12.0}}
        self.sources = {"fixture.py": "frozen-source"}
        source_patch = patch.object(runs, "sources", return_value=self.sources)
        source_patch.start()
        self.addCleanup(source_patch.stop)

    def acceptance(self):
        result = {"status": "passed", "milestone": "BS3", "sources": self.sources,
            "prepared_manifest_sha256": self.identity["prepared_manifest_sha256"],
            "cuda_backend": self.backend, "total_optimizer_updates": 80}
        script_hash = runtime.hash_file(ROOT / "scripts/verify_track1_att_fusion_bs3.py")
        for name, updates in (("cpu", 32), ("cuda", 48)):
            directory = self.root / ("acceptance-" + name)
            directory.mkdir(exist_ok=True)
            payload = directory / "artifact.txt"
            payload.write_text("verified fixture")
            backend = self.backend if name == "cuda" else {**self.backend, "device": "cpu", "device_type": "cpu"}
            receipt = {"status": "passed", "sources": self.sources,
                "total_optimizer_updates": updates, "training_only": True,
                "validation_or_test_rows_used": False,
                "script_sha256": script_hash, "backend": backend,
                "prepared_manifest_sha256": self.identity["prepared_manifest_sha256"],
                "identity": {**self.identity, "backend": backend},
                "files": {"artifact.txt": runtime.hash_file(payload)}}
            path = directory / "verification.json"
            runtime.atomic_json(path, receipt)
            result[name] = {"path": str(path), "sha256": runtime.hash_file(path)}
        aggregate = self.root / "acceptance.json"
        runtime.atomic_json(aggregate, result)
        return aggregate

    def mutate_receipt(self, aggregate, name, edit):
        top = runtime.read_json(aggregate)
        path = Path(top[name]["path"])
        receipt = runtime.read_json(path)
        edit(receipt)
        runtime.atomic_json(path, receipt)
        top[name]["sha256"] = runtime.hash_file(path)
        runtime.atomic_json(aggregate, top)

    def test_subset_preserves_order_and_all_associated_fields(self):
        part = self.context["partitions"]["train"]
        indices = [4, 2, 0, 12]
        selected = runs.subset(part, indices)
        self.assertEqual(selected.name, "train")
        self.assertEqual(selected.ids, tuple(part.ids[i] for i in indices))
        self.assertEqual(selected.subjects, tuple(part.subjects[i] for i in indices))
        self.assertTrue(torch.equal(selected.context.arrays["fixture"], part.context.arrays["fixture"][indices]))
        self.assertTrue(torch.equal(selected.availability, part.availability[indices]))
        for name in ("waveforms", "centers", "timestamps", "cache_indices", "normalization", "metadata"):
            for result, index in zip(getattr(selected, name), indices):
                self.assertIs(result, getattr(part, name)[index])
        for invalid in ([], [1, 1], [-1], [len(part.ids)], [True], [1.2]):
            with self.assertRaises(ValueError):
                runs.subset(part, invalid)

    def test_qa_coverage_selection_uses_training_inputs_not_target_values(self):
        train, monitor, targets, receipt = runs.qa_partitions(self.context)
        self.assertEqual((len(train.ids), len(monitor.ids)), (128, 32))
        self.assertEqual((train.name, monitor.name), ("train", "train"))
        self.assertTrue(set(monitor.ids) <= set(train.ids))
        self.assertFalse(set(train.ids) & set(self.context["partitions"]["validation"].ids))
        self.assertFalse(receipt["validation_labels_used"])
        for selected in (train, monitor):
            sizes = [len(value) for value in selected.waveforms]
            self.assertTrue(any(size >= 32 for size in sizes))
            self.assertTrue(any(0 < size < 32 for size in sizes))
            self.assertIn(0, sizes)
        changed = dict(self.context, targets_by_partition={
            "train": self.context["targets_by_partition"]["train"] * -1000,
            "validation": np.full((8, 2), np.nan),
        })
        _, _, changed_targets, changed_receipt = runs.qa_partitions(changed)
        self.assertEqual(receipt, changed_receipt)
        self.assertTrue(np.array_equal(changed_targets["train"], targets["train"] * -1000))
        self.assertTrue(np.array_equal(changed_targets["validation"], targets["validation"] * -1000))

    def test_qa_selection_refuses_missing_coverage_or_insufficient_rows(self):
        with self.assertRaisesRegex(ValueError, "full, short and unavailable"):
            runs._coverage_indices(partition(count=4), 3)
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            runs._coverage_indices(partition(count=8), 128)

    def test_input_acceptance_hash_checked_before_expensive_loading(self):
        acceptance = self.root / "bs2-acceptance.json"
        acceptance.write_text("{}")
        with patch.object(runs, "INPUT_ACCEPTANCE", acceptance), \
             patch.object(runs.beat_preparation, "load_prepared", side_effect=AssertionError("Expensive load forbidden")) as load, \
             patch.object(runs.beat_runtime, "configuration", side_effect=AssertionError("Configuration load forbidden")) as configuration:
            with self.assertRaisesRegex(ValueError, "identity changed"):
                runs.load_context(self.prepared)
        load.assert_not_called()
        configuration.assert_not_called()

    def test_bundle_identity_and_complete_status_checked_before_loading(self):
        acceptance = self.root / "bs2-acceptance.json"
        for changes in ({"status": "failed"}, {"milestone_complete": False},
                        {"production_accepted": False}, {"provenance": {"bundle_manifest_sha256": "wrong"}}):
            value = {"status": "passed", "milestone_complete": True, "production_accepted": True,
                     "provenance": {"bundle_manifest_sha256": runtime.hash_file(self.prepared / "manifest.json")}}
            value.update(changes)
            runtime.atomic_json(acceptance, value)
            with patch.object(runs, "INPUT_ACCEPTANCE", acceptance), \
                 patch.object(runs, "INPUT_ACCEPTANCE_SHA256", runtime.hash_file(acceptance)), \
                 patch.object(runs.beat_preparation, "load_prepared") as load, \
                 patch.object(runs.beat_runtime, "configuration") as configuration:
                with self.assertRaisesRegex(ValueError, "independently accepted BS2"):
                    runs.load_context(self.prepared)
            load.assert_not_called()
            configuration.assert_not_called()

    def test_completed_output_rejected_before_context_load(self):
        output = self.root / "completed"
        output.mkdir()
        runtime.atomic_json(output / "manifest.json", {"status": "complete"})
        before = runtime.hash_file(output / "manifest.json")
        with patch.object(runs, "load_context") as context, patch.object(beat_engine, "fit_run") as fit:
            with self.assertRaisesRegex(ValueError, "fresh destination"):
                runs.fit_run(output, variant="average_waveform", seed=0)
        context.assert_not_called()
        fit.assert_not_called()
        self.assertEqual(before, runtime.hash_file(output / "manifest.json"))

    def test_output_cannot_overlap_inputs_or_nest_inside_artifact(self):
        for output in (self.prepared, self.prepared / "child", self.root, self.paths["beat_cache"] / "fit"):
            with self.assertRaisesRegex(ValueError, "separate"):
                runs.guard_output(output, self.context)
        artifact = self.root / "old-artifact"
        artifact.mkdir()
        runtime.atomic_json(artifact / "manifest.json", {"status": "complete"})
        with self.assertRaisesRegex(ValueError, "nested"):
            runs.guard_output(artifact / "child", self.context)
        runs.guard_output(self.root / "new-result", self.context)

    def test_development_requires_acceptance_before_sampling_or_fitting(self):
        with patch.object(runs, "load_context", return_value=self.context), \
             patch.object(runs, "check_development_acceptance", side_effect=ValueError("required acceptance")) as gate, \
             patch.object(beat_engine, "canonical_batch_hashes") as sample, \
             patch.object(beat_engine, "fit_run") as fit:
            with self.assertRaisesRegex(ValueError, "required acceptance"):
                runs.fit_run(self.root / "fit", variant="average_waveform", seed=0, mode="development")
        gate.assert_called_once()
        sample.assert_not_called()
        fit.assert_not_called()

    def test_smoke_interface_is_training_only_and_two_epochs(self):
        canonical = ["a" * 64] * 4
        with patch.object(runs, "load_context", return_value=self.context), \
             patch.object(runs, "check_development_acceptance", side_effect=AssertionError("No development gate for smoke")), \
             patch.object(beat_engine, "canonical_batch_hashes", return_value=canonical), \
             patch.object(beat_engine, "fit_run", return_value={"status": "complete"}) as fit:
            runs.fit_run(self.root / "fit", variant="mean_beat_embeddings", seed=1)
        options = fit.call_args.kwargs
        self.assertTrue(options["qa"])
        self.assertEqual(options["epochs"], 2)
        self.assertEqual(options["train"].name, "train")
        self.assertEqual(options["validation"].name, "train")
        self.assertEqual((len(options["train"].ids), len(options["validation"].ids)), (128, 32))
        self.assertEqual(options["identity"]["context"], self.identity)
        self.assertEqual(options["identity"]["train_ids"], list(options["train"].ids))
        self.assertEqual(options["identity"]["canonical_batch_hashes_sha256"], runtime.hash_json(canonical))

    def test_development_acceptance_binds_sources_checksums_and_backend(self):
        acceptance = self.acceptance()
        self.assertEqual(runs.check_development_acceptance(acceptance, self.context)["total_optimizer_updates"], 80)
        top = runtime.read_json(acceptance)
        Path(top["cuda"]["path"]).write_text("tampered")
        with self.assertRaisesRegex(ValueError, "checksum"):
            runs.check_development_acceptance(acceptance, self.context)

    def test_acceptance_rejects_changed_underlying_artifact_or_escape(self):
        acceptance = self.acceptance()
        Path(self.root / "acceptance-cpu/artifact.txt").write_text("changed")
        with self.assertRaisesRegex(ValueError, "artifact checksum"):
            runs.check_development_acceptance(acceptance, self.context)
        acceptance = self.acceptance()
        outside = self.root / "external.txt"
        outside.write_text("external")
        self.mutate_receipt(acceptance, "cpu", lambda value: value.update(files={"../external.txt": runtime.hash_file(outside)}))
        with self.assertRaisesRegex(ValueError, "artifact checksum"):
            runs.check_development_acceptance(acceptance, self.context)

    def test_acceptance_rejects_receipts_from_wrong_inputs_or_backend_role(self):
        mutations = [
            ("cpu", lambda value: value.update(prepared_manifest_sha256="different-input")),
            ("cuda", lambda value: value.update(prepared_manifest_sha256="different-input")),
            ("cpu", lambda value: value.update(backend=self.backend)),
            ("cuda", lambda value: value.update(backend={**self.backend, "device": "cuda:1"})),
            ("cpu", lambda value: value["identity"].update(fixture="different-identity")),
        ]
        for name, mutation in mutations:
            acceptance = self.acceptance()
            self.mutate_receipt(acceptance, name, mutation)
            with self.assertRaises(ValueError):
                runs.check_development_acceptance(acceptance, self.context)

    def replay_fixture(self):
        bundle = self.root / "weights"
        bundle.mkdir()
        runtime.atomic_json(bundle / "manifest.json", {"status": "complete"})
        selected = [2, 4, 7]
        train = self.context["partitions"]["train"]
        predicted = np.array([[111.25, 71.5], [123.75, 80.5], [143.25, 82.75]], dtype=np.float32)
        np.savez(bundle / "predictions.npz", train=np.stack([predicted - 1, predicted]),
                 validation=np.stack([predicted[:1] - 1, predicted[:1]]))
        manifest = {"qa_training_only": True, "epochs": 2, "best_epoch": 1,
                    "identity": {"context": self.identity, "train_ids": [train.ids[i] for i in selected]}}
        return bundle, manifest, predicted

    def test_saved_prediction_replay_never_fits_and_keeps_record_order(self):
        bundle, manifest, predicted = self.replay_fixture()
        output = self.root / "replay"
        with patch.object(runs, "load_context", return_value=self.context), \
             patch.object(runs, "_load_fit", return_value=(object(), manifest)), \
             patch.object(beat_engine, "predict", return_value=predicted) as predict, \
             patch.object(beat_engine, "fit_run", side_effect=AssertionError("Replay must never fit")) as fit, \
             patch.object(runs.beat_preparation, "prepare", side_effect=AssertionError("Replay must never prepare")):
            receipt = runs.replay_run(bundle, output, verify=True)
        self.assertEqual(receipt["status"], "passed")
        self.assertFalse(receipt["training_performed"])
        self.assertFalse(receipt["preprocessing_fitted"])
        self.assertEqual(receipt["rows"], 3)
        self.assertEqual(list(predict.call_args.args[1].ids), manifest["identity"]["train_ids"])
        self.assertTrue(np.array_equal(np.load(output / "predictions.npy"), predicted))
        csv_ids = [line.split(",")[0] for line in (output / "predictions.csv").read_text().splitlines()[1:]]
        self.assertEqual(csv_ids, manifest["identity"]["train_ids"])
        fit.assert_not_called()

    def test_qa_checkpoint_refuses_heldout_validation_prediction(self):
        bundle, manifest, _ = self.replay_fixture()
        with patch.object(runs, "load_context", return_value=self.context), \
             patch.object(runs, "_load_fit", return_value=(object(), manifest)), \
             patch.object(beat_engine, "predict") as predict:
            with self.assertRaisesRegex(ValueError, "held-out validation"):
                runs.replay_run(bundle, self.root / "replay", partition="validation")
        predict.assert_not_called()
        self.assertFalse((self.root / "replay").exists())

    def test_checkpoint_loading_checks_provenance_then_uses_verified_loader(self):
        bundle = self.root / "weights"
        manifest = {"identity": {"context": self.identity}, "target_state": self.context["preprocessing"]}
        sentinel = object()
        with patch.object(beat_engine, "verify_run", return_value=manifest), \
             patch.object(beat_engine, "load_checkpoint", return_value=sentinel) as load:
            model, actual = runs._load_fit(bundle, self.context, "best")
            self.assertIs(model, sentinel)
            self.assertIs(actual, manifest)
            load.assert_called_once_with(bundle / "best.pt", device=self.backend["device"])
        for change in ({"identity": {"context": {"different": "input"}}},
                       {"target_state": {"different": "preprocessing"}}):
            modified = dict(manifest, **change)
            with patch.object(beat_engine, "verify_run", return_value=modified), \
                 patch.object(beat_engine, "load_checkpoint") as load:
                with self.assertRaises(ValueError):
                    runs._load_fit(bundle, self.context)
            load.assert_not_called()

    def test_prediction_replay_mismatch_does_not_publish_output(self):
        bundle, manifest, predicted = self.replay_fixture()
        with patch.object(runs, "load_context", return_value=self.context), \
             patch.object(runs, "_load_fit", return_value=(object(), manifest)), \
             patch.object(beat_engine, "predict", return_value=predicted + 0.125):
            with self.assertRaisesRegex(ValueError, "predictions differ"):
                runs.replay_run(bundle, self.root / "replay")
        self.assertFalse((self.root / "replay").exists())


if __name__ == "__main__":
    unittest.main()
