"""BS2 prepared-state lifecycle tests, using synthetic immutable input fixtures."""
from __future__ import annotations

import copy
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_att_fusion import beat_preparation as preparation
from bp_monitor_att_fusion import beat_runtime as runtime


class BeatConfigurationTests(unittest.TestCase):
    def test_copied_frozen_recipe_permits_relocated_inputs_but_changed_recipe_stops(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            copied = root / "same.yaml"
            shutil.copyfile(runtime.DEFAULT_CONFIG, copied)
            config, paths = runtime.configuration(copied, data_root=root / "raw",
                parent_cache=root / "parent", split_path=root / "split.json")
            self.assertEqual(config["sampling"]["max_beats"], 32)
            self.assertEqual(paths["data_root"], root / "raw")
            self.assertEqual(paths["parent_cache"], root / "parent")
            self.assertEqual(paths["split_manifest"], root / "split.json")
            copied.write_text(copied.read_text() + "\n# different recipe identity\n")
            with self.assertRaisesRegex(ValueError, "Configuration differs"):
                runtime.configuration(copied)


class BeatPreparationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bundle = self.root / "prepared"
        self.beat_cache = self.root / "beats"
        self.beat_cache.mkdir()
        self.paths = {"data_root": self.root / "raw", "parent_cache": self.root / "parent",
                      "split_manifest": self.root / "frozen.json"}
        self.paths["data_root"].mkdir()
        self.paths["parent_cache"].mkdir()
        self.split = {"train_ids": ["a", "b"], "train_subjects": ["1"],
                      "validation_ids": ["c"], "validation_subjects": ["2"]}
        runtime.atomic_json(self.paths["split_manifest"], self.split)
        self.inputs = SimpleNamespace(identity={"fixture": "verified frozen parent"})
        self.records = {"a": "fixture-a", "b": "fixture-b", "c": "fixture-c"}
        self.identity = {"fixture": "same content", "inputs": self.inputs.identity,
                         "kind": preparation.KIND, "diagnostic_only": False}
        self.load_result = ({"recipe": "fixed"}, self.paths, self.inputs, self.records, self.identity)
        self.state = {"state_sha256": "fixture-saved-state", "training_rows": 2,
                      "bp_center": [125.5, 75.25], "bp_scale": 12.0,
                      "stats": {"mean": [1.25, None], "std_plus_epsilon": [0.125, None]}}
        self.parts = {"train": "prepared train", "validation": "prepared validation"}
        self.verification = {"status": "passed", "training_performed": False,
                             "test_prepared": False, "exact_sampling_replay": True}
        self.normalization = {"train": {"a": {"pool_beats": 73}, "b": {"pool_beats": 20}},
                              "validation": {"c": {"pool_beats": 64}}}
        self.loader = self.patch("_load_inputs", return_value=self.load_result)
        self.fit = self.patch("fit_preprocessing", return_value=self.state)
        self.transform = self.patch("_partitions", return_value=self.parts)
        self.check = self.patch("_verification", return_value=self.verification)
        self.norm = self.patch("_normalization_record", return_value=self.normalization)
        self.patch("installed_packages", return_value={"fixture": "unchanged"})

    def patch(self, name, **kwargs):
        patcher = patch.object(preparation, name, **kwargs)
        result = patcher.start()
        self.addCleanup(patcher.stop)
        return result

    def create(self, *, diagnostic_only=False):
        self.identity["diagnostic_only"] = diagnostic_only
        return preparation.prepare(self.bundle, beat_cache=self.beat_cache, diagnostic_only=diagnostic_only)

    def fingerprints(self):
        return {str(path.relative_to(self.bundle)): runtime.hash_file(path)
                for path in self.bundle.rglob("*") if path.is_file()}

    def rewrite_manifest(self, **changes):
        payload = runtime.read_json(self.bundle / "manifest.json")
        payload.update(changes)
        payload.pop("manifest_sha256")
        payload["manifest_sha256"] = runtime.hash_json(payload)
        runtime.atomic_json(self.bundle / "manifest.json", payload)

    def reseal(self):
        payload = runtime.read_json(self.bundle / "manifest.json")
        payload.pop("manifest_sha256")
        files = payload.pop("files")
        runtime.seal_manifest(self.bundle, payload, files)

    def test_fits_context_once_and_persists_exact_state_normalization_and_assignments(self):
        manifest = self.create()
        self.assertEqual(manifest["status"], "complete")
        self.assertTrue(manifest["production_accepted"])
        self.fit.assert_called_once_with(self.inputs)
        self.transform.assert_called_once_with(self.inputs, self.records, self.state)
        self.assertEqual(runtime.read_json(self.bundle / "preprocessing.json"), self.state)
        self.assertEqual(runtime.read_json(self.bundle / "normalization.json"), self.normalization)
        self.assertEqual(runtime.read_json(self.bundle / "split.json"), self.split)
        self.assertEqual(set(manifest["files"]), {"preprocessing.json", "verification.json",
            "normalization.json", "split.json", "locations.json", "config.json", "environment.json"})
        self.assertFalse(manifest["training_performed"])

    def test_complete_bundle_refuses_overwrite_and_resume_replays_without_refitting(self):
        expected = self.create()
        before = self.fingerprints()
        self.loader.reset_mock()
        with self.assertRaisesRegex(ValueError, "output exists"):
            preparation.prepare(self.bundle, beat_cache=self.beat_cache)
        self.loader.assert_not_called()
        self.fit.reset_mock()
        self.fit.side_effect = AssertionError("Must not refit on resume")
        actual = preparation.prepare(self.bundle, beat_cache=self.beat_cache, resume=True)
        self.assertEqual(actual, expected)
        self.fit.assert_not_called()
        self.assertEqual(before, self.fingerprints())

    def test_load_uses_saved_training_state_and_separate_verification_is_read_only(self):
        self.create()
        before = self.fingerprints()
        self.fit.reset_mock()
        self.fit.side_effect = AssertionError("Must not refit for replay")
        self.transform.reset_mock()
        _, state, partitions, verification = preparation.load_prepared(self.bundle)
        self.assertEqual(state, self.state)
        self.assertEqual(partitions, self.parts)
        self.assertEqual(verification, self.verification)
        self.transform.assert_called_once_with(self.inputs, self.records, self.state)
        output = self.root / "verify"
        receipt = preparation.verify(self.bundle, output)
        self.assertTrue(receipt["replay_exact"])
        self.assertEqual(receipt["bundle_manifest_sha256"], runtime.hash_file(self.bundle / "manifest.json"))
        self.assertEqual(runtime.read_json(output / "verification.json"), receipt)
        self.fit.assert_not_called()
        self.assertEqual(before, self.fingerprints())
        with self.assertRaisesRegex(ValueError, "output exists"):
            preparation.verify(self.bundle, output)

    def test_relocated_input_paths_preserve_identity_and_are_forwarded_explicitly(self):
        self.create()
        moved_split = self.root / "moved-split.json"
        shutil.copyfile(self.paths["split_manifest"], moved_split)
        moved_raw, moved_parent, moved_beats = (self.root / name for name in ("moved-raw", "moved-parent", "moved-beats"))
        preparation.load_prepared(self.bundle, beat_cache=moved_beats, data_root=moved_raw,
                                  parent_cache=moved_parent, split_path=moved_split)
        self.assertEqual(self.loader.call_args.args[0], moved_beats)
        self.assertEqual(self.loader.call_args.args[2:5], (moved_raw, moved_parent, moved_split))

    def test_changed_scientific_identity_rejects_replay_before_transform(self):
        self.create()
        self.transform.reset_mock()
        changed = dict(self.identity, fixture="new source/cache/environment")
        self.loader.return_value = (*self.load_result[:4], changed)
        with self.assertRaisesRegex(ValueError, "provenance differs"):
            preparation.load_prepared(self.bundle)
        self.transform.assert_not_called()

    def test_corrupt_missing_extra_and_incomplete_bundle_artifacts_stop(self):
        self.create()
        state_path = self.bundle / "preprocessing.json"
        original = state_path.read_bytes()
        state_path.write_text("{}")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            preparation.load_prepared(self.bundle)
        state_path.write_bytes(original)
        state_path.unlink()
        with self.assertRaisesRegex(ValueError, "file inventory"):
            preparation.load_prepared(self.bundle)
        state_path.write_bytes(original)
        extra = self.bundle / "extra.json"
        extra.write_text("{}")
        with self.assertRaisesRegex(ValueError, "file inventory"):
            preparation.load_prepared(self.bundle)
        extra.unlink()
        self.rewrite_manifest(status="incomplete")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            preparation.load_prepared(self.bundle)

    def test_partial_output_cannot_be_resumed_or_silently_refitted(self):
        self.bundle.mkdir()
        runtime.atomic_json(self.bundle / "preprocessing.json", self.state)
        self.fit.side_effect = AssertionError("Never refit incomplete stage")
        with self.assertRaises(FileNotFoundError):
            preparation.prepare(self.bundle, beat_cache=self.beat_cache, resume=True)
        self.fit.assert_not_called()

    def test_exact_sampling_and_normalization_replay_are_required(self):
        self.create()
        self.check.return_value = dict(self.verification, exact_sampling_replay=False)
        with self.assertRaisesRegex(ValueError, "input replay differs"):
            preparation.load_prepared(self.bundle)
        self.check.return_value = self.verification
        self.norm.return_value = {"train": {"a": {"pool_beats": 72}}}
        with self.assertRaisesRegex(ValueError, "normalization replay differs"):
            preparation.load_prepared(self.bundle)

    def test_frozen_assignment_tamper_stops_even_with_updated_file_checksum(self):
        self.create()
        changed = copy.deepcopy(self.split)
        changed["train_ids"].reverse()
        runtime.atomic_json(self.bundle / "split.json", changed)
        self.reseal()
        with self.assertRaisesRegex(ValueError, "assignments differ"):
            preparation.load_prepared(self.bundle)

    def test_outputs_cannot_alias_or_contain_immutable_inputs(self):
        for output in (self.paths["data_root"] / "nested", self.beat_cache / "nested", self.root):
            with self.subTest(output=output), self.assertRaises(ValueError):
                preparation.prepare(output, beat_cache=self.beat_cache)
        self.fit.assert_not_called()
        self.create()
        with self.assertRaisesRegex(ValueError, "separate"):
            preparation.verify(self.bundle, self.bundle / "nested")
        with self.assertRaisesRegex(ValueError, "separate"):
            preparation.verify(self.bundle, self.paths["data_root"] / "nested")

    def test_diagnostic_bundle_is_explicitly_quarantined_from_production_loading(self):
        manifest = self.create(diagnostic_only=True)
        self.assertFalse(manifest["production_accepted"])
        with self.assertRaisesRegex(ValueError, "Diagnostic prepared inputs"):
            preparation.load_prepared(self.bundle)
        with self.assertRaisesRegex(ValueError, "Diagnostic prepared inputs"):
            preparation.prepare(self.bundle, beat_cache=self.beat_cache, resume=True)
        actual, _, _, _ = preparation.load_prepared(self.bundle, diagnostic_only=True)
        self.assertEqual(actual, manifest)
        receipt = preparation.verify(self.bundle, self.root / "diagnostic-verify", diagnostic_only=True)
        self.assertEqual(receipt["status"], "input_checks_passed_acceptance_open")
        self.assertFalse(receipt["production_accepted"])


if __name__ == "__main__":
    unittest.main()
