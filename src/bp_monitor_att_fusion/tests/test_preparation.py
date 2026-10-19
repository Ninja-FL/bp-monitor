"""Bundle lifecycle and provenance guards, without participant-data access."""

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

from bp_monitor_att_fusion import preparation, runtime


class FrozenConfigurationTests(unittest.TestCase):
    def test_exact_copied_configuration_accepts_relocated_input_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            copied = root / "copied.yaml"
            shutil.copyfile(runtime.DEFAULT_CONFIG, copied)
            config, paths = runtime.configuration(
                copied, data_root=root / "moved-data", cache_dir=root / "moved-cache",
                split_path=root / "moved-split.json",
            )
            original, _ = runtime.configuration()
            self.assertEqual(config, original)
            self.assertEqual(paths, {
                "data_root": root / "moved-data", "parent_cache": root / "moved-cache",
                "split_manifest": root / "moved-split.json",
            })
            copied.write_text(copied.read_text() + "\n# changed recipe identity\n")
            with self.assertRaisesRegex(ValueError, "Configuration differs"):
                runtime.configuration(copied)

    def test_changed_protocol_document_identity_is_rejected(self):
        with patch.object(runtime, "PROTOCOL_SHA256", "wrong"):
            with self.assertRaisesRegex(ValueError, "protocol document changed"):
                runtime.configuration()

    def test_numerical_environment_is_checked_against_accepted_evidence(self):
        evidence = runtime.read_json(runtime.ROOT / "docs/methods/att_fusion/m1_input_audit_accepted.json")
        expected = evidence["provenance"]["environment"]
        with patch.object(runtime, "environment", return_value=copy.deepcopy(expected)):
            self.assertEqual(runtime.checked_environment(), expected)
        for field in ("python", "packages"):
            altered = copy.deepcopy(expected)
            if field == "packages":
                key = next(iter(altered[field]))
                altered[field][key] = "changed-version"
            else:
                altered[field] = "changed-version"
            with self.subTest(field=field), patch.object(runtime, "environment", return_value=altered):
                with self.assertRaisesRegex(ValueError, "Numerical environment differs"):
                    runtime.checked_environment()
        with patch.object(runtime, "M1_EVIDENCE_SHA256", "wrong"):
            with self.assertRaisesRegex(ValueError, "environment evidence changed"):
                runtime.checked_environment()

    def test_relocated_physical_paths_do_not_change_scientific_identity(self):
        inputs = SimpleNamespace(identity={"input": "same-content"})
        env = {"python": "fixed", "packages": {"numerical": "fixed"}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(preparation, "checked_environment", return_value=env), \
                 patch.object(preparation, "load_verified_inputs", return_value=inputs) as load:
                first = preparation._context(runtime.DEFAULT_CONFIG,
                    data_root=root / "a", cache_dir=root / "b", split_path=root / "c.json")
                second = preparation._context(runtime.DEFAULT_CONFIG,
                    data_root=root / "d", cache_dir=root / "e", split_path=root / "f.json")
                self.assertNotEqual(first[1], second[1])
                self.assertEqual(first[4], second[4])
                self.assertEqual(load.call_args.kwargs["data_root"], root / "d")
                self.assertEqual(load.call_args.kwargs["cache_dir"], root / "e")
                self.assertEqual(load.call_args.kwargs["split_path"], root / "f.json")


class PreparedBundleTests(unittest.TestCase):
    """Mock scientific work only; exercise actual persistence and rejection code."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bundle = self.root / "prepared"
        self.paths = {"data_root": self.root / "inputs", "parent_cache": self.root / "cache",
                      "split_manifest": self.root / "split.json"}
        self.paths["data_root"].mkdir()
        self.paths["parent_cache"].mkdir()
        runtime.atomic_json(self.paths["split_manifest"], {
            "train_ids": ["a", "b"], "train_subjects": ["1"],
            "validation_ids": ["c"], "validation_subjects": ["2"],
        })
        self.inputs = SimpleNamespace(identity={
            "split_manifest_sha256": runtime.hash_file(self.paths["split_manifest"]),
            "parent_cache_fingerprint": "synthetic-verified-cache",
        })
        self.env = {"python": "fixture-python", "packages": {"numeric": "fixture-version"}}
        self.identity = preparation._identity(self.inputs, self.env)
        self.context = ({"frozen": "fixture-config"}, self.paths, self.env, self.inputs, self.identity)
        self.state = {"state_sha256": "fixture-state", "statistics": [1, 2]}
        self.record = {"status": "passed", "training_performed": False, "fixture": "exact replay"}
        self.partitions = {"train": "fixture-train", "validation": "fixture-validation"}
        self.context_mock = self.patch("_context", return_value=self.context)
        self.fit_mock = self.patch("fit_preprocessing", return_value=self.state)
        self.verify_mock = self.patch("_verification", return_value=(self.record, self.partitions))
        self.patch("installed_packages", return_value={"fixture": "version"})

    def patch(self, name, **kwargs):
        patcher = patch.object(preparation, name, **kwargs)
        mocked = patcher.start()
        self.addCleanup(patcher.stop)
        return mocked

    def create_bundle(self):
        manifest = preparation.prepare(self.bundle)
        self.assertEqual(manifest["status"], "complete")
        self.fit_mock.assert_called_once_with(self.inputs)
        self.assertEqual(set(manifest["files"]), preparation.BUNDLE_FILES)
        return manifest

    def fingerprint(self):
        return {str(path.relative_to(self.bundle)): runtime.hash_file(path)
                for path in self.bundle.rglob("*") if path.is_file()}

    def rewrite_manifest(self, edit, *, resign):
        path = self.bundle / "manifest.json"
        manifest = runtime.read_json(path)
        edit(manifest)
        if resign:
            payload = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
            manifest["manifest_sha256"] = runtime.hash_json(payload)
        runtime.atomic_json(path, manifest)

    def test_complete_bundle_refuses_overwrite_and_resume_never_refits(self):
        expected = self.create_bundle()
        before = self.fingerprint()
        self.context_mock.reset_mock()
        with self.assertRaisesRegex(ValueError, "output exists"):
            preparation.prepare(self.bundle)
        self.context_mock.assert_not_called()
        self.fit_mock.reset_mock()
        self.fit_mock.side_effect = AssertionError("Resume must not refit")
        actual = preparation.prepare(self.bundle, resume=True)
        self.assertEqual(expected, actual)
        self.fit_mock.assert_not_called()
        self.assertEqual(before, self.fingerprint())

    def test_load_and_separate_verification_replay_without_refitting(self):
        self.create_bundle()
        before = self.fingerprint()
        self.fit_mock.reset_mock()
        self.fit_mock.side_effect = AssertionError("Loading must not refit")
        _, state, partitions, record = preparation.load_prepared(self.bundle)
        self.assertEqual(state, self.state)
        self.assertEqual(partitions, self.partitions)
        self.assertEqual(record, self.record)
        output = self.root / "verification"
        receipt = preparation.verify(self.bundle, output)
        self.assertTrue(receipt["replay_exact"])
        self.assertFalse(receipt["training_performed"])
        self.assertEqual(receipt["bundle_manifest_sha256"], runtime.hash_file(self.bundle / "manifest.json"))
        self.assertEqual(runtime.read_json(output / "verification.json"), receipt)
        self.fit_mock.assert_not_called()
        self.assertEqual(before, self.fingerprint())
        with self.assertRaisesRegex(ValueError, "already exists"):
            preparation.verify(self.bundle, output)
        with self.assertRaises(ValueError):
            preparation.verify(self.bundle, self.bundle)
        with self.assertRaisesRegex(ValueError, "separate"):
            preparation.verify(self.bundle, self.bundle / "nested-receipt")
        self.assertEqual(before, self.fingerprint())

    def test_source_environment_and_input_identity_changes_reject_resume(self):
        self.create_bundle()
        self.fit_mock.reset_mock()
        for key in ("adapter_sources", "parent_sources", "numerical_environment", "inputs", "config_sha256"):
            different = copy.deepcopy(self.identity)
            different[key] = {"changed": "identity"}
            self.context_mock.return_value = (*self.context[:4], different)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "incompatible"):
                preparation.prepare(self.bundle, resume=True)
        self.fit_mock.assert_not_called()

    def test_bundle_manifest_checksum_and_status_are_enforced(self):
        self.create_bundle()
        original = (self.bundle / "manifest.json").read_bytes()
        self.rewrite_manifest(lambda manifest: manifest.update(created_utc="tampered"), resign=False)
        with self.assertRaisesRegex(ValueError, "manifest checksum"):
            preparation.load_prepared(self.bundle)
        (self.bundle / "manifest.json").write_bytes(original)
        self.rewrite_manifest(lambda manifest: manifest.update(status="incomplete"), resign=True)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            preparation.prepare(self.bundle, resume=True)

    def test_corrupt_missing_and_unexpected_artifacts_are_rejected(self):
        self.create_bundle()
        artifact = self.bundle / "preprocessing.json"
        original = artifact.read_bytes()
        artifact.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            preparation.load_prepared(self.bundle)
        artifact.unlink()
        with self.assertRaisesRegex(ValueError, "inventory differs"):
            preparation.load_prepared(self.bundle)
        artifact.write_bytes(original)
        (self.bundle / "unexpected.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "inventory differs"):
            preparation.prepare(self.bundle, resume=True)

    def test_artifact_symlink_cannot_escape_the_bundle(self):
        self.create_bundle()
        artifact = self.bundle / "preprocessing.json"
        external = self.root / "external.json"
        external.write_bytes(artifact.read_bytes())
        artifact.unlink()
        artifact.symlink_to(external)
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            preparation.load_prepared(self.bundle)

    def test_changed_replay_result_rejects_resume_and_load(self):
        self.create_bundle()
        before = self.fingerprint()
        self.fit_mock.reset_mock()
        self.verify_mock.return_value = ({**self.record, "changed": True}, self.partitions)
        with self.assertRaisesRegex(ValueError, "replay"):
            preparation.prepare(self.bundle, resume=True)
        with self.assertRaisesRegex(ValueError, "replay"):
            preparation.load_prepared(self.bundle)
        self.fit_mock.assert_not_called()
        self.assertEqual(before, self.fingerprint())

    def test_interrupted_stage_cannot_be_resumed_or_overwritten(self):
        self.bundle.mkdir()
        runtime.atomic_json(self.bundle / "preprocessing.json", self.state)
        with self.assertRaises(ValueError):
            preparation.prepare(self.bundle)
        with self.assertRaisesRegex(ValueError, "[Ii]ncomplete"):
            preparation.prepare(self.bundle, resume=True)
        self.fit_mock.assert_not_called()

    def test_preparation_cannot_write_inside_input_directories(self):
        for path in (self.paths["data_root"], self.paths["parent_cache"] / "new-output"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "immutable input"):
                preparation.prepare(path)
        self.fit_mock.assert_not_called()

    def test_verification_cannot_write_inside_input_directories(self):
        self.create_bundle()
        before = self.fingerprint()
        for path in (self.paths["data_root"], self.paths["parent_cache"] / "new-output"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "immutable input"):
                preparation.verify(self.bundle, path,
                    data_root=self.paths["data_root"], cache_dir=self.paths["parent_cache"],
                    split_path=self.paths["split_manifest"])
        self.assertEqual(before, self.fingerprint())

    def test_relocated_matching_inputs_replay_without_rewriting_saved_locations(self):
        self.create_bundle()
        before = self.fingerprint()
        moved = {"data_root": self.root / "moved-inputs", "parent_cache": self.root / "moved-cache",
                 "split_manifest": self.root / "moved-split.json"}
        moved["data_root"].mkdir()
        moved["parent_cache"].mkdir()
        shutil.copyfile(self.paths["split_manifest"], moved["split_manifest"])
        self.context_mock.return_value = (self.context[0], moved, *self.context[2:])
        self.fit_mock.reset_mock()
        preparation.prepare(self.bundle, resume=True,
            data_root=moved["data_root"], cache_dir=moved["parent_cache"], split_path=moved["split_manifest"])
        self.fit_mock.assert_not_called()
        self.assertEqual(before, self.fingerprint())

    def test_failed_verification_does_not_publish_a_completed_manifest(self):
        self.verify_mock.side_effect = RuntimeError("interrupted scientific verification")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            preparation.prepare(self.bundle)
        self.assertTrue((self.bundle / "preprocessing.json").is_file())
        self.assertFalse((self.bundle / "manifest.json").exists())
        self.fit_mock.reset_mock()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            preparation.prepare(self.bundle, resume=True)
        self.fit_mock.assert_not_called()

    def test_output_lock_rejects_a_second_writer(self):
        with runtime.output_lock(self.bundle):
            with self.assertRaisesRegex(ValueError, "Another process"):
                with runtime.output_lock(self.bundle):
                    self.fail("second writer acquired an already held lock")


if __name__ == "__main__":
    unittest.main()
