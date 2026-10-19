"""Operational boundary tests for the separate M4 extra orchestration."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from bp_monitor_att_fusion import exploration as subject
from bp_monitor_att_fusion.runtime import atomic_json, hash_file


class ExplorationBoundaryTests(unittest.TestCase):
    def test_separate_frozen_grid_and_checkpoint_policy(self):
        config = subject.load_configuration()
        self.assertEqual(config["development_fits"], 18)
        self.assertEqual(config["updates_per_fit"] * 18, 26496)
        self.assertEqual(config["max_learning_rates"], [0.002, 0.004, 0.008])
        self.assertFalse(config["checkpoint"]["keep_all_epoch_model_files"])
        self.assertEqual(config["checkpoint"]["tie"], "earliest_epoch")

    def test_changed_configuration_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.yaml"
            path.write_text(subject.DEFAULT_EXTRA_CONFIG.read_text().replace("epochs: 32", "epochs: 64"))
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                subject.load_configuration(path)

    def test_identical_configuration_can_be_relocated(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.yaml"
            path.write_bytes(subject.DEFAULT_EXTRA_CONFIG.read_bytes())
            self.assertEqual(subject.load_configuration(path), subject.load_configuration())

    def test_completed_output_refused_before_loading_gpu_or_data(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "completed"
            output.mkdir()
            (output / "manifest.json").write_text("{}")
            with mock.patch.object(subject, "load_context", side_effect=AssertionError("Must not load")):
                with self.assertRaisesRegex(ValueError, "exists"):
                    subject.run_study(output)

    def _bundle(self, root):
        (root / "metrics.json").write_text('{"value": 1}\n')
        value = subject.study._sealed({"kind": subject.KIND, "status": "complete",
            "identity": {"source": "pinned"}, "fits": {},
            "files": {"metrics.json": hash_file(root / "metrics.json")}})
        atomic_json(root / "manifest.json", value)
        return value

    def test_completed_manifest_checks_identity_and_artifact_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original = self._bundle(root)
            self.assertEqual(subject.read_study_manifest(root, {"source": "pinned"}), original)
            with self.assertRaisesRegex(ValueError, "identity changed"):
                subject.read_study_manifest(root, {"source": "changed"})
            (root / "metrics.json").write_text('{"value": 2}\n')
            with self.assertRaisesRegex(ValueError, "checksums differ"):
                subject.read_study_manifest(root)

    def test_completed_manifest_rejects_added_artifact(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self._bundle(root)
            (root / "extra.txt").write_text("unexpected")
            with self.assertRaisesRegex(ValueError, "inventory"):
                subject.read_study_manifest(root)

    def test_completed_manifest_rejects_unsealed_change(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            value = self._bundle(root)
            value["status"] = "interrupted"
            (root / "manifest.json").write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "checksum"):
                subject.read_study_manifest(root)


if __name__ == "__main__":
    unittest.main()
