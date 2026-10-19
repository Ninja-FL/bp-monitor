"""Reference parity, frozen preprocessing, saved inference, and resume checks."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_hybrid import models
from bp_monitor_hybrid.runtime import atomic_json, load_upstream, read_json


class HybridModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Extraction is not exercised here and tests need no competition data.
        cls.loader_directory = tempfile.TemporaryDirectory()
        cls.data_root = Path(cls.loader_directory.name)
        (cls.data_root / "Data_Loader.py").write_text(
            'PPG_CHANNELS = [f"PPG_{c}_{i}" for c in ("IR", "R", "G", "B") for i in range(1, 5)]\n'
            'ACC_CHANNELS = ["Acc_x", "Acc_y", "Acc_z"]\n'
            'def load_subject_segments(*args, **kwargs):\n'
            '    raise AssertionError("Model tests must not load recordings")\n'
        )
        cls.upstream = load_upstream(cls.data_root)
        cls.schemas = models._schemas(cls.upstream)
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        cls.loader_directory.cleanup()

    def fixture(self, n=8):
        rng = np.random.default_rng(31)
        columns = list(dict.fromkeys(self.schemas["gbm"] + self.schemas["tab"] + self.schemas["acc"]))
        frame = pd.DataFrame(rng.normal(size=(n, len(columns))), columns=columns)
        frame["ID"] = [f"record_{i:03}" for i in range(n)]
        frame["pid"] = [f"{i // 2:03}" for i in range(n)]
        frame["ecg_ok"] = 1.0
        frame["sbp"] = 105 + np.arange(n) * 1.7
        frame["dbp"] = 65 + np.arange(n) * 0.7
        frame["age"] = 30 + np.arange(n)
        frame["IR_q"] = np.nan
        frame.loc[0, "G_q"] = np.nan
        templates = {name: rng.normal(size=(n, 5, channels, 120)).astype(np.float32)
                     for name, channels in (("ppg", 16), ("ecg", 5), ("acc", 3))}
        return frame, templates

    def test_saved_preprocessing_matches_reference_and_does_not_fit_prediction_rows(self):
        frame, templates = self.fixture()
        preprocessing = models._fit_preprocessing(frame, self.schemas)
        arrays = models._prepare_arrays(self.upstream, frame, templates, preprocessing)
        reference, reference_stats = self.upstream.fusion.make_arrays(frame, templates)
        for key in arrays:
            if key != "y":
                torch.testing.assert_close(arrays[key], reference[key], rtol=0, atol=0)
        np.testing.assert_array_equal(preprocessing["bp_center"], frame[["sbp", "dbp"]].mean().to_numpy(np.float32))
        age = self.schemas["tab"].index("age")
        self.assertEqual(preprocessing["stats"]["tab"]["std_plus_epsilon"][age], reference_stats["tab"][1]["age"])
        expected_y = (frame[["sbp", "dbp"]].to_numpy() - preprocessing["bp_center"]) / 12
        np.testing.assert_array_equal(arrays["y"].numpy(), expected_y.astype(np.float32))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "preprocessing.json"
            atomic_json(path, preprocessing)
            loaded = read_json(path)
            validation = frame.drop(columns=["sbp", "dbp"]).copy()
            validation["age"] = 1000
            transformed = models._prepare_arrays(self.upstream, validation, templates, loaded)
            np.testing.assert_array_equal(transformed["tab"][:, age].numpy(), np.full(len(frame), 5))
            self.assertEqual(loaded, preprocessing)
            self.assertTrue(torch.isnan(transformed["y"]).all())

    def test_one_epoch_training_and_checkpoint_predictions_match_upstream(self):
        frame, templates = self.fixture(n=68)  # Two optimizer steps including a partial batch.
        preprocessing = models._fit_preprocessing(frame, self.schemas)
        arrays = models._prepare_arrays(self.upstream, frame, templates, preprocessing)
        arguments = SimpleNamespace(modalities=models.MODALITIES, fusion="attention", lr=0.002, epochs=1)
        reference = self.upstream.fusion.fit_predict(arrays, arrays, arguments, seed=17, device="cpu")
        model, history = models._train_fusion(self.upstream, arrays, seed=17, device="cpu", epochs=1)
        prediction = models._predict_fusion(self.upstream, model, arrays, self.upstream.fusion.BP_MEAN, device="cpu")
        np.testing.assert_array_equal(prediction, reference)
        self.assertEqual(history[0]["rows_seen"], 68)
        self.assertEqual(history[0]["optimizer_steps"], 2)
        self.assertTrue(np.isfinite(history[0]["augmented_training_weighted_mae_mmhg"]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.pt"
            torch.save(model.state_dict(), path)
            loaded = self.upstream.fusion.FusionNet(arrays["tab"].shape[1], arrays["acc_sc"].shape[1])
            loaded.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            restored = models._predict_fusion(self.upstream, loaded, arrays, self.upstream.fusion.BP_MEAN, device="cpu")
            np.testing.assert_array_equal(restored, reference)

    def test_bundle_roundtrip_inference_and_resume_validation(self):
        frame, templates = self.fixture()
        identity = {"experiment": "synthetic-model-persistence"}
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "models"
            manifest = models.fit_models(frame, templates, bundle, data_root=self.data_root,
                                         stage="development", device="cpu", identity=identity)
            self.assertEqual(manifest["seeds"], {"gbm": [0], "fusion": [0, 1, 2]})
            self.assertTrue(manifest["complete"])
            self.assertEqual(len(read_json(bundle / "fusion_seed0_history.json")), 8)
            unlabeled = frame.drop(columns=["sbp", "dbp"])
            with patch.object(models, "_train_fusion", side_effect=AssertionError("Inference must never train")), \
                    patch.object(models, "_fit_preprocessing", side_effect=AssertionError("Inference must never fit preprocessing")):
                first = models.predict_models(bundle, unlabeled, templates, data_root=self.data_root, device="cpu")
                second = models.predict_models(bundle, unlabeled, templates, data_root=self.data_root, device="cpu")
            self.assertEqual(first["gbm_per_seed"].shape, (1, len(frame), 2))
            self.assertEqual(first["fusion_per_seed"].shape, (3, len(frame), 2))
            for key in first:
                np.testing.assert_array_equal(first[key], second[key])
            with patch.object(models, "_train_fusion", side_effect=AssertionError("Completed seeds must not retrain")):
                resumed = models.fit_models(frame, templates, bundle, data_root=self.data_root,
                                            stage="development", device="cpu", identity=identity, resume=True)
            self.assertEqual(resumed, manifest)
            with self.assertRaisesRegex(ValueError, "use resume"):
                models.fit_models(frame, templates, bundle, data_root=self.data_root,
                                  stage="development", device="cpu", identity=identity)
            changed = frame.copy()
            changed.loc[0, "sbp"] += 1
            with self.assertRaisesRegex(ValueError, "Resume refused"):
                models.fit_models(changed, templates, bundle, data_root=self.data_root,
                                  stage="development", device="cpu", identity=identity, resume=True)
            checkpoint = bundle / "fusion_seed0.pt"
            checkpoint.write_bytes(checkpoint.read_bytes() + b"corrupted")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                models.predict_models(bundle, unlabeled, templates, data_root=self.data_root, device="cpu")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                models.fit_models(frame, templates, bundle, data_root=self.data_root,
                                  stage="development", device="cpu", identity=identity, resume=True)

    def test_interrupted_seed_restarts_without_retraining_completed_models(self):
        frame, templates = self.fixture()
        original = models._train_fusion
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "models"
            with patch.object(models, "_train_fusion", side_effect=RuntimeError("simulated interruption")):
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    models.fit_models(frame, templates, bundle, data_root=self.data_root,
                                      stage="development", device="cpu", identity={"run": 1})
            partial = read_json(bundle / "manifest.json")
            self.assertEqual(set(partial["completed"]["gbm"]), {"0"})
            self.assertFalse(partial["completed"]["fusion"])
            self.assertFalse(partial["complete"])
            # The unit fixture uses one epoch on resumed seeds; production's
            # public fit function has no epoch override and always uses eight.
            def shortened(upstream, arrays, *, seed, device):
                return original(upstream, arrays, seed=seed, device=device, epochs=1)
            with patch.object(models, "_train_fusion", side_effect=shortened), \
                    patch("lightgbm.LGBMRegressor.fit", side_effect=AssertionError("Completed GBM must not retrain")):
                resumed = models.fit_models(frame, templates, bundle, data_root=self.data_root,
                                            stage="development", device="cpu", identity={"run": 1}, resume=True)
            self.assertTrue(resumed["complete"])


if __name__ == "__main__":
    unittest.main()
