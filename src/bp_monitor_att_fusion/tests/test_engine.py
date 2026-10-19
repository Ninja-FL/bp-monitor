"""Optimization mathematics, data randomness, and five-view prediction checks."""

from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_att_fusion.data import PreparedPartition
from bp_monitor_att_fusion import engine


def configuration():
    return yaml.safe_load((ROOT / "configs/methods/att_fusion/temporal_patch_v1.yaml").read_text())


def fixture(n=70, name="train"):
    generator = torch.Generator().manual_seed(808)
    arrays = {
        "ppg": torch.randn(n, 5, 16, 120, generator=generator),
        "ecg": torch.randn(n, 5, 5, 120, generator=generator),
        "acc": torch.randn(n, 5, 3, 120, generator=generator),
        "tab": torch.randn(n, 309, generator=generator),
        "acc_sc": torch.randn(n, 7, generator=generator),
        "ecg_ok": (torch.arange(n) % 3 != 0).float()[:, None],
        "y": torch.randn(n, 2, generator=generator),
    }
    return PreparedPartition(name, tuple(f"record{i}" for i in range(n)),
                             tuple(f"subject{i // 2}" for i in range(n)), arrays)


class TinyModel(torch.nn.Module):
    """Different model RNG consumption must never change prepared batches."""

    def __init__(self, variant="matched_global_v1"):
        super().__init__()
        self.variant = variant
        self.head = torch.nn.Linear(2, 2)
        self.dropout = torch.nn.Dropout(0.2)

    def forward(self, batch):
        if self.variant == "temporal_patch_v1" and self.training:
            torch.rand(71, device=batch["tab"].device)
        return self.head(self.dropout(batch["tab"][:, :2]))


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = engine.configure_backend("cpu")

    def test_backend_installs_frozen_deterministic_policy(self):
        result = engine.configure_backend("cpu")
        self.assertEqual(result["device"], "cpu")
        self.assertEqual(result["cpu_threads"], 4)
        self.assertEqual(result["cublas_workspace_config"], ":4096:8")
        self.assertTrue(result["deterministic_algorithms"])
        self.assertTrue(result["cudnn_deterministic"])
        self.assertFalse(result["cudnn_benchmark"])
        self.assertFalse(result["matmul_tf32"])
        self.assertFalse(result["cudnn_tf32"])
        self.assertEqual(torch.get_default_dtype(), torch.float32)

    def test_backend_rejects_unsupported_devices_and_late_cuda_configuration(self):
        for device in ("mps", "cpu:1", "not-a-device", None):
            with self.subTest(device=device), self.assertRaises(ValueError):
                engine.configure_backend(device)
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "unavailable"):
                engine.configure_backend("cuda")
        with patch.object(torch.cuda, "is_initialized", return_value=True), patch.dict(
            engine.os.environ, {"CUBLAS_WORKSPACE_CONFIG": ":16:8"}
        ):
            with self.assertRaisesRegex(RuntimeError, "initialized"):
                engine.configure_backend("cpu")

    def test_model_seeds_replay_numpy_and_torch_without_touching_private_generator(self):
        private = torch.Generator().manual_seed(10001)
        before = private.get_state().clone()
        engine.seed_everything(2)
        first = (np.random.rand(6), torch.rand(7))
        engine.seed_everything(2)
        self.assertTrue(np.array_equal(first[0], np.random.rand(6)))
        self.assertTrue(torch.equal(first[1], torch.rand(7)))
        self.assertTrue(torch.equal(before, private.get_state()))
        for seed in (-1, True, 2.0, 2 ** 32):
            with self.assertRaises(ValueError):
                engine.seed_everything(seed)

    def test_weighted_loss_uses_recording_mean_and_preserves_target_order(self):
        prediction = torch.tensor([[1., 8.], [-3., 2.]], requires_grad=True)
        target = torch.tensor([[0., 3.], [-1., 1.]])
        # ((0.6*1 + 0.4*5) + (0.6*2 + 0.4*1)) / 2 = 2.1.
        loss = engine.weighted_loss(prediction, target)
        self.assertAlmostEqual(float(loss.detach()), 2.1, places=6)
        loss.backward()
        torch.testing.assert_close(prediction.grad, torch.tensor([[0.3, 0.2], [-0.3, 0.2]]), rtol=0, atol=0)
        for invalid in (torch.zeros(2, 3), torch.full((2, 2), float("nan")), torch.zeros(2, 2, dtype=torch.float64)):
            with self.assertRaises(ValueError):
                engine.weighted_loss(invalid, target)

    def test_optimizer_and_first_learning_rate_follow_cosine_mathematics(self):
        model = TinyModel()
        optimizer, scheduler = engine.build_optimizer(model, configuration())
        group = optimizer.param_groups[0]
        self.assertEqual(group["weight_decay"], 0.05)
        self.assertEqual(group["eps"], 1e-8)
        self.assertFalse(group["amsgrad"])
        self.assertEqual(group["betas"], (0.95, 0.999))
        self.assertEqual(scheduler.total_steps, 368)
        initial = 0.002 / 25.0
        self.assertAlmostEqual(group["lr"], initial, places=15)
        optimizer.step()
        scheduler.step()
        first_expected = initial + (0.002 - initial) * (1 - math.cos(math.pi / (0.15 * 368 - 1))) / 2
        self.assertAlmostEqual(group["lr"], first_expected, places=15)
        used = [initial]
        for _ in range(367):
            used.append(group["lr"])
            optimizer.step()
            scheduler.step()
        self.assertEqual(scheduler.last_epoch, 368)
        self.assertAlmostEqual(used[-1], initial / 10000, places=15)
        self.assertGreater(max(used), 0.00199)
        self.assertEqual(len(used), 368)

    def test_recipe_changes_are_rejected(self):
        for path, value in (("learning_rate", 0.001), ("epochs", 1), ("target_weights", [0.5, 0.5])):
            config = configuration()
            config["training"][path] = value
            with self.assertRaisesRegex(ValueError, "frozen"):
                engine.build_optimizer(TinyModel(), config)
        config = configuration()
        config["training"]["scheduler"]["total_steps"] = 4
        with self.assertRaisesRegex(ValueError, "368"):
            engine.build_optimizer(TinyModel(), config)

    def test_smoke_replay_is_exact_and_keeps_full_schedule(self):
        train = fixture()
        with patch.object(engine, "_new_model", TinyModel):
            model1, history1 = engine.fit_model(train, "matched_global_v1", 1, configuration(), self.backend, max_steps=4)
            model2, history2 = engine.fit_model(train, "matched_global_v1", 1, configuration(), self.backend, max_steps=4)
        self.assertEqual(engine.state_dict_sha256(model1.state_dict()), engine.state_dict_sha256(model2.state_dict()))
        for key in ("steps", "epochs", "sampled_data_sha256", "initial_state_sha256", "final_state_sha256", "final_data_generator_sha256"):
            self.assertEqual(history1[key], history2[key], key)
        self.assertEqual(history1["completed_steps"], 4)
        self.assertEqual(history1["scheduled_steps"], 368)
        self.assertTrue(history1["smoke"])
        self.assertFalse(history1["full_training_complete"])
        self.assertFalse(history1["validation_used"])
        self.assertEqual(history1["checkpoint"], "smoke_incomplete")
        self.assertEqual([item["rows"] for item in history1["steps"]], [64, 6, 64, 6])
        self.assertEqual([item["rows_seen"] for item in history1["epochs"]], [70, 70])
        self.assertTrue(all(item["all_gradients_finite"] for item in history1["steps"]))
        self.assertGreater(history1["steps"][-1]["learning_rate_next"], history1["steps"][0]["learning_rate_used"])

    def test_model_randomness_does_not_change_training_data_across_variants(self):
        train = fixture()
        with patch.object(engine, "_new_model", TinyModel):
            _, global_history = engine.fit_model(train, "matched_global_v1", 2, configuration(), self.backend, max_steps=4)
            _, temporal_history = engine.fit_model(train, "temporal_patch_v1", 2, configuration(), self.backend, max_steps=4)
        self.assertEqual(global_history["initial_state_sha256"], temporal_history["initial_state_sha256"])
        self.assertEqual(global_history["sampled_data_sha256"], temporal_history["sampled_data_sha256"])
        self.assertEqual(global_history["final_data_generator_sha256"], temporal_history["final_data_generator_sha256"])
        self.assertNotEqual(global_history["final_state_sha256"], temporal_history["final_state_sha256"])

    def test_both_real_models_train_and_predict_on_synthetic_inputs(self):
        train = fixture(n=8)
        states = []
        batches = []
        for variant in ("matched_global_v1", "temporal_patch_v1"):
            model, history = engine.fit_model(train, variant, 0, configuration(), self.backend, max_steps=1)
            states.append(history["initial_state_sha256"])
            batches.append(history["sampled_data_sha256"])
            gradients = history["steps"][0]["gradient_norms_by_parameter"]
            for stream in ("ecg_r", "ppg_r"):
                for suffix in ("conv.0.0.weight", "out.1.weight", "local_out.1.weight"):
                    self.assertGreater(gradients[f"enc.{stream}.{suffix}"], 0)
            prediction = engine.predict(model, train, {"bp_center": [120., 80.], "bp_scale": 12.}, device="cpu")
            self.assertEqual(prediction.shape, (8, 2))
            self.assertTrue(np.isfinite(prediction).all())
        self.assertEqual(states[0], states[1])
        self.assertEqual(batches[0], batches[1])

    def test_clipping_is_applied_before_every_optimizer_update(self):
        train = fixture(n=4)
        train.arrays["tab"] *= 1e4
        seen = []
        original = torch.optim.AdamW.step
        def inspect_step(optimizer, *args, **kwargs):
            square_norm = sum(float(parameter.grad.detach().square().sum())
                              for group in optimizer.param_groups for parameter in group["params"]
                              if parameter.grad is not None)
            seen.append(math.sqrt(square_norm))
            return original(optimizer, *args, **kwargs)
        with patch.object(engine, "_new_model", TinyModel), patch.object(torch.optim.AdamW, "step", inspect_step):
            _, history = engine.fit_model(train, "matched_global_v1", 0, configuration(), self.backend, max_steps=2)
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(value <= 1.000001 for value in seen))
        self.assertTrue(all(step["gradient_norm_before_clip"] > 1 for step in history["steps"]))

    def test_fit_rejects_validation_incomplete_full_fits_and_nonfinite_targets(self):
        with self.assertRaisesRegex(ValueError, "train partition"):
            engine.fit_model(fixture(name="validation"), "matched_global_v1", 0, configuration(), self.backend, max_steps=1)
        with self.assertRaisesRegex(ValueError, "2,896"):
            engine.fit_model(fixture(), "matched_global_v1", 0, configuration(), self.backend)
        for value in (0, -1, True, 1.5, 369):
            with self.assertRaisesRegex(ValueError, "max_steps"):
                engine.fit_model(fixture(n=3), "matched_global_v1", 0, configuration(), self.backend, max_steps=value)
        train = fixture(n=3)
        train.arrays["y"][0, 0] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite"):
            engine.fit_model(train, "matched_global_v1", 0, configuration(), self.backend, max_steps=1)

    def test_nonfinite_input_output_and_gradients_stop_fit(self):
        train = fixture(n=3)
        train.arrays["tab"][1, 7] = float("nan")
        with patch.object(engine, "_new_model", TinyModel), self.assertRaisesRegex(ValueError, "sampled"):
            engine.fit_model(train, "matched_global_v1", 0, configuration(), self.backend, max_steps=1)

        class BadOutput(TinyModel):
            def forward(self, batch):
                return super().forward(batch) * float("inf")
        with patch.object(engine, "_new_model", BadOutput), self.assertRaisesRegex(ValueError, "nonfinite"):
            engine.fit_model(fixture(n=3), "matched_global_v1", 0, configuration(), self.backend, max_steps=1)

        class BadGradient(TinyModel):
            def __init__(self, variant):
                super().__init__(variant)
                self.head.weight.register_hook(lambda gradient: gradient * float("inf"))
        with patch.object(engine, "_new_model", BadGradient), self.assertRaisesRegex(ValueError, "gradient"):
            engine.fit_model(fixture(n=3), "matched_global_v1", 0, configuration(), self.backend, max_steps=1)

    def test_five_view_mean_then_inverse_transform_and_no_target_read(self):
        data = fixture(n=7, name="validation")
        data.arrays.pop("y")
        for view in range(5):
            data.arrays["ecg"][:, view].fill_(view)
            data.arrays["ppg"][:, view].fill_(view * 2)
        calls = []
        class ReadViews(torch.nn.Module):
            def forward(self, batch):
                calls.append((tuple(batch["ids"]), batch["view_indices"].cpu().clone(), self.training))
                return torch.stack((batch["ecg_r"][:, 0, 0], batch["ppg_morph"][:, 0, 0]), dim=1)
        model = ReadViews().train()
        before = torch.random.get_rng_state().clone()
        prediction = engine.predict(model, data, {"bp_center": [120., 80.], "bp_scale": 12.}, device="cpu", batch_size=3)
        np.testing.assert_array_equal(prediction, np.tile(np.array([144., 128.], dtype=np.float32), (7, 1)))
        self.assertEqual(prediction.dtype, np.float32)
        self.assertEqual(len(calls), 15)
        self.assertTrue(all(not training for _, _, training in calls))
        for view in range(5):
            self.assertTrue(all(bool((indices == view).all()) for _, indices, _ in calls[3 * view:3 * (view + 1)]))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertTrue(model.training)

    def test_prediction_rejects_test_scope_bad_centers_and_nonfinite_output(self):
        state = {"bp_center": [120., 80.], "bp_scale": 12.}
        with self.assertRaisesRegex(ValueError, "train/validation"):
            engine.predict(TinyModel(), fixture(n=2, name="test"), state, device="cpu")
        for bad in ({"bp_center": [120.], "bp_scale": 12.}, {"bp_center": [120., float("nan")], "bp_scale": 12.}, {"bp_center": [120., 80.], "bp_scale": 10.}):
            with self.assertRaisesRegex(ValueError, "transform"):
                engine.predict(TinyModel(), fixture(n=2), bad, device="cpu")
        model = TinyModel()
        with torch.no_grad():
            model.head.weight.fill_(float("nan"))
        with self.assertRaisesRegex(ValueError, "finite"):
            engine.predict(model, fixture(n=2), state, device="cpu")

    def test_state_digest_detects_buffers_values_shape_and_dtype(self):
        original = {"weight": torch.ones(2, 3), "counter": torch.tensor(0)}
        digest = engine.state_dict_sha256(original)
        self.assertEqual(digest, engine.state_dict_sha256(copy.deepcopy(original)))
        for altered in (
            {"weight": torch.ones(3, 2), "counter": torch.tensor(0)},
            {"weight": torch.ones(2, 3, dtype=torch.float64), "counter": torch.tensor(0)},
            {"weight": torch.ones(2, 3), "counter": torch.tensor(1)},
        ):
            self.assertNotEqual(digest, engine.state_dict_sha256(altered))


if __name__ == "__main__":
    unittest.main()
