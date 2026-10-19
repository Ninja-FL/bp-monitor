"""Acceptance-verifier tests; these never fit a network or update an optimizer."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("bs3_independent_acceptance", ROOT / "scripts/verify_track1_att_fusion_bs3.py")
qa = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(qa)


class AcceptanceStateTests(unittest.TestCase):
    def test_recursive_tensor_numpy_rng_equality(self):
        left = {"tensor": torch.tensor([1., 2.]), "numpy": np.array([3, 4], np.uint32),
                "tuple": (None, [0.25, True])}
        self.assertTrue(qa.equal_state(left, {"tensor": left["tensor"].clone(),
            "numpy": left["numpy"].copy(), "tuple": (None, [0.25, True])}))

    def test_recursive_equality_rejects_dtype_shape_and_container_changes(self):
        self.assertFalse(qa.equal_state(torch.tensor([1]), torch.tensor([1.])))
        self.assertFalse(qa.equal_state(np.array([1]), np.array([[1]])))
        self.assertFalse(qa.equal_state([1, 2], (1, 2)))
        self.assertFalse(qa.equal_state({"a": 1}, {"b": 1}))

    def test_recursive_equality_detects_rng_or_optimizer_change(self):
        left = {"rng": torch.tensor([1, 2], dtype=torch.uint8), "optimizer": {0: {"step": 4}}}
        right = {"rng": torch.tensor([1, 3], dtype=torch.uint8), "optimizer": {0: {"step": 4}}}
        self.assertFalse(qa.equal_state(left, right))

    def test_fresh_output_rejects_completed_or_failed_contents(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertEqual(qa.fresh_output(root), root.resolve())
            (root / "failure.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "fresh output"):
                qa.fresh_output(root)

    def test_fresh_output_rejects_regular_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "file"
            path.write_text("retained")
            with self.assertRaises(ValueError):
                qa.fresh_output(path)

    def test_batch_clone_is_independent(self):
        original = {"waveforms": torch.tensor([1.]), "ids": ["example"]}
        cloned = qa._clone_batch(original)
        cloned["waveforms"][0] = 2.
        cloned["ids"][0] = "changed"
        self.assertEqual(original["waveforms"].item(), 1.)
        self.assertEqual(original["ids"], ["example"])


class AcceptanceScheduleTests(unittest.TestCase):
    def test_independent_formula_frozen_endpoints(self):
        first, first_beta = qa.schedule_formula(0)
        last, last_beta = qa.schedule_formula(1471)
        self.assertAlmostEqual(first, 0.002 / 25.)
        self.assertAlmostEqual(first_beta, 0.95)
        self.assertAlmostEqual(last, 0.002 / 25. / 10000.)
        self.assertAlmostEqual(last_beta, 0.95)
        maximum, minimum_beta = qa.schedule_formula(0.15 * 1472 - 1)
        self.assertAlmostEqual(maximum, .002)
        self.assertAlmostEqual(minimum_beta, .85)

    def test_full_scheduler_has_zero_optimizer_updates(self):
        with mock.patch.object(torch.optim.AdamW, "step", side_effect=AssertionError("Unexpected optimizer update")):
            receipt = qa.verify_full_schedule()
        self.assertEqual(receipt["optimizer_updates"], 0)
        self.assertEqual(receipt["used_rates"], 1472)
        self.assertTrue(receipt["independent_cosine_formula_matches"])

    def test_independent_semantic_checks_without_optimizer(self):
        from bp_monitor_att_fusion.tests.test_beat_data import prepared
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            partition, _ = prepared()
            with mock.patch.object(torch.optim.AdamW, "step", side_effect=AssertionError("Unexpected fit")):
                receipt = qa.semantic_checks(partition, "cpu")
            self.assertEqual(receipt["status"], "passed")
            self.assertEqual(receipt["optimizer_updates"], 0)
            self.assertEqual(len(receipt["arms"]), 4)
        finally:
            torch.set_num_threads(previous_threads)


class AcceptanceGradientTests(unittest.TestCase):
    def setUp(self):
        self.model = torch.nn.Linear(1, 1)

    def test_gradients_union_checks_all_parameters(self):
        history = {"steps": [{"gradients": {"weight": 1., "bias": 0.}},
                             {"gradients": {"weight": 0., "bias": .1}}]}
        record = qa.gradient_coverage(history, self.model)
        self.assertTrue(record["all_intended_paths_train"])
        self.assertEqual(record["nonzero_gradient_tensors_over_four_updates"], 2)

    def test_never_reached_parameter_rejected(self):
        with self.assertRaisesRegex(AssertionError, "never received a gradient"):
            qa.gradient_coverage({"steps": [{"gradients": {"weight": 1.}}]}, self.model)

    def test_always_zero_parameter_rejected(self):
        with self.assertRaisesRegex(AssertionError, "nonzero gradient"):
            qa.gradient_coverage({"steps": [{"gradients": {"weight": 1., "bias": 0.}}]}, self.model)

    def test_nonfinite_gradient_rejected(self):
        with self.assertRaisesRegex(AssertionError, "Nonfinite"):
            qa.gradient_coverage({"steps": [{"gradients": {"weight": float("nan"), "bias": 1.}}]}, self.model)


if __name__ == "__main__":
    unittest.main()
