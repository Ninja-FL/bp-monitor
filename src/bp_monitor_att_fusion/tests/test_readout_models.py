"""Isolated M5 model checks; no development fitting or existing-source edits."""
from __future__ import annotations

import math
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bp_monitor_att_fusion.engine import state_dict_sha256
from bp_monitor_att_fusion.models import AttFusionNet, PairedWaveEncoder, VARIANTS, parameter_count
from bp_monitor_att_fusion.readout_models import (
    CLSOnlyFusionNet, EXPECTED_PARAMETERS, HEAD_SEED_OFFSET, shared_state_dict,
)


def batch(n=4):
    generator = torch.Generator().manual_seed(627)
    shapes = {"tab": (n, 309), "ppg_morph": (n, 16, 120), "ecg_r": (n, 1, 120),
              "ppg_r": (n, 4, 120), "acc": (n, 3, 120), "acc_sc": (n, 7)}
    result = {name: torch.randn(shape, generator=generator) for name, shape in shapes.items()}
    result["present"] = torch.ones(n, 5, dtype=torch.bool)
    return result


class ReadoutModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def test_seeded_shared_initialization_and_global_rng_match_frozen_controls(self):
        for seed in (0, 1, 2):
            states = []
            for variant in VARIANTS:
                with self.subTest(seed=seed, variant=variant):
                    torch.manual_seed(seed)
                    control = AttFusionNet(variant)
                    control_rng = torch.get_rng_state().clone()
                    torch.manual_seed(seed)
                    model = CLSOnlyFusionNet(variant, seed=seed)
                    self.assertTrue(torch.equal(torch.get_rng_state(), control_rng))
                    expected, actual = shared_state_dict(control), shared_state_dict(model)
                    self.assertEqual(expected.keys(), actual.keys())
                    for name in expected:
                        self.assertTrue(torch.equal(expected[name], actual[name]), name)
                    self.assertEqual(model.initialization_record, {
                        "model_seed": seed, "head_seed": 30000 + seed,
                        "fresh_control_state_sha256": state_dict_sha256(control.state_dict()),
                        "fresh_control_shared_state_sha256": state_dict_sha256(expected),
                    })
                    self.assertEqual(state_dict_sha256(actual), model.initialization_record["fresh_control_shared_state_sha256"])
                    states.append(model.state_dict())
            self.assertEqual(states[0].keys(), states[1].keys())
            for name in states[0]:
                self.assertTrue(torch.equal(states[0][name], states[1][name]), name)

    def test_both_models_have_exact_active_count_and_only_required_projections(self):
        for variant in VARIANTS:
            model = CLSOnlyFusionNet(variant, seed=0)
            self.assertEqual(EXPECTED_PARAMETERS, 361794)
            self.assertEqual(parameter_count(model), EXPECTED_PARAMETERS)
            self.assertEqual(417218 - parameter_count(model), 55424)
            for stream in ("ecg_r", "ppg_r"):
                self.assertFalse(hasattr(model.enc[stream], "out"))
                self.assertTrue(hasattr(model.enc[stream], "local_out"))
            for stream in ("ppg_morph", "acc"):
                self.assertTrue(hasattr(model.enc[stream], "out"))
            self.assertFalse(any(name.startswith(("enc.ecg_r.out.", "enc.ppg_r.out.")) for name in model.state_dict()))
            self.assertEqual((model.head[1].in_features, model.head[1].out_features), (64, 96))
            self.assertEqual((model.head[4].in_features, model.head[4].out_features), (96, 2))
            self.assertIsInstance(model.head[2], nn.GELU)
            self.assertEqual(model.head[0].p, .2)
            self.assertEqual(model.head[3].p, .2)
            self.assertEqual(model.readout, "cls_only")

    def test_narrow_head_uses_declared_private_fan_in_initialization(self):
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            model = CLSOnlyFusionNet(VARIANTS[0], seed=seed)
            generator = torch.Generator().manual_seed(HEAD_SEED_OFFSET + seed)
            bound = 1 / math.sqrt(64)
            weight = torch.empty((96, 64)).uniform_(-bound, bound, generator=generator)
            bias = torch.empty(96).uniform_(-bound, bound, generator=generator)
            self.assertTrue(torch.equal(model.head[1].weight, weight))
            self.assertTrue(torch.equal(model.head[1].bias, bias))
            self.assertLessEqual(float(model.head[1].weight.detach().abs().max()), bound)
            self.assertGreater(float(model.head[1].weight.detach().std()), .05)

    def test_constructor_does_not_touch_python_numpy_or_cuda_generators(self):
        torch.manual_seed(0)
        python_state, numpy_state = random.getstate(), np.random.get_state()
        with patch.object(torch.cuda, "get_rng_state", side_effect=AssertionError("CUDA RNG queried")), \
             patch.object(torch.cuda, "get_rng_state_all", side_effect=AssertionError("CUDA RNG queried")), \
             patch.object(torch.cuda, "set_rng_state", side_effect=AssertionError("CUDA RNG modified")), \
             patch.object(torch.cuda, "set_rng_state_all", side_effect=AssertionError("CUDA RNG modified")), \
             patch.object(torch.cuda, "manual_seed_all", side_effect=AssertionError("CUDA RNG reseeded")):
            CLSOnlyFusionNet(VARIANTS[0], seed=0)
        self.assertEqual(random.getstate(), python_state)
        after = np.random.get_state()
        self.assertEqual(after[0], numpy_state[0])
        np.testing.assert_array_equal(after[1], numpy_state[1])
        self.assertEqual(after[2:], numpy_state[2:])

    def test_evaluation_attention_tokens_and_masks_exact_for_all_seeds_and_variants(self):
        values = batch()
        values["present"][1, 1:] = False
        values["present"][2, 2:4] = False
        values["present"][3, 4] = False
        for seed in (0, 1, 2):
            for variant, length in zip(VARIANTS, (6, 64)):
                with self.subTest(seed=seed, variant=variant):
                    torch.manual_seed(seed)
                    control = AttFusionNet(variant).eval()
                    torch.manual_seed(seed)
                    model = CLSOnlyFusionNet(variant, seed=seed).eval()
                    with torch.no_grad():
                        expected_tokens, expected_mask, _ = control.encode_tokens(values)
                        tokens, mask = model.encode_tokens(values)
                    self.assertTrue(torch.equal(tokens, expected_tokens))
                    self.assertTrue(torch.equal(mask, expected_mask))
                    self.assertEqual(tokens.shape, (4, length, 64))

    def test_head_receives_only_exact_updated_cls_vector(self):
        for variant in VARIANTS:
            model = CLSOnlyFusionNet(variant, seed=0).eval()
            updated, received = [], []
            mixer_hook = model.mixer.register_forward_hook(lambda module, args, value: updated.append(value.detach().clone()))
            head_hook = model.head.register_forward_pre_hook(lambda module, args: received.append(args[0].detach().clone()))
            with torch.no_grad():
                result = model(batch())
            mixer_hook.remove()
            head_hook.remove()
            self.assertEqual(received[0].shape, (4, 64))
            self.assertTrue(torch.equal(received[0], updated[0][:, 0]))
            self.assertEqual(result.shape, (4, 2))
            self.assertTrue(bool(torch.isfinite(result).all()))

    def test_bypass_specific_computation_is_not_executed(self):
        for variant in VARIANTS:
            model = CLSOnlyFusionNet(variant, seed=0).eval()
            with patch.object(PairedWaveEncoder, "global_summary", side_effect=AssertionError("Inactive global path executed")):
                with torch.no_grad():
                    model(batch())

    def test_every_trainable_parameter_has_a_finite_gradient(self):
        for variant in VARIANTS:
            torch.manual_seed(0)
            model = CLSOnlyFusionNet(variant, seed=0).train()
            values = batch(5)
            values["present"][1, 1:] = False
            values["present"][2, 2:4] = False
            prediction = model(values)
            loss = (prediction - torch.tensor([.7, -.3])).square().mean()
            loss.backward()
            for name, parameter in model.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(bool(torch.isfinite(parameter.grad).all()), name)
            for stream in ("tab", "ppg_morph", "ecg_r", "ppg_r", "acc"):
                self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.enc[stream].parameters()), 0., stream)
            self.assertGreater(float(model.missing.grad[1:].abs().sum()), 0.)

    def test_missing_pair_keeps_one_typed_token_and_29_padding_positions(self):
        values = batch(2)
        values["present"][1, 2:4] = False
        for variant in VARIANTS:
            model = CLSOnlyFusionNet(variant, seed=0).eval()
            with torch.no_grad():
                model.missing.copy_(torch.arange(320, dtype=torch.float32).reshape(5, 64) / 100)
                tokens, mask = model.encode_tokens(values)
            starts = (3, 4) if variant == VARIANTS[0] else (3, 33)
            for stream, start in zip((2, 3), starts):
                self.assertTrue(torch.equal(tokens[1, start], model.missing[stream] + model.type_emb[stream]))
                self.assertFalse(bool(mask[1, start]))
                if variant == VARIANTS[1]:
                    self.assertTrue(bool(mask[1, start + 1:start + 30].all()))
                    self.assertTrue(torch.equal(tokens[1, start + 1:start + 30], torch.zeros(29, 64)))
            self.assertEqual(int(mask[1].sum()), 0 if variant == VARIANTS[0] else 58)

    def test_extreme_absent_waveforms_do_not_change_evaluation_or_inputs(self):
        original = batch(2)
        original["present"][1, 1:] = False
        changed = {name: value.clone() for name, value in original.items()}
        for name in ("ppg_morph", "ecg_r", "ppg_r", "acc", "acc_sc"):
            changed[name][1] = 1e6
        snapshots = {name: value.clone() for name, value in changed.items()}
        for variant in VARIANTS:
            model = CLSOnlyFusionNet(variant, seed=0).eval()
            with torch.no_grad():
                expected = model(original)
                actual = model(changed)
            self.assertTrue(torch.equal(expected, actual))
            for name in snapshots:
                self.assertTrue(torch.equal(changed[name], snapshots[name]), name)

    def test_state_dictionary_roundtrip_and_invalid_seed_or_masks(self):
        for variant in VARIANTS:
            model = CLSOnlyFusionNet(variant, seed=0).eval()
            loaded = CLSOnlyFusionNet(variant, seed=2).eval()
            loaded.load_state_dict(model.state_dict(), strict=True)
            values = batch()
            with torch.no_grad():
                self.assertTrue(torch.equal(model(values), loaded(values)))
        for seed in (True, -1, 2**32, 1.0, "1"):
            with self.assertRaises(ValueError):
                CLSOnlyFusionNet(VARIANTS[0], seed=seed)
        with self.assertRaises(ValueError):
            CLSOnlyFusionNet("unknown", seed=0)
        model = CLSOnlyFusionNet(VARIANTS[0], seed=0)
        values = batch()
        values["present"][0, 2] = False
        with self.assertRaises(ValueError):
            model(values)


if __name__ == "__main__":
    unittest.main()

