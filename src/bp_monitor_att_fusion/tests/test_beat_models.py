"""BS3 architecture semantics; synthetic forward/backward checks, no fitting."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bp_monitor_att_fusion.beat_models import (
    BeatFusionNet, EXPECTED_PARAMETERS, JointBeatEncoder, VARIANTS,
    initialization_record, parameter_count, physical_time_encoding, shared_state_dict,
)
from bp_monitor_att_fusion.models import AttFusionNet
from bp_monitor_att_fusion.tests.test_models import make_batch


def make_beat_batch(n: int = 4) -> dict[str, torch.Tensor]:
    batch = make_batch(n)
    generator = torch.Generator().manual_seed(924)
    batch["beat_waveforms"] = torch.randn(n, 32, 5, 120, generator=generator)
    batch["beat_timestamps"] = (torch.arange(32, dtype=torch.float64) * 1.342 + 0.712).expand(n, -1).clone()
    batch["beat_valid_mask"] = torch.zeros(n, 32, dtype=torch.bool)
    for row in range(n):
        batch["beat_valid_mask"][row, :1 + 3 * row] = True
    batch["beat_present"] = torch.ones(n, dtype=torch.bool)
    return batch


class BeatModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_parameter_counts_and_exact_parent_initialization_and_rng(self):
        for seed in (0, 2, 17):
            torch.manual_seed(seed)
            parent = AttFusionNet("matched_global_v1")
            parent_rng = torch.random.get_rng_state().clone()
            records = []
            for variant in VARIANTS:
                model = BeatFusionNet(variant, seed=seed)
                self.assertEqual(parameter_count(model), EXPECTED_PARAMETERS[variant])
                shared = shared_state_dict(model)
                self.assertEqual(shared.keys(), parent.state_dict().keys())
                for name, tensor in parent.state_dict().items():
                    self.assertTrue(torch.equal(shared[name], tensor), (variant, name))
                self.assertTrue(torch.equal(torch.random.get_rng_state(), parent_rng))
                records.append(initialization_record(model))
                self.assertTrue(torch.equal(torch.random.get_rng_state(), parent_rng))
            for key in ("shared_state_sha256", "beat_encoder_sha256", "beat_type_missing_sha256"):
                self.assertEqual(len({record[key] for record in records}), 1)
            self.assertEqual(records[2]["beat_attention_sha256"], records[3]["beat_attention_sha256"])
            self.assertIsNone(records[0]["beat_attention_sha256"])
            self.assertNotEqual(records[0]["shared_state_sha256"], records[0]["beat_encoder_sha256"])

    def test_seed_changes_parameters_without_changing_initial_missing_values(self):
        a = BeatFusionNet(VARIANTS[0], seed=0)
        b = BeatFusionNet(VARIANTS[0], seed=1)
        self.assertFalse(torch.equal(a.beat_encoder.conv[0].weight, b.beat_encoder.conv[0].weight))
        self.assertFalse(torch.equal(a.beat_type, b.beat_type))
        self.assertTrue(torch.equal(a.beat_missing, torch.zeros(64)))
        self.assertEqual(tuple(a.beat_type.shape), (64,))

    def test_new_cnn_has_no_batch_normalization_or_dropout(self):
        model = JointBeatEncoder()
        self.assertEqual(parameter_count(model), 78208)
        self.assertFalse(any(isinstance(module, (nn.Dropout, nn.modules.batchnorm._BatchNorm)) for module in model.modules()))
        convs = [module for module in model.modules() if isinstance(module, nn.Conv1d)]
        self.assertEqual([(m.in_channels, m.out_channels, m.kernel_size, m.stride, m.padding) for m in convs], [
            (10, 48, (7,), (1,), (3,)), (48, 48, (5,), (2,), (2,)),
            (48, 96, (5,), (1,), (2,)), (96, 96, (3,), (2,), (1,)),
        ])
        self.assertTrue(all(module.bias is not None for module in convs))
        waves = make_beat_batch()["beat_waveforms"][0, :3]
        self.assertEqual(tuple(model.feature_map(waves).shape), (3, 96, 30))
        self.assertEqual(tuple(model(waves).shape), (3, 64))
        self.assertTrue(torch.equal(model.train()(waves), model.eval()(waves)))

    def test_new_cnn_derivative_and_projection_follow_frozen_formula(self):
        model = JointBeatEncoder()
        waves = torch.arange(120, dtype=torch.float32).expand(2, 5, -1)
        captured = []
        hook = model.conv.register_forward_pre_hook(lambda _, args: captured.append(args[0].detach().clone()))
        actual = model(waves)
        hook.remove()
        self.assertTrue(torch.equal(captured[0][:, :5], waves))
        self.assertTrue(torch.equal(captured[0][:, 5:, 0], torch.zeros(2, 5)))
        self.assertTrue(torch.equal(captured[0][:, 5:, 1:], torch.full((2, 5, 119), 4.0)))
        features = model.feature_map(waves)
        expected = model.out(torch.cat([features.mean(2), features.amax(2)], dim=1))
        self.assertTrue(torch.equal(actual, expected))

    def test_outer_tokens_and_head_preserve_exact_five_context_summaries(self):
        batch = make_beat_batch()
        parent = AttFusionNet("matched_global_v1").eval()
        for variant in VARIANTS:
            model = BeatFusionNet(variant, seed=5).eval()
            parent.load_state_dict(shared_state_dict(model))
            captured = []
            hook = model.head.register_forward_pre_hook(lambda _, args: captured.append(args[0].detach().clone()))
            with torch.no_grad():
                old_tokens, old_padding, old_globals = parent.encode_tokens(batch)
                tokens, padding, globals_ = model.encode_tokens(batch)
                result = model(batch)
            hook.remove()
            self.assertEqual(tuple(tokens.shape), (4, 7, 64))
            self.assertTrue(torch.equal(tokens[:, :6], old_tokens))
            self.assertTrue(torch.equal(padding[:, :6], old_padding))
            self.assertFalse(bool(padding[:, -1].any()))
            self.assertTrue(torch.equal(globals_, old_globals))
            self.assertEqual(tuple(captured[0].shape), (4, 384))
            self.assertTrue(torch.equal(captured[0][:, 64:], globals_.flatten(1)))
            self.assertEqual(tuple(result.shape), (4, 2))
            self.assertTrue(bool(torch.isfinite(result).all()))

    def test_inner_transformer_is_single_prenorm_layer_with_no_cls(self):
        for variant in VARIANTS[2:]:
            model = BeatFusionNet(variant)
            inner = model.beat_attention
            self.assertIsInstance(inner, nn.TransformerEncoderLayer)
            self.assertEqual(parameter_count(inner), 33472)
            self.assertEqual(inner.self_attn.num_heads, 4)
            self.assertEqual(inner.linear1.out_features, 128)
            self.assertTrue(inner.norm_first)
            self.assertEqual(inner.dropout.p, 0.2)
            self.assertFalse(any("cls" in name for name, _ in inner.named_parameters()))
            self.assertEqual(len(model.mixer.layers), 2)

    def test_equal_identical_beats_make_averaging_locations_agree(self):
        batch = make_beat_batch()
        batch["beat_waveforms"] = batch["beat_waveforms"][:, :1].expand(-1, 32, -1, -1).clone()
        a = BeatFusionNet(VARIANTS[0], seed=7).eval()
        b = BeatFusionNet(VARIANTS[1], seed=7).eval()
        with torch.no_grad():
            torch.testing.assert_close(a.encode_beat_summary(batch), b.encode_beat_summary(batch), atol=1e-7, rtol=1e-6)
            torch.testing.assert_close(a(batch), b(batch), atol=1e-7, rtol=1e-6)

    def test_nonidentical_beats_can_distinguish_averaging_locations(self):
        batch = make_beat_batch()
        a = BeatFusionNet(VARIANTS[0]).eval()
        b = BeatFusionNet(VARIANTS[1]).eval()
        with torch.no_grad():
            self.assertGreater(float((a.encode_beat_summary(batch)[1:] - b.encode_beat_summary(batch)[1:]).abs().max()), 1e-4)

    def test_physical_time_code_matches_double_precision_formula(self):
        times = torch.tensor([0.0, 0.002, 0.712, 30.624, 59.998], dtype=torch.float64)
        actual = physical_time_encoding(times)
        self.assertEqual(actual.device.type, "cpu")
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(torch.equal(actual[0, 0::2], torch.zeros(32)))
        self.assertTrue(torch.equal(actual[0, 1::2], torch.ones(32)))
        expected = torch.empty(len(times), 64)
        for row, t in enumerate(times.tolist()):
            for j in range(32):
                period = 0.5 * (128 / 0.5) ** (j / 31)
                phase = 2 * math.pi * t / period
                expected[row, 2 * j] = math.sin(phase)
                expected[row, 2 * j + 1] = math.cos(phase)
        self.assertTrue(torch.equal(actual, expected))
        self.assertFalse(actual.requires_grad)
        with self.assertRaisesRegex(ValueError, "finite"):
            physical_time_encoding(torch.tensor([float("nan")]))

    def test_timed_attention_adds_scaled_code_only_to_valid_embedded_beats(self):
        batch = make_beat_batch()
        batch["beat_present"][3] = False
        model = BeatFusionNet(VARIANTS[3]).eval()
        captured = []
        hook = model.beat_attention.register_forward_pre_hook(lambda _, args: captured.append(args[0].detach().clone()))
        with torch.no_grad():
            model.encode_beat_summary(batch)
            active = batch["beat_valid_mask"][:3]
            encoded = model.beat_encoder(batch["beat_waveforms"][:3][active])
            expected = encoded + 0.1 * physical_time_encoding(batch["beat_timestamps"][:3][active])
        hook.remove()
        self.assertTrue(torch.equal(captured[0][active], expected))
        self.assertTrue(torch.equal(captured[0][~active], torch.zeros_like(captured[0][~active])))

    def test_joint_permutation_invariance_and_time_content_association(self):
        batch = make_beat_batch()
        permutation = torch.randperm(32, generator=torch.Generator().manual_seed(214))
        jointly_permuted = {key: value.clone() for key, value in batch.items()}
        time_reassigned = {key: value.clone() for key, value in batch.items()}
        for key in ("beat_waveforms", "beat_timestamps", "beat_valid_mask"):
            jointly_permuted[key] = batch[key][:, permutation]
        # Change associations among valid beats, not availability or time origin.
        for row in range(4):
            count = int(batch["beat_valid_mask"][row].sum())
            time_reassigned["beat_timestamps"][row, :count] = batch["beat_timestamps"][row, :count].flip(0)
        for variant in VARIANTS:
            model = BeatFusionNet(variant).eval()
            with torch.no_grad():
                original = model.encode_beat_summary(batch)
                reordered = model.encode_beat_summary(jointly_permuted)
                reassigned = model.encode_beat_summary(time_reassigned)
            torch.testing.assert_close(original, reordered, atol=2e-7, rtol=1e-5)
            if variant == "timed_beat_attention":
                self.assertGreater(float((original[1:] - reassigned[1:]).abs().max()), 1e-5)
            else:
                self.assertTrue(torch.equal(original, reassigned))

    def test_padding_and_dropped_beats_are_inert_even_when_nonfinite(self):
        batch = make_beat_batch()
        batch["beat_present"][2] = False
        batch["beat_valid_mask"][3] = False
        changed = {key: value.clone() for key, value in batch.items()}
        active = batch["beat_valid_mask"] & batch["beat_present"][:, None]
        changed["beat_waveforms"][~active] = float("nan")
        changed["beat_timestamps"][~active] = float("nan")
        for variant in VARIANTS:
            model = BeatFusionNet(variant).eval()
            with torch.no_grad():
                self.assertTrue(torch.equal(model.encode_beat_summary(batch), model.encode_beat_summary(changed)))
                self.assertTrue(torch.equal(model(batch), model(changed)))

    def test_all_unavailable_rows_bypass_cnn_and_inner_attention(self):
        batch = make_beat_batch()
        batch["beat_present"].fill_(False)
        batch["beat_waveforms"].fill_(float("nan"))
        batch["beat_timestamps"].fill_(float("nan"))
        for variant in VARIANTS:
            model = BeatFusionNet(variant).eval()
            with torch.no_grad():
                model.beat_missing.copy_(torch.arange(64) / 32)
            with patch.object(model.beat_encoder, "forward", side_effect=AssertionError("CNN must be bypassed")):
                if hasattr(model, "beat_attention"):
                    with patch.object(model.beat_attention, "forward", side_effect=AssertionError("attention must be bypassed")):
                        summary = model.encode_beat_summary(batch)
                else:
                    summary = model.encode_beat_summary(batch)
                tokens, padding, _ = model.encode_tokens(batch)
            self.assertTrue(torch.equal(summary, model.beat_missing.expand(4, -1)))
            self.assertTrue(torch.equal(tokens[:, -1], (model.beat_missing + model.beat_type).expand(4, -1)))
            self.assertFalse(bool(padding[:, -1].any()))

    def test_cnn_only_receives_valid_present_waveforms(self):
        batch = make_beat_batch()
        batch["beat_present"][3] = False
        counts = []
        for variant in VARIANTS:
            model = BeatFusionNet(variant).eval()
            hook = model.beat_encoder.register_forward_pre_hook(lambda _, args: counts.append(len(args[0])))
            model.encode_beat_summary(batch)
            hook.remove()
        self.assertEqual(counts, [3, 12, 12, 12])

    def test_masked_inner_pool_matches_valid_only_per_row_attention(self):
        batch = make_beat_batch()
        for variant in VARIANTS[2:]:
            model = BeatFusionNet(variant).eval()
            with torch.no_grad():
                summary = model.encode_beat_summary(batch)
                for row in range(4):
                    valid = batch["beat_valid_mask"][row]
                    embedded = model.beat_encoder(batch["beat_waveforms"][row, valid])
                    if variant == "timed_beat_attention":
                        embedded = embedded + 0.1 * physical_time_encoding(batch["beat_timestamps"][row, valid])
                    expected = model.beat_attention(embedded[None]).mean(1)[0]
                    torch.testing.assert_close(summary[row], expected, atol=2e-7, rtol=1e-5)

    def test_all_intended_learned_paths_receive_gradients(self):
        batch = make_beat_batch()
        batch["present"][3, 1:] = False
        batch["beat_present"][3] = False
        batch["beat_waveforms"].requires_grad_(True)
        active = batch["beat_valid_mask"] & batch["beat_present"][:, None]
        for variant in VARIANTS:
            batch["beat_waveforms"].grad = None
            model = BeatFusionNet(variant, seed=5).train()
            output = model(batch)
            target = torch.tensor([[1.5, -1.0], [0.5, 0.3], [-1.0, 1.5], [2.0, 0.1]])
            loss = ((output - target).abs() * torch.tensor([0.6, 0.4])).sum(1).mean()
            loss.backward()
            for name, parameter in model.named_parameters():
                self.assertIsNotNone(parameter.grad, (variant, name))
                self.assertTrue(bool(torch.isfinite(parameter.grad).all()), (variant, name))
                self.assertGreater(float(parameter.grad.abs().sum()), 0.0, (variant, name))
            self.assertTrue(bool((batch["beat_waveforms"].grad[~active] == 0).all()))
            self.assertGreater(float(batch["beat_waveforms"].grad[active].abs().sum()), 0.0)

    def test_forward_does_not_mutate_inputs(self):
        batch = make_beat_batch()
        saved = {key: value.clone() for key, value in batch.items()}
        for variant in VARIANTS:
            model = BeatFusionNet(variant).train()
            model(batch)
            for key in batch:
                self.assertTrue(torch.equal(batch[key], saved[key]), key)

    def test_invalid_shapes_types_seeds_and_active_nonfinite_values_rejected(self):
        with self.assertRaises(ValueError):
            BeatFusionNet("within_beat_attention")
        for seed in (True, -1, 2 ** 32, 1.5):
            with self.assertRaises(ValueError):
                BeatFusionNet(VARIANTS[0], seed=seed)
        mutations = [
            lambda b: b.update(beat_waveforms=b["beat_waveforms"][:, :31]),
            lambda b: b.update(beat_waveforms=b["beat_waveforms"].double()),
            lambda b: b.update(beat_timestamps=b["beat_timestamps"].float()),
            lambda b: b.update(beat_valid_mask=b["beat_valid_mask"].float()),
            lambda b: b.update(beat_present=b["beat_present"][:, None]),
            lambda b: b["beat_waveforms"].__setitem__((0, 0, 0, 0), float("nan")),
            lambda b: b["beat_timestamps"].__setitem__((0, 0), float("inf")),
        ]
        model = BeatFusionNet(VARIANTS[0])
        for mutation in mutations:
            batch = make_beat_batch()
            mutation(batch)
            with self.assertRaises(ValueError):
                model(batch)


if __name__ == "__main__":
    unittest.main()
