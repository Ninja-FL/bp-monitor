"""Architecture contracts for the frozen matched comparison, without fitting."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import sys
import unittest

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bp_monitor_att_fusion.models import (  # noqa: E402
    AttFusionNet, EXPECTED_PARAMETERS, PairedWaveEncoder, VARIANTS,
    WaveEncoder, parameter_count, sinusoidal_positions,
)


def make_batch(n: int = 4) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(320)
    shapes = {
        "tab": (n, 309), "ppg_morph": (n, 16, 120),
        "ecg_r": (n, 1, 120), "ppg_r": (n, 4, 120),
        "acc": (n, 3, 120), "acc_sc": (n, 7),
    }
    result = {key: torch.randn(shape, generator=generator) for key, shape in shapes.items()}
    result["present"] = torch.ones(n, 5, dtype=torch.bool)
    return result


def reference_wave_encoder():
    """Execute only the original class AST, avoiding data imports/side effects."""
    path = ROOT / "bp_monitor_hybrid/upstream/03_train_fusion.py"
    tree = ast.parse(path.read_text())
    original_class = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "WaveEncoder"
    )
    scope = {"nn": nn, "torch": torch, "D": 64}
    exec(compile(ast.Module(body=[original_class], type_ignores=[]), str(path), "exec"), scope)
    return scope["WaveEncoder"]


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def test_parameter_inventory_and_identical_seeded_initial_state(self):
        states = []
        rng_states = []
        for variant in VARIANTS:
            torch.manual_seed(7)
            model = AttFusionNet(variant)
            self.assertEqual(parameter_count(model), EXPECTED_PARAMETERS)
            states.append(model.state_dict())
            rng_states.append(torch.random.get_rng_state())
            self.assertNotIn("position", dict(model.named_parameters()))
            self.assertEqual(tuple(model.position.shape), (30, 64))
            self.assertEqual(float(model.cls.detach().abs().sum()), 0.0)
            self.assertEqual(float(model.missing.detach().abs().sum()), 0.0)
            self.assertGreater(float(model.type_emb.detach().std()), 0.015)
            self.assertLess(float(model.type_emb.detach().std()), 0.025)
        self.assertEqual(states[0].keys(), states[1].keys())
        for key in states[0]:
            self.assertTrue(torch.equal(states[0][key], states[1][key]), key)
        self.assertTrue(torch.equal(*rng_states))

    def test_layers_start_as_equal_but_independent_clones(self):
        model = AttFusionNet(VARIANTS[0])
        layers = model.mixer.layers
        self.assertEqual(len(layers), 2)
        for left, right in zip(layers[0].parameters(), layers[1].parameters()):
            self.assertTrue(torch.equal(left, right))
            self.assertNotEqual(left.data_ptr(), right.data_ptr())
        self.assertTrue(layers[0].norm_first)
        self.assertEqual(layers[0].self_attn.num_heads, 4)
        self.assertEqual(layers[0].linear1.out_features, 128)

    def test_backbone_and_global_projection_match_untouched_upstream_class(self):
        reference_class = reference_wave_encoder()
        for channels, extras, width in [(16, 0, 48), (1, 0, 48), (4, 0, 48), (3, 7, 24)]:
            with self.subTest(channels=channels):
                reference = reference_class(channels, extras, width).eval()
                adapted = WaveEncoder(channels, extras, width).eval()
                adapted.load_state_dict(reference.state_dict())
                x = torch.randn(3, channels, 120)
                extra = torch.randn(3, extras) if extras else None
                with torch.no_grad():
                    expected = reference(x, extra)
                    actual = adapted(x, extra)
                    h = adapted.feature_map(x)
                self.assertTrue(torch.equal(expected, actual))
                self.assertEqual(tuple(h.shape), (3, 2 * width, 30))

    def test_paired_global_path_matches_reference_and_local_projection_uses_same_map(self):
        reference_class = reference_wave_encoder()
        for channels in (1, 4):
            model = PairedWaveEncoder(channels).eval()
            reference = reference_class(channels).eval()
            reference.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("local_out.")})
            x = torch.randn(3, channels, 120)
            with torch.no_grad():
                global_, local = model(x)
                h = model.feature_map(x)
                expected = model.local_out(h.transpose(1, 2))
                self.assertTrue(torch.equal(global_, reference(x)))
                self.assertTrue(torch.equal(local, expected))
                self.assertEqual(tuple(local.shape), (3, 30, 64))

    def test_derivative_scaling_and_first_sample_padding_match_reference(self):
        model = WaveEncoder(1).eval()
        captured = []
        hook = model.conv.register_forward_pre_hook(lambda _, args: captured.append(args[0].clone()))
        x = torch.arange(120, dtype=torch.float32)[None, None, :]
        model(x)
        hook.remove()
        self.assertTrue(torch.equal(captured[0][:, :1], x))
        self.assertEqual(float(captured[0][0, 1, 0]), 0.0)
        self.assertTrue(torch.equal(captured[0][0, 1, 1:], torch.full((119,), 4.0)))

    def test_fixed_positions_use_shared_r_reference_and_declared_formula(self):
        positions = sinusoidal_positions()
        self.assertTrue(torch.equal(positions[5, 0::2], torch.zeros(32)))
        self.assertTrue(torch.equal(positions[5, 1::2], torch.ones(32)))
        for j in (0, 4, 6, 29):
            for k in (0, 7, 31):
                phase = (j - 5) / 10000 ** (2 * k / 64)
                self.assertAlmostEqual(float(positions[j, 2 * k]), math.sin(phase), places=6)
                self.assertAlmostEqual(float(positions[j, 2 * k + 1]), math.cos(phase), places=6)

    def test_sequence_shapes_and_global_readout_shape(self):
        batch = make_batch()
        for variant, sequence_length in zip(VARIANTS, (6, 64)):
            model = AttFusionNet(variant).eval()
            received = []
            hook = model.head.register_forward_pre_hook(lambda _, args: received.append(args[0].clone()))
            with torch.no_grad():
                tokens, mask, globals_ = model.encode_tokens(batch)
                result = model(batch)
            hook.remove()
            self.assertEqual(tuple(tokens.shape), (4, sequence_length, 64))
            self.assertEqual(tuple(mask.shape), (4, sequence_length))
            self.assertEqual(mask.dtype, torch.bool)
            self.assertFalse(bool(mask.any()))
            self.assertEqual(tuple(globals_.shape), (4, 5, 64))
            self.assertEqual(tuple(received[0].shape), (4, 384))
            self.assertTrue(torch.equal(received[0][:, 64:], globals_.flatten(1)))
            self.assertEqual(tuple(result.shape), (4, 2))
            self.assertTrue(bool(torch.isfinite(result).all()))

    def test_only_paired_pre_attention_compression_differs(self):
        batch = make_batch()
        global_model = AttFusionNet(VARIANTS[0]).eval()
        temporal_model = AttFusionNet(VARIANTS[1]).eval()
        temporal_model.load_state_dict(global_model.state_dict())
        with torch.no_grad():
            g, _, bypass_g = global_model.encode_tokens(batch)
            t, _, bypass_t = temporal_model.encode_tokens(batch)
            for index, stream in ((2, "ecg_r"), (3, "ppg_r")):
                global_, local = temporal_model.enc[stream](batch[stream])
                start = 3 if stream == "ecg_r" else 33
                expected_local = local + temporal_model.position + temporal_model.type_emb[index]
                self.assertTrue(torch.equal(t[:, start:start + 30], expected_local))
                self.assertTrue(torch.equal(bypass_t[:, index], global_))
            self.assertTrue(torch.equal(bypass_g, bypass_t))
            self.assertTrue(torch.equal(g[:, :3], t[:, :3]))
            self.assertTrue(torch.equal(g[:, 5], t[:, 63]))
            self.assertTrue(torch.allclose(g[:, 3], t[:, 3:33].mean(dim=1), atol=1e-7, rtol=1e-6))
            self.assertTrue(torch.allclose(g[:, 4], t[:, 33:63].mean(dim=1), atol=1e-7, rtol=1e-6))

    def test_missing_stream_is_one_typed_key_and_plain_bypass_without_positions(self):
        batch = make_batch()
        batch["present"][1, 1:] = False
        batch["present"][2, 2:4] = False  # ACC dropout remains independent of paired dropout.
        for variant in VARIANTS:
            model = AttFusionNet(variant).eval()
            with torch.no_grad():
                model.missing.copy_(torch.arange(5 * 64).reshape(5, 64) / 100.0)
                tokens, mask, bypass = model.encode_tokens(batch)
            self.assertTrue(torch.equal(bypass[1, 1:], model.missing[1:]))
            starts = (1, 2, 3, 4, 5) if variant == VARIANTS[0] else (1, 2, 3, 33, 63)
            for stream in range(1, 5):
                self.assertTrue(torch.equal(tokens[1, starts[stream]], model.missing[stream] + model.type_emb[stream]))
                self.assertFalse(bool(mask[1, starts[stream]]))
            if variant == VARIANTS[1]:
                self.assertEqual(int(mask[1].sum()), 58)
                self.assertEqual(int(mask[2].sum()), 58)
                self.assertTrue(bool(mask[1, 4:33].all()))
                self.assertTrue(bool(mask[1, 34:63].all()))
                self.assertTrue(torch.equal(tokens[1, 4:33], torch.zeros(29, 64)))
                self.assertTrue(torch.equal(tokens[1, 34:63], torch.zeros(29, 64)))
                self.assertFalse(bool(mask[0].any()))
                self.assertFalse(bool(mask[2, 63]))
            else:
                self.assertFalse(bool(mask.any()))

    def test_masked_padding_cannot_influence_cls_or_valid_query_outputs(self):
        model = AttFusionNet(VARIANTS[1]).eval()
        batch = make_batch()
        batch["present"][1:, 2:4] = False
        with torch.no_grad():
            tokens, mask, _ = model.encode_tokens(batch)
            changed = tokens.clone()
            changed[mask] = torch.randn_like(changed[mask]) * 100.0
            expected = model.mixer(tokens, src_key_padding_mask=mask)
            actual = model.mixer(changed, src_key_padding_mask=mask)
        self.assertTrue(torch.equal(expected[~mask], actual[~mask]))
        self.assertTrue(torch.equal(expected[:, 0], actual[:, 0]))

    def test_unavailable_finite_waveforms_and_scalars_do_not_change_eval_predictions(self):
        original = make_batch()
        original["present"][:, 1:] = False
        changed = {k: v.clone() for k, v in original.items()}
        for key in ("ppg_morph", "ecg_r", "ppg_r", "acc", "acc_sc"):
            changed[key].mul_(47.0).add_(300.0)
        for variant in VARIANTS:
            model = AttFusionNet(variant).eval()
            with torch.no_grad():
                self.assertTrue(torch.equal(model(original), model(changed)))

    def test_both_paired_projection_paths_and_backbones_receive_finite_gradients(self):
        batch = make_batch()
        batch["present"][3, 1:] = False
        for variant in VARIANTS:
            torch.manual_seed(5)
            model = AttFusionNet(variant).train()
            prediction = model(batch)
            target = torch.tensor([[1.5, -1.0], [0.5, 0.3], [-1.0, 1.5], [2.0, 0.1]])
            loss = ((prediction - target).abs() * torch.tensor([0.6, 0.4])).sum(1).mean()
            loss.backward()
            for stream in ("ecg_r", "ppg_r"):
                for parameter in (
                    model.enc[stream].conv[0][0].weight,
                    model.enc[stream].out[1].weight,
                    model.enc[stream].local_out[1].weight,
                ):
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
                    self.assertGreater(float(parameter.grad.abs().sum()), 0.0)
            self.assertTrue(bool(torch.isfinite(model.missing.grad).all()))
            self.assertGreater(float(model.missing.grad[1:].abs().sum()), 0.0)

    def test_forward_does_not_mutate_batch_and_does_not_redraw_presence(self):
        batch = make_batch()
        saved = {k: v.clone() for k, v in batch.items()}
        for variant in VARIANTS:
            model = AttFusionNet(variant).train()
            for _ in range(3):
                _, mask, _ = model.encode_tokens(batch)
                self.assertFalse(bool(mask.any()))
            for key in batch:
                self.assertTrue(torch.equal(batch[key], saved[key]), key)

    def test_rejects_unsupported_variants_and_invalid_input_contracts(self):
        with self.assertRaises(ValueError):
            AttFusionNet("cls_only")
        model = AttFusionNet(VARIANTS[0])
        mutations = [
            lambda b: b.update(present=b["present"].float()),
            lambda b: b["present"].__setitem__((0, 0), False),
            lambda b: b["present"].__setitem__((0, 2), False),
            lambda b: b.update(ecg_r=b["ecg_r"][..., :119]),
            lambda b: b.update(tab=b["tab"].double()),
        ]
        for mutation in mutations:
            batch = make_batch()
            mutation(batch)
            with self.assertRaises(ValueError):
                model(batch)


if __name__ == "__main__":
    unittest.main()
