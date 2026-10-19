"""Independent checks of the M1 data-randomness and paired-input contract."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_att_fusion.sampling import epoch_batches, make_data_generator, sample_batch


def partition(n=9, name="train", targets=True):
    """Give every row/view/channel/sample a distinguishable value."""
    row = torch.arange(n, dtype=torch.float32)[:, None, None, None] * 10000
    view = torch.arange(5, dtype=torch.float32)[None, :, None, None] * 1000
    time = torch.arange(120, dtype=torch.float32)[None, None, None, :] / 120
    def wave(channels):
        channel = torch.arange(channels, dtype=torch.float32)[None, None, :, None] * 10
        return row + view + channel + time
    arrays = {
        "ppg": wave(16), "ecg": wave(5), "acc": wave(3),
        "tab": torch.arange(n * 309, dtype=torch.float32).reshape(n, 309),
        "acc_sc": torch.arange(n * 7, dtype=torch.float32).reshape(n, 7),
        "ecg_ok": (torch.arange(n) % 3 != 0).to(torch.float32)[:, None],
    }
    if targets:
        arrays["y"] = torch.arange(n * 2, dtype=torch.float32).reshape(n, 2)
    return SimpleNamespace(
        name=name, ids=tuple(f"r{i}" for i in range(n)),
        subjects=tuple(f"s{i // 2}" for i in range(n)), arrays=arrays,
    )


class SamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def assert_same(self, actual, expected):
        self.assertEqual(set(actual), set(expected))
        for key in actual:
            if isinstance(actual[key], torch.Tensor):
                self.assertTrue(torch.equal(actual[key], expected[key]), key)
            else:
                self.assertEqual(actual[key], expected[key], key)

    def test_training_matches_independently_written_random_draw_oracle(self):
        data = partition()
        ix = torch.tensor([7, 0, 4, 2])
        oracle = torch.Generator().manual_seed(10002)
        count = len(ix)
        ppg_view = torch.randint(0, 5, (count,), generator=oracle)
        pair_view = torch.randint(0, 5, (count,), generator=oracle)
        acc_view = torch.randint(0, 5, (count,), generator=oracle)
        ppg = data.arrays["ppg"][ix, ppg_view] + 0.03 * torch.randn((count, 16, 120), generator=oracle)
        pair = data.arrays["ecg"][ix, pair_view] + 0.03 * torch.randn((count, 5, 120), generator=oracle)
        acc = data.arrays["acc"][ix, acc_view] + 0.03 * torch.randn((count, 3, 120), generator=oracle)
        ppg_keep = torch.rand(count, generator=oracle) > 0.15
        pair_keep = torch.rand(count, generator=oracle) > 0.15
        acc_keep = torch.rand(count, generator=oracle) > 0.15

        gen = make_data_generator(2)
        actual = sample_batch(data, ix, training=True, generator=gen)
        self.assertTrue(torch.equal(actual["ppg_morph"], ppg))
        self.assertTrue(torch.equal(torch.cat((actual["ecg_r"], actual["ppg_r"]), 1), pair))
        self.assertTrue(torch.equal(actual["acc"], acc))
        self.assertTrue(torch.equal(actual["view_indices"], torch.stack((ppg_view, pair_view, acc_view), 1)))
        expected_keep = torch.stack((torch.ones(count, dtype=torch.bool), ppg_keep, pair_keep, pair_keep, acc_keep), 1)
        self.assertTrue(torch.equal(actual["dropout_keep"], expected_keep))
        self.assertTrue(torch.equal(gen.get_state(), oracle.get_state()))

    def test_model_rng_cannot_change_batches_and_data_rng_does_not_change_global_state(self):
        data = partition()
        first = make_data_generator(0)
        second = make_data_generator(0)
        global_before = torch.random.get_rng_state().clone()
        expected = sample_batch(data, [1, 3, 5], training=True, generator=first)
        self.assertTrue(torch.equal(global_before, torch.random.get_rng_state()))
        torch.rand(113)
        actual = sample_batch(data, [1, 3, 5], training=True, generator=second)
        self.assert_same(actual, expected)

    def test_generator_state_restores_exact_batch_and_prepared_tensors_are_unchanged(self):
        data = partition()
        before = {key: value.clone() for key, value in data.arrays.items()}
        gen = make_data_generator(1)
        state = gen.get_state()
        expected = sample_batch(data, [0, 8, 4], training=True, generator=gen)
        gen.set_state(state)
        actual = sample_batch(data, [0, 8, 4], training=True, generator=gen)
        self.assert_same(actual, expected)
        for key, value in data.arrays.items():
            self.assertTrue(torch.equal(value, before[key]), key)

    def test_all_five_evaluation_views_are_paired_without_rng_consumption(self):
        data = partition(name="validation")
        gen = make_data_generator(2)
        before = gen.get_state().clone()
        global_before = torch.random.get_rng_state().clone()
        for view in range(5):
            actual = sample_batch(data, [8, 1, 0], training=False, view=view, generator=gen)
            self.assertTrue(torch.equal(actual["view_indices"], torch.full((3, 3), view)))
            self.assertTrue(torch.equal(actual["ecg_r"], data.arrays["ecg"][[8, 1, 0], view, :1]))
            self.assertTrue(torch.equal(actual["ppg_r"], data.arrays["ecg"][[8, 1, 0], view, 1:]))
            self.assertTrue(torch.equal(actual["ppg_morph"], data.arrays["ppg"][[8, 1, 0], view]))
            self.assertTrue(torch.equal(actual["acc"], data.arrays["acc"][[8, 1, 0], view]))
            self.assertTrue(bool(actual["dropout_keep"].all()))
            self.assertTrue(torch.equal(actual["present"], actual["availability"]))
        self.assertTrue(torch.equal(before, gen.get_state()))
        self.assertTrue(torch.equal(global_before, torch.random.get_rng_state()))

    def test_pair_selection_detects_independent_sampler_negative_control(self):
        data = partition(n=32)
        actual = sample_batch(data, list(range(32)), training=True, generator=make_data_generator(0))
        # Large sentinel spacing separates view identity from the small noise.
        ecg_view = torch.round((actual["ecg_r"][:, 0, 0] - torch.arange(32) * 10000) / 1000).long()
        ppg_view = torch.round((actual["ppg_r"][:, 0, 0] - torch.arange(32) * 10000 - 10) / 1000).long()
        self.assertTrue(torch.equal(ecg_view, ppg_view))
        self.assertTrue(torch.equal(ecg_view, actual["view_indices"][:, 1]))
        wrong_ppg_view = actual["view_indices"][:, 0]
        self.assertTrue(bool((wrong_ppg_view != ecg_view).any()))

    def test_synthetic_ecg_ppg_delay_survives_every_view(self):
        data = partition(n=2, name="validation")
        data.arrays["ecg"].zero_()
        for view in range(5):
            data.arrays["ecg"][:, view, 0, 20] = 1
            data.arrays["ecg"][:, view, 1:, 38 + view] = 1
            actual = sample_batch(data, [0, 1], training=False, view=view)
            ecg_peak = actual["ecg_r"].argmax(-1)
            ppg_peak = actual["ppg_r"].argmax(-1)
            self.assertTrue(bool(((ppg_peak - ecg_peak) == 18 + view).all()))

    def test_actual_missingness_and_group_dropout_are_separate_and_combined(self):
        data = partition(n=128)
        actual = sample_batch(data, list(range(128)), training=True, generator=make_data_generator(1))
        available = actual["availability"]
        keep = actual["dropout_keep"]
        self.assertTrue(bool(available[:, :2].all()))
        self.assertTrue(bool(keep[:, 0].all()))
        for column in (2, 3, 4):
            self.assertTrue(torch.equal(available[:, column], data.arrays["ecg_ok"][:, 0].bool()))
        self.assertTrue(torch.equal(keep[:, 2], keep[:, 3]))
        self.assertTrue(bool((keep[:, 2] != keep[:, 4]).any()))
        self.assertTrue(torch.equal(actual["present"], available & keep))
        self.assertTrue(bool((~available[:, 2] & keep[:, 2]).any()))
        self.assertTrue(bool((available[:, 2] & ~keep[:, 2]).any()))
        # Missingness/dropout must not erase inputs here; the model owns masking.
        self.assertTrue(bool(actual["ecg_r"][~actual["present"][:, 2]].abs().sum() > 0))

    def test_zero_acceleration_and_zero_morphology_do_not_infer_missingness(self):
        data = partition(n=2)
        data.arrays["acc"].zero_()
        data.arrays["ppg"].zero_()
        data.arrays["ecg_ok"].fill_(1)
        actual = sample_batch(data, [0, 1], training=False, view=0)
        self.assertTrue(bool(actual["availability"].all()))
        self.assertEqual(actual["acc"].count_nonzero().item(), 0)
        self.assertEqual(actual["ppg_morph"].count_nonzero().item(), 0)

    def test_dropout_boundary_preserves_upstream_strict_comparison(self):
        data = partition(n=3)
        with patch("bp_monitor_att_fusion.sampling.torch.rand", return_value=torch.full((3,), 0.15)):
            actual = sample_batch(data, [0, 1, 2], training=True, generator=make_data_generator(0))
        self.assertTrue(bool(actual["dropout_keep"][:, 0].all()))
        self.assertFalse(bool(actual["dropout_keep"][:, 1:].any()))

    def test_identity_target_alignment_and_optional_targets(self):
        data = partition()
        actual = sample_batch(data, [5, 1, 7], training=False, view=3)
        self.assertEqual(actual["ids"], ("r5", "r1", "r7"))
        self.assertEqual(actual["subjects"], ("s2", "s0", "s3"))
        for key in ("tab", "acc_sc", "y"):
            self.assertTrue(torch.equal(actual[key], data.arrays[key][[5, 1, 7]]))
        self.assertEqual(tuple(actual["ecg_r"].shape), (3, 1, 120))
        self.assertEqual(tuple(actual["ppg_r"].shape), (3, 4, 120))
        unlabelled = partition(name="test", targets=False)
        self.assertNotIn("y", sample_batch(unlabelled, [0], training=False, view=0))

    def test_epoch_draws_permutation_first_and_keeps_every_row(self):
        data = partition(n=11)
        oracle = make_data_generator(1)
        expected_order = torch.randperm(11, generator=oracle)
        expected = [sample_batch(data, expected_order[i:i + 4], training=True, generator=oracle) for i in range(0, 11, 4)]
        gen = make_data_generator(1)
        actual = list(epoch_batches(data, generator=gen, batch_size=4))
        self.assertEqual([len(batch["ids"]) for batch in actual], [4, 4, 3])
        self.assertEqual(sorted(i for batch in actual for i in batch["indices"].tolist()), list(range(11)))
        for observed, expected_batch in zip(actual, expected):
            self.assert_same(observed, expected_batch)
        self.assertTrue(torch.equal(gen.get_state(), oracle.get_state()))
        next_epoch = list(epoch_batches(data, generator=gen, batch_size=4))
        self.assertNotEqual([batch["ids"] for batch in actual], [batch["ids"] for batch in next_epoch])

    def test_training_and_evaluation_misuse_is_rejected(self):
        data = partition()
        for name in ("validation", "test"):
            other = partition(name=name)
            with self.assertRaisesRegex(ValueError, "only.*train"):
                sample_batch(other, [0], training=True, generator=make_data_generator(0))
            with self.assertRaisesRegex(ValueError, "only.*train"):
                list(epoch_batches(other, generator=make_data_generator(0)))
        with self.assertRaisesRegex(ValueError, "generator"):
            sample_batch(data, [0], training=True)
        with self.assertRaisesRegex(ValueError, "fixed view"):
            sample_batch(data, [0], training=True, generator=make_data_generator(0), view=0)
        for view in (None, -1, 5, 1.5, True):
            with self.subTest(view=view), self.assertRaisesRegex(ValueError, "integer view"):
                sample_batch(data, [0], training=False, view=view)
        for indices in ([], [0.5], [True], [-1], [9], [[0, 1]]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                sample_batch(data, indices, training=False, view=0)
        for size in (0, -1, True, 1.5):
            with self.subTest(size=size), self.assertRaises(ValueError):
                list(epoch_batches(data, generator=make_data_generator(0), batch_size=size))
        for seed in (-1, True, 0.5):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                make_data_generator(seed)

    def test_malformed_prepared_inputs_are_rejected(self):
        for field, value in (("ecg", torch.zeros(9, 5, 4, 120)), ("tab", torch.zeros(9, 309, dtype=torch.float64))):
            data = partition()
            data.arrays[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                sample_batch(data, [0], training=False, view=0)
        data = partition()
        data.arrays["ecg_ok"][0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "binary"):
            sample_batch(data, [0], training=False, view=0)


if __name__ == "__main__":
    unittest.main()
