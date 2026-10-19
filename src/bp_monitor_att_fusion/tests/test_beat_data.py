"""BS2 scientific input tests using synthetic signals, with no participant I/O."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_att_fusion.beat_data import (
    BeatRecord, effective_quality_mask, epoch_beat_batches, make_beat_generator,
    normalize_beat_pool, prepare_beat_partition, sample_beat_batch,
    selected_beat_indices, validate_record,
)
from bp_monitor_att_fusion.data import PreparedPartition
from bp_monitor_att_fusion.sampling import epoch_batches, make_data_generator, sample_batch


def context(count=4, name="train"):
    row = torch.arange(count, dtype=torch.float32)[:, None, None, None] * 10
    view = torch.arange(5, dtype=torch.float32)[None, :, None, None]
    time = torch.arange(120, dtype=torch.float32)[None, None, None, :] / 120
    def wave(channels):
        return row + view + time + torch.arange(channels)[None, None, :, None] / 100
    return PreparedPartition(name, tuple(f"r{i}" for i in range(count)),
        tuple(f"s{i // 2}" for i in range(count)), {
            "ppg": wave(16), "ecg": wave(5), "acc": wave(3),
            "tab": torch.arange(count * 309, dtype=torch.float32).reshape(count, 309),
            "acc_sc": torch.arange(count * 7, dtype=torch.float32).reshape(count, 7),
            "ecg_ok": torch.ones((count, 1), dtype=torch.float32),
            "y": torch.arange(count * 2, dtype=torch.float32).reshape(count, 2),
        })


def record(index=0, count=40, scores=None):
    samples = np.arange(120, dtype=np.float64)
    signal = np.zeros((count, 5, 120), dtype=np.float64)
    for beat in range(count):
        signal[beat, 0] = (1 + beat / 10) * np.exp(-((samples - 20) / 2) ** 2)
        for channel in range(1, 5):
            signal[beat, channel] = ((1 + beat / 10) * channel
                * np.exp(-((samples - 20 - 4 * channel) / 5) ** 2) + channel / 3)
    values = np.full(count, 0.9, dtype=np.float64) if scores is None else np.asarray(scores, np.float64)
    passed, effective, fallback = effective_quality_mask(values)
    return BeatRecord(f"r{index}", f"s{index // 2}", signal.astype(np.float16),
                      103 + np.arange(count, dtype=np.int64) * 473,
                      values, passed, effective, bool(count),
                      "direct" if count else "unavailable", fallback,
                      None if count else "no_usable_r_reference")


def prepared(counts=(40, 20, 0, 65), name="train"):
    data = context(len(counts), name)
    records = {f"r{i}": record(i, count) for i, count in enumerate(counts)}
    return prepare_beat_partition(data, records), records


class BeatDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def assert_context_equal(self, actual, expected):
        for key, value in expected.items():
            if isinstance(value, torch.Tensor):
                self.assertTrue(torch.equal(actual[key], value), key)
            else:
                self.assertEqual(actual[key], value, key)

    def test_strict_quality_threshold_and_nonfinite_values(self):
        values = np.array([0.7, np.nextafter(0.7, 1), 0.95, 0.8, np.nan, np.inf, -np.inf])
        passed, effective, fallback = effective_quality_mask(values)
        np.testing.assert_array_equal(passed, [False, True, True, True, False, False, False])
        np.testing.assert_array_equal(effective, passed)
        self.assertFalse(fallback)

    def test_quality_fallback_keeps_original_beats_without_averaging(self):
        original = record(0, 5, [0.9, 0.7, np.nan, 0.4, 0.8])
        self.assertTrue(original.fallback)
        self.assertTrue(original.effective_mask.all())
        result = prepare_beat_partition(context(1), {"r0": original})
        self.assertEqual(result.waveforms[0].shape, (5, 5, 120))
        self.assertFalse(np.array_equal(result.waveforms[0][0], result.waveforms[0][1]))
        self.assertEqual(result.metadata[0]["quality_passing_beats"], 2)

    def test_empty_quality_pool_is_not_a_fallback(self):
        passed, effective, fallback = effective_quality_mask(np.empty(0, np.float64))
        self.assertEqual(passed.shape, (0,))
        self.assertEqual(effective.shape, (0,))
        self.assertFalse(fallback)
        validate_record(record(count=0))

    def test_record_schema_and_quality_contradictions_are_rejected(self):
        original = record(count=4)
        invalid = [
            replace(original, windows=original.windows.astype(np.float32)),
            replace(original, centers=original.centers.astype(np.int32)),
            replace(original, quality_scores=original.quality_scores.astype(np.float32)),
            replace(original, quality_pass=np.zeros(4, bool)),
            replace(original, effective_mask=np.zeros(4, bool)),
            replace(original, fallback=True), replace(original, available=False),
            replace(original, reference_mode="unavailable"),
            replace(original, reference_mode="estimated"),
            replace(original, failure_reason="failed"),
            replace(original, recording_id=""), replace(record(count=0), failure_reason=None),
        ]
        for item in invalid:
            with self.subTest(item=item.reference_mode, dtype=item.windows.dtype):
                with self.assertRaises(ValueError):
                    validate_record(item)

    def test_duplicate_decreasing_negative_and_nonfinite_inputs_stop(self):
        original = record(count=4)
        for centers in ([103, 103, 1000, 1500], [103, 1000, 800, 1500], [-1, 300, 600, 900]):
            with self.subTest(centers=centers), self.assertRaisesRegex(ValueError, "strictly increasing"):
                validate_record(replace(original, centers=np.asarray(centers, np.int64)))
        broken = original.windows.copy()
        broken[0, 0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_record(replace(original, windows=broken))

    def test_normalization_uses_float16_loaded_full_pool_and_population_std(self):
        windows = record(count=7).windows
        before = windows.copy()
        normalized, stats = normalize_beat_pool(windows)
        oracle = windows.astype(np.float32).astype(np.float64)
        ecg_scale = np.max(np.abs(oracle[:, 0])) + 1e-6
        means = oracle[:, 1:].mean(axis=(0, 2))
        stds = oracle[:, 1:].std(axis=(0, 2), ddof=0)
        oracle[:, 0] /= ecg_scale
        oracle[:, 1:] = (oracle[:, 1:] - means[None, :, None]) / (stds[None, :, None] + 1e-6)
        np.testing.assert_array_equal(normalized, oracle.astype(np.float32))
        np.testing.assert_array_equal(windows, before)
        self.assertEqual(stats["ecg_divisor"], ecg_scale)
        self.assertEqual(stats["ppg_mean"], means.tolist())
        self.assertEqual(stats["ppg_std"], stds.tolist())
        self.assertEqual(stats["pool_beats"], 7)

    def test_normalization_does_not_center_ecg_or_reject_constant_channels(self):
        windows = np.ones((3, 5, 120), np.float16) * 4
        windows[:, 0] = 2
        normalized, stats = normalize_beat_pool(windows)
        self.assertTrue((normalized[:, 0] > 0.99).all())
        self.assertEqual(np.count_nonzero(normalized[:, 1:]), 0)
        self.assertEqual(stats["ppg_std"], [0.0] * 4)
        empty, empty_stats = normalize_beat_pool(np.empty((0, 5, 120), np.float16))
        self.assertEqual(empty.shape, (0, 5, 120))
        self.assertIsNone(empty_stats["ecg_divisor"])

    def test_common_normalization_preserves_amplitude_ratios_and_event_delay(self):
        windows = np.zeros((3, 5, 120), np.float16)
        for beat, amplitude in enumerate((1, 2, 4)):
            windows[beat, 0, 20] = amplitude
            windows[beat, 1:, 39] = amplitude
        normalized, _ = normalize_beat_pool(windows)
        peak_to_peak = np.ptp(normalized[:, 1], axis=1)
        np.testing.assert_allclose(peak_to_peak / peak_to_peak[0], [1, 2, 4], rtol=1e-7)
        np.testing.assert_array_equal(normalized[:, 1:].argmax(-1) - normalized[:, :1].argmax(-1), 19)
        # A per-beat alternative would erase exactly the variation being tested.
        wrong = windows[:, 0] / np.abs(windows[:, 0]).max(axis=1)[:, None]
        np.testing.assert_array_equal(wrong.max(axis=1), [1, 1, 1])

    def test_quality_selection_precedes_full_pool_normalization(self):
        original = record(count=6, scores=[0.9, 0.8, 0.1, 0.95, 0.2, 0.9])
        original.windows[2] = 60000
        actual = prepare_beat_partition(context(1), {"r0": original})
        expected, _ = normalize_beat_pool(original.windows[[0, 1, 3, 5]])
        np.testing.assert_array_equal(actual.waveforms[0], expected)
        np.testing.assert_array_equal(actual.cache_indices[0], [0, 1, 3, 5])
        self.assertLess(actual.normalization[0]["ecg_max_abs"], 10)

    def test_k_selection_does_not_refit_normalization_on_selected_beats(self):
        original = record(count=64)
        # Evaluation chooses even ranks for N=64, so this large odd-rank beat is omitted.
        original.windows[63, 0, 20] = 5000
        data = prepare_beat_partition(context(1), {"r0": original})
        batch = sample_beat_batch(data, [0], training=False, view=0)
        self.assertEqual(data.normalization[0]["ecg_max_abs"], 5000)
        self.assertNotIn(63, batch["beat_pool_indices"][0].tolist())
        self.assertLess(float(batch["beat_waveforms"][0, :, 0].max()), 0.01)

    def test_prepare_joins_context_order_and_keeps_targets_and_empty_rows(self):
        data, records = prepared()
        self.assertEqual(data.ids, tuple(records))
        self.assertEqual(data.subjects, data.context.subjects)
        self.assertEqual(data.waveforms[2].shape, (0, 5, 120))
        self.assertFalse(data.availability[2])
        batch = sample_beat_batch(data, [3, 2, 0], training=False, view=1)
        self.assertEqual(batch["ids"], ("r3", "r2", "r0"))
        self.assertTrue(torch.equal(batch["y"], data.context.arrays["y"][[3, 2, 0]]))

    def test_other_partition_records_are_not_read_or_fitted(self):
        records = {"r0": record(0, 40), "validation_bad": object()}
        with patch("bp_monitor_att_fusion.data.fit_preprocessing", side_effect=AssertionError("no fit")):
            train = prepare_beat_partition(context(1), records)
            valid = prepare_beat_partition(context(1, "validation"), records)
        np.testing.assert_array_equal(train.waveforms[0], valid.waveforms[0])

    def test_cache_context_identity_and_availability_contradictions_stop(self):
        original = record(count=40)
        for wrong in (replace(original, recording_id="other"), replace(original, subject_id="other")):
            with self.assertRaisesRegex(ValueError, "identity"):
                prepare_beat_partition(context(1), {"r0": wrong})
        missing = context(1)
        missing.arrays["ecg_ok"].zero_()
        with self.assertRaisesRegex(ValueError, "ecg_ok"):
            prepare_beat_partition(missing, {"r0": original})
        with self.assertRaisesRegex(ValueError, "cover"):
            prepare_beat_partition(context(1), {})
        with self.assertRaisesRegex(ValueError, "test is inventory-only"):
            prepare_beat_partition(context(1, "test"), {"r0": original})

    def test_zero_waveforms_with_valid_reference_stay_available(self):
        original = record(count=3)
        original.windows[:] = 0
        data = prepare_beat_partition(context(1), {"r0": original})
        batch = sample_beat_batch(data, [0], training=False, view=0)
        self.assertTrue(batch["beat_availability"].item())
        self.assertEqual(batch["beat_valid_mask"].sum().item(), 3)
        self.assertEqual(batch["beat_waveforms"].count_nonzero().item(), 0)

    def test_rank_bin_formula_edges_midpoints_and_training_upper_bound(self):
        for count in (0, 1, 31, 32, 33, 64, 71, 116):
            left = np.array([j * count // 32 for j in range(32)])
            right = np.array([(j + 1) * count // 32 for j in range(32)])
            expected = np.arange(count) if count <= 32 else (left + right - 1) // 2
            np.testing.assert_array_equal(selected_beat_indices(count), expected)
            if count > 32:
                np.testing.assert_array_equal(selected_beat_indices(count, uniforms=np.zeros(32)), left)
                np.testing.assert_array_equal(selected_beat_indices(count,
                    uniforms=np.full(32, np.nextafter(1.0, 0))), right - 1)
                self.assertTrue((np.diff(expected) > 0).all())

    def test_training_draw_oracle_includes_short_empty_and_dropped_rows(self):
        data, _ = prepared((70, 3, 0, 45))
        beat_gen = make_beat_generator(1)
        oracle = torch.Generator().manual_seed(40001)
        draws = torch.rand((4, 32), dtype=torch.float64, generator=oracle).numpy()
        batch = sample_beat_batch(data, [2, 0, 1, 3], training=True,
            context_generator=make_data_generator(1), beat_generator=beat_gen)
        for row, source in enumerate((2, 0, 1, 3)):
            n = len(data.waveforms[source])
            if n <= 32:
                expected = np.arange(n)
            else:
                expected = np.array([j * n // 32 + int(np.floor(draws[row, j]
                    * ((j + 1) * n // 32 - j * n // 32))) for j in range(32)])
            np.testing.assert_array_equal(batch["beat_pool_indices"][row, :len(expected)], expected)
            np.testing.assert_array_equal(batch["beat_waveforms"][row, :len(expected)],
                                          data.waveforms[source][expected])
        self.assertTrue(torch.equal(beat_gen.get_state(), oracle.get_state()))

    def test_short_sequences_pad_without_repeating_beats_and_keep_physical_times(self):
        data, _ = prepared((20, 0))
        batch = sample_beat_batch(data, [0, 1], training=False, view=3)
        self.assertEqual(tuple(batch["beat_waveforms"].shape), (2, 32, 5, 120))
        self.assertEqual(batch["beat_timestamps"].dtype, torch.float64)
        self.assertEqual(batch["beat_valid_mask"].sum(1).tolist(), [20, 0])
        self.assertEqual(batch["beat_waveforms"][0, 20:].count_nonzero().item(), 0)
        self.assertTrue(bool((batch["beat_centers"][0, 20:] == -1).all()))
        self.assertTrue(bool((batch["beat_pool_indices"][1] == -1).all()))
        np.testing.assert_array_equal(batch["beat_timestamps"][0, :20],
                                      (103 + np.arange(20) * 473) / 500)
        self.assertEqual(batch["beat_timestamps"][0, 0].item(), 0.206)

    def test_quality_gaps_and_original_window_indices_survive_sampling(self):
        original = record(count=7, scores=[0.95, 0.2, 0.8, 0.1, 0.9, 0.2, 0.85])
        data = prepare_beat_partition(context(1), {"r0": original})
        batch = sample_beat_batch(data, [0], training=False, view=0)
        np.testing.assert_array_equal(batch["beat_cache_indices"][0, :4], [0, 2, 4, 6])
        np.testing.assert_array_equal(batch["beat_centers"][0, :4], original.centers[[0, 2, 4, 6]])
        np.testing.assert_allclose(np.diff(batch["beat_timestamps"][0, :4]), 946 / 500, rtol=1e-15)

    def test_context_rng_stream_and_outputs_are_exactly_unchanged(self):
        data, _ = prepared()
        old_rng, new_rng = make_data_generator(2), make_data_generator(2)
        old = sample_batch(data.context, [1, 0, 3, 2], training=True, generator=old_rng)
        new = sample_beat_batch(data, [1, 0, 3, 2], training=True,
            context_generator=new_rng, beat_generator=make_beat_generator(2))
        self.assert_context_equal(new, old)
        self.assertTrue(torch.equal(new_rng.get_state(), old_rng.get_state()))

    def test_beat_dropout_shares_pair_decision_and_does_not_skip_draws(self):
        data, _ = prepared((40,) * 48)
        beat_gen = make_beat_generator(2)
        oracle = make_beat_generator(2)
        torch.rand((48, 32), dtype=torch.float64, generator=oracle)
        batch = sample_beat_batch(data, list(range(48)), training=True,
            context_generator=make_data_generator(2), beat_generator=beat_gen)
        self.assertTrue(torch.equal(batch["beat_dropout_keep"], batch["dropout_keep"][:, 2]))
        self.assertTrue(torch.equal(batch["beat_dropout_keep"], batch["dropout_keep"][:, 3]))
        self.assertTrue(bool((~batch["beat_dropout_keep"]).any()))
        self.assertTrue(torch.equal(batch["beat_present"], batch["beat_availability"] & batch["beat_dropout_keep"]))
        self.assertTrue(bool(batch["beat_valid_mask"].all()))
        self.assertTrue(torch.equal(beat_gen.get_state(), oracle.get_state()))

    def test_inference_reuses_whole_minute_across_views_without_rng_consumption(self):
        data, _ = prepared(name="validation")
        context_rng, beat_rng = make_data_generator(0), make_beat_generator(0)
        context_before, beat_before = context_rng.get_state(), beat_rng.get_state()
        global_before = torch.random.get_rng_state()
        batches = [sample_beat_batch(data, [0, 1, 2], training=False,
            context_generator=context_rng, beat_generator=beat_rng, view=view) for view in range(5)]
        for batch in batches:
            for key in ("beat_waveforms", "beat_timestamps", "beat_valid_mask", "beat_centers"):
                self.assertTrue(torch.equal(batch[key], batches[0][key]), key)
            self.assertTrue(torch.equal(batch["beat_present"], batch["beat_availability"]))
        self.assertTrue(torch.equal(context_before, context_rng.get_state()))
        self.assertTrue(torch.equal(beat_before, beat_rng.get_state()))
        self.assertTrue(torch.equal(global_before, torch.random.get_rng_state()))

    def test_independent_rng_state_restore_reproduces_complete_batch(self):
        data, _ = prepared()
        context_rng, beat_rng = make_data_generator(2), make_beat_generator(2)
        context_state, beat_state = context_rng.get_state(), beat_rng.get_state()
        global_before = torch.random.get_rng_state()
        one = sample_beat_batch(data, [0, 2, 3], training=True,
            context_generator=context_rng, beat_generator=beat_rng)
        self.assertTrue(torch.equal(global_before, torch.random.get_rng_state()))
        context_rng.set_state(context_state)
        beat_rng.set_state(beat_state)
        torch.rand(17)  # Model RNG must not affect either data stream.
        two = sample_beat_batch(data, [0, 2, 3], training=True,
            context_generator=context_rng, beat_generator=beat_rng)
        self.assert_context_equal(two, one)

    def test_prepared_and_cached_arrays_are_unchanged_by_sampling(self):
        data, records = prepared()
        context_before = {key: value.clone() for key, value in data.context.arrays.items()}
        beat_before = [value.copy() for value in data.waveforms]
        cache_before = {key: value.windows.copy() for key, value in records.items()}
        batch = sample_beat_batch(data, [0, 1, 2], training=True,
            context_generator=make_data_generator(0), beat_generator=make_beat_generator(0))
        batch["beat_waveforms"].zero_()
        for key, value in data.context.arrays.items():
            self.assertTrue(torch.equal(value, context_before[key]))
        for actual, before in zip(data.waveforms, beat_before):
            np.testing.assert_array_equal(actual, before)
            self.assertFalse(actual.flags.writeable)
        for key, value in records.items():
            np.testing.assert_array_equal(value.windows, cache_before[key])

    def test_epoch_order_context_draws_and_last_batch_match_M2(self):
        data, _ = prepared((40, 3, 0, 50, 35, 17, 61))
        old_rng, new_rng = make_data_generator(1), make_data_generator(1)
        expected = list(epoch_batches(data.context, generator=old_rng, batch_size=3))
        actual = list(epoch_beat_batches(data, context_generator=new_rng,
                                        beat_generator=make_beat_generator(1), batch_size=3))
        self.assertEqual([len(batch["ids"]) for batch in actual], [3, 3, 1])
        for new, old in zip(actual, expected):
            self.assert_context_equal(new, old)
        self.assertTrue(torch.equal(new_rng.get_state(), old_rng.get_state()))
        self.assertEqual(sorted(i for batch in actual for i in batch["indices"].tolist()), list(range(7)))

    def test_invalid_seeds_uniforms_generators_and_partition_modes_are_rejected(self):
        for seed in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                make_beat_generator(seed)
        for uniforms in (np.ones(32), np.zeros(32, np.float32), np.zeros(31), np.full(32, np.nan)):
            with self.assertRaises(ValueError):
                selected_beat_indices(40, uniforms=uniforms)
        for count in (True, -1, 3.4):
            with self.assertRaises(ValueError):
                selected_beat_indices(count)
        data, _ = prepared()
        same = make_beat_generator(1)
        with self.assertRaisesRegex(ValueError, "separate"):
            sample_beat_batch(data, [0], training=True, context_generator=same, beat_generator=same)
        with self.assertRaisesRegex(ValueError, "generator"):
            sample_beat_batch(data, [0], training=True, context_generator=make_data_generator(0))
        valid, _ = prepared(name="validation")
        with self.assertRaisesRegex(ValueError, "only.*train"):
            sample_beat_batch(valid, [0], training=True,
                context_generator=make_data_generator(0), beat_generator=make_beat_generator(0))
        with self.assertRaisesRegex(ValueError, "only.*train"):
            list(epoch_beat_batches(valid, context_generator=make_data_generator(0),
                                    beat_generator=make_beat_generator(0)))


if __name__ == "__main__":
    unittest.main()
