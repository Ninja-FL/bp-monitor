"""Independent examples for recording-weighted metrics and subject bootstrap."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bp_monitor_att_fusion.comparison import (  # noqa: E402
    BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, TOLERANCE, VARIANTS, _decision, analyze,
)


def predictions(global_prediction, temporal_prediction):
    return {
        VARIANTS[0]: {seed: np.asarray(global_prediction, dtype=np.float32).copy() for seed in range(3)},
        VARIANTS[1]: {seed: np.asarray(temporal_prediction, dtype=np.float32).copy() for seed in range(3)},
    }


class ComparisonTests(unittest.TestCase):
    def test_scores_mean_predictions_not_mean_seed_scores(self):
        p = predictions([[2.0, 4.0]], [[1.0, 1.0]])
        p[VARIANTS[0]][1] *= -1
        p[VARIANTS[0]][2] *= 0
        result, _ = analyze(p, np.zeros((1, 2)), ["subject"])
        metrics = result["variants"][VARIANTS[0]]
        self.assertAlmostEqual(metrics["per_seed"]["0"]["weighted_mae"], 2.8)
        self.assertAlmostEqual(metrics["per_seed"]["1"]["weighted_mae"], 2.8)
        self.assertEqual(metrics["ensemble"]["weighted_mae"], 0.0)
        self.assertEqual(result["contrast"]["ensemble"]["weighted_mae"], 1.0)

    def test_seed_prediction_mean_uses_float64_before_aggregation(self):
        p = predictions([[0.0, 0.0]], [[0.0, 0.0]])
        p[VARIANTS[0]][0][:] = 2**24
        p[VARIANTS[0]][1][:] = 1
        p[VARIANTS[0]][2][:] = -(2**24)
        result, _ = analyze(p, np.zeros((1, 2)), ["subject"])
        self.assertEqual(result["variants"][VARIANTS[0]]["ensemble"]["sbp_mae"], 1 / 3)
        self.assertEqual(result["variants"][VARIANTS[0]]["ensemble"]["dbp_mae"], 1 / 3)

    def test_unequal_record_counts_receive_recording_weights_in_every_draw(self):
        target = np.zeros((4, 2))
        temporal = np.array([[10.0, 10.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
        result, delta = analyze(predictions(target, temporal), target, ["b", "a", "a", "a"])
        self.assertEqual(result["contrast"]["ensemble"]["weighted_mae"], 3.25)
        self.assertEqual(set(delta), {1.0, 3.25, 10.0})
        self.assertNotIn(5.5, delta)  # Equal weighting of subject MAEs is wrong.
        draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, 2, size=(BOOTSTRAP_DRAWS, 2))
        for sampled, actual in zip(draws, delta):
            numerator = sum(3.0 if index == 0 else 10.0 for index in sampled)
            denominator = sum(3 if index == 0 else 1 for index in sampled)
            self.assertEqual(actual, numerator / denominator)

    def test_bootstrap_matches_independent_expansion_of_every_sampled_record(self):
        rng = np.random.default_rng(58)
        target = rng.normal(size=(7, 2)) + [120, 80]
        subject = ("z", "b", "z", "a", "a", "z", "a")
        p = {
            variant: {seed: target + rng.normal(scale=seed + 1, size=(7, 2)) for seed in range(3)}
            for variant in VARIANTS
        }
        result, actual = analyze(p, target, subject)
        ordered = sorted(set(subject))
        groups = [np.flatnonzero(np.array(subject) == name) for name in ordered]
        reference_rng = np.random.default_rng(BOOTSTRAP_SEED)
        expected = np.empty(BOOTSTRAP_DRAWS)
        ensemble = {variant: sum(p[variant][seed] for seed in range(3)) / 3 for variant in VARIANTS}
        for draw in range(BOOTSTRAP_DRAWS):
            selected = reference_rng.choice(len(groups), size=len(groups), replace=True)
            rows = np.concatenate([groups[index] for index in selected])
            mae = {
                variant: np.mean(np.abs(ensemble[variant][rows] - target[rows]), axis=0)
                for variant in VARIANTS
            }
            expected[draw] = 0.6 * (mae[VARIANTS[1]][0] - mae[VARIANTS[0]][0]) + 0.4 * (mae[VARIANTS[1]][1] - mae[VARIANTS[0]][1])
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            result["contrast"]["bootstrap"]["interval95"],
            np.percentile(expected, [2.5, 97.5], method="linear"), atol=1e-12, rtol=0,
        )

    def test_single_subject_bootstrap_retains_all_recordings(self):
        target = np.zeros((3, 2))
        p = predictions(target, [[1.0, 2.0], [4.0, 3.0], [0.0, 7.0]])
        result, delta = analyze(p, target, [1, 1, 1])
        expected = 0.6 * (5 / 3) + 0.4 * 4
        np.testing.assert_allclose(delta, expected, atol=1e-15, rtol=0)
        self.assertEqual(result["counts"]["subjects"], 1)

    def test_sorted_subject_order_is_independent_of_first_record_occurrence(self):
        target = np.zeros((4, 2))
        p = predictions(target, [[10.0, 10.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
        a, delta_a = analyze(p, target, ["z", "a", "a", "a"])
        order = [3, 2, 1, 0]
        reordered = {v: {s: value[order] for s, value in by_seed.items()} for v, by_seed in p.items()}
        b, delta_b = analyze(reordered, target[order], ["a", "a", "a", "z"])
        self.assertEqual(a, b)
        np.testing.assert_array_equal(delta_a, delta_b)

    def test_promising_requires_favorable_interval_seeds_and_both_targets(self):
        target = np.zeros((3, 2))
        p = predictions(np.ones((3, 2)), target)
        result, delta = analyze(p, target, ["a", "b", "c"])
        decision = result["contrast"]["decision"]
        self.assertEqual(decision["outcome"], "promising")
        self.assertEqual(decision["improving_seed_count"], 3)
        self.assertTrue(decision["temporal_qualifies_for_separately_scoped_follow_up"])
        self.assertFalse(decision["automatic_additional_training"])
        np.testing.assert_array_equal(delta, np.full(BOOTSTRAP_DRAWS, -1.0))

    def test_negative_direction_favors_global(self):
        target = np.zeros((3, 2))
        result, delta = analyze(predictions(target, np.ones((3, 2))), target, ["a", "b", "c"])
        self.assertEqual(result["contrast"]["decision"]["outcome"], "negative")
        self.assertEqual(result["contrast"]["ensemble"]["weighted_mae"], 1.0)
        np.testing.assert_array_equal(delta, np.ones(BOOTSTRAP_DRAWS))

    def test_identical_predictions_produce_zero_interval_and_inconclusive_tie(self):
        target = np.zeros((3, 2))
        result, delta = analyze(predictions(target + 1, target + 1), target, ["a", "a", "b"])
        self.assertEqual(result["contrast"]["decision"]["outcome"], "inconclusive")
        self.assertEqual(result["contrast"]["bootstrap"]["interval95"], [0.0, 0.0])
        np.testing.assert_array_equal(delta, np.zeros(BOOTSTRAP_DRAWS))

    def test_one_improving_seed_is_inconclusive_despite_better_ensemble(self):
        target = np.zeros((2, 2))
        p = predictions(target + 1, target)
        p[VARIANTS[1]][1][:] = 1.1
        p[VARIANTS[1]][2][:] = 1.1
        result, _ = analyze(p, target, ["a", "b"])
        decision = result["contrast"]["decision"]
        self.assertLess(result["contrast"]["ensemble"]["weighted_mae"], 0)
        self.assertLess(result["contrast"]["bootstrap"]["interval95"][1], 0)
        self.assertEqual(decision["improving_seed_count"], 1)
        self.assertEqual(decision["outcome"], "inconclusive")

    def test_worsening_one_target_is_inconclusive_despite_weighted_improvement(self):
        target = np.zeros((2, 2))
        result, _ = analyze(predictions([[3, 0], [3, 0]], [[0, 1], [0, 1]]), target, ["a", "b"])
        self.assertLess(result["contrast"]["ensemble"]["weighted_mae"], 0)
        self.assertGreater(result["contrast"]["ensemble"]["dbp_mae"], 0)
        self.assertEqual(result["contrast"]["decision"]["outcome"], "inconclusive")

    def test_overlap_interval_is_inconclusive(self):
        target = np.zeros((2, 2))
        result, _ = analyze(predictions([[2, 2], [0, 0]], [[0, 0], [2, 2]]), target, ["a", "b"])
        self.assertEqual(result["contrast"]["bootstrap"]["interval95"], [-2.0, 2.0])
        self.assertEqual(result["contrast"]["decision"]["outcome"], "inconclusive")

    def test_tolerance_boundaries_use_strict_improvements_and_nonstrict_target_gate(self):
        target_difference = {"sbp_mae": -1.0, "dbp_mae": TOLERANCE, "weighted_mae": -0.6}
        just_below = np.nextafter(-TOLERANCE, -np.inf)
        self.assertEqual(_decision([-1, -TOLERANCE], [-1, -1, 0], target_difference)["outcome"], "inconclusive")
        self.assertEqual(_decision([-1, just_below], [-1, -1, 0], target_difference)["outcome"], "promising")
        self.assertEqual(_decision([-1, -0.1], [-1, -TOLERANCE, 0], target_difference)["outcome"], "inconclusive")
        self.assertEqual(_decision([TOLERANCE, 1], [1, 1, 1], target_difference)["outcome"], "inconclusive")
        self.assertEqual(_decision([np.nextafter(TOLERANCE, np.inf), 1], [1, 1, 1], target_difference)["outcome"], "negative")
        target_difference["dbp_mae"] = np.nextafter(TOLERANCE, np.inf)
        self.assertEqual(_decision([-1, -0.1], [-1, -1, 0], target_difference)["outcome"], "inconclusive")

    def test_historical_predictions_are_context_and_cannot_change_selection(self):
        target = np.zeros((3, 2))
        p = predictions(target + 2, target + 1)
        base, delta = analyze(p, target, ["a", "b", "c"])
        result, other_delta = analyze(p, target, ["a", "b", "c"], historical=target + 100)
        self.assertEqual(base["contrast"], result["contrast"])
        np.testing.assert_array_equal(delta, other_delta)
        self.assertFalse(result["historical"]["selection_candidate"])
        self.assertEqual(result["historical"]["metrics"]["weighted_mae"], 100.0)

    def test_summary_is_json_safe_and_contains_no_individual_ids_or_values(self):
        target = np.array([[129.73453, 81.34539]])
        result, delta = analyze(predictions(target, target), target, ["secret_subject_532"])
        encoded = json.dumps(result, allow_nan=False)
        self.assertNotIn("secret_subject_532", encoded)
        self.assertNotIn("129.73453", encoded)
        self.assertEqual(delta.dtype, np.float64)
        self.assertEqual(delta.shape, (10000,))

    def test_repeatability_does_not_consume_global_rng_or_modify_inputs(self):
        target = np.zeros((4, 2))
        p = predictions(target + 2, target + 1)
        saved = copy.deepcopy(p)
        np.random.seed(124)
        state = np.random.get_state()
        a, delta_a = analyze(p, target, [1, 2, 2, 3])
        current = np.random.get_state()
        self.assertEqual(state[0], current[0])
        np.testing.assert_array_equal(state[1], current[1])
        self.assertEqual(state[2:], current[2:])
        b, delta_b = analyze(p, target, [1, 2, 2, 3])
        self.assertEqual(a, b)
        np.testing.assert_array_equal(delta_a, delta_b)
        for variant in VARIANTS:
            for seed in range(3):
                np.testing.assert_array_equal(p[variant][seed], saved[variant][seed])

    def test_rejects_incomplete_or_extra_variants_and_seed_sets(self):
        target = np.zeros((2, 2))
        p = predictions(target, target)
        invalid = [None, {}, {VARIANTS[0]: p[VARIANTS[0]]}, {**p, "extra": p[VARIANTS[0]]}]
        for by_seed in ({0: target, 1: target}, {0: target, 1: target, 2: target, 3: target}, {False: target, 1: target, 2: target}, {"0": target, "1": target, "2": target}, None):
            invalid.append({VARIANTS[0]: by_seed, VARIANTS[1]: p[VARIANTS[1]]})
        for value in invalid:
            with self.subTest(value=type(value)):
                with self.assertRaises(ValueError):
                    analyze(value, target, ["a", "b"])

    def test_rejects_malformed_nonfinite_nonfloat_and_misaligned_arrays(self):
        target = np.zeros((2, 2))
        values = [
            np.zeros(2), np.zeros((0, 2)), np.zeros((2, 3)), np.zeros((3, 2)),
            np.full((2, 2), np.nan), np.full((2, 2), np.inf),
            np.zeros((2, 2), dtype=int), np.zeros((2, 2), dtype=complex),
            np.full((2, 2), "0"),
        ]
        for value in values:
            p = predictions(target, target)
            p[VARIANTS[0]][0] = value
            with self.assertRaises(ValueError):
                analyze(p, target, ["a", "b"])
        for value in values:
            with self.assertRaises(ValueError):
                analyze(predictions(target, target), target, ["a", "b"], historical=value)
        with self.assertRaises(ValueError):
            analyze(predictions(target, target), np.full((2, 2), np.nan), ["a", "b"])

    def test_rejects_bad_subject_id_contract(self):
        target = np.zeros((2, 2))
        for subject in ("ab", None, ["a"], ["a", "b", "c"], [None, None], ["a", 1], [True, False], ["", "a"], [float("nan"), 1.0], [["a"], ["b"]]):
            with self.assertRaises(ValueError):
                analyze(predictions(target, target), target, subject)

    def test_finite_input_overflow_is_rejected_before_writing_invalid_summary(self):
        target = np.full((2, 2), -1e308)
        p = {v: {seed: np.full((2, 2), 1e308) for seed in range(3)} for v in VARIANTS}
        with self.assertRaises(ValueError):
            analyze(p, target, ["a", "b"])


if __name__ == "__main__":
    unittest.main()
