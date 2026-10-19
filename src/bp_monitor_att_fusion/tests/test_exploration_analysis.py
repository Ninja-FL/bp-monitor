"""Independent numerical and selection examples for the extra M4 analysis."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bp_monitor_att_fusion.exploration_analysis import (  # noqa: E402
    BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, EPOCHS, METRICS, RATES, TOLERANCE,
    VARIANTS, _best_epoch, analyze,
)


def fixture(train_rows=3, validation_rows=4):
    targets = {"train": np.zeros((train_rows, 2)), "validation": np.zeros((validation_rows, 2))}
    predictions = {
        rate: {variant: {seed: {
            part: np.zeros((EPOCHS, len(target), 2), dtype=np.float32)
            for part, target in targets.items()
        } for seed in range(3)} for variant in VARIANTS} for rate in RATES
    }
    return predictions, targets, [str(x // 2) for x in range(validation_rows)]


class ExplorationAnalysisTests(unittest.TestCase):
    def test_complete_shape_schema_and_explicit_exploratory_roles(self):
        p, t, subjects = fixture()
        summary, arrays = analyze(p, t, subjects)
        json.dumps(summary, allow_nan=False)
        self.assertEqual(summary["counts"]["fits"], 18)
        self.assertEqual(summary["counts"]["epochs_per_fit"], 32)
        self.assertEqual(len(summary["contrasts"]), 7)
        self.assertEqual(len(arrays), 31)
        self.assertEqual(summary["checkpoint_policy"]["primary"], "fixed_final_epoch_32")
        self.assertFalse(summary["common_rate_ranking"]["m5_recipe_selected"])
        self.assertNotIn("decision", summary)
        self.assertEqual(summary["stage"], "development_selection")
        for key, value in arrays.items():
            self.assertEqual(value.dtype, np.float64)
            if key.startswith("bootstrap/"):
                self.assertEqual(value.shape, (10000, 3))
                np.testing.assert_array_equal(value, 0)

    def test_ensemble_scores_predictions_not_average_seed_metrics(self):
        p, t, subjects = fixture()
        for part in t:
            p["lr_0p002"][VARIANTS[0]][0][part][:] = [2, 4]
            p["lr_0p002"][VARIANTS[0]][1][part][:] = [-2, -4]
        summary, arrays = analyze(p, t, subjects)
        result = summary["rates"]["lr_0p002"]["variants"][VARIANTS[0]]
        self.assertAlmostEqual(result["per_seed"]["0"]["final"]["validation"]["weighted_mae"], 2.8)
        self.assertEqual(result["ensemble"]["final"]["validation"]["weighted_mae"], 0)
        np.testing.assert_array_equal(arrays[f"ensembles/lr_0p002/{VARIANTS[0]}/validation.npy"], 0)

    def test_float64_conversion_precedes_seed_mean(self):
        p, t, subjects = fixture()
        for seed, value in enumerate([2**24, 1, -(2**24)]):
            p["lr_0p002"][VARIANTS[0]][seed]["validation"][:] = value
        summary, arrays = analyze(p, t, subjects)
        self.assertEqual(summary["rates"]["lr_0p002"]["variants"][VARIANTS[0]]["ensemble"]["final"]["validation"]["sbp_mae"], 1/3)
        np.testing.assert_array_equal(arrays[f"ensembles/lr_0p002/{VARIANTS[0]}/validation.npy"], 1/3)

    def test_each_seed_selects_validation_epoch_and_applies_it_to_both_partitions(self):
        p, t, subjects = fixture()
        for seed, best in enumerate([2, 5, 9]):
            for part in t:
                p["lr_0p004"][VARIANTS[1]][seed][part][:] = 10
            p["lr_0p004"][VARIANTS[1]][seed]["validation"][best - 1] = seed + 1
            p["lr_0p004"][VARIANTS[1]][seed]["train"][best - 1] = 4 + seed
            p["lr_0p004"][VARIANTS[1]][seed]["train"][19] = 0  # Train minimum must not select the epoch.
        summary, arrays = analyze(p, t, subjects)
        result = summary["rates"]["lr_0p004"]["variants"][VARIANTS[1]]
        best = result["ensemble"]["best_validation_selected"]
        self.assertEqual(best["epochs_by_seed"], {"0": 2, "1": 5, "2": 9})
        self.assertEqual(best["validation"]["weighted_mae"], 2)
        self.assertEqual(best["train"]["weighted_mae"], 5)
        self.assertEqual(result["ensemble"]["final"]["validation"]["weighted_mae"], 10)
        self.assertEqual(result["per_seed"]["1"]["best_validation_epoch"], 5)
        np.testing.assert_array_equal(arrays[f"ensembles/lr_0p004/{VARIANTS[1]}/best_train.npy"], 5)

    def test_best_epoch_requires_more_than_tolerance_and_retains_earliest_tie(self):
        self.assertEqual(_best_epoch([{"weighted_mae": 1.0}, {"weighted_mae": 1.0}]), 1)
        self.assertEqual(_best_epoch([{"weighted_mae": TOLERANCE}, {"weighted_mae": 0.0}]), 1)
        self.assertEqual(_best_epoch([{"weighted_mae": np.nextafter(TOLERANCE, np.inf)}, {"weighted_mae": 0.0}]), 2)
        # Compare each candidate against the retained incumbent, not the immediately preceding epoch.
        self.assertEqual(_best_epoch([{"weighted_mae": 3*TOLERANCE}, {"weighted_mae": 2.5*TOLERANCE}, {"weighted_mae": TOLERANCE}]), 3)

    def test_best_selection_uses_weighted_error_not_either_target_alone(self):
        p, t, subjects = fixture()
        for seed in range(3):
            p["lr_0p002"][VARIANTS[0]][seed]["validation"][:] = [1, 10]
            p["lr_0p002"][VARIANTS[0]][seed]["validation"][3] = [3, 1]
        summary, _ = analyze(p, t, subjects)
        self.assertEqual(summary["rates"]["lr_0p002"]["variants"][VARIANTS[0]]["per_seed"]["0"]["best_validation_epoch"], 4)

    def test_all_contrasts_match_independent_expanded_subject_draws(self):
        p, t, _ = fixture(3, 7)
        rng = np.random.default_rng(989)
        t["validation"][:] = rng.normal(size=(7, 2)) + [120, 80]
        subjects = ["z", "a", "a", "b", "z", "a", "z"]
        for rate in RATES:
            for variant in VARIANTS:
                for seed in range(3):
                    p[rate][variant][seed]["validation"][:] = t["validation"] + rng.normal(size=(7, 2))
        summary, arrays = analyze(p, t, subjects)
        groups = [np.flatnonzero(np.array(subjects) == s) for s in sorted(set(subjects))]
        draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(groups), (BOOTSTRAP_DRAWS, len(groups)))
        expanded_rows = [np.concatenate([groups[group] for group in draw]) for draw in draws]
        reference_ensembles = {(rate, variant): sum(p[rate][variant][seed]["validation"][-1].astype(np.float64) for seed in range(3)) / 3
                               for rate in RATES for variant in VARIANTS}
        for name, contrast in summary["contrasts"].items():
            first, second = contrast["first"], contrast["second"]
            a = reference_ensembles[(first["rate"], first["variant"])]
            b = reference_ensembles[(second["rate"], second["variant"])]
            expected = np.empty((BOOTSTRAP_DRAWS, 3))
            for index, rows in enumerate(expanded_rows):
                am = np.abs(a[rows] - t["validation"][rows]).mean(axis=0)
                bm = np.abs(b[rows] - t["validation"][rows]).mean(axis=0)
                expected[index] = [am[0]-bm[0], am[1]-bm[1], .6*(am[0]-bm[0])+.4*(am[1]-bm[1])]
            np.testing.assert_allclose(arrays[contrast["bootstrap_array"]], expected, atol=1e-12, rtol=0, err_msg=name)
            ci = np.percentile(expected, [2.5, 97.5], axis=0, method="linear")
            for metric_index, metric in enumerate(METRICS):
                np.testing.assert_allclose(contrast["interval95"][metric], ci[:, metric_index], atol=1e-12, rtol=0)

    def test_bootstrap_preserves_unequal_recording_weights(self):
        p, t, _ = fixture(2, 4)
        for seed in range(3):
            p["lr_0p002"][VARIANTS[1]][seed]["validation"][:] = [[10, 10], [1, 1], [1, 1], [1, 1]]
        summary, arrays = analyze(p, t, ["b", "a", "a", "a"])
        values = arrays["bootstrap/architecture_lr_0p002.npy"][:, 2]
        self.assertEqual(set(values), {1.0, 3.25, 10.0})
        self.assertEqual(summary["contrasts"]["architecture_lr_0p002"]["difference"]["weighted_mae"], 3.25)

    def test_contrast_directions_and_common_rate_ranking(self):
        p, t, subjects = fixture()
        for rate, value in zip(RATES, [4, 2, 3]):
            for variant, offset in zip(VARIANTS, [0, 1]):
                for seed in range(3):
                    p[rate][variant][seed]["validation"][:] = value + offset
        summary, _ = analyze(p, t, subjects)
        self.assertEqual(summary["contrasts"]["architecture_lr_0p002"]["difference"]["weighted_mae"], 1)
        self.assertEqual(summary["contrasts"][f"learning_rate_{VARIANTS[0]}_lr_0p004_minus_lr_0p002"]["difference"]["weighted_mae"], -2)
        self.assertEqual([row["rate"] for row in summary["common_rate_ranking"]["rows"]], ["lr_0p004", "lr_0p008", "lr_0p002"])
        self.assertFalse(summary["common_rate_ranking"]["automatic_promotion"])

    def test_best_secondary_does_not_enter_final_contrasts_or_ranking(self):
        p, t, subjects = fixture()
        for seed in range(3):
            p["lr_0p004"][VARIANTS[1]][seed]["validation"][:] = 8
            p["lr_0p004"][VARIANTS[1]][seed]["validation"][2] = 0
        summary, arrays = analyze(p, t, subjects)
        self.assertEqual(summary["contrasts"]["architecture_lr_0p004"]["difference"]["weighted_mae"], 8)
        np.testing.assert_array_equal(arrays["bootstrap/architecture_lr_0p004.npy"], 8)
        self.assertEqual(summary["rates"]["lr_0p004"]["variants"][VARIANTS[1]]["ensemble"]["best_validation_selected"]["validation"]["weighted_mae"], 0)

    def test_repeated_call_and_inputs_unchanged(self):
        p, t, subjects = fixture()
        p["lr_0p002"][VARIANTS[0]][0]["validation"][:] = .125
        old = copy.deepcopy(p)
        a, aa = analyze(p, t, subjects)
        b, ba = analyze(p, t, subjects)
        self.assertEqual(a, b)
        for key in aa:
            np.testing.assert_array_equal(aa[key], ba[key])
        for rate in p:
            for variant in p[rate]:
                for seed in p[rate][variant]:
                    for part in p[rate][variant][seed]:
                        np.testing.assert_array_equal(p[rate][variant][seed][part], old[rate][variant][seed][part])

    def test_invalid_shapes_inventory_types_and_values_rejected(self):
        def invalid_prediction(transform):
            p, t, subjects = fixture()
            transform(p)
            with self.assertRaises(ValueError):
                analyze(p, t, subjects)
        invalid_prediction(lambda p: p.pop("lr_0p008"))
        invalid_prediction(lambda p: p["lr_0p002"].pop(VARIANTS[0]))
        invalid_prediction(lambda p: p["lr_0p002"][VARIANTS[0]].pop(2))
        invalid_prediction(lambda p: p["lr_0p002"][VARIANTS[0]][0].pop("train"))
        invalid_prediction(lambda p: p["lr_0p002"][VARIANTS[0]][0].update(validation=np.zeros((31, 4, 2))))
        invalid_prediction(lambda p: p["lr_0p002"][VARIANTS[0]][0].update(validation=np.zeros((32, 4, 2), dtype=int)))
        invalid_prediction(lambda p: p["lr_0p002"][VARIANTS[0]][0].update(validation=np.full((32, 4, 2), np.nan)))
        invalid_prediction(lambda p: p["lr_0p002"][VARIANTS[0]][0].update(validation=np.full((32, 4, 2), np.inf)))
        def bool_seed(p):
            by_seed = p["lr_0p002"][VARIANTS[0]]
            by_seed[False] = by_seed.pop(0)
        invalid_prediction(bool_seed)

    def test_invalid_targets_and_subjects_rejected(self):
        p, t, subjects = fixture()
        for bad in (subjects[:-1], "aaaa", ["", "a", "b", "c"], [1, 1, 2, 2], None):
            with self.assertRaises(ValueError):
                analyze(p, t, bad)
        for bad in (np.zeros((0, 2)), np.zeros((4, 3)), np.full((4, 2), np.inf), np.zeros((4, 2), dtype=int)):
            with self.assertRaises(ValueError):
                analyze(p, {"train": t["train"], "validation": bad}, subjects)

    def test_finite_inputs_with_overflowing_errors_are_rejected(self):
        p, t, subjects = fixture()
        t["validation"][:] = -np.finfo(np.float64).max
        p["lr_0p002"][VARIANTS[0]][0]["validation"] = np.full((32, 4, 2), np.finfo(np.float64).max)
        with self.assertRaisesRegex(ValueError, "overflow"):
            analyze(p, t, subjects)


if __name__ == "__main__":
    unittest.main()
