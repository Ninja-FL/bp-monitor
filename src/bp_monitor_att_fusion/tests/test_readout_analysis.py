"""Independent numerical checks of M5 readout and interaction analysis."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bp_monitor_att_fusion.readout_analysis import (  # noqa: E402
    BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, EPOCHS, METRICS, READOUTS, VARIANTS,
    TOLERANCE, _best_epoch, analyze,
)


def fixture(train_rows=3, validation_rows=4):
    targets = {"train": np.zeros((train_rows, 2)), "validation": np.zeros((validation_rows, 2))}
    predictions = {readout: {variant: {seed: {
        part: np.zeros((EPOCHS, len(target), 2), dtype=np.float32) for part, target in targets.items()
    } for seed in range(3)} for variant in VARIANTS} for readout in READOUTS}
    return predictions, targets, [str(index // 2) for index in range(validation_rows)]


def reference_contrasts(cells):
    bg, bt = cells[("cls_plus_globals", VARIANTS[0])], cells[("cls_plus_globals", VARIANTS[1])]
    cg, ct = cells[("cls_only", VARIANTS[0])], cells[("cls_only", VARIANTS[1])]
    return {"readout_global": cg-bg, "readout_temporal": ct-bt,
            "tokens_cls_plus_globals": bt-bg, "tokens_cls_only": ct-cg,
            "interaction": (ct-bt)-(cg-bg)}


class ReadoutAnalysisTests(unittest.TestCase):
    def test_schema_counts_and_nonconfirmatory_policies(self):
        p, t, s = fixture()
        summary, arrays = analyze(p, t, s)
        json.dumps(summary, allow_nan=False)
        self.assertEqual(summary["stage"], "development_selection")
        self.assertEqual(summary["counts"]["new_fits"], 6)
        self.assertEqual(summary["counts"]["reused_control_fits"], 6)
        self.assertEqual(summary["counts"]["models"], 12)
        self.assertEqual(summary["design"]["active_parameters"], {"cls_plus_globals": 417218, "cls_only": 361794})
        self.assertFalse(summary["design"]["equal_capacity_claim"])
        self.assertEqual(summary["checkpoint_policy"]["primary"], "fixed_final_epoch_32")
        self.assertFalse(summary["checkpoint_policy"]["ensemble_epoch_selected"])
        self.assertFalse(summary["checkpoint_policy"]["checkpoint_reselected_in_bootstrap"])
        self.assertIsNone(summary["selection"]["formal_advancement_gate"])
        self.assertEqual(len(arrays), 26)
        for policy, contrasts in summary["contrasts"].items():
            self.assertEqual(len(contrasts), 5)
            for value in contrasts.values():
                self.assertFalse(value["automatic_promotion"])
                self.assertEqual(value["checkpoint_policy"], policy)
        for name, value in arrays.items():
            self.assertEqual(value.dtype, np.float64)
            if name.startswith("bootstrap/"):
                self.assertEqual(value.shape, (10000, 3))
                np.testing.assert_array_equal(value, 0)

    def test_ensemble_scores_predictions_instead_of_mean_seed_errors(self):
        p, t, s = fixture()
        for part in t:
            p["cls_only"][VARIANTS[0]][0][part][:] = [2, 4]
            p["cls_only"][VARIANTS[0]][1][part][:] = [-2, -4]
        summary, arrays = analyze(p, t, s)
        result = summary["readouts"]["cls_only"]["variants"][VARIANTS[0]]
        self.assertAlmostEqual(result["per_seed"]["0"]["final"]["validation"]["weighted_mae"], 2.8)
        self.assertEqual(result["ensemble"]["final"]["validation"]["weighted_mae"], 0)
        self.assertEqual(summary["contrasts"]["final"]["readout_global"]["per_seed"]["0"]["weighted_mae"], 2.8)
        self.assertEqual(summary["contrasts"]["final"]["readout_global"]["difference"]["weighted_mae"], 0)
        np.testing.assert_array_equal(arrays[f"ensembles/cls_only/{VARIANTS[0]}/validation.npy"], 0)

    def test_prediction_conversion_precedes_float64_mean(self):
        p, t, s = fixture()
        for seed, value in enumerate([2**24, 1, -(2**24)]):
            p["cls_only"][VARIANTS[1]][seed]["validation"][:] = value
        summary, arrays = analyze(p, t, s)
        self.assertEqual(summary["readouts"]["cls_only"]["variants"][VARIANTS[1]]["ensemble"]["final"]["validation"]["sbp_mae"], 1/3)
        np.testing.assert_array_equal(arrays[f"ensembles/cls_only/{VARIANTS[1]}/validation.npy"], 1/3)

    def test_best_epochs_are_per_seed_validation_selected_and_apply_to_train(self):
        p, t, s = fixture()
        for seed, epoch in enumerate([2, 7, 11]):
            for part in t:
                p["cls_only"][VARIANTS[1]][seed][part][:] = 10
            p["cls_only"][VARIANTS[1]][seed]["validation"][epoch-1] = seed + 1
            p["cls_only"][VARIANTS[1]][seed]["train"][epoch-1] = 5 + seed
            p["cls_only"][VARIANTS[1]][seed]["train"][20] = 0
        summary, arrays = analyze(p, t, s)
        cell = summary["readouts"]["cls_only"]["variants"][VARIANTS[1]]
        best = cell["ensemble"]["best_validation_selected"]
        self.assertEqual(best["epochs_by_seed"], {"0": 2, "1": 7, "2": 11})
        self.assertEqual(best["validation"]["weighted_mae"], 2)
        self.assertEqual(best["train"]["weighted_mae"], 6)
        self.assertEqual(cell["ensemble"]["final"]["validation"]["weighted_mae"], 10)
        np.testing.assert_array_equal(arrays[f"ensembles/cls_only/{VARIANTS[1]}/best_train.npy"], 6)
        self.assertEqual(summary["contrasts"]["final"]["readout_temporal"]["difference"]["weighted_mae"], 10)
        self.assertEqual(summary["contrasts"]["best_validation_selected"]["readout_temporal"]["difference"]["weighted_mae"], 2)

    def test_best_epoch_strict_tolerance_and_incumbent_earliest_tie(self):
        self.assertEqual(_best_epoch([{"weighted_mae": 1.0}, {"weighted_mae": 1.0}]), 1)
        self.assertEqual(_best_epoch([{"weighted_mae": TOLERANCE}, {"weighted_mae": 0.0}]), 1)
        self.assertEqual(_best_epoch([{"weighted_mae": np.nextafter(TOLERANCE, np.inf)}, {"weighted_mae": 0.0}]), 2)
        self.assertEqual(_best_epoch([{"weighted_mae": 3*TOLERANCE}, {"weighted_mae": 2.5*TOLERANCE}, {"weighted_mae": TOLERANCE}]), 3)

    def test_best_uses_weighted_metric_with_identical_rule_in_every_cell(self):
        p, t, s = fixture()
        for readout in READOUTS:
            for variant in VARIANTS:
                for seed in range(3):
                    p[readout][variant][seed]["validation"][:] = [1, 10]
                    p[readout][variant][seed]["validation"][3] = [3, 1]
        summary, _ = analyze(p, t, s)
        for readout in READOUTS:
            for variant in VARIANTS:
                for seed in range(3):
                    self.assertEqual(summary["readouts"][readout]["variants"][variant]["per_seed"][str(seed)]["best_validation_epoch"], 4)

    def test_contrast_directions_and_interaction_metric_algebra(self):
        p, t, s = fixture()
        values = {("cls_plus_globals", VARIANTS[0]): 5, ("cls_plus_globals", VARIANTS[1]): 4,
                  ("cls_only", VARIANTS[0]): 3, ("cls_only", VARIANTS[1]): 1}
        for (readout, variant), value in values.items():
            for seed in range(3):
                p[readout][variant][seed]["validation"][:] = value
        summary, arrays = analyze(p, t, s)
        for policy in ("final", "best_validation_selected"):
            expected = reference_contrasts(values)
            for name, value in expected.items():
                c = summary["contrasts"][policy][name]
                self.assertEqual(c["difference"]["weighted_mae"], value)
                np.testing.assert_array_equal(arrays[c["bootstrap_array"]], value)
            c = summary["contrasts"][policy]
            self.assertEqual(c["interaction"]["difference"]["weighted_mae"], -1)
            self.assertEqual(c["interaction"]["difference"]["weighted_mae"],
                             c["tokens_cls_only"]["difference"]["weighted_mae"] - c["tokens_cls_plus_globals"]["difference"]["weighted_mae"])
            self.assertEqual(c["readout_global"]["negative_favors"], "cls_only")
            self.assertEqual(c["tokens_cls_only"]["negative_favors"], "temporal_patch_v1")

    def test_all_ten_bootstraps_match_independent_expanded_record_draws(self):
        p, t, _ = fixture(2, 7)
        rng = np.random.default_rng(291)
        t["validation"][:] = rng.normal(size=(7, 2)) + [120, 80]
        subjects = ["z", "a", "a", "b", "z", "a", "z"]
        reference_predictions = {"final": {}, "best_validation_selected": {}}
        reference_seed_metrics = {"final": {}, "best_validation_selected": {}}
        for readout in READOUTS:
            for variant in VARIANTS:
                final, best = [], []
                reference_seed_metrics["final"][(readout, variant)] = []
                reference_seed_metrics["best_validation_selected"][(readout, variant)] = []
                for seed in range(3):
                    p[readout][variant][seed]["validation"][:] = t["validation"] + rng.normal(size=(32, 7, 2))
                    values = p[readout][variant][seed]["validation"].astype(np.float64)
                    errors = np.abs(values - t["validation"]).mean(axis=1)
                    weighted = .6 * errors[:, 0] + .4 * errors[:, 1]
                    selected = 0
                    for epoch in range(1, 32):
                        if weighted[epoch] < weighted[selected] - 1e-9:
                            selected = epoch
                    final.append(values[-1]);best.append(values[selected])
                    reference_seed_metrics["final"][(readout, variant)].append(np.r_[errors[-1], weighted[-1]])
                    reference_seed_metrics["best_validation_selected"][(readout, variant)].append(np.r_[errors[selected], weighted[selected]])
                reference_predictions["final"][(readout, variant)] = sum(final) / 3
                reference_predictions["best_validation_selected"][(readout, variant)] = sum(best) / 3
        summary, arrays = analyze(p, t, subjects)
        groups = [np.flatnonzero(np.array(subjects) == name) for name in sorted(set(subjects))]
        draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(groups), (BOOTSTRAP_DRAWS, len(groups)))
        rows_by_draw = [np.concatenate([groups[index] for index in draw]) for draw in draws]
        for policy in ("final", "best_validation_selected"):
            expected = {name: np.empty((10000, 3)) for name in reference_contrasts({cell: np.zeros(3) for cell in reference_predictions[policy]})}
            for draw, rows in enumerate(rows_by_draw):
                cell_metrics = {}
                for cell, prediction in reference_predictions[policy].items():
                    mae = np.abs(prediction[rows] - t["validation"][rows]).mean(axis=0)
                    cell_metrics[cell] = np.r_[mae, .6*mae[0]+.4*mae[1]]
                for name, delta in reference_contrasts(cell_metrics).items():
                    expected[name][draw] = delta
            for name, value in expected.items():
                result = summary["contrasts"][policy][name]
                np.testing.assert_allclose(arrays[result["bootstrap_array"]], value, atol=1e-12, rtol=0)
                ci = np.percentile(value, [2.5, 97.5], axis=0, method="linear")
                for metric_index, metric in enumerate(METRICS):
                    np.testing.assert_allclose(result["interval95"][metric], ci[:, metric_index], atol=1e-12, rtol=0)
                for seed in range(3):
                    seed_expected = reference_contrasts({cell: vals[seed] for cell, vals in reference_seed_metrics[policy].items()})[name]
                    np.testing.assert_allclose([result["per_seed"][str(seed)][metric] for metric in METRICS], seed_expected, atol=1e-12, rtol=0)
            # Interaction identities hold draw by draw using the common samples.
            interaction = arrays[f"bootstrap/{policy}/interaction.npy"]
            np.testing.assert_allclose(interaction, arrays[f"bootstrap/{policy}/readout_temporal.npy"] - arrays[f"bootstrap/{policy}/readout_global.npy"], atol=1e-12, rtol=0)
            np.testing.assert_allclose(interaction, arrays[f"bootstrap/{policy}/tokens_cls_only.npy"] - arrays[f"bootstrap/{policy}/tokens_cls_plus_globals.npy"], atol=1e-12, rtol=0)

    def test_interaction_interval_is_not_subtraction_of_interval_endpoints(self):
        p, t, _ = fixture(2, 2)
        # The readout effects vary together across subjects, so their difference
        # is exactly one despite each effect's broad marginal interval.
        for seed in range(3):
            p["cls_only"][VARIANTS[0]][seed]["validation"][:] = [[1, 1], [9, 9]]
            p["cls_only"][VARIANTS[1]][seed]["validation"][:] = [[2, 2], [10, 10]]
        summary, arrays = analyze(p, t, ["a", "b"])
        c = summary["contrasts"]["final"]
        self.assertEqual(c["readout_global"]["interval95"]["weighted_mae"], [1, 9])
        self.assertEqual(c["readout_temporal"]["interval95"]["weighted_mae"], [2, 10])
        self.assertEqual(c["interaction"]["interval95"]["weighted_mae"], [1, 1])
        np.testing.assert_array_equal(arrays["bootstrap/final/interaction.npy"], 1)

    def test_subject_bootstrap_retains_unequal_recording_weights(self):
        p, t, _ = fixture(2, 4)
        for seed in range(3):
            p["cls_only"][VARIANTS[0]][seed]["validation"][:] = [[10, 10], [1, 1], [1, 1], [1, 1]]
        summary, arrays = analyze(p, t, ["b", "a", "a", "a"])
        self.assertEqual(set(arrays["bootstrap/final/readout_global.npy"][:, 2]), {1, 3.25, 10})
        self.assertEqual(summary["contrasts"]["final"]["readout_global"]["difference"]["weighted_mae"], 3.25)

    def test_sorted_subject_draws_and_prediction_rows_are_aligned(self):
        p, t, _ = fixture(2, 4)
        for seed in range(3):
            p["cls_only"][VARIANTS[1]][seed]["validation"][:] = [[10, 10], [1, 1], [1, 1], [1, 1]]
        a, aa = analyze(p, t, ["z", "a", "a", "a"])
        order = [3, 2, 1, 0]
        for readout in p:
            for variant in p[readout]:
                for seed in p[readout][variant]:
                    p[readout][variant][seed]["validation"] = p[readout][variant][seed]["validation"][:, order]
        t["validation"] = t["validation"][order]
        b, ba = analyze(p, t, ["a", "a", "a", "z"])
        self.assertEqual(a, b)
        for key in aa:
            if key.startswith("bootstrap/"):
                np.testing.assert_array_equal(aa[key], ba[key])

    def test_no_mutation_and_deterministic_repeated_analysis(self):
        p, t, s = fixture()
        p["cls_only"][VARIANTS[0]][0]["validation"][:] = .125
        before = copy.deepcopy(p)
        a, aa = analyze(p, t, s)
        b, ba = analyze(p, t, s)
        self.assertEqual(a, b)
        for key in aa:
            np.testing.assert_array_equal(aa[key], ba[key])
        for readout in p:
            for variant in p[readout]:
                for seed in p[readout][variant]:
                    for part in p[readout][variant][seed]:
                        np.testing.assert_array_equal(p[readout][variant][seed][part], before[readout][variant][seed][part])

    def test_malformed_inventory_seed_types_and_prediction_arrays_rejected(self):
        def bad(change):
            p, t, s = fixture()
            change(p)
            with self.assertRaises(ValueError):
                analyze(p, t, s)
        bad(lambda p: p.pop("cls_only"))
        bad(lambda p: p["cls_only"].pop(VARIANTS[0]))
        bad(lambda p: p["cls_only"][VARIANTS[0]].pop(2))
        bad(lambda p: p["cls_only"][VARIANTS[0]][0].pop("train"))
        bad(lambda p: p["cls_only"][VARIANTS[0]][0].update(validation=np.zeros((31, 4, 2))))
        bad(lambda p: p["cls_only"][VARIANTS[0]][0].update(validation=np.zeros((32, 4, 2), dtype=int)))
        bad(lambda p: p["cls_only"][VARIANTS[0]][0].update(validation=np.full((32, 4, 2), np.nan)))
        bad(lambda p: p["cls_only"][VARIANTS[0]][0].update(validation=np.full((32, 4, 2), np.inf)))
        def boolean_key(p):
            cell = p["cls_only"][VARIANTS[0]]
            cell[False] = cell.pop(0)
        bad(boolean_key)

    def test_invalid_targets_and_subjects_rejected(self):
        p, t, s = fixture()
        for subjects in (s[:-1], "aaaa", ["", "a", "b", "c"], [1, 1, 2, 2], None):
            with self.assertRaises(ValueError):
                analyze(p, t, subjects)
        for target in (np.zeros((0, 2)), np.zeros((4, 3)), np.zeros((4, 2), dtype=int), np.full((4, 2), np.inf)):
            with self.assertRaises(ValueError):
                analyze(p, {"train": t["train"], "validation": target}, s)

    def test_finite_inputs_with_overflowing_errors_rejected(self):
        p, t, s = fixture()
        t["validation"][:] = -np.finfo(np.float64).max
        p["cls_only"][VARIANTS[0]][0]["validation"] = np.full((32, 4, 2), np.finfo(np.float64).max)
        with self.assertRaisesRegex(ValueError, "overflow"):
            analyze(p, t, s)


if __name__ == "__main__":
    unittest.main()
