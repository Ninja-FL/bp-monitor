"""Small, no-fit regression tests for independent verification safeguards.

Fixtures are synthetic and require neither source CSVs nor trained run artifacts.
No test constructs an estimator or calls an unguarded training operation.
"""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd

from bp_monitor_report import classical_verify as verifier


def schema_fixture():
    groups = {
        "DEMO": [f"demo_{i}" for i in range(8)] + ["round"],
        "PPG": [f"ppg_{i}" for i in range(116)],
        "ECG": ["ecg_ok", "ecg_guided"] + [f"ecg_{i}" for i in range(26)],
        "ACC": [f"acc_{i}" for i in range(8)],
        "ECG_SHAPE": [f"shape_{i}" for i in range(10)],
        "GAP": ["vascular_age_gap"],
        "MED": ["age_if_medicated", "age_if_unmedicated", "bmi_if_medicated"],
    }
    combinations = {
        "C00": (), "C01": ("DEMO",), "C02": ("PPG", "ECG", "ACC"),
        "C03": ("DEMO", "PPG"), "C04": ("DEMO", "ECG"), "C05": ("DEMO", "ACC"),
        "C06": ("DEMO", "PPG", "ECG"), "C07": ("DEMO", "PPG", "ECG", "ACC"),
        "C08": ("DEMO", "PPG", "ECG", "ACC", "ECG_SHAPE"),
        "C09": ("DEMO", "PPG", "ECG", "ACC", "GAP", "MED", "ECG_SHAPE"),
    }
    columns = {method: [column for group in names for column in groups[group]]
               + (["round"] if method == "C02" else []) for method, names in combinations.items()}
    age = [column for column in groups["PPG"] + groups["ECG"]
           if column not in ("ecg_ok", "ecg_guided")]
    rows = [{"protocol_row_id": method, "label": method, "planned_primary_seeds": [0, 1, 2],
             **({"feature_columns": names} if method != "C00" else {})}
            for method, names in columns.items()]
    inventory = {"classical": {"methods": rows, "feature_schema": {
        "groups": groups, "vascular_age_input_columns": age}}}
    schema = {method: {"sbp": names.copy(), "dbp": names + (["sbp_hat"] if method == "C09" else [])}
              for method, names in columns.items()}
    schema["age"] = age
    return inventory, schema


def population_plan(frame, count, seed):
    """Serialize a small independent fixture in the persisted plan format."""
    ids, subjects = frame.ID.tolist(), frame.pid.tolist()
    shuffled = np.random.default_rng(seed).permutation(sorted(set(subjects)))
    heldout_subjects = [set(shuffled[number::count]) for number in range(count)]
    folds = []
    for number, members in enumerate(heldout_subjects):
        heldout = [index for index, subject in enumerate(subjects) if subject in members]
        fit = [index for index, subject in enumerate(subjects) if subject not in members]
        folds.append({"fold": number, "train_indices": fit, "heldout_indices": heldout,
                      "train_ids": [ids[i] for i in fit], "heldout_ids": [ids[i] for i in heldout],
                      "train_subjects": sorted({subjects[i] for i in fit}),
                      "heldout_subjects": sorted({subjects[i] for i in heldout})})
    return {"index_basis": "position_in_population_ids", "n_splits": count, "seed": seed,
            "population_ids": ids, "population_subjects": subjects,
            "full_fit": {"train_indices": list(range(len(frame))), "train_ids": ids,
                         "train_subjects": sorted(set(subjects))}, "folds": folds}


def nested_fixture():
    subjects = [letter for letter in "ABCDEFGH" for _ in range(2)]
    frame = pd.DataFrame({"ID": [f"record_{i}" for i in range(len(subjects))], "pid": subjects})
    plan = {"schema_version": 1, "main_seeds": [0, 1, 2], "age_learner_seed": 0,
            "fit_counts": {"age": 78, "sbp_oof": 12, "final_bp": 6},
            "top_age": population_plan(frame, 5, 7), "sbp": {}}
    for seed in (0, 1, 2):
        outer = population_plan(frame, 4, 100 + seed)
        for fold in outer["folds"]:
            fold["age"] = population_plan(frame.iloc[fold["train_indices"]], 5, 7)
            fold["age"]["parent_train_indices"] = fold["train_indices"].copy()
        plan["sbp"][str(seed)] = outer
    return frame, plan


def metric_fixture():
    # Every target error is the same known magnitude, so expected metrics do
    # not depend on the verifier's own metric implementation.
    arrays = {"train_targets": np.array([[100., 70.], [120., 80.]]),
              "validation_targets": np.array([[110., 75.], [130., 85.]])}
    inventory = {"classical": {"methods": [{"protocol_row_id": "C01", "label": "One predictor"}]}}
    schema = {"C01": {"sbp": ["feature"], "dbp": ["feature"]}}
    predictions, per_seed = {}, {}
    for seed in range(3):
        magnitude = float(seed + 1)
        metric = {"SBP_MAE": magnitude, "DBP_MAE": magnitude, "weighted_MAE": magnitude}
        per_seed[str(seed)] = {}
        for partition in ("train", "validation"):
            predictions[f"C01_seed{seed}_{partition}"] = arrays[partition + "_targets"] + magnitude
            per_seed[str(seed)][partition] = metric.copy()
    ensemble = {}
    for partition in ("train", "validation"):
        predictions[f"C01_ensemble_{partition}"] = arrays[partition + "_targets"] + 2.
        ensemble[partition] = {"SBP_MAE": 2., "DBP_MAE": 2., "weighted_MAE": 2.}
    report = {"schema_version": 1, "study": "report_classical_v1", "target_order": ["SBP", "DBP"],
              "selection_performed": False, "metric": "raw recording-weighted 0.6SBP+0.4DBP MAE",
              "median_reference": [110., 75.], "methods": {"C01": {
                  "name": "One predictor", "features_sbp": 1, "features_dbp": 1,
                  "per_seed": per_seed, "ensemble": ensemble}}}
    return report, arrays, predictions, schema, inventory


class ClassicalVerifyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="bp_classical_verify_test_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.run = self.root / "run"
        self.run.mkdir()
        self.output = self.root / "verification"

    def test_rejects_wrong_dbp_chain_predictor(self):
        inventory, schema = schema_fixture()
        verifier.verify_schema(inventory, schema)
        schema["C09"]["dbp"][-1] = "sbp"
        with self.assertRaisesRegex(ValueError, "Saved feature order differs: C09"):
            verifier.verify_schema(inventory, schema)

    def test_rejects_validation_subject_in_nested_age_fold(self):
        frame, plan = nested_fixture()
        verifier.verify_folds(plan, frame)
        plan["sbp"]["0"]["folds"][0]["age"]["folds"][0]["train_subjects"].append("validation_subject")
        with self.assertRaisesRegex(ValueError, "Subject fold indices or identities differ"):
            verifier.verify_folds(plan, frame)

    def test_rejects_altered_metric(self):
        report, arrays, predictions, schema, inventory = metric_fixture()
        self.assertEqual(verifier.verify_metrics(report, arrays, predictions, schema, inventory), 8)
        report["methods"]["C01"]["ensemble"]["validation"]["weighted_MAE"] += .0001
        with self.assertRaisesRegex(ValueError, "Metric differs: C01_ensemble_validation weighted_MAE"):
            verifier.verify_metrics(report, arrays, predictions, schema, inventory)

    def test_rejects_validation_id_in_fit_receipt_before_loading_model(self):
        train = pd.DataFrame({"ID": ["train_a", "train_b"], "pid": ["A", "B"],
                              "feature": [1., 2.], "sbp": [100., 120.]})
        validation = pd.DataFrame({"ID": ["validation_c"], "pid": ["C"],
                                   "feature": [3.], "sbp": [130.]})
        record = {"key": "C01_seed0_sbp", "kind": "bp", "role": "standard", "method": "C01",
                  "seed": 0, "scope": "top", "fold": None, "target": "sbp",
                  "fit_ids": ["validation_c", "train_b"], "fit_subjects": ["A", "B"],
                  "heldout_ids": ["validation_c"], "heldout_subjects": ["C"]}
        # Replay requires the fixed inventory size, but this test fails before
        # accessing any other model receipt or file.
        records = [record] + [{"key": f"unused_{i}"} for i in range(143)]
        replay = verifier.Replay(self.run, records, {}, train, validation,
                                 {"train_ids": train.ID.to_numpy()}, {})
        with patch.object(lgb, "Booster") as load_model:
            with self.assertRaisesRegex(ValueError, "Model population differs: C01_seed0_sbp fit"):
                replay.model("C01_seed0_sbp", train, validation, ["feature"], train.sbp.to_numpy(),
                             kind="bp", role="standard", method="C01", seed=0, scope="top")
            load_model.assert_not_called()

    def test_medication_missingness_and_age_gap_sign(self):
        frame = pd.DataFrame({"age": [30., 60., 40.], "bmi": [20., 25., np.nan],
                              "med_today_yes": [0, 1, 1]})
        original = frame.copy(deep=True)
        result = verifier.augmented(frame, np.array([32., 57., 40.]))
        np.testing.assert_array_equal(result.vascular_age_gap, [2., -3., 0.])
        np.testing.assert_array_equal(result.age_if_medicated, [np.nan, 60., 40.])
        np.testing.assert_array_equal(result.age_if_unmedicated, [30., np.nan, np.nan])
        np.testing.assert_array_equal(result.bmi_if_medicated, [np.nan, 25., np.nan])
        pd.testing.assert_frame_equal(frame, original)

    def test_subject_folds_match_fixed_assignment_and_partition_all_records(self):
        subjects = np.array(["A", "A", "B", "C", "D", "D", "E", "F", "G", "H"])
        folds = verifier.subject_folds(subjects, 4, 100)
        expected_heldout = [[3, 7], [2, 6], [4, 5, 9], [0, 1, 8]]
        self.assertEqual([heldout.tolist() for _, heldout in folds], expected_heldout)
        self.assertEqual(sorted(np.concatenate([heldout for _, heldout in folds]).tolist()),
                         list(range(len(subjects))))
        for fit, heldout in folds:
            self.assertTrue(set(subjects[fit]).isdisjoint(subjects[heldout]))
            self.assertEqual(sorted(np.concatenate([fit, heldout]).tolist()), list(range(len(subjects))))

    def test_runtime_guards_block_every_supported_training_entrypoint(self):
        for owner, name in ((lgb, "train"), (lgb.LGBMRegressor, "fit"),
                            (lgb.Booster, "update"), (lgb.Booster, "refit")):
            original = getattr(owner, name)

            def attempt_training(_run):
                # Only invoked after verify() has installed its guards. No
                # estimator, training data or native learner is constructed.
                getattr(owner, name)()

            with self.subTest(entrypoint=name), patch.object(verifier, "_verify", side_effect=attempt_training):
                with self.assertRaisesRegex(RuntimeError, "Model fitting is forbidden"):
                    verifier.verify(self.run, self.output)
            self.assertIs(getattr(owner, name), original)
            self.assertFalse(self.output.exists())

    def test_failure_does_not_issue_an_acceptance_receipt(self):
        marker = self.run / "preserve.txt"
        marker.write_text("original artifact", encoding="utf-8")
        with patch.object(verifier, "_verify", side_effect=ValueError("Corrupt source checksum")):
            with self.assertRaisesRegex(ValueError, "Corrupt source checksum"):
                verifier.verify(self.run, self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(marker.read_text(), "original artifact")
        self.assertEqual(list(self.run.iterdir()), [marker])

    def test_refuses_existing_and_nested_outputs_before_replay(self):
        self.output.mkdir()
        marker = self.output / "preserve.txt"
        marker.write_text("existing receipt", encoding="utf-8")
        with patch.object(verifier, "_verify") as replay:
            for output in (self.output, self.run, self.run / "new_verification"):
                with self.subTest(output=output), self.assertRaisesRegex(ValueError, "fresh separate"):
                    verifier.verify(self.run, output)
            replay.assert_not_called()
        self.assertEqual(marker.read_text(), "existing receipt")
        self.assertFalse((self.run / "new_verification").exists())


if __name__ == "__main__":
    unittest.main()
