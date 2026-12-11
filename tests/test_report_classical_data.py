"""Data identity and nested holdout guarantees; these tests never fit models."""
import copy
import unittest

import numpy as np
import pandas as pd

from bp_monitor_report import classical_data as data


def example_tables():
    rows = []
    for person in range(14):
        for recording in (1, 2):
            rows.append({
                "ID": f"p{person:02d}_{recording}", "pid": f"p{person:02d}",
                "split": "test" if person == 13 else "train", "round": recording,
                "n_rounds": 2, "sbp": np.nan if person == 13 else 110.0 + person,
                "dbp": np.nan if person == 13 else 70.0 + person,
                "age": 30.0 + person, "height": 170.0, "weight": 70.0,
                "sex": "m" if person % 2 else "f", "med_his": "yes",
                "med_today": "yes" if person % 2 else "no", "med_type": "1",
                "shared_measurement": float(person) + 1.0 / 7.0,
            })
    original = pd.DataFrame(rows)
    updated = original.copy(deep=True)
    updated["shared_measurement"] += 3e-8
    for number, name in enumerate(data.ECG_SHAPE):
        updated[name] = np.arange(len(updated), dtype=np.float64) + number
    updated.loc[0, data.ECG_SHAPE[0]] = np.nan
    updated = updated.iloc[::-1].reset_index(drop=True)
    return original, updated


def example_split(original):
    training_subjects = [f"p{i:02d}" for i in range(12)]
    validation_subjects = ["p12"]
    return {
        "train_subjects": training_subjects,
        "validation_subjects": validation_subjects,
        # Deliberately different order from either source CSV.
        "train_ids": original.loc[original.pid.isin(training_subjects), "ID"].tolist()[::-1],
        "validation_ids": original.loc[original.pid.isin(validation_subjects), "ID"].tolist()[::-1],
    }


class CanonicalSourcesTest(unittest.TestCase):
    def test_keyed_join_retains_original_exact_values_and_inputs(self):
        original, updated = example_tables()
        snapshots = original.copy(deep=True), updated.copy(deep=True)
        joined = data.canonical_table(original, updated)
        pd.testing.assert_frame_equal(joined[original.columns], original, check_exact=True)
        pd.testing.assert_frame_equal(original, snapshots[0], check_exact=True)
        pd.testing.assert_frame_equal(updated, snapshots[1], check_exact=True)
        expected = updated.set_index("ID").loc[original.ID, data.ECG_SHAPE].reset_index(drop=True)
        pd.testing.assert_frame_equal(joined[data.ECG_SHAPE], expected, check_exact=True)
        self.assertTrue(np.isnan(joined.loc[0, data.ECG_SHAPE[0]]))

    def test_changed_reference_or_subject_metadata_is_rejected(self):
        for column, value in (("sbp", 999.0), ("age", 999.0), ("pid", "different"), ("round", 9)):
            original, updated = example_tables()
            updated.loc[2, column] = value
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, "metadata/target mismatch"):
                data.canonical_table(original, updated)

    def test_duplicate_missing_and_infinite_additions_are_rejected(self):
        original, updated = example_tables()
        duplicate = pd.concat([updated, updated.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "duplicate recording IDs"):
            data.canonical_table(original, duplicate)
        with self.assertRaisesRegex(ValueError, "ID coverage"):
            data.canonical_table(original, updated.iloc[1:])
        updated.loc[0, data.ECG_SHAPE[0]] = np.inf
        with self.assertRaisesRegex(ValueError, "infinite"):
            data.canonical_table(original, updated)

    def test_partition_is_manifest_order_and_excludes_test(self):
        original, updated = example_tables()
        split = example_split(original)
        joined = data.add_metadata_features(data.canonical_table(original, updated))
        train, validation = data.partition_table(joined, split)
        self.assertEqual(train.ID.tolist(), split["train_ids"])
        self.assertEqual(validation.ID.tolist(), split["validation_ids"])
        self.assertTrue(set(train.pid).isdisjoint(validation.pid))
        self.assertNotIn("p13", set(train.pid) | set(validation.pid))
        self.assertEqual(train.index.tolist(), list(range(len(train))))
        train.loc[0, "sbp"] = -99
        self.assertTrue((joined.sbp.dropna() > 0).all())

    def test_manifest_overlap_omission_and_test_subject_crossover_fail(self):
        original, updated = example_tables()
        joined = data.canonical_table(original, updated)
        split = example_split(original)
        overlap = copy.deepcopy(split)
        overlap["validation_subjects"].append(split["train_subjects"][0])
        with self.assertRaisesRegex(ValueError, "overlap"):
            data.partition_table(joined, overlap)
        omitted = copy.deepcopy(split)
        omitted["train_ids"].pop()
        with self.assertRaisesRegex(ValueError, "exactly cover"):
            data.partition_table(joined, omitted)
        crossed = joined.copy(deep=True)
        crossed.loc[crossed.split == "test", "pid"] = split["train_subjects"][0]
        with self.assertRaisesRegex(ValueError, "test subjects overlap"):
            data.partition_table(crossed, split)


class FeatureConstructionTest(unittest.TestCase):
    def test_schema_sizes_and_updated_order(self):
        self.assertEqual([len(data.SCHEMAS[f"C{i:02d}"]) for i in range(10)],
                         [0, 9, 153, 125, 37, 17, 153, 161, 171, 175])
        columns = data.feature_columns("C09")
        self.assertEqual(columns[161:165], ["vascular_age_gap", "age_if_medicated", "age_if_unmedicated", "bmi_if_medicated"])
        self.assertEqual(columns[165:], data.ECG_SHAPE)
        self.assertEqual(data.feature_columns("C09", "dbp")[-1], "sbp_hat")
        self.assertNotIn("age", data.AGE_FEATURES)
        self.assertNotIn("sbp", data.AGE_FEATURES)
        self.assertNotIn("dbp", data.AGE_FEATURES)
        columns[0] = "mutated"
        self.assertEqual(data.SCHEMAS["C09"][0], "age")

    def test_missingness_and_known_age_subtraction_preserve_input(self):
        original, _ = example_tables()
        frame = data.add_metadata_features(original.iloc[:4].copy())
        frame.index = [30, 40, 50, 60]
        before = frame.copy(deep=True)
        predictions = frame.age.to_numpy() + np.array([1.0, -2.0, 3.0, -4.0])
        features = data.add_model_features(frame, predictions)
        np.testing.assert_array_equal(features.vascular_age_gap, [1.0, -2.0, 3.0, -4.0])
        self.assertTrue(features.loc[[30, 40], "age_if_medicated"].isna().all())
        self.assertTrue(features.loc[[50, 60], "age_if_unmedicated"].isna().all())
        pd.testing.assert_frame_equal(frame, before, check_exact=True)
        self.assertEqual(features.index.tolist(), [30, 40, 50, 60])
        with self.assertRaisesRegex(ValueError, "aligned"):
            data.add_model_features(frame, predictions[:, None])
        with self.assertRaisesRegex(ValueError, "finite"):
            data.add_model_features(frame, np.array([1.0, 2.0, 3.0, np.nan]))


class FoldPopulationTest(unittest.TestCase):
    def setUp(self):
        original, updated = example_tables()
        self.train, _ = data.partition_table(data.canonical_table(original, updated), example_split(original))

    def test_grouped_partition_coverage_and_row_order_invariance(self):
        folds = data.grouped_folds(self.train.pid, 5, 7)
        covered = []
        for fitting, heldout in folds:
            self.assertTrue(set(self.train.pid.iloc[fitting]).isdisjoint(self.train.pid.iloc[heldout]))
            self.assertEqual(set(fitting) | set(heldout), set(range(len(self.train))))
            covered.extend(heldout)
        self.assertEqual(sorted(covered), list(range(len(self.train))))
        shuffled = self.train.sample(frac=1, random_state=123).reset_index(drop=True)
        shuffled_folds = data.grouped_folds(shuffled.pid, 5, 7)
        for (_, heldout), (_, other) in zip(folds, shuffled_folds):
            self.assertEqual(set(self.train.pid.iloc[heldout]), set(shuffled.pid.iloc[other]))

    def test_nested_age_fits_cannot_see_parent_holdout(self):
        plan = data.nested_fold_plan(self.train)
        self.assertEqual(plan["fit_counts"], {"age": 78, "sbp_oof": 12, "final_bp": 6})
        for seed in (0, 1, 2):
            sbp = plan["sbp"][str(seed)]
            self.assertEqual(sbp["seed"], 100 + seed)
            for outer in sbp["folds"]:
                age = outer["age"]
                self.assertEqual(age["population_ids"], outer["train_ids"])
                self.assertEqual(age["parent_train_indices"], outer["train_indices"])
                self.assertTrue(set(age["full_fit"]["train_subjects"]).isdisjoint(outer["heldout_subjects"]))
                for inner in age["folds"]:
                    self.assertTrue(set(inner["train_subjects"]).isdisjoint(outer["heldout_subjects"]))
                    self.assertTrue(set(inner["train_subjects"]).isdisjoint(inner["heldout_subjects"]))
                    self.assertEqual([age["population_ids"][i] for i in inner["train_indices"]], inner["train_ids"])

    def test_fold_input_guards(self):
        with self.assertRaisesRegex(ValueError, "Not enough"):
            data.grouped_folds(["a", "a"], 5, 7)
        with self.assertRaisesRegex(ValueError, "nonempty"):
            data.grouped_folds(["a", None], 2, 7)
        with self.assertRaisesRegex(ValueError, "frozen primary"):
            data.nested_fold_plan(self.train, (0,))
        bad = self.train.copy(deep=True)
        bad.loc[0, "split"] = "test"
        with self.assertRaisesRegex(ValueError, "competition-test"):
            data.nested_fold_plan(bad)


if __name__ == "__main__":
    unittest.main()
