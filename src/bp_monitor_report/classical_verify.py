"""Independent saved-model verification for the report's classical experiment.

This module does not import the experiment's trainer, feature builder, metrics,
or inference helpers. It rebuilds the nested features from saved Boosters and
checks the exact recorded fitting matrices without fitting any model.
"""
from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import re
from unittest.mock import patch

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
STUDY = "report_classical_v1"
PREDICTION_ATOL = 1e-10
SPLIT_SHA256 = "57a84f3927aee0e4c241b004d5d0c4a0204844b65714d0c1ee81b498560d267a"
TARGETS = ["SBP", "DBP"]
SEEDS = [0, 1, 2]
INPUT_PINS = {
    "old_features": "aaed5f58c43e1d674feaad2408ad5b71d375c546194d394c38ee514bf655b115",
    "updated_features": "4f70feff44e7fcae07448c5b4599dc059b734471a4250b9534f7e47b434e94cd",
    "split": SPLIT_SHA256,
}
EXPECTED_COUNTS = {
    "new_models": 142, "reused_models": 2, "new_bp_models": 64,
    "new_age_models": 78, "primary_configuration_seed_jobs": 27,
    "new_primary_jobs": 26, "reused_primary_jobs": 1,
    "total_model_records": 144, "final_bp_models": 54,
    "sbp_oof_models": 12, "standard_bp_models": 48,
    "age_oof_models": 65, "age_full_models": 13,
}
BP_PARAMETERS = {
    "objective": "huber", "alpha": 10., "n_estimators": 500,
    "learning_rate": .03, "num_leaves": 8, "min_child_samples": 40,
    "subsample": .8, "subsample_freq": 1, "colsample_bytree": .5,
    "reg_lambda": 5., "verbose": -1, "n_jobs": 4,
}
AGE_PARAMETERS = {key: value for key, value in BP_PARAMETERS.items() if key != "alpha"}
AGE_PARAMETERS.update(objective="l2", n_estimators=400, random_state=0)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_hash(values):
    """The documented wire fingerprint, independently implemented here."""
    values = np.ascontiguousarray(values)
    digest = hashlib.sha256(json.dumps(
        [list(values.shape), str(values.dtype)], separators=(",", ":"),
    ).encode())
    digest.update(values.tobytes())
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def resolve_source(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def bounded_file(root, name):
    root = Path(root).resolve()
    name = Path(name)
    require(not name.is_absolute() and ".." not in name.parts,
            "Artifact path escapes the run: " + str(name))
    path = root / name
    require(path.resolve().is_relative_to(root) and path.is_file()
            and not path.is_symlink(), "Missing or unsafe artifact: " + str(path))
    return path


def pinned_source(reference, label):
    require(isinstance(reference, dict) and {"path", "sha256"} <= reference.keys(),
            "Malformed source reference: " + label)
    path = resolve_source(reference["path"])
    require(path.is_file() and not path.is_symlink()
            and hash_file(path) == reference["sha256"],
            "Source identity changed: " + label)
    return path


def load_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def exact(actual, expected, label):
    actual, expected = np.asarray(actual), np.asarray(expected)
    require(actual.shape == expected.shape, "Array shape differs: " + label)
    if np.issubdtype(actual.dtype, np.number) and np.issubdtype(expected.dtype, np.number):
        equal = np.array_equal(actual, expected, equal_nan=True)
    else:
        equal = np.array_equal(actual, expected)
    require(equal, "Array values differ: " + label)


def prediction_equal(actual, expected, label, differences):
    actual, expected = np.asarray(actual), np.asarray(expected)
    require(actual.shape == expected.shape and np.isfinite(actual).all()
            and np.isfinite(expected).all(), "Malformed predictions: " + label)
    difference = float(np.max(np.abs(actual.astype(np.float64) - expected)))
    differences[label] = difference
    require(difference <= PREDICTION_ATOL, "Prediction replay differs: " + label)


def score(targets, predictions):
    targets = np.asarray(targets, np.float64)
    predictions = np.asarray(predictions, np.float64)
    require(targets.shape == predictions.shape and targets.ndim == 2
            and targets.shape[1] == 2 and len(targets)
            and np.isfinite(targets).all() and np.isfinite(predictions).all(),
            "Metrics require finite (N, 2) arrays")
    errors = np.abs(predictions - targets).mean(axis=0)
    return {"SBP_MAE": float(errors[0]), "DBP_MAE": float(errors[1]),
            "weighted_MAE": float(0.6 * errors[0] + 0.4 * errors[1])}


def check_score(actual, expected, label):
    require(set(actual) == set(expected), "Metric inventory differs: " + label)
    for name, value in expected.items():
        require(np.isfinite(actual[name]) and abs(actual[name] - value) <= 1e-12,
                "Metric differs: " + label + " " + name)


def subject_folds(subjects, count, seed):
    """Rebuild the archived permutation/modulo subject assignment independently."""
    subjects = np.asarray(subjects, str)
    unique = np.asarray(sorted(set(subjects.tolist())))
    require(len(unique) >= count > 1, "Not enough subjects for declared folds")
    shuffled = np.random.default_rng(seed).permutation(unique)
    membership = {subject: index % count for index, subject in enumerate(shuffled)}
    assignment = np.asarray([membership[subject] for subject in subjects], np.int64)
    return [(np.flatnonzero(assignment != fold), np.flatnonzero(assignment == fold))
            for fold in range(count)]


def augmented(frame, predicted_age):
    """C09 features; unavailable medication interactions remain missing values."""
    predicted_age = np.asarray(predicted_age, np.float64)
    require(predicted_age.shape == (len(frame),) and np.isfinite(predicted_age).all(),
            "Malformed age inference")
    result = frame.copy()
    result["vascular_age_gap"] = predicted_age - frame["age"].to_numpy(np.float64)
    medicated = frame["med_today_yes"] == 1
    result["age_if_medicated"] = frame["age"].where(medicated)
    result["age_if_unmedicated"] = frame["age"].where(~medicated)
    result["bmi_if_medicated"] = frame["bmi"].where(medicated)
    return result


def verify_schema(inventory, schema):
    """Check the planned independent group combinations and exact saved order."""
    classical = inventory["classical"]
    groups = classical["feature_schema"]["groups"]
    groups = {name: value["columns"] if isinstance(value, dict) else value
              for name, value in groups.items()}
    demo, ppg, ecg, acc = [groups[name] for name in ("DEMO", "PPG", "ECG", "ACC")]
    shape, gap, med = [groups[name] for name in ("ECG_SHAPE", "GAP", "MED")]
    expected = {
        "C00": [], "C01": demo, "C02": ppg + ecg + acc + ["round"],
        "C03": demo + ppg, "C04": demo + ecg, "C05": demo + acc,
        "C06": demo + ppg + ecg, "C07": demo + ppg + ecg + acc,
        "C08": demo + ppg + ecg + acc + shape,
        "C09": demo + ppg + ecg + acc + gap + med + shape,
    }
    sizes = [0, 9, 153, 125, 37, 17, 153, 161, 171, 175]
    rows = {row["protocol_row_id"]: row for row in classical["methods"]}
    require(len(classical["methods"]) == len(rows) == 10 and set(rows) == set(expected),
            "Inventory classical method coverage differs")
    require(set(schema) == set(expected) | {"age"}, "Saved schema method coverage differs")
    for index, (method, columns) in enumerate(expected.items()):
        require(len(columns) == sizes[index] and len(columns) == len(set(columns)),
                "Invalid planned predictor list: " + method)
        require(rows[method].get("feature_columns", []) == columns, "Inventory feature order differs: " + method)
        if method != "C00":
            require(rows[method]["planned_primary_seeds"] == SEEDS, "Inventory main seeds differ")
        require(schema[method] == {"sbp": columns, "dbp": columns + (["sbp_hat"] if method == "C09" else [])},
                "Saved feature order differs: " + method)
    age = [column for column in ppg + ecg if column not in ("ecg_ok", "ecg_guided")]
    require(len(age) == 142 and schema["age"] == age
            and classical["feature_schema"]["vascular_age_input_columns"] == age,
            "Age predictor order differs")
    return expected, shape


def verify_inputs(provenance, arrays, inventory, inventory_reference, schema):
    expected, shape = verify_schema(inventory, schema)
    require(provenance["inventory"] == {"path": str(resolve_source(inventory_reference["path"])),
                                       "sha256": inventory_reference["sha256"]},
            "Input provenance names a different inventory")
    require(set(provenance["sources"]) == set(INPUT_PINS), "Input source inventory differs")
    sources = {}
    for name, checksum in INPUT_PINS.items():
        reference = provenance["sources"][name]
        require(reference["sha256"] == checksum, "Input is not protocol-pinned: " + name)
        sources[name] = pinned_source(reference, name)
    original = pd.read_csv(sources["old_features"], dtype={"pid": str, "med_type": str})
    updated = pd.read_csv(sources["updated_features"], dtype={"pid": str, "med_type": str})
    require(original.shape == (4021, 172) and updated.shape == (4021, 182),
            "Source table dimensions differ")
    for frame in (original, updated):
        require(not frame.columns.duplicated().any() and frame.ID.is_unique
                and not frame[["ID", "pid"]].isna().any().any(), "Ambiguous source identities")
    require(set(original.ID) == set(updated.ID) and not set(shape) & set(original),
            "Source ID coverage or original column inventory differs")
    aligned = updated.set_index("ID", drop=False).loc[original.ID].reset_index(drop=True)
    for name in ("ID", "pid", "split", "round", "n_rounds", "sbp", "dbp", "age",
                 "height", "weight", "sex", "med_his", "med_today", "med_type"):
        pd.testing.assert_series_equal(original[name], aligned[name], check_names=False,
                                       check_dtype=False, check_exact=True)
    joined = original.copy()
    for name in shape:
        joined[name] = pd.to_numeric(aligned[name], errors="raise")
    pd.testing.assert_frame_equal(joined[original.columns], original, check_exact=True)
    joined_hash = hashlib.sha256(joined.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    expected_provenance = {
        "schema_version": 1, "study": "report_comparison_v1",
        "original_shape": list(original.shape), "updated_shape": list(updated.shape),
        "joined_shape": list(joined.shape), "joined_csv_sha256": joined_hash,
        "joined_csv_serialization": "pandas.to_csv(index=False, lineterminator='\\n'), UTF-8",
        "shared_columns": original.columns.tolist(), "appended_columns": shape,
        "original_shared_values_preserved_exactly": True, "metadata_and_targets_equal_by_id": True,
        "test_records_exposed_for_fitting": 0, "schemas": expected,
        "age_features": schema["age"], "bp_params": BP_PARAMETERS, "age_params": AGE_PARAMETERS,
    }
    for key, value in expected_provenance.items():
        require(provenance[key] == value, "Canonical provenance differs: " + key)
    joined["male"] = joined.sex.astype(str).str.startswith("m").astype(int)
    joined["bmi"] = joined.weight / (joined.height / 100) ** 2
    joined["med_his_yes"] = joined.med_his.astype(str).str.startswith("y").astype(int)
    joined["med_today_yes"] = joined.med_today.astype(str).str.startswith("y").astype(int)
    joined["med_type_num"] = pd.to_numeric(joined.med_type, errors="coerce")
    split = read_json(sources["split"])
    require(set(split["train_ids"]).isdisjoint(split["validation_ids"])
            and set(split["train_subjects"]).isdisjoint(split["validation_subjects"]),
            "Frozen split has overlap")
    require(set(joined.loc[joined.split == "train", "ID"]) == set(split["train_ids"] + split["validation_ids"]),
            "Labelled input does not match the development split")
    require(set(joined.loc[joined.split == "test", "pid"]).isdisjoint(
        split["train_subjects"] + split["validation_subjects"]), "Test/development subject crossover")
    expected_keys = {"columns"} | {part + "_" + suffix for part in ("train", "validation")
                                   for suffix in ("features", "ids", "subjects", "targets", "rounds")}
    require(set(arrays) == expected_keys, "Saved data array inventory differs")
    exact(arrays["columns"], schema["C08"]["sbp"], "canonical columns")
    parts = []
    for part, count, subject_count in (("train", 2896, 720), ("validation", 724, 180)):
        frame = joined.set_index("ID", drop=False).loc[split[part + "_ids"]].reset_index(drop=True)
        require(len(frame) == count and frame.pid.nunique() == subject_count
                and set(frame.pid) == set(split[part + "_subjects"])
                and (frame.split == "train").all(), "Unexpected fitting/evaluation population: " + part)
        require(provenance[part + "_ids"] == frame.ID.tolist()
                and provenance[part + "_subjects"] == sorted(frame.pid.unique()),
                "Provenance partition identity differs: " + part)
        values = {"ids": frame.ID.to_numpy(str), "subjects": frame.pid.to_numpy(str),
                  "features": frame[schema["C08"]["sbp"]].to_numpy(np.float64),
                  "targets": frame[["sbp", "dbp"]].to_numpy(np.float64),
                  "rounds": frame["round"].to_numpy(np.float64)}
        for suffix, value in values.items():
            name = part + "_" + suffix
            if suffix in ("features", "targets", "rounds"):
                require(arrays[name].dtype == np.float64 and not np.isinf(arrays[name]).any(),
                        "Canonical arrays must be float64 without infinities: " + name)
            exact(arrays[name], value, name)
        require(np.isfinite(values["targets"]).all(), "Nonfinite reference target")
        parts.append(frame)
    return parts


def verify_folds(plan, train):
    def check_population(saved, frame, count, seed):
        ids, subjects = frame.ID.tolist(), frame.pid.tolist()
        require(saved["index_basis"] == "position_in_population_ids" and saved["n_splits"] == count
                and saved["seed"] == seed and saved["population_ids"] == ids
                and saved["population_subjects"] == subjects,
                "Fold population or assignment policy differs")
        require(saved["full_fit"] == {"train_indices": list(range(len(frame))), "train_ids": ids,
                                      "train_subjects": sorted(set(subjects))}, "Full-fold fitting population differs")
        require(len(saved["folds"]) == count, "Wrong fold count")
        for number, (fit, heldout) in enumerate(subject_folds(subjects, count, seed)):
            expected = {"fold": number, "train_indices": fit.tolist(), "heldout_indices": heldout.tolist(),
                        "train_ids": [ids[i] for i in fit], "heldout_ids": [ids[i] for i in heldout],
                        "train_subjects": sorted({subjects[i] for i in fit}),
                        "heldout_subjects": sorted({subjects[i] for i in heldout})}
            actual = saved["folds"][number]
            require(all(actual[key] == value for key, value in expected.items()),
                    "Subject fold indices or identities differ")
    require(plan["schema_version"] == 1 and plan["main_seeds"] == SEEDS
            and plan["age_learner_seed"] == 0
            and plan["fit_counts"] == {"age": 78, "sbp_oof": 12, "final_bp": 6}
            and set(plan["sbp"]) == {str(seed) for seed in SEEDS}, "Nested fold policy differs")
    check_population(plan["top_age"], train, 5, 7)
    for seed in SEEDS:
        outer = plan["sbp"][str(seed)]
        check_population(outer, train, 4, 100 + seed)
        for fold in outer["folds"]:
            inner = fold["age"]
            require(inner["parent_train_indices"] == fold["train_indices"], "Nested fold parent mapping differs")
            check_population(inner, train.iloc[fold["train_indices"]], 5, 7)


def check_booster(booster, model_path, columns, parameters, kind, seed):
    """Inspect both the native saved settings and the executable model schema."""
    iterations = 400 if kind == "age" else 500
    require(booster.feature_name() == list(columns), "Booster feature order differs")
    require(booster.num_trees() == iterations and booster.current_iteration() == iterations,
            "Booster iteration count differs")
    native = dict(re.findall(r"^\[([^:\]]+): ([^\]]*)\]$",
                             Path(model_path).read_text(), flags=re.MULTILINE))
    expected = {"num_iterations": iterations, "learning_rate": .03, "num_leaves": 8,
                "min_data_in_leaf": 40, "bagging_fraction": .8, "bagging_freq": 1,
                "feature_fraction": .5, "lambda_l2": 5., "seed": seed,
                "early_stopping_round": 0}
    if kind == "bp":
        expected["alpha"] = 10.
    for name, value in expected.items():
        require(name in native and float(native[name]) == value,
                "Saved Booster setting differs: " + name)
    objective = native.get("objective")
    require(objective == "huber" if kind == "bp" else objective in ("regression", "regression_l2", "l2"),
            "Saved Booster objective differs")
    require(parameters.get("n_estimators") == iterations
            and parameters.get("random_state") == seed,
            "Declared Booster parameters differ")


class Replay:
    """Verify each fitting population/matrix, then replay the saved estimator."""

    def __init__(self, run, records, settings, train, validation, arrays, schema):
        import lightgbm as lgb
        self.lgb = lgb
        self.run, self.settings = Path(run), settings
        require(isinstance(records, list) and len(records) == 144,
                "Expected exactly 144 saved model records")
        self.records = {record["key"]: record for record in records}
        require(len(self.records) == len(records), "Duplicate saved model keys")
        self.train, self.validation, self.arrays, self.schema = train, validation, arrays, schema
        self.used = set()
        self.native_checks = []

    def model(self, key, fit, heldout, columns, targets, *, kind, role, method,
              seed, scope, fold=None):
        require(key in self.records and key not in self.used, "Missing/repeated model key: " + key)
        record = self.records[key]
        expected = {"kind": kind, "role": role, "method": method, "seed": seed,
                    "scope": scope, "fold": fold, "target": "age" if kind == "age" else ("dbp" if role == "final_dbp" or key.endswith("_dbp") else "sbp")}
        for field, value in expected.items():
            require(record.get(field) == value, "Model receipt differs: " + key + " " + field)
        for name, frame in (("fit", fit), ("heldout", heldout)):
            require(record[name + "_ids"] == frame["ID"].tolist()
                    and record[name + "_subjects"] == sorted(frame["pid"].unique().tolist()),
                    "Model population differs: " + key + " " + name)
        require(set(record["fit_subjects"]).isdisjoint(record["heldout_subjects"]),
                "Subject leakage in model: " + key)
        require(set(record["fit_ids"]) <= set(self.arrays["train_ids"].tolist()),
                "Model fitted outside development training: " + key)
        require(record["feature_columns"] == list(columns), "Fit feature order differs: " + key)
        features = fit[list(columns)].to_numpy(dtype=np.float64)
        targets = np.asarray(targets, dtype=np.float64)
        require(not np.isinf(features).any() and np.isfinite(targets).all(),
                "Invalid fitting inputs: " + key)
        require(record["fit_feature_sha256"] == array_hash(features)
                and record["fit_target_sha256"] == array_hash(targets),
                "Recorded fitting matrix differs: " + key)
        params = dict(self.settings["age_params" if kind == "age" else "bp_params"])
        params["random_state"] = seed
        require(record["parameters"] == params, "Learner recipe differs: " + key)
        expected_origin = "reused" if key in ("C07_seed0_sbp", "C07_seed0_dbp") else "trained"
        require(record["origin"] == expected_origin, "Model reuse/training origin differs: " + key)
        model_path = bounded_file(self.run, record["relative_path"])
        require(hash_file(model_path) == record["sha256"], "Model checksum differs: " + key)
        if expected_origin == "reused":
            source = resolve_source(record["source_path"])
            expected_name = "gbm_seed0_" + record["target"] + ".txt"
            expected_source = ROOT / "results/track1/hybrid_upstream/20261012_holdout_v1/development/models" / expected_name
            require(source.resolve() == expected_source.resolve()
                    and hash_file(source) == record["sha256"],
                    "C07 reused weights are not original development seed 0")
        booster = self.lgb.Booster(model_file=str(model_path))
        check_booster(booster, model_path, columns, record["parameters"], kind, seed)
        require(record["num_iterations"] == (400 if kind == "age" else 500),
                "Recorded model duration differs")
        self.used.add(key)
        self.native_checks.append(key)
        return booster

    def predict(self, booster, frame, columns):
        result = np.asarray(booster.predict(frame[list(columns)], num_threads=4), np.float64)
        require(result.shape == (len(frame),) and np.isfinite(result).all(),
                "Saved model produced invalid predictions")
        return result

    def age(self, population, heldout, *, scope):
        columns = self.schema["age"]
        predicted = np.full(len(population), np.nan, np.float64)
        folds = subject_folds(population.pid, 5, 7)
        for fold, (fit_index, hold_index) in enumerate(folds):
            fit, hold = population.iloc[fit_index], population.iloc[hold_index]
            key = "age_" + scope + f"_fold{fold}"
            model = self.model(key, fit, hold, columns, fit.age.to_numpy(np.float64),
                               kind="age", role="age_oof", method="C09", seed=0,
                               scope=scope, fold=fold)
            predicted[hold_index] = self.predict(model, hold, columns)
        model = self.model("age_" + scope + "_full", population, heldout, columns,
                           population.age.to_numpy(np.float64), kind="age", role="age_full",
                           method="C09", seed=0, scope=scope)
        heldout_predictions = self.predict(model, heldout, columns)
        return predicted, heldout_predictions, model

    def reconstruct(self):
        train, validation = self.train, self.validation
        diagnostics, predictions = {}, {}
        age_oof, age_validation, age_model = self.age(train, validation, scope="top")
        age_train = self.predict(age_model, train, self.schema["age"])
        diagnostics.update(top_age_oof=age_oof, top_age_train_full=age_train,
                           top_age_validation=age_validation)
        fitting_features = augmented(train, age_oof)
        inference_train = augmented(train, age_train)
        inference_validation = augmented(validation, age_validation)
        for seed in SEEDS:
            sbp_oof = np.full(len(train), np.nan, np.float64)
            for fold, (fit_index, hold_index) in enumerate(subject_folds(train.pid, 4, 100 + seed)):
                fit, hold = train.iloc[fit_index], train.iloc[hold_index]
                scope = f"chain_seed{seed}_fold{fold}"
                inner_age, heldout_age, _ = self.age(fit, hold, scope=scope)
                diagnostics[scope + "_age_oof"] = inner_age
                diagnostics[scope + "_age_heldout"] = heldout_age
                fit_features, hold_features = augmented(fit, inner_age), augmented(hold, heldout_age)
                model = self.model(f"C09_seed{seed}_fold{fold}_sbp", fit_features, hold_features,
                                   self.schema["C09"]["sbp"], fit.sbp.to_numpy(np.float64),
                                   kind="bp", role="sbp_oof", method="C09", seed=seed,
                                   scope=scope, fold=fold)
                sbp_oof[hold_index] = self.predict(model, hold_features, self.schema["C09"]["sbp"])
            diagnostics[f"chain_seed{seed}_sbp_oof"] = sbp_oof
            sbp = self.model(f"C09_seed{seed}_sbp", fitting_features, inference_validation,
                             self.schema["C09"]["sbp"], train.sbp.to_numpy(np.float64),
                             kind="bp", role="final_sbp", method="C09", seed=seed, scope="top")
            train_sbp = self.predict(sbp, inference_train, self.schema["C09"]["sbp"])
            validation_sbp = self.predict(sbp, inference_validation, self.schema["C09"]["sbp"])
            dbp_fit = fitting_features.assign(sbp_hat=sbp_oof)
            dbp_train = inference_train.assign(sbp_hat=train_sbp)
            dbp_validation = inference_validation.assign(sbp_hat=validation_sbp)
            dbp = self.model(f"C09_seed{seed}_dbp", dbp_fit, dbp_validation,
                             self.schema["C09"]["dbp"], train.dbp.to_numpy(np.float64),
                             kind="bp", role="final_dbp", method="C09", seed=seed, scope="top")
            predictions[f"C09_seed{seed}_train"] = np.column_stack(
                [train_sbp, self.predict(dbp, dbp_train, self.schema["C09"]["dbp"])])
            predictions[f"C09_seed{seed}_validation"] = np.column_stack(
                [validation_sbp, self.predict(dbp, dbp_validation, self.schema["C09"]["dbp"])])
        for method in [f"C{index:02d}" for index in range(1, 9)]:
            for seed in SEEDS:
                pieces = {role: [] for role in ("train", "validation")}
                for target in ("sbp", "dbp"):
                    columns = self.schema[method][target]
                    model = self.model(f"{method}_seed{seed}_{target}", train, validation,
                                       columns, train[target].to_numpy(np.float64),
                                       kind="bp", role="standard", method=method,
                                       seed=seed, scope="top")
                    for role, frame in (("train", train), ("validation", validation)):
                        pieces[role].append(self.predict(model, frame, columns))
                for role in pieces:
                    predictions[f"{method}_seed{seed}_{role}"] = np.column_stack(pieces[role])
        for method in [f"C{index:02d}" for index in range(1, 10)]:
            for role in ("train", "validation"):
                predictions[f"{method}_ensemble_{role}"] = np.stack(
                    [predictions[f"{method}_seed{seed}_{role}"].astype(np.float64)
                     for seed in SEEDS], axis=0).mean(axis=0, dtype=np.float64)
        median = np.median(self.arrays["train_targets"].astype(np.float64), axis=0)
        for role in ("train", "validation"):
            predictions["C00_ensemble_" + role] = np.tile(median, (len(self.arrays[role + "_ids"]), 1))
        require(self.used == set(self.records), "Saved model inventory contains unused models")
        return diagnostics, predictions


def count_models(records):
    final = [record for record in records if record["role"] in ("standard", "final_sbp", "final_dbp")]
    jobs = {}
    for record in final:
        jobs.setdefault((record["method"], record["seed"]), []).append(record)
    require(len(jobs) == 27 and all(len(items) == 2 and {item["target"] for item in items} == {"sbp", "dbp"}
                                   for items in jobs.values()), "Primary job/target inventory differs")
    require(all(len({item["origin"] for item in items}) == 1 for items in jobs.values()),
            "Mixed origin within one primary seed job")
    new = [record for record in records if record["origin"] == "trained"]
    counts = {
        "new_models": len(new), "reused_models": sum(record["origin"] == "reused" for record in records),
        "new_bp_models": sum(record["kind"] == "bp" for record in new),
        "new_age_models": sum(record["kind"] == "age" for record in new),
        "primary_configuration_seed_jobs": len(jobs),
        "new_primary_jobs": sum(items[0]["origin"] == "trained" for items in jobs.values()),
        "reused_primary_jobs": sum(items[0]["origin"] == "reused" for items in jobs.values()),
        "total_model_records": len(records), "final_bp_models": len(final),
        "sbp_oof_models": sum(record["role"] == "sbp_oof" for record in records),
        "standard_bp_models": sum(record["role"] == "standard" for record in records),
        "age_oof_models": sum(record["role"] == "age_oof" for record in records),
        "age_full_models": sum(record["role"] == "age_full" for record in records),
    }
    require(counts == EXPECTED_COUNTS, "Unexpected total, new, reused, auxiliary or main fit count")
    return counts


def verify_metrics(report, arrays, predictions, schema, inventory):
    require(report["schema_version"] == 1 and report["study"] == STUDY
            and report["target_order"] == TARGETS and report["selection_performed"] is False
            and report["metric"] == "raw recording-weighted 0.6SBP+0.4DBP MAE",
            "Metric or model-selection policy differs")
    methods = {row["protocol_row_id"]: row for row in inventory["classical"]["methods"]}
    require(set(report["methods"]) == set(methods), "Metrics method coverage differs")
    exact(report["median_reference"], np.median(arrays["train_targets"], axis=0), "training median")
    checks = 0
    for method, specification in methods.items():
        saved = report["methods"][method]
        require(saved["name"] == specification["label"]
                and saved["features_sbp"] == len(schema[method]["sbp"])
                and saved["features_dbp"] == len(schema[method]["dbp"]),
                "Metric method label/predictor count differs: " + method)
        seeds = [] if method == "C00" else [str(seed) for seed in SEEDS]
        require(set(saved["per_seed"]) == set(seeds), "Metric seed coverage differs")
        for label, metric_set in [("ensemble", saved["ensemble"])] + [
                ("seed" + seed, saved["per_seed"][seed]) for seed in seeds]:
            require(set(metric_set) == {"train", "validation"}, "Metric partition coverage differs")
            for part in ("train", "validation"):
                key = method + "_" + label + "_" + part
                check_score(metric_set[part], score(arrays[part + "_targets"], predictions[key]), key)
                checks += 1
    return checks


def verify_reuse(run, inventory, configuration, arrays, predictions, differences):
    manifest_path = resolve_source(inventory["classical"]["original_seed0_reuse"]["model_manifest"])
    historical = read_json(manifest_path)
    require(historical["complete"] is True and historical["stage"] == "development"
            and historical["seeds"]["gbm"] == [0]
            and historical["settings"]["gbm"] == BP_PARAMETERS
            and historical["columns"]["gbm"] == inventory["classical"]["methods"][7]["feature_columns"],
            "Historical seed-0 bundle is not eligible")
    identity = historical["identity"]
    for part in ("train", "validation"):
        require(identity["split"][part + "_ids"] == arrays[part + "_ids"].tolist()
                and sorted(identity["split"][part + "_subjects"]) == sorted(set(arrays[part + "_subjects"].tolist())),
                "Reused bundle fitting/evaluation identity differs")
    for name, version in configuration["environment"]["packages"].items():
        require(identity["environment"]["packages"][name] == version,
                "Reused model environment differs: " + name)
    for target in ("sbp", "dbp"):
        name = "gbm_seed0_" + target + ".txt"
        require(hash_file(manifest_path.parent / name) == historical["files"][name],
                "Historical saved Booster checksum differs")
    historical_predictions = manifest_path.parent.parent / "validation_predictions.npz"
    values = load_arrays(historical_predictions)
    prediction_equal(predictions["C07_seed0_validation"], values["gbm_per_seed"][0],
                     "C07_original_seed0_validation", differences)
    receipt = read_json(run / "reuse_preflight.json")
    require(receipt["status"] == "passed" and receipt["max_prediction_difference"] == 0.0
            and resolve_source(receipt["model_manifest"]).resolve() == manifest_path.resolve()
            and receipt["model_manifest_sha256"] == hash_file(manifest_path)
            and resolve_source(receipt["predictions"]).resolve() == historical_predictions.resolve()
            and receipt["predictions_sha256"] == hash_file(historical_predictions),
            "Historical reuse preflight receipt differs")


def verify_preservation(run, configuration):
    audit_path = pinned_source(configuration["pins"]["artifact_audit"], "historical artifact audit")
    audit = read_json(audit_path)
    checked = 0
    for entry in audit["files"]:
        path = resolve_source(entry["path"])
        if entry["exists"]:
            require(path.is_file() and hash_file(path) == entry["sha256"],
                    "Historical artifact changed: " + str(path))
            checked += 1
        else:
            require(not path.exists(), "Formerly absent historical artifact was created: " + str(path))
    expected = {"status": "passed", "existing_files_checked": checked,
                "expected_absent_files": sum(not entry["exists"] for entry in audit["files"])}
    for name in ("preservation_before.json", "preservation_after.json"):
        require(read_json(run / name) == expected, "Historical preservation receipt differs")
    return expected


def verify_events(run, records, counts):
    events = [json.loads(line) for line in (run / "fit_events.jsonl").read_text().splitlines()]
    expected, index = [], 0
    for record in records:
        if record["origin"] == "trained":
            index += 1
            require(record["new_fit_index"] == index and np.isfinite(record["training_seconds"])
                    and record["training_seconds"] >= 0, "Fit index or timing differs")
            expected += [{"event": event, "key": record["key"], "new_fit_index": index}
                         for event in ("fit_started", "fit_completed")]
        else:
            require(record["training_seconds"] == 0.0
                    and record["source_sha256"] == record["sha256"], "Reuse receipt differs")
            expected.append({"event": "model_reused", "key": record["key"],
                             "source_sha256": record["sha256"]})
    require(events == expected and index == 142, "Fit event ledger differs or contains extra fits")
    execution = read_json(run / "execution.json")
    require(execution["new_fit_starts"] == 142 and execution["fit_counts"] == counts
            and execution["model_selection"] is False and execution["postprocessing"] is False
            and execution["test_predictions"] is False, "Execution policy differs")


def _verify(run):
    complete_path = bounded_file(run, "complete.json")
    complete = read_json(complete_path)
    require(complete["schema_version"] == 1 and complete["study"] == STUDY
            and complete["status"] == "training_complete", "Run is not training-complete")
    actual_files = {str(path.relative_to(run)) for path in run.rglob("*") if path.is_file()} - {"complete.json"}
    require(set(complete["files"]) == actual_files and "failure.json" not in actual_files,
            "Completed artifact inventory differs or records a failure")
    for name, checksum in complete["files"].items():
        require(hash_file(bounded_file(run, name)) == checksum, "Artifact checksum differs: " + name)
    configuration = read_json(run / "configuration.json")
    settings = {"seeds": SEEDS, "threads": 4, "bp_params": BP_PARAMETERS, "age_params": AGE_PARAMETERS}
    require(configuration["schema_version"] == 1 and configuration["study"] == STUDY
            and configuration["settings"] == settings, "Frozen learner settings differ")
    for name in ("protocol", "inventory", "config_source"):
        pinned_source(configuration[name], name)
    frozen_config = read_json(pinned_source(configuration["config_source"], "config_source"))
    require(frozen_config["settings"] == settings
            and frozen_config["expected_counts"] == EXPECTED_COUNTS
            and frozen_config["pins"] == configuration["pins"], "Run differs from its frozen configuration")
    for name, reference in configuration["pins"].items():
        pinned_source(reference, name)
    require(configuration["protocol"] == configuration["pins"]["protocol"]
            and configuration["inventory"] == configuration["pins"]["inventory"],
            "Conflicting protocol/inventory references")
    source_names = {"src/bp_monitor_report/" + name for name in (
        "classical_training.py", "classical_data.py", "classical_utils.py", "__init__.py")}
    source_names.add("scripts/run_track1_report_classical.py")
    require(set(configuration["source_files"]) == source_names, "Training source inventory differs")
    for name, checksum in configuration["source_files"].items():
        require(hash_file(bounded_file(ROOT, name)) == checksum, "Training source changed: " + name)
    environment = configuration["environment"]
    require(environment["python"] == platform.python_version()
            and set(environment["packages"]) == {"lightgbm", "numpy", "pandas", "scikit-learn"},
            "Python/package inventory differs")
    for name, version in environment["packages"].items():
        require(metadata.version(name) == version, "Replay package version differs: " + name)
    inventory = read_json(resolve_source(configuration["inventory"]["path"]))
    schema = read_json(run / "schema.json")
    arrays = load_arrays(run / "data.npz")
    train, validation = verify_inputs(read_json(run / "input_manifest.json"), arrays, inventory,
                                     configuration["inventory"], schema)
    verify_folds(read_json(run / "folds.json"), train)
    manifest = read_json(run / "model_manifest.json")
    require(manifest["schema_version"] == 1, "Model manifest version differs")
    counts = count_models(manifest["records"])
    report = read_json(run / "metrics.json")
    for label, saved in (("configuration", configuration["expected_counts"]), ("models", manifest["counts"]),
                         ("complete", complete["fit_counts"]), ("metrics", report["fit_counts"])):
        require(saved == counts, "Fit count receipt differs: " + label)
    verify_events(run, manifest["records"], counts)
    replay = Replay(run, manifest["records"], settings, train, validation, arrays, schema)
    diagnostics, predictions = replay.reconstruct()
    differences = {}
    saved_diagnostics = load_arrays(run / "diagnostics.npz")
    require(set(saved_diagnostics) == set(diagnostics), "Diagnostic array inventory differs")
    for name, value in diagnostics.items():
        require(saved_diagnostics[name].dtype == np.float64, "Diagnostic predictions must be float64")
        prediction_equal(saved_diagnostics[name], value, name, differences)
    saved_predictions = load_arrays(run / "predictions.npz")
    metadata_keys = {name for name in arrays if name != "columns" and not name.endswith("_features")}
    require(set(saved_predictions) == set(predictions) | metadata_keys, "Prediction array inventory differs")
    for name in metadata_keys:
        exact(saved_predictions[name], arrays[name], "prediction metadata " + name)
    for name, value in predictions.items():
        require(saved_predictions[name].dtype == np.float64, "Predictions must be float64: " + name)
        prediction_equal(saved_predictions[name], value, name, differences)
    metric_checks = verify_metrics(report, arrays, predictions, schema, inventory)
    verify_reuse(run, inventory, configuration, arrays, predictions, differences)
    preservation = verify_preservation(run, configuration)
    # Refuse acceptance if any artifact or source changed during the replay.
    for name, checksum in complete["files"].items():
        require(hash_file(bounded_file(run, name)) == checksum, "Artifact changed during verification: " + name)
    for name, checksum in configuration["source_files"].items():
        require(hash_file(ROOT / name) == checksum, "Source changed during verification: " + name)
    return {"schema_version": 1, "study": STUDY, "complete_sha256": hash_file(complete_path),
            "fit_counts": counts, "source_files": configuration["source_files"],
            "max_prediction_difference": max(differences.values()),
            "prediction_differences": differences, "prediction_atol": PREDICTION_ATOL,
            "checks": {"artifact_checksums": len(actual_files), "saved_models_replayed": len(replay.used),
                       "fitting_matrix_and_target_hashes": len(replay.used), "nested_subject_folds": "passed",
                       "training_only_fitting_populations": "passed", "canonical_shared_values": "passed",
                       "raw_metric_sets_recomputed": metric_checks, "prediction_arrays": len(predictions),
                       "diagnostic_arrays": len(diagnostics), "float64_equal_seed_ensembles": "passed",
                       "C09_training_metric_uses_full_fitted_inference_pipeline": "passed",
                       "C07_original_seed0_replay": "passed", "historical_preservation": preservation,
                       "fit_event_ledger": "passed", "source_pins": "passed", "no_selection": "passed"}}


def prohibit_training(*args, **kwargs):
    raise RuntimeError("Model fitting is forbidden during independent verification")


def verify(run, output):
    """Verify a completed run; the output must be a fresh, separate directory."""
    import lightgbm as lgb
    run, output = Path(run).resolve(), Path(output).resolve()
    require(run.is_dir() and not output.exists() and not output.is_relative_to(run),
            "Verification needs a completed run and a fresh separate output directory")
    with ExitStack() as guards:
        for owner, name in ((lgb, "train"), (lgb.LGBMRegressor, "fit"),
                            (lgb.Booster, "update"), (lgb.Booster, "refit")):
            guards.enter_context(patch.object(owner, name, side_effect=prohibit_training))
        receipt = _verify(run)
    output.mkdir(parents=True, exist_ok=False)
    receipt.update(status="passed", run=str(run), created_utc=datetime.now(timezone.utc).isoformat(),
                   verifier_sources={str(Path(__file__).relative_to(ROOT)): hash_file(__file__)},
                   training_forbidden=True, new_model_fits=0)
    (output / "verification.json").write_text(json.dumps(receipt, sort_keys=True, indent=2,
                                                        allow_nan=False) + "\n")
    return receipt
