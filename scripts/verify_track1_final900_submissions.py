#!/usr/bin/env python3
"""Independently audit final-900 fitting, replay models and check submissions.

No training or exporter helpers are imported. Fold assignments, model inputs,
OOF predictions and final pointwise transformations are reconstructed here.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import zipfile

sys.dont_write_bytecode = True
import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "results/track1/final900_record_independent_20261031"
DEVELOPMENT = ROOT / "results/track1/report_classical_v1/20261022_development"
COLUMNS = ["ID", "Predicted_SBP", "Predicted_DBP"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def array_digest(value):
    value = np.ascontiguousarray(value)
    checksum = hashlib.sha256(json.dumps([list(value.shape), str(value.dtype)],
                                        separators=(",", ":")).encode())
    checksum.update(memoryview(value).cast("B"))
    return checksum.hexdigest()


def exact(left, right, label):
    require(np.array_equal(left, right), label + " differs")


def close(left, right, label, tolerance=1e-10):
    left, right = np.asarray(left), np.asarray(right)
    require(left.shape == right.shape and np.isfinite(left).all()
            and np.isfinite(right).all(), label + " shape or finite values differ")
    maximum = float(np.max(np.abs(left - right))) if left.size else 0.0
    require(maximum <= tolerance, f"{label}: maximum difference {maximum}")
    return maximum


def verify_references(value):
    references = []
    def visit(item):
        if isinstance(item, dict):
            if isinstance(item.get("path"), str) and isinstance(item.get("sha256"), str):
                references.append(item)
            for child in item.values():
                visit(child)
        elif isinstance(item, list):
            for child in item:
                visit(child)
    visit(value)
    for item in references:
        require(digest(item["path"]) == item["sha256"], "Reference checksum: " + item["path"])
    return len(references)


def independent_folds(subjects, count, seed):
    shuffled = np.random.default_rng(seed).permutation(sorted(set(subjects)))
    membership = {subject: position % count for position, subject in enumerate(shuffled)}
    assignment = np.array([membership[subject] for subject in subjects])
    return [(np.flatnonzero(assignment != fold), np.flatnonzero(assignment == fold))
            for fold in range(count)]


def verify_plan(plan, frame, count, seed):
    require(plan["n_splits"] == count and plan["seed"] == seed, "Fold settings differ")
    exact(plan["population_ids"], frame.ID, "Fold recording population")
    exact(plan["population_subjects"], frame.pid, "Fold subject population")
    exact(plan["full_fit"]["train_ids"], frame.ID, "Full fit population")
    result = independent_folds(frame.pid.tolist(), count, seed)
    require(len(plan["folds"]) == count, "Wrong fold count")
    for number, ((train, held), saved) in enumerate(zip(result, plan["folds"])):
        require(saved["fold"] == number, "Wrong fold number")
        for label, indices in (("train", train), ("heldout", held)):
            exact(saved[label + "_indices"], indices, "Fold indices")
            exact(saved[label + "_ids"], frame.iloc[indices].ID, "Fold IDs")
            exact(saved[label + "_subjects"], sorted(set(frame.iloc[indices].pid)), "Fold subjects")
        require(not set(frame.iloc[train].pid) & set(frame.iloc[held].pid), "Subject leakage in fold")
    return result


def derived_features(frame, age_predictions):
    result = frame.copy()
    result["vascular_age_gap"] = np.asarray(age_predictions) - result.age.to_numpy()
    medicated = result.med_today_yes == 1
    result["age_if_medicated"] = result.age.where(medicated)
    result["age_if_unmedicated"] = result.age.where(~medicated)
    result["bmi_if_medicated"] = result.bmi.where(medicated)
    return result


def audit_classical(directory, official_ids):
    run = directory / "classical_fit"
    completion = read_json(run / "complete.json")
    require(completion["status"] == "complete", "Classical fitting is incomplete")
    for name, checksum in completion["files"].items():
        require(digest(run / name) == checksum, "Classical completion checksum: " + name)
    provenance = read_json(directory / "classical_provenance.json")
    reference_count = verify_references(provenance)
    inputs = read_json(run / "input_manifest.json")
    plan = read_json(run / "folds.json")
    configuration = read_json(run / "configuration.json")
    records = read_json(run / "model_manifest.json")["records"]
    require(len(records) == 96 and len({r["key"] for r in records}) == 96, "Expected 96 unique fits")
    by_key = {record["key"]: record for record in records}
    frozen = {r["key"]: r for r in read_json(DEVELOPMENT / "model_manifest.json")["records"]}
    diagnostics = load_npz(run / "diagnostics.npz")
    exported = load_npz(directory / "classical_raw.npz")
    saved_data = load_npz(run / "data.npz")
    old = pd.read_csv(inputs["sources"]["old_features"]["path"], dtype={"ID": str, "pid": str, "med_type": str})
    new = pd.read_csv(inputs["sources"]["updated_features"]["path"], dtype={"ID": str, "pid": str, "med_type": str})
    additions = provenance["ecg_shape_columns"]
    require(len(additions) == 10, "ECG shape recipe differs")
    frame = old.copy()
    frame[additions] = new.set_index("ID").loc[old.ID, additions].to_numpy()
    frame["male"] = frame.sex.astype(str).str.startswith("m").astype(int)
    frame["bmi"] = frame.weight / (frame.height / 100) ** 2
    frame["med_his_yes"] = frame.med_his.astype(str).str.startswith("y").astype(int)
    frame["med_today_yes"] = frame.med_today.astype(str).str.startswith("y").astype(int)
    frame["med_type_num"] = pd.to_numeric(frame.med_type, errors="coerce")
    train = frame[frame.split == "train"].reset_index(drop=True)
    test = frame[frame.split == "test"].set_index("ID", drop=False).loc[official_ids].reset_index(drop=True)
    require((len(train), train.pid.nunique(), len(test), test.pid.nunique()) == (3620, 900, 401, 100),
            "Classical full-training or test population differs")
    require(not set(train.pid) & set(test.pid) and test[["sbp", "dbp"]].isna().all().all(),
            "Test subjects overlap fitting subjects or have labels")
    split = read_json(ROOT / "reproducibility/track1/subject_holdout_80_20_seed42.json")
    require(set(train.ID) == set(split["train_ids"]) | set(split["validation_ids"]), "Official training coverage differs")
    for part, table in (("train", train), ("test", test)):
        exact(inputs[part + "_ids"], table.ID, part + " input IDs")
        exact(inputs[part + "_subjects"], sorted(set(table.pid)), part + " subjects")
        exact(saved_data[part + "_ids"], table.ID, part + " saved IDs")
        require(np.array_equal(saved_data[part + "_features"],
                               table[saved_data["columns"].tolist()].to_numpy(float), equal_nan=True),
                part + " source features differ")
    exact(exported["train_targets"], train[["sbp", "dbp"]], "Full-training targets")
    centre = np.median(train[["sbp", "dbp"]].to_numpy(), axis=0)
    exact(centre, [115, 74.5], "Full-training target medians")
    models, checked, replay_deltas = {}, set(), []

    def check_model(key, fitted, held):
        record = by_key[key]
        require(record["parameters"] == frozen[key]["parameters"]
                and record["feature_columns"] == frozen[key]["feature_columns"], "Frozen C09 recipe differs: " + key)
        exact(record["fit_ids"], fitted.ID, key + " fitting IDs")
        exact(record["heldout_ids"], held.ID, key + " heldout IDs")
        exact(record["fit_subjects"], sorted(set(fitted.pid)), key + " fitting subjects")
        exact(record["heldout_subjects"], sorted(set(held.pid)), key + " heldout subjects")
        require(set(fitted.pid) <= set(train.pid) and not set(fitted.pid) & set(test.pid)
                and not set(fitted.pid) & set(held.pid), "Fitting population leakage: " + key)
        require(array_digest(fitted[record["feature_columns"]].to_numpy(np.float64)) == record["fit_feature_sha256"],
                "Fitting feature matrix differs: " + key)
        require(array_digest(fitted[record["target"]].to_numpy(np.float64)) == record["fit_target_sha256"],
                "Fitting targets differ: " + key)
        model = lgb.Booster(model_file=str(run / record["relative_path"]))
        require(model.feature_name() == record["feature_columns"]
                and model.current_iteration() == record["parameters"]["n_estimators"], "Native model recipe differs")
        models[key] = model
        checked.add(key)
        return model

    def predict(key, rows):
        return models[key].predict(rows[by_key[key]["feature_columns"]].astype(np.float64), num_threads=4)

    def age_audit(population, held, age_plan, scope, oof_key, held_key):
        folds = verify_plan(age_plan, population, 5, 7)
        oof = np.full(len(population), np.nan)
        for number, (a, b) in enumerate(folds):
            key = f"age_{scope}_fold{number}"
            check_model(key, population.iloc[a], population.iloc[b])
            oof[b] = predict(key, population.iloc[b])
        key = f"age_{scope}_full"
        check_model(key, population, held)
        held_predictions = predict(key, held)
        replay_deltas.extend([close(oof, diagnostics[oof_key], oof_key),
                              close(held_predictions, diagnostics[held_key], held_key)])
        return oof, held_predictions

    top_age, test_age = age_audit(train, test, plan["top_age"], "top", "top_age_oof", "top_age_test")
    train_aug, test_aug = derived_features(train, top_age), derived_features(test, test_age)
    predictions = []
    for seed in (0, 1, 2):
        folds = verify_plan(plan["sbp"][str(seed)], train, 4, 100 + seed)
        sbp_oof = np.full(len(train), np.nan)
        for number, (a, b) in enumerate(folds):
            scope = f"chain_seed{seed}_fold{number}"
            inner, held = train.iloc[a].reset_index(drop=True), train.iloc[b].reset_index(drop=True)
            inner_age, held_age = age_audit(inner, held, plan["sbp"][str(seed)]["folds"][number]["age"],
                scope, scope + "_age_oof", scope + "_age_heldout")
            inner_aug, held_aug = derived_features(inner, inner_age), derived_features(held, held_age)
            key = f"C09_seed{seed}_fold{number}_sbp"
            check_model(key, inner_aug, held_aug)
            sbp_oof[b] = predict(key, held_aug)
        replay_deltas.append(close(sbp_oof, diagnostics[f"chain_seed{seed}_sbp_oof"], "SBP OOF replay"))
        key = f"C09_seed{seed}_sbp"
        check_model(key, train_aug, test_aug)
        sbp = predict(key, test_aug)
        key = f"C09_seed{seed}_dbp"
        check_model(key, train_aug.assign(sbp_hat=sbp_oof), test_aug.assign(sbp_hat=sbp))
        dbp = predict(key, test_aug.assign(sbp_hat=sbp))
        predictions.append(np.column_stack([sbp, dbp]))
    require(checked == set(by_key), "Not every fit was independently checked")
    require(sum(r["kind"] == "age" for r in records) == 78
            and sum(r["role"] == "sbp_oof" for r in records) == 12
            and sum(r["role"] in ("final_sbp", "final_dbp") for r in records) == 6, "Fit counts differ")
    per_seed = np.stack(predictions)
    replay_deltas.append(close(per_seed, exported["per_seed"], "Full401 final model replay"))
    replay_deltas.append(close(per_seed.mean(0), exported["predictions"], "Three-seed mean"))
    exact(exported["ids"], official_ids, "Classical official test IDs")
    exact(exported["seeds"], [0, 1, 2], "Classical seeds")

    def forward(rows):
        augmented = derived_features(rows, predict("age_top_full", rows))
        result = []
        for seed in range(3):
            sbp = predict(f"C09_seed{seed}_sbp", augmented)
            dbp = predict(f"C09_seed{seed}_dbp", augmented.assign(sbp_hat=sbp))
            result.append(np.column_stack([sbp, dbp]))
        return np.stack(result).mean(0)

    selected = [0, 1, 2, 3, 4, 127, 128, 400]
    batch = forward(test.iloc[selected])
    single = np.concatenate([forward(test.iloc[[i]]) for i in selected])
    reverse = forward(test.iloc[selected[::-1]])[::-1]
    invariance = {"subset_vs_saved": close(batch, exported["predictions"][selected], "Subset replay"),
                  "singletons": close(batch, single, "Singleton replay"),
                  "reversed": close(batch, reverse, "Reversed replay")}
    return {"fits": 96, "age_fits": 78, "sbp_oof_fits": 12, "final_bp_fits": 6,
            "all_fitting_ids_inside_official_900": True, "test_excluded_from_all_fits": True,
            "nested_subject_folds_independently_reconstructed": True,
            "frozen_development_hyperparameters_and_features_preserved": True,
            "all96_fit_feature_and_target_hashes_reconstructed": True,
            "all96_native_models_loaded": True, "all_oof_diagnostics_replayed": True,
            "max_replay_difference_mmhg": max(replay_deltas), "actual_model_invariance": invariance,
            "reference_checks": reference_count, "training_medians": centre.tolist()}, train, test


def audit_neural(directory, train, test, official_ids):
    provenance = read_json(directory / "neural_provenance.json")
    reference_count = verify_references(provenance)
    raw = load_npz(directory / "neural_raw.npz")
    exact(raw["ids"], official_ids, "Neural official IDs")
    exact(raw["seeds"], [1000, 1001, 1002], "Fixed first three neural seeds")
    state = read_json(provenance["prepared_files"]["preprocessing.json"]["path"])
    require(state["training_subjects"] == 900 and state["training_rows"] == 3620, "Neural preprocessing population")
    exact(state["bp_center"], train[["sbp", "dbp"]].to_numpy().mean(0).astype(np.float32), "Neural target centre")
    for item in state["stats"].values():
        values = train[item["columns"]].astype(float)
        for key, expected in (("mean", values.mean()), ("std_plus_epsilon", values.std() + 1e-6)):
            actual = np.asarray(item[key], dtype=np.float64)
            require(np.allclose(actual, expected.to_numpy(), rtol=0, atol=1e-10, equal_nan=True),
                    "Neural context normalization is not the full-training statistic")
    source_manifest = read_json(provenance["source_prediction_manifest"]["path"])
    require(set(source_manifest["train_ids"]) == set(train.ID), "Neural training recording coverage")
    lookup = {rid: i for i, rid in enumerate(source_manifest["test_ids"])}
    order = [lookup[rid] for rid in official_ids]
    predictions = []
    for item in provenance["per_seed"]:
        fit = read_json(item["fit_manifest"]["path"])
        require(fit["selection"] == "fixed_epoch_no_validation" and fit["epochs"] == 11
                and fit["schedule_epochs"] == 32 and fit["completed_steps"] == 627
                and not fit["test_labels_used"] and not fit["validation_labels_used"], "Neural fixed fitting policy differs")
        require(set(fit["partitions"]["train"]["ids"]) == set(train.ID)
                and set(fit["partitions"]["train"]["subjects"]) == set(train.pid)
                and set(fit["partitions"]["test"]["ids"]) == set(test.ID), "Neural fit population differs")
        require(fit["target_state"] == state, "Neural frozen preprocessing differs")
        saved = load_npz(item["saved_predictions"]["path"])
        reconstructed = saved["test_views"].mean(0) * np.float32(12) + np.asarray(state["bp_center"], np.float32)
        exact(reconstructed, saved["test"], "Neural saved view arithmetic")
        predictions.append(saved["test"][order])
    per_seed = np.stack(predictions).astype(np.float64)
    close(per_seed, raw["per_seed"], "Neural seed predictions")
    close(per_seed.mean(0), raw["predictions"], "Neural three-seed average")
    return {"training_subjects": 900, "training_records": 3620, "seeds": [1000, 1001, 1002],
            "fixed_epoch": 11, "development_selected_schedule": 32,
            "test_excluded_from_fitting": True, "training_preprocessing_verified": True,
            "saved_view_arithmetic_and_seed_mean_exact": True, "reference_checks": reference_count}


def audit_bundle(directory, submission_dir, official_ids, train):
    manifest = read_json(directory / "submission_manifest.json")
    refs = verify_references(manifest)
    predictions = load_npz(directory / "submission_predictions.npz")
    classical = load_npz(directory / "classical_raw.npz")
    neural = load_npz(directory / "neural_raw.npz")
    exact(predictions["ids"], official_ids, "Bundle official IDs")
    exact(predictions["subjects"], classical["subjects"], "Bundle subjects")
    exact(predictions["rounds"], classical["rounds"], "Bundle rounds")
    exact(predictions["target_order"], ["SBP", "DBP"], "Bundle target order")
    exact(predictions["classical_seeds"], [0, 1, 2], "Bundle classical seeds")
    exact(predictions["neural_seeds"], [1000, 1001, 1002], "Bundle neural seeds")
    require(not any("validation" in key or "targets" in key for key in predictions),
            "Bundle unexpectedly contains evaluation labels or validation results")
    require(manifest["training_subjects"] == 900 and not manifest["test_metrics_available"]
            and not manifest["uploaded_to_kaggle"] and not manifest["prior_kaggle_scores_applicable"],
            "Bundle population, metrics or upload policy differs")
    for key in ("subject_averaging", "round_correction", "recipient_cohort_statistics"):
        require(manifest["postprocessing"][key] is False, "Cross-record processing enabled")
    centre = np.median(train[["sbp", "dbp"]].to_numpy(), axis=0)
    exact(predictions["target_medians"], centre, "Bundle training medians")
    exact(manifest["postprocessing"]["target_medians"], centre, "Manifest training medians")
    blend = (classical["predictions"] + neural["predictions"]) / 2
    expected = {"lightgbm": classical["predictions"], "fusionnet": neural["predictions"], "hybrid": blend}
    for factor, name in ((1.3, "hybrid_stretch_1p3"), (1.7, "hybrid_stretch_1p7")):
        expected[name] = np.where(blend > centre, centre + factor * (blend - centre), blend)
    formula_differences = {name: close(predictions[name], values, name + " independent formula")
                           for name, values in expected.items()}
    require(len(manifest["submissions"]) == 5 and len(list(submission_dir.glob("*.csv"))) == 5,
            "Expected exactly five submission CSVs")
    csv_results = []
    for entry in manifest["submissions"]:
        path = Path(entry["path"])
        require(path.parent == submission_dir.resolve(), "Unexpected submission location")
        with path.open(newline="") as handle:
            rows = list(csv.reader(handle))
        require(rows[0] == COLUMNS and len(rows) == 402 and all(len(row) == 3 for row in rows),
                "Submission CSV schema or row count differs")
        exact([row[0] for row in rows[1:]], official_ids, "Submission CSV IDs")
        values = np.asarray([row[1:] for row in rows[1:]], dtype=float)
        difference = close(values, expected[entry["method"]], "CSV six-decimal serialization", 5.1e-7)
        csv_results.append({"method": entry["method"], "rows": 401,
                            "max_serialization_difference_mmhg": difference, "sha256": digest(path)})
    require((submission_dir / "manifest.json").read_bytes() == (directory / "submission_manifest.json").read_bytes(),
            "Submission manifest copy differs")
    archive = submission_dir.with_suffix(".zip")
    with zipfile.ZipFile(archive) as bundle:
        expected_names = [entry["filename"] for entry in manifest["submissions"]] + ["README.txt", "manifest.json"]
        require(sorted(bundle.namelist()) == sorted(expected_names), "ZIP member list differs")
        for name in expected_names:
            require(bundle.read(name) == (submission_dir / name).read_bytes(), "ZIP content differs: " + name)
    return {"csv_count": 5, "rows_each": 401, "official_ids_order_schema_exact": True,
            "finite_predictions": True, "training_medians": centre.tolist(),
            "fixed_equal_weight_blend": True, "upper_tail_only_stretch_of_raw_blend": True,
            "maximum_formula_difference_mmhg": max(formula_differences.values()),
            "csv_checks": csv_results, "zip_contents_exact": True, "zip_sha256": digest(archive),
            "reference_checks": refs, "test_metrics_available": False, "validation_recomputed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT)
    parser.add_argument("--submission-dir", type=Path, default=ROOT / "submissions/final900_record_independent_20261031")
    parser.add_argument("--components-only", action="store_true")
    args = parser.parse_args()
    with (ROOT / "data/bhi-2026-data-challenge-competition-track1/Sample_Submission.csv").open(newline="") as handle:
        sample = list(csv.reader(handle))
    require(sample[0] == COLUMNS, "Official submission schema differs")
    ids = [row[0] for row in sample[1:]]
    classical, train, test = audit_classical(args.result_dir, ids)
    neural = audit_neural(args.result_dir, train, test, ids)
    report = {"schema_version": 1, "status": "passed", "verified_utc": datetime.now(timezone.utc).isoformat(),
              "classical": classical, "neural": neural,
              "scope": "Independent fold/fit-input reconstruction and native model replay; no training or exporter helpers imported."}
    if not args.components_only:
        report["submissions"] = audit_bundle(args.result_dir, args.submission_dir, ids, train)
        report["verified_artifacts"] = {name: digest(args.result_dir / name) for name in (
            "classical_raw.npz", "classical_provenance.json", "neural_raw.npz", "neural_provenance.json",
            "submission_manifest.json", "submission_predictions.npz", "submission_checks.json")}
        report["verifier"] = {"path": str(Path(__file__).resolve()), "sha256": digest(__file__)}
        report["limitations"] = [
            "Final-900 models include former validation subjects, so no fresh validation estimate is claimed.",
            "No test targets or new leaderboard scores were available.",
            "Neural verification replays saved view arithmetic and provenance; no new neural forward was required.",
        ]
        (args.result_dir / "independent_verification.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
