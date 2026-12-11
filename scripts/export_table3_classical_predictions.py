#!/usr/bin/env python3
"""Export competition-test predictions from the exact Table 3 C09 models.

Only saved development-trained estimators are loaded. No estimator fitting,
feature extraction, full-data refit, or postprocessing is performed here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import lightgbm as lgb
import numpy as np
import pandas as pd

from bp_monitor_report.classical_data import (
    AGE_FEATURES, ECG_SHAPE, MAIN_SEEDS, PINNED_HASHES,
    add_metadata_features, add_model_features, canonical_table,
    feature_columns, feature_matrix, partition_table,
)
from bp_monitor_report.classical_utils import array_hash, hash_file, metrics, write_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reference(path):
    return {"path": str(path.resolve()), "sha256": hash_file(path)}


def predict(booster, frame, columns):
    matrix = frame.loc[:, columns].astype(np.float64)
    require(not np.isinf(matrix.to_numpy()).any(), "Infinite input feature")
    values = np.asarray(booster.predict(
        matrix, num_iteration=-1, num_threads=4, validate_features=True,
    ), dtype=np.float64)
    require(values.shape == (len(frame),) and np.isfinite(values).all(),
            "Invalid saved-model predictions")
    return values


def export(run, output, sample_path):
    run, output, sample_path = run.resolve(), output.resolve(), sample_path.resolve()
    output_npz = output / "classical_raw.npz"
    output_json = output / "classical_provenance.json"
    require(not output_npz.exists() and not output_json.exists(),
            "Refusing to replace existing C09 exports")
    complete = json.loads((run / "complete.json").read_text())
    source_refs = {"completion": reference(run / "complete.json")}
    for name in ["input_manifest.json", "model_manifest.json", "schema.json",
                 "predictions.npz", "configuration.json"]:
        path = run / name
        require(hash_file(path) == complete["files"][name],
                f"Saved development artifact hash differs: {name}")
        source_refs[name] = reference(path)

    inputs = json.loads((run / "input_manifest.json").read_text())
    sources = inputs["sources"]
    for name, item in sources.items():
        path = Path(item["path"])
        require(hash_file(path) == item["sha256"] == PINNED_HASHES[name],
                f"Pinned input source differs: {name}")
    original = pd.read_csv(sources["old_features"]["path"],
                           dtype={"pid": str, "med_type": str})
    updated = pd.read_csv(sources["updated_features"]["path"],
                          dtype={"pid": str, "med_type": str})
    require(original.shape == (4021, 172) and updated.shape == (4021, 182),
            "Unexpected pinned feature table dimensions")
    table = add_metadata_features(canonical_table(original, updated))
    # Preserve all shared measurements from the original canonical source.
    # Only ten per-record ECG-shape measurements come from the updated CSV.
    feature_matrix(table, "C08")
    split = json.loads(Path(sources["split"]["path"]).read_text())
    train, validation = partition_table(table, split)
    require((len(train), train.pid.nunique(), len(validation), validation.pid.nunique())
            == (2896, 720, 724, 180), "Development split differs")
    sample = pd.read_csv(sample_path, dtype={"ID": str})
    require(sample.columns.tolist() == ["ID", "Predicted_SBP", "Predicted_DBP"],
            "Unexpected official submission schema")
    test = table.loc[table.split == "test"].copy()
    require(len(sample) == 401 and not sample.ID.duplicated().any()
            and set(sample.ID) == set(test.ID), "Official test ID coverage differs")
    test = test.set_index("ID", drop=False).loc[sample.ID].reset_index(drop=True)
    require(test.pid.nunique() == 100 and test[["sbp", "dbp"]].isna().all().all(),
            "Unexpected test population or nonempty test labels")
    require(np.array_equal(test["round"], np.rint(test["round"])),
            "Nonintegral test round metadata")

    records = {item["key"]: item for item in
               json.loads((run / "model_manifest.json").read_text())["records"]}
    models, model_refs = {}, {}
    keys = ["age_top_full"] + [f"C09_seed{s}_{target}"
                               for s in MAIN_SEEDS for target in ("sbp", "dbp")]
    for key in keys:
        record = records[key]
        require(record["fit_ids"] == split["train_ids"]
                and set(record["fit_subjects"]) == set(split["train_subjects"]),
                f"Estimator is not fitted only on the 720 training subjects: {key}")
        path = run / record["relative_path"]
        require(hash_file(path) == record["sha256"] == complete["files"][record["relative_path"]],
                f"Saved estimator hash differs: {key}")
        model = lgb.Booster(model_file=str(path))
        columns = AGE_FEATURES if key == "age_top_full" else feature_columns("C09", record["target"])
        require(model.feature_name() == columns == record["feature_columns"],
                f"Saved estimator feature order differs: {key}")
        require(model.current_iteration() == record["num_iterations"],
                f"Saved estimator tree count differs: {key}")
        models[key] = model
        model_refs[key] = dict(reference(path), fit_records=len(record["fit_ids"]),
                               fit_subjects=len(record["fit_subjects"]),
                               feature_columns=columns,
                               num_iterations=record["num_iterations"])

    def forward(frame):
        age = predict(models["age_top_full"], frame, AGE_FEATURES)
        augmented = add_model_features(frame, age)
        predictions = []
        for seed in MAIN_SEEDS:
            sbp = predict(models[f"C09_seed{seed}_sbp"], augmented, feature_columns("C09"))
            dbp = predict(models[f"C09_seed{seed}_dbp"], augmented.assign(sbp_hat=sbp),
                          feature_columns("C09", "dbp"))
            predictions.append(np.column_stack([sbp, dbp]))
        per_seed = np.stack(predictions)
        return per_seed, np.mean(per_seed, axis=0, dtype=np.float64), age

    validation_per_seed, validation_ensemble, validation_age = forward(validation)
    replay = {}
    with np.load(run / "predictions.npz", allow_pickle=False) as saved:
        require(np.array_equal(saved["validation_ids"], validation.ID.to_numpy(dtype=str)),
                "Validation replay ID order differs")
        for seed, actual in zip(MAIN_SEEDS, validation_per_seed):
            expected = saved[f"C09_seed{seed}_validation"]
            replay[f"seed{seed}"] = {
                "max_abs_difference_mmhg": float(np.max(np.abs(actual - expected))),
                "within_tolerance": bool(np.allclose(actual, expected, atol=1e-5, rtol=1e-6)),
            }
        expected = saved["C09_ensemble_validation"]
        replay["ensemble"] = {
            "max_abs_difference_mmhg": float(np.max(np.abs(validation_ensemble - expected))),
            "within_tolerance": bool(np.allclose(validation_ensemble, expected, atol=1e-5, rtol=1e-6)),
        }
    require(all(item["within_tolerance"] for item in replay.values()),
            "Validation replay exceeds meaningful numerical tolerance; investigate before export")
    test_per_seed, test_ensemble, test_age = forward(test)
    arrays = {
        "ids": test.ID.to_numpy(dtype=str), "subjects": test.pid.to_numpy(dtype=str),
        "rounds": test["round"].to_numpy(dtype=np.int64), "predictions": test_ensemble,
        "per_seed": test_per_seed, "seeds": np.asarray(MAIN_SEEDS, dtype=np.int64),
        "target_order": np.asarray(["SBP", "DBP"]), "age_predictions": test_age,
        "validation_ids": validation.ID.to_numpy(dtype=str),
        "validation_subjects": validation.pid.to_numpy(dtype=str),
        "validation_rounds": validation["round"].to_numpy(dtype=np.int64),
        "validation_predictions": validation_ensemble,
        "validation_per_seed": validation_per_seed, "validation_age_predictions": validation_age,
        "validation_targets": validation[["sbp", "dbp"]].to_numpy(dtype=np.float64),
    }
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_npz, **arrays)
    provenance = {
        "schema_version": 1, "method_id": "C09", "source_run": str(run),
        "training_regime": "exact Table 3 development-trained estimators; 720 subjects / 2896 recordings",
        "fitting_performed": False, "optimizer_updates": 0, "full_training_refit": False,
        "test_records": len(test), "test_subjects": int(test.pid.nunique()),
        "seeds": list(MAIN_SEEDS), "target_order": ["SBP", "DBP"],
        "aggregation": "float64 arithmetic mean of seeds 0, 1, 2",
        "postprocessing": "none; raw per-record predictions",
        "input_sources": sources, "development_artifacts": source_refs,
        "sample_submission": reference(sample_path), "models": model_refs,
        "feature_policy": {
            "shared_features": "all original pinned values, unchanged",
            "updated_additions": ECG_SHAPE,
            "age_feature": "saved age_top_full trained on the 720 development-training subjects; prediction minus known age",
            "medication": "original deterministic metadata and medication interactions; missing values retained",
            "dbp_chain": "each seed uses that seed's final SBP prediction as sbp_hat",
            "new_raw_extraction": False,
        },
        "validation_replay": {
            "records": len(validation), "subjects": int(validation.pid.nunique()),
            "atol_mmhg": 1e-5, "rtol": 1e-6, "comparisons": replay,
            "metrics": metrics(arrays["validation_targets"], validation_ensemble),
        },
        "environment": {"lightgbm": lgb.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "code": {"exporter": reference(Path(__file__)),
                 "classical_data": reference(ROOT / "src/bp_monitor_report/classical_data.py")},
        "output": reference(output_npz),
        "arrays": {key: {"shape": list(value.shape), "dtype": str(value.dtype),
                          "sha256": array_hash(value)} for key, value in arrays.items()},
    }
    write_json(output_json, provenance)
    print(json.dumps({"output": str(output_npz), "provenance": str(output_json),
                      "test_shape": list(test_ensemble.shape),
                      "validation_replay": provenance["validation_replay"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path,
                        default=ROOT / "results/track1/report_classical_v1/20261022_development")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/track1/table3_submissions/20261030")
    parser.add_argument("--sample-submission", type=Path,
                        default=ROOT / "data/bhi-2026-data-challenge-competition-track1/Sample_Submission.csv")
    args = parser.parse_args()
    export(args.run, args.output, args.sample_submission)
