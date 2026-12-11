#!/usr/bin/env python3
"""Final training-only LightGBM refit on all 900 labelled subjects.

Reuse the fixed development-selected feature recipe and hyperparameters. Age
features and SBP-to-DBP chaining are nested subject-OOF within these 900 subjects.
No test fitting, model selection, subject averaging, or round correction.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import lightgbm as lgb
import numpy as np
import pandas as pd

from bp_monitor_report.classical_data import (
    AGE_FEATURES, AGE_PARAMS, BP_PARAMS, ECG_SHAPE, MAIN_SEEDS,
    add_metadata_features, add_model_features, canonical_table, feature_columns,
    load_canonical_data, nested_fold_plan,
)
from bp_monitor_report.classical_training import FitRecorder, age_pipeline, predict
from bp_monitor_report.classical_utils import hash_file, write_json

DEFAULT_OUTPUT = ROOT / "results/track1/final900_record_independent_20261031"
SAMPLE = ROOT / "data/bhi-2026-data-challenge-competition-track1/Sample_Submission.csv"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hash_file(path)}


class FinalFitRecorder(FitRecorder):
    """Same fit recorder, with the selected pipeline's actual 96-fit budget."""

    def fit(self, key, frame, heldout, columns, target, parameters, **metadata):
        record = self._record(key, frame, heldout, columns, target, parameters, metadata)
        self.started += 1
        record.update(origin="trained", new_fit_index=self.started)
        self.event({"event": "fit_started", "key": key, "new_fit_index": self.started})
        print(f"fit {self.started}/96: {key} ({len(frame)} training rows)", flush=True)
        start = time.monotonic()
        estimator = lgb.LGBMRegressor(**parameters)
        # No eval_set, test labels, callbacks, early stopping, or model search.
        estimator.fit(frame[list(columns)].astype(np.float64), frame[target].to_numpy(dtype=np.float64))
        model = estimator.booster_
        model.save_model(str(self.directory / record["relative_path"]), num_iteration=-1)
        result = self.save_record(model, record, time.monotonic() - start)
        self.event({"event": "fit_completed", "key": key, "new_fit_index": self.started})
        return result


def load_full_data(sample_path):
    development = load_canonical_data()
    sources = development.provenance["sources"]
    original = pd.read_csv(sources["old_features"]["path"], dtype={"pid": str, "med_type": str})
    updated = pd.read_csv(sources["updated_features"]["path"], dtype={"pid": str, "med_type": str})
    table = add_metadata_features(canonical_table(original, updated))
    train = table.loc[table.split == "train"].reset_index(drop=True)
    sample = pd.read_csv(sample_path, dtype={"ID": str})
    require(sample.columns.tolist() == ["ID", "Predicted_SBP", "Predicted_DBP"], "Submission columns differ")
    test = table.loc[table.split == "test"].copy()
    require(len(sample) == 401 and sample.ID.is_unique and set(sample.ID) == set(test.ID), "Test IDs differ")
    test = test.set_index("ID", drop=False).loc[sample.ID].reset_index(drop=True)
    require((len(train), train.pid.nunique(), len(test), test.pid.nunique()) == (3620, 900, 401, 100),
            "Final fitting populations differ")
    require(set(train.ID) == set(development.train.ID) | set(development.validation.ID),
            "Full training must equal the two development partitions")
    require(not set(train.pid) & set(test.pid), "Train/test subject overlap")
    require(np.isfinite(train[["sbp", "dbp"]].to_numpy()).all(), "Training labels are missing")
    require(test[["sbp", "dbp"]].isna().all().all(), "Test labels unexpectedly present")
    # Remove even empty BP target columns from the inference-only frame.
    return train, test.drop(columns=["sbp", "dbp"]), development.provenance


def fit_selected(train, test, plans, recorder):
    diagnostics = {}
    age_oof, age_test, age_full = age_pipeline(train, test, plans["top_age"], recorder, "top")
    diagnostics.update(top_age_oof=age_oof, top_age_test=age_test)
    train_fit = add_model_features(train, age_oof)
    test_inference = add_model_features(test, age_test)
    predictions = []
    for seed in MAIN_SEEDS:
        sbp_oof = np.full(len(train), np.nan, dtype=np.float64)
        for fold in plans["sbp"][str(seed)]["folds"]:
            a, b, k = fold["train_indices"], fold["heldout_indices"], fold["fold"]
            inner_train = train.iloc[a].reset_index(drop=True)
            inner_hold = train.iloc[b].reset_index(drop=True)
            scope = f"chain_seed{seed}_fold{k}"
            inner_age, held_age, _ = age_pipeline(inner_train, inner_hold, fold["age"], recorder, scope)
            diagnostics[f"{scope}_age_oof"] = inner_age
            diagnostics[f"{scope}_age_heldout"] = held_age
            fit_frame = add_model_features(inner_train, inner_age)
            held_frame = add_model_features(inner_hold, held_age)
            model = recorder.fit(f"C09_seed{seed}_fold{k}_sbp", fit_frame, held_frame,
                feature_columns("C09"), "sbp", dict(BP_PARAMS, random_state=seed),
                kind="bp", role="sbp_oof", method="C09", seed=seed, scope=scope, fold=k)
            sbp_oof[b] = predict(model, held_frame, feature_columns("C09"))
        require(np.isfinite(sbp_oof).all(), "Incomplete SBP OOF coverage")
        diagnostics[f"chain_seed{seed}_sbp_oof"] = sbp_oof
        sbp = recorder.fit(f"C09_seed{seed}_sbp", train_fit, test_inference,
            feature_columns("C09"), "sbp", dict(BP_PARAMS, random_state=seed),
            kind="bp", role="final_sbp", method="C09", seed=seed, scope="top", fold=None)
        test_sbp = predict(sbp, test_inference, feature_columns("C09"))
        dbp = recorder.fit(f"C09_seed{seed}_dbp", train_fit.assign(sbp_hat=sbp_oof),
            test_inference.assign(sbp_hat=test_sbp), feature_columns("C09", "dbp"),
            "dbp", dict(BP_PARAMS, random_state=seed), kind="bp", role="final_dbp",
            method="C09", seed=seed, scope="top", fold=None)
        test_dbp = predict(dbp, test_inference.assign(sbp_hat=test_sbp), feature_columns("C09", "dbp"))
        predictions.append(np.column_stack([test_sbp, test_dbp]))
    return np.stack(predictions), diagnostics


def run(output, sample_path):
    output = Path(output).resolve()
    run_dir = output / "classical_fit"
    require(not run_dir.exists(), "Use a fresh classical_fit directory; existing fits are preserved")
    require(not (output / "classical_raw.npz").exists(), "Existing predictions are preserved")
    train, test, source = load_full_data(sample_path)
    medians = np.median(train[["sbp", "dbp"]].to_numpy(dtype=np.float64), axis=0)
    require(np.array_equal(medians, [115.0, 74.5]), "Full training target medians differ")
    plans = nested_fold_plan(train)
    run_dir.mkdir(parents=True)
    sources = [Path(__file__)] + [ROOT / "src/bp_monitor_report" / name for name in
                                ("classical_data.py", "classical_training.py", "classical_utils.py")]
    configuration = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_subjects": 900, "training_rows": 3620, "test_subjects": 100, "test_rows": 401,
        "seeds": list(MAIN_SEEDS), "bp_params": BP_PARAMS, "age_params": AGE_PARAMS,
        "new_fits": 96, "age_fits": 78, "sbp_oof_fits": 12, "final_bp_fits": 6,
        "model_selection": False, "test_data_used_for_fitting": False,
        "target_medians": medians.tolist(), "training_row_order": "canonical original feature table order",
        "environment": {name: importlib.metadata.version(name) for name in
                        ("lightgbm", "numpy", "pandas", "scikit-learn")},
        "source_files": {str(p): hash_file(p) for p in sources},
    }
    write_json(run_dir / "configuration.json", configuration)
    write_json(run_dir / "folds.json", plans)
    write_json(run_dir / "input_manifest.json", {
        "sources": source["sources"], "development_input_manifest": source,
        "train_ids": train.ID.tolist(), "train_subjects": sorted(train.pid.unique()),
        "test_ids": test.ID.tolist(), "test_subjects": sorted(test.pid.unique()),
        "sample_submission": reference(sample_path),
        "feature_policy": "Original shared measurements plus ten per-record ECG shape columns; no upstream learned derived columns",
    })
    np.savez_compressed(run_dir / "data.npz", columns=np.asarray(feature_columns("C08")),
        train_features=train[feature_columns("C08")].to_numpy(dtype=np.float64),
        test_features=test[feature_columns("C08")].to_numpy(dtype=np.float64),
        train_ids=train.ID.to_numpy(dtype=str), train_subjects=train.pid.to_numpy(dtype=str),
        train_targets=train[["sbp", "dbp"]].to_numpy(dtype=np.float64),
        test_ids=test.ID.to_numpy(dtype=str), test_subjects=test.pid.to_numpy(dtype=str))
    recorder = FinalFitRecorder(run_dir, train.pid.unique())
    started = time.monotonic()
    try:
        per_seed, diagnostics = fit_selected(train, test, plans, recorder)
        counts = {"total": len(recorder.records), "age": sum(r["kind"] == "age" for r in recorder.records),
                  "sbp_oof": sum(r["role"] == "sbp_oof" for r in recorder.records),
                  "final_bp": sum(r["role"] in ("final_sbp", "final_dbp") for r in recorder.records)}
        require(counts == {"total": 96, "age": 78, "sbp_oof": 12, "final_bp": 6}, "Fit counts differ")
        np.savez_compressed(run_dir / "diagnostics.npz", **diagnostics)
        write_json(run_dir / "execution.json", {"elapsed_seconds": time.monotonic() - started, "counts": counts})
        for path, expected in configuration["source_files"].items():
            require(hash_file(path) == expected, "Training source changed during fitting")
        np.savez_compressed(output / "classical_raw.npz", ids=test.ID.to_numpy(dtype=str),
            subjects=test.pid.to_numpy(dtype=str), rounds=test["round"].to_numpy(dtype=np.int64),
            predictions=per_seed.mean(axis=0, dtype=np.float64), per_seed=per_seed,
            seeds=np.asarray(MAIN_SEEDS), target_order=np.asarray(["SBP", "DBP"]),
            age_predictions=diagnostics["top_age_test"], train_ids=train.ID.to_numpy(dtype=str),
            train_subjects=train.pid.to_numpy(dtype=str),
            train_targets=train[["sbp", "dbp"]].to_numpy(dtype=np.float64))
        write_json(run_dir / "complete.json", {"status": "complete", "counts": counts,
            "files": {str(p.relative_to(run_dir)): hash_file(p) for p in sorted(run_dir.rglob("*")) if p.is_file()}})
        models = {r["key"]: dict(reference(run_dir / r["relative_path"]),
                    fit_subjects=len(r["fit_subjects"]), fit_records=len(r["fit_ids"]),
                    feature_columns=r["feature_columns"], num_iterations=r["num_iterations"])
                  for r in recorder.records if r["key"] == "age_top_full" or r["role"] in ("final_sbp", "final_dbp")}
        write_json(output / "classical_provenance.json", {
            "schema_version": 1, "method_id": "C09", "training_subjects": 900, "training_rows": 3620,
            "test_subjects": 100, "test_records": 401, "target_medians": medians.tolist(),
            "source_run": str(run_dir), "seeds": list(MAIN_SEEDS), "target_order": ["SBP", "DBP"],
            "new_training": True, "full_training_refit": True, "counts": counts,
            "age_model_policy": "Nested subject-level OOF within the 900 labelled subjects only; full900 frozen age helper at test inference",
            "dbp_chain_policy": "Subject-OOF SBP predictions for DBP training; each final seed SBP at inference",
            "aggregation": "float64 arithmetic mean of seeds 0, 1, 2",
            "postprocessing": "none; raw per-record predictions", "test_data_used_for_fitting": False,
            "models": models, "input_sources": source["sources"], "ecg_shape_columns": ECG_SHAPE,
            "completion": reference(run_dir / "complete.json"),
            "model_manifest": reference(run_dir / "model_manifest.json"),
            "configuration": reference(run_dir / "configuration.json"),
            "sample_submission": reference(sample_path), "implementation": reference(__file__),
            "output": reference(output / "classical_raw.npz"),
        })
        print(json.dumps({"status": "complete", "output": str(output), "counts": counts,
                          "target_medians": medians.tolist(), "seconds": time.monotonic() - started}), flush=True)
    except BaseException as error:
        write_json(run_dir / "failure.json", {"error": str(error), "fit_starts": recorder.started,
                                              "saved_models": len(recorder.records)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sample-submission", type=Path, default=SAMPLE)
    args = parser.parse_args()
    run(args.output, args.sample_submission)
