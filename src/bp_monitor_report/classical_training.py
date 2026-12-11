"""Fixed-split classical comparison with fully persisted nested cross-fitting.

All fits receive training rows only. Validation is predicted but never passed
to fitting, early stopping, feature fitting, or model selection.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import time

import lightgbm as lgb
import numpy as np

from .classical_data import (AGE_FEATURES, AGE_PARAMS, BP_PARAMS, SCHEMAS,
                             add_model_features, feature_columns,
                             load_canonical_data, nested_fold_plan)
from .classical_utils import (ROOT, array_hash, hash_file, metrics,
                              prediction_mean, read_json, write_json)

STUDY = "report_classical_v1"
TARGETS = ("sbp", "dbp")
SEEDS = (0, 1, 2)
EXPECTED_COUNTS = {
    "new_models": 142, "reused_models": 2, "new_bp_models": 64,
    "new_age_models": 78, "primary_configuration_seed_jobs": 27,
    "new_primary_jobs": 26, "reused_primary_jobs": 1,
    "total_model_records": 144, "final_bp_models": 54,
    "sbp_oof_models": 12, "standard_bp_models": 48,
    "age_oof_models": 65, "age_full_models": 13,
}
DEFAULT_CONFIG = ROOT / "configs/methods/report_classical_v1.json"


def resolved(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def predict(model, frame, columns):
    result = np.asarray(model.predict(frame[list(columns)].astype(np.float64),
                                      num_iteration=-1, num_threads=4,
                                      validate_features=True), dtype=np.float64)
    if result.shape != (len(frame),) or not np.isfinite(result).all():
        raise ValueError("Invalid saved-model prediction")
    return result


def check_config(path):
    config = read_json(path)
    if config["study"] != STUDY or config["settings"] != {
            "seeds": list(SEEDS), "threads": 4,
            "bp_params": BP_PARAMS, "age_params": AGE_PARAMS}:
        raise ValueError("Configuration differs from the frozen scientific settings")
    if config["expected_counts"] != EXPECTED_COUNTS:
        raise ValueError("Configuration fit count differs from the frozen plan")
    for name, ref in config["pins"].items():
        if hash_file(resolved(ref["path"])) != ref["sha256"]:
            raise ValueError(f"Pinned input changed: {name}")
    return config


def preflight_reuse(data, inventory):
    """Replay historical C07 without fitting, checking its original identity."""
    item = inventory["classical"]["original_seed0_reuse"]
    bundle_path = resolved(item["model_manifest"])
    bundle = read_json(bundle_path)
    if not bundle["complete"] or bundle["stage"] != "development":
        raise ValueError("C07 reuse requires a complete development bundle")
    if bundle["seeds"]["gbm"] != [0] or bundle["columns"]["gbm"] != feature_columns("C07"):
        raise ValueError("Historical C07 seed/schema mismatch")
    if bundle["settings"]["gbm"] != BP_PARAMS:
        raise ValueError("Historical C07 parameters differ")
    split = bundle["identity"]["split"]
    for partition, frame in (("train", data.train), ("validation", data.validation)):
        if split[partition + "_ids"] != frame.ID.astype(str).tolist():
            raise ValueError(f"Historical C07 {partition} ID order differs")
        if sorted(split[partition + "_subjects"]) != sorted(frame.pid.astype(str).unique()):
            raise ValueError(f"Historical C07 {partition} subjects differ")
    packages = bundle["identity"]["environment"]["packages"]
    for name in ("lightgbm", "numpy", "pandas", "scikit-learn"):
        if importlib.metadata.version(name) != packages[name]:
            raise ValueError(f"Historical C07 environment mismatch: {name}")
    models = []
    for target in TARGETS:
        path = bundle_path.parent / f"gbm_seed0_{target}.txt"
        if hash_file(path) != bundle["files"][path.name]:
            raise ValueError("Historical C07 model changed")
        model = lgb.Booster(model_file=str(path))
        if model.feature_name() != feature_columns("C07") or model.current_iteration() != 500:
            raise ValueError("Historical C07 native schema/iterations differ")
        models.append(model)
    prediction = np.column_stack([predict(model, data.validation, feature_columns("C07")) for model in models])
    old_path = bundle_path.parent.parent / "validation_predictions.npz"
    with np.load(old_path, allow_pickle=False) as old:
        difference = float(np.max(np.abs(prediction - old["gbm_per_seed"][0])))
    if difference != 0.0:
        raise ValueError(f"C07 reuse replay differs by {difference} mmHg")
    return {"status": "passed", "max_prediction_difference": difference,
            "model_manifest": str(bundle_path), "model_manifest_sha256": hash_file(bundle_path),
            "predictions": str(old_path), "predictions_sha256": hash_file(old_path),
            "source_models": [str(bundle_path.parent / f"gbm_seed0_{t}.txt") for t in TARGETS]}


class FitRecorder:
    def __init__(self, directory, training_subjects):
        self.directory = Path(directory)
        self.allowed_subjects = set(map(str, training_subjects))
        self.records = []
        self.started = 0
        (self.directory / "models").mkdir()

    def _record(self, key, frame, heldout, columns, target, parameters, metadata):
        fit_subjects = sorted(frame.pid.astype(str).unique())
        heldout_subjects = sorted(heldout.pid.astype(str).unique())
        if not set(fit_subjects) <= self.allowed_subjects:
            raise ValueError("Fit includes a nontraining subject")
        if set(fit_subjects) & set(heldout_subjects):
            raise ValueError("Fit and held-out subject populations overlap")
        if any(r["key"] == key for r in self.records):
            raise ValueError("Duplicate model key")
        x = frame[list(columns)].to_numpy(dtype=np.float64)
        y = frame[target].to_numpy(dtype=np.float64)
        if np.isinf(x).any() or not np.isfinite(y).all():
            raise ValueError("Nonfinite training labels or infinite features")
        return dict(metadata, key=key, target=target, feature_columns=list(columns),
                    parameters=dict(parameters), fit_ids=frame.ID.astype(str).tolist(),
                    fit_subjects=fit_subjects, heldout_ids=heldout.ID.astype(str).tolist(),
                    heldout_subjects=heldout_subjects, fit_feature_sha256=array_hash(x),
                    fit_target_sha256=array_hash(y), relative_path=f"models/{key}.txt")

    def event(self, value):
        with (self.directory / "fit_events.jsonl").open("a") as stream:
            stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()

    def save_record(self, model, record, seconds):
        path = self.directory / record["relative_path"]
        record.update(sha256=hash_file(path), training_seconds=seconds,
                      num_iterations=model.current_iteration())
        if record["num_iterations"] != record["parameters"]["n_estimators"]:
            raise ValueError("Model did not retain the declared fixed iteration count")
        if model.feature_name() != record["feature_columns"]:
            raise ValueError("Native saved feature order differs")
        self.records.append(record)
        write_json(self.directory / "model_manifest.json", {"schema_version": 1, "records": self.records})
        return model

    def fit(self, key, frame, heldout, columns, target, parameters, **metadata):
        record = self._record(key, frame, heldout, columns, target, parameters, metadata)
        record["origin"] = "trained"
        self.started += 1
        record["new_fit_index"] = self.started
        self.event({"event": "fit_started", "key": key, "new_fit_index": self.started})
        print(f"fit {self.started}/142: {key} ({len(frame)} training rows)", flush=True)
        start = time.monotonic()
        estimator = lgb.LGBMRegressor(**parameters)
        # Intentionally no eval_set, callbacks, validation labels, or early stopping.
        estimator.fit(frame[list(columns)].astype(np.float64), frame[target].to_numpy(dtype=np.float64))
        model = estimator.booster_
        model.save_model(str(self.directory / record["relative_path"]), num_iteration=-1)
        result = self.save_record(model, record, time.monotonic() - start)
        self.event({"event": "fit_completed", "key": key, "new_fit_index": self.started})
        return result

    def reuse(self, key, source_path, frame, heldout, columns, target, parameters, **metadata):
        record = self._record(key, frame, heldout, columns, target, parameters, metadata)
        record.update(origin="reused", source_path=str(source_path), source_sha256=hash_file(source_path))
        shutil.copyfile(source_path, self.directory / record["relative_path"])
        model = lgb.Booster(model_file=str(self.directory / record["relative_path"]))
        self.event({"event": "model_reused", "key": key, "source_sha256": record["source_sha256"]})
        return self.save_record(model, record, 0.0)


def age_pipeline(train, heldout, plan, recorder, scope):
    """Training OOF age features and a separate full-training inference model."""
    if plan["population_ids"] != train.ID.astype(str).tolist():
        raise ValueError("Age fold plan does not match its training row order")
    oof = np.full(len(train), np.nan, dtype=np.float64)
    for fold in plan["folds"]:
        a, b, k = fold["train_indices"], fold["heldout_indices"], fold["fold"]
        model = recorder.fit(f"age_{scope}_fold{k}", train.iloc[a], train.iloc[b], AGE_FEATURES,
                             "age", AGE_PARAMS, kind="age", role="age_oof", method="C09",
                             seed=0, scope=scope, fold=k)
        oof[b] = predict(model, train.iloc[b], AGE_FEATURES)
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete age OOF coverage")
    full = recorder.fit(f"age_{scope}_full", train, heldout, AGE_FEATURES, "age", AGE_PARAMS,
                        kind="age", role="age_full", method="C09", seed=0, scope=scope, fold=None)
    return oof, predict(full, heldout, AGE_FEATURES), full


def fit_comparison(train, validation, plans, recorder, reuse):
    predictions, diagnostics = {}, {}
    if any(plans["sbp"][str(seed)]["population_ids"] != train.ID.astype(str).tolist() for seed in SEEDS):
        raise ValueError("SBP fold plan does not match its training row order")
    for method in [f"C{i:02d}" for i in range(1, 9)]:
        columns = feature_columns(method)
        for seed in SEEDS:
            models = []
            for ti, target in enumerate(TARGETS):
                args = (f"{method}_seed{seed}_{target}", train, validation, columns,
                        target, dict(BP_PARAMS, random_state=seed))
                meta = dict(kind="bp", role="standard", method=method, seed=seed, scope="top", fold=None)
                if method == "C07" and seed == 0:
                    model = recorder.reuse(args[0], reuse["source_models"][ti], *args[1:], **meta)
                else:
                    model = recorder.fit(*args, **meta)
                models.append(model)
            for partition, frame in (("train", train), ("validation", validation)):
                predictions[f"{method}_seed{seed}_{partition}"] = np.column_stack([
                    predict(model, frame, columns) for model in models])

    age_oof, age_val, age_full = age_pipeline(train, validation, plans["top_age"], recorder, "top")
    age_train_full = predict(age_full, train, AGE_FEATURES)
    diagnostics.update(top_age_oof=age_oof, top_age_train_full=age_train_full, top_age_validation=age_val)
    train_fit = add_model_features(train, age_oof)
    train_inference = add_model_features(train, age_train_full)
    validation_inference = add_model_features(validation, age_val)
    for seed in SEEDS:
        sbp_oof = np.full(len(train), np.nan, dtype=np.float64)
        for fold in plans["sbp"][str(seed)]["folds"]:
            a, b, k = fold["train_indices"], fold["heldout_indices"], fold["fold"]
            inner_train, inner_hold = train.iloc[a].reset_index(drop=True), train.iloc[b].reset_index(drop=True)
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
        if not np.isfinite(sbp_oof).all():
            raise ValueError("Incomplete SBP OOF coverage")
        diagnostics[f"chain_seed{seed}_sbp_oof"] = sbp_oof
        sbp = recorder.fit(f"C09_seed{seed}_sbp", train_fit, validation_inference,
                           feature_columns("C09"), "sbp", dict(BP_PARAMS, random_state=seed),
                           kind="bp", role="final_sbp", method="C09", seed=seed, scope="top", fold=None)
        val_sbp = predict(sbp, validation_inference, feature_columns("C09"))
        dbp = recorder.fit(f"C09_seed{seed}_dbp", train_fit.assign(sbp_hat=sbp_oof),
                           validation_inference.assign(sbp_hat=val_sbp), feature_columns("C09", "dbp"),
                           "dbp", dict(BP_PARAMS, random_state=seed), kind="bp", role="final_dbp",
                           method="C09", seed=seed, scope="top", fold=None)
        for partition, frame in (("train", train_inference), ("validation", validation_inference)):
            s = predict(sbp, frame, feature_columns("C09"))
            d = predict(dbp, frame.assign(sbp_hat=s), feature_columns("C09", "dbp"))
            predictions[f"C09_seed{seed}_{partition}"] = np.column_stack([s, d])
    medians = np.median(train[list(TARGETS)].to_numpy(dtype=np.float64), axis=0)
    for partition, frame in (("train", train), ("validation", validation)):
        predictions[f"C00_ensemble_{partition}"] = np.tile(medians, (len(frame), 1))
        for method in [f"C{i:02d}" for i in range(1, 10)]:
            predictions[f"{method}_ensemble_{partition}"] = prediction_mean([
                predictions[f"{method}_seed{seed}_{partition}"] for seed in SEEDS])
    return predictions, diagnostics, medians


def count_records(records):
    new = [r for r in records if r["origin"] == "trained"]
    standard = [r for r in records if r["role"] == "standard"]
    final = [r for r in records if r["role"] in ("standard", "final_sbp", "final_dbp")]
    jobs = {}
    for record in final:
        jobs.setdefault((record["method"], record["seed"]), []).append(record)
    if any(sorted(r["target"] for r in pair) != ["dbp", "sbp"] for pair in jobs.values()):
        raise ValueError("A primary job is missing or duplicates a target model")
    reused_jobs = sum(all(r["origin"] == "reused" for r in pair) for pair in jobs.values())
    return {"new_models": len(new), "reused_models": len(records) - len(new),
            "new_bp_models": sum(r["kind"] == "bp" for r in new),
            "new_age_models": sum(r["kind"] == "age" for r in new),
            "primary_configuration_seed_jobs": len(jobs), "new_primary_jobs": len(jobs) - reused_jobs,
            "reused_primary_jobs": reused_jobs,
            "total_model_records": len(records),
            "final_bp_models": len(final),
            "sbp_oof_models": sum(r["role"] == "sbp_oof" for r in records),
            "standard_bp_models": len(standard),
            "age_oof_models": sum(r["role"] == "age_oof" for r in records),
            "age_full_models": sum(r["role"] == "age_full" for r in records)}


def check_preservation(audit):
    checked = 0
    for ref in audit["files"]:
        path = resolved(ref["path"])
        if ref["exists"]:
            if hash_file(path) != ref["sha256"]:
                raise ValueError(f"Historical artifact changed: {path}")
            checked += 1
        elif path.exists():
            raise ValueError(f"Expected absent historical file now exists: {path}")
    return {"status": "passed", "existing_files_checked": checked,
            "expected_absent_files": sum(not f["exists"] for f in audit["files"])}


def run(output, config_path=DEFAULT_CONFIG):
    output, config_path = Path(output).resolve(), Path(config_path).resolve()
    if output.exists():
        raise ValueError("Use a fresh run directory; automatic resume/overwrite is not supported")
    config = check_config(config_path)
    inventory = read_json(resolved(config["pins"]["inventory"]["path"]))
    audit = read_json(resolved(config["pins"]["artifact_audit"]["path"]))
    data = load_canonical_data()
    reuse = preflight_reuse(data, inventory)
    preservation = check_preservation(audit)
    plans = nested_fold_plan(data.train)
    output.mkdir(parents=True)
    sources = [Path(__file__), Path(__file__).with_name("classical_data.py"),
               Path(__file__).with_name("classical_utils.py"), Path(__file__).with_name("__init__.py"),
               ROOT / "scripts/run_track1_report_classical.py"]
    frozen = {"schema_version": 1, "study": STUDY,
              "protocol": config["pins"]["protocol"], "inventory": config["pins"]["inventory"],
              "config_source": {"path": str(config_path), "sha256": hash_file(config_path)},
              "pins": config["pins"], "settings": config["settings"], "expected_counts": EXPECTED_COUNTS,
              "environment": {"python": platform.python_version(), "packages": {
                  name: importlib.metadata.version(name) for name in ("lightgbm", "numpy", "pandas", "scikit-learn")}},
              "source_files": {str(p.relative_to(ROOT)): hash_file(p) for p in sources}}
    write_json(output / "configuration.json", frozen)
    write_json(output / "input_manifest.json", data.provenance)
    write_json(output / "reuse_preflight.json", reuse)
    write_json(output / "preservation_before.json", preservation)
    write_json(output / "folds.json", plans)
    schemas = {method: {t: feature_columns(method, t) for t in TARGETS} for method in SCHEMAS}
    schemas["age"] = list(AGE_FEATURES)
    write_json(output / "schema.json", schemas)
    arrays = {"columns": np.asarray(feature_columns("C08"), dtype=str)}
    for partition, frame in (("train", data.train), ("validation", data.validation)):
        arrays.update({f"{partition}_features": frame[feature_columns("C08")].to_numpy(dtype=np.float64),
                       f"{partition}_ids": frame.ID.to_numpy(dtype=str),
                       f"{partition}_subjects": frame.pid.to_numpy(dtype=str),
                       f"{partition}_targets": frame[list(TARGETS)].to_numpy(dtype=np.float64),
                       f"{partition}_rounds": frame['round'].to_numpy(dtype=np.float64)})
    np.savez_compressed(output / "data.npz", **arrays)
    recorder = FitRecorder(output, data.train.pid.unique())
    started = time.monotonic()
    try:
        predictions, diagnostics, medians = fit_comparison(data.train, data.validation, plans, recorder, reuse)
        counts = count_records(recorder.records)
        if counts != EXPECTED_COUNTS:
            raise ValueError(f"Fit count mismatch: {counts}")
        write_json(output / "model_manifest.json", {"schema_version": 1, "records": recorder.records, "counts": counts})
        np.savez_compressed(output / "diagnostics.npz", **diagnostics)
        np.savez_compressed(output / "predictions.npz", **predictions,
                            **{k: v for k, v in arrays.items() if not k.endswith('_features') and k != 'columns'})
        names = {m["protocol_row_id"]: m["label"] for m in inventory["classical"]["methods"]}
        report = {"schema_version": 1, "study": STUDY, "metric": "raw recording-weighted 0.6SBP+0.4DBP MAE",
                  "target_order": ["SBP", "DBP"], "methods": {}, "fit_counts": counts,
                  "selection_performed": False, "median_reference": medians.tolist(),
                  "training_metric_policy": "final frozen inference pipeline; C09 full-training age and final SBP-to-DBP chain"}
        for method in [f"C{i:02d}" for i in range(10)]:
            entry = {"name": names[method], "features_sbp": len(feature_columns(method)),
                     "features_dbp": len(feature_columns(method, 'dbp')), "per_seed": {}, "ensemble": {}}
            for seed in (() if method == "C00" else SEEDS):
                entry["per_seed"][str(seed)] = {partition: metrics(arrays[f"{partition}_targets"],
                    predictions[f"{method}_seed{seed}_{partition}"]) for partition in ("train", "validation")}
            entry["ensemble"] = {partition: metrics(arrays[f"{partition}_targets"],
                predictions[f"{method}_ensemble_{partition}"]) for partition in ("train", "validation")}
            report["methods"][method] = entry
        write_json(output / "metrics.json", report)
        write_json(output / "preservation_after.json", check_preservation(audit))
        for path, expected in frozen["source_files"].items():
            if hash_file(ROOT / path) != expected:
                raise ValueError(f"Training source changed during execution: {path}")
        write_json(output / "execution.json", {"elapsed_seconds": time.monotonic() - started,
                   "new_fit_starts": recorder.started, "fit_counts": counts,
                   "model_selection": False, "postprocessing": False, "test_predictions": False})
        complete = {"schema_version": 1, "study": STUDY, "status": "training_complete", "fit_counts": counts,
                    "files": {str(p.relative_to(output)): hash_file(p) for p in sorted(output.rglob('*')) if p.is_file()}}
        write_json(output / "complete.json", complete)
        print(json.dumps({"status": "training_complete", "run": str(output), "fit_counts": counts}), flush=True)
        return complete
    except BaseException as error:
        write_json(output / "failure.json", {"status": "failed", "error_type": type(error).__name__,
                   "error": str(error), "new_fit_starts": recorder.started,
                   "saved_model_records": len(recorder.records), "automatic_retry": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    run(args.run_dir, args.config)


if __name__ == "__main__":
    main()
