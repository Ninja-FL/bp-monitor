"""Portable full-data LightGBM model with training-only auxiliary fits.

``predict`` only loads frozen native models. ``train`` accepts the labelled raw
training partition, reproduces the fixed 96-fit nested subject-OOF procedure,
and publishes the same seven-model inference interface in a fresh directory.
Neither entry point reads feature caches or paths from the original project.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

SEEDS = (0, 1, 2)
TARGETS = ("sbp", "dbp")
WAVELENGTHS = ("IR", "R", "G", "B")
SHAPE = ("rise", "w25", "w50", "w75", "slope", "dia_area", "t_dn", "dn_h",
         "b_a", "c_a", "d_a", "late_h", "skew")
DEMO = ["age", "male", "height", "weight", "bmi", "med_his_yes",
        "med_today_yes", "med_type_num", "round"]
PPG = (
    ["hr_ppg", "ppg_regular", "ppg_ibi_sd", "ppg_ibi_rmssd", "ppg_beat_q", "ppg_keep_frac"]
    + [f"{w}_{k}" for w in WAVELENGTHS for k in ("dc_log", "pi_log", "q", "site_spread", "up_t") + SHAPE]
    + [f"{p}_{a}_{b}" for p in ("dc", "pi", "dup", "xd")
       for a, b in (("R", "IR"), ("G", "IR"), ("B", "IR"), ("B", "G"))]
    + [f"{w}_{k}" for w in ("IR", "G") for k in ("lf_rel", "resp_rel", "amp_cv")]
    + [f"{w}_{k}" for w in WAVELENGTHS
       for k in ("site2_delay", "site3_delay", "site4_delay", "site_delay_range")]
)
ECG = (
    ["ecg_ok", "ecg_guided", "ecg_shape_q", "hrv_sdnn", "hrv_rmssd", "hrv_pnn50", "pat_beat_med", "pat_beat_sd"]
    + [f"{w}_pat_{k}" for w in WAVELENGTHS for k in ("foot", "up", "peak")]
    + [f"{p}_{a}_{b}" for p in ("dpat", "dfoot")
       for a, b in (("R", "IR"), ("G", "IR"), ("B", "IR"), ("B", "G"))]
)
ACC = ["acc_gx", "acc_gy", "acc_gz", "acc_g", "acc_move_med", "acc_move_p95", "acc_drift", "bcg_amp"]
ECG_SHAPE = ["ecg_r_amp_log", "ecg_rs_amp_log", "ecg_q_rel", "ecg_s_rel", "ecg_qrs_ms", "ecg_qt_ms",
             "ecg_qtc", "ecg_t_rel", "ecg_t_peak_ms", "ecg_st_rel"]
AGE_FEATURES = [c for c in PPG + ECG if c not in ("ecg_ok", "ecg_guided")]
DERIVED = ["vascular_age_gap", "age_if_medicated", "age_if_unmedicated", "bmi_if_medicated"]
SBP_FEATURES = DEMO + PPG + ECG + ACC + DERIVED + ECG_SHAPE
DBP_FEATURES = SBP_FEATURES + ["sbp_hat"]
BP_PARAMS = dict(objective="huber", alpha=10.0, n_estimators=500, learning_rate=0.03,
                 num_leaves=8, min_child_samples=40, subsample=0.8, subsample_freq=1,
                 colsample_bytree=0.5, reg_lambda=5.0, verbose=-1, n_jobs=4)
AGE_PARAMS = dict(objective="l2", n_estimators=400, learning_rate=0.03, num_leaves=8,
                  min_child_samples=40, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.5, reg_lambda=5.0, verbose=-1, n_jobs=4,
                  random_state=0)
AGE_MODEL = "age_helper_full900.txt"


def feature_schema():
    return {"schema_version": 1, "target_order": ["SBP", "DBP"],
            "age_features": AGE_FEATURES, "sbp_features": SBP_FEATURES,
            "dbp_features": DBP_FEATURES, "ecg_shape_features": ECG_SHAPE,
            "missing_values": "retained as NaN; native LightGBM handling",
            "row_order": "input frame order; no subject averaging or round correction"}


def _hash_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _array_hash(value):
    array = np.ascontiguousarray(value, dtype=np.float64)
    # Match the original fit-input audit: shape, dtype, then unchanged bytes.
    header = json.dumps([list(array.shape), str(array.dtype)], separators=(",", ":"))
    return hashlib.sha256(header.encode() + array.tobytes()).hexdigest()


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _frame(raw):
    source = raw.frame if hasattr(raw, "frame") else raw["frame"]
    _require(isinstance(source, pd.DataFrame), "raw.frame must be a pandas DataFrame")
    frame = source.reset_index(drop=True).copy(deep=True)
    _require(len(frame) > 0 and not frame.columns.duplicated().any(), "Empty frame or duplicate columns")
    for column in ("ID", "pid"):
        _require(column in frame, f"Missing identity column: {column}")
        _require(frame[column].map(lambda x: isinstance(x, str) and bool(x)).all(),
                 f"{column} must contain nonempty strings")
    _require(frame.ID.is_unique, "Duplicate recording IDs")
    for column in ("sex", "height", "weight", "med_his", "med_today", "med_type"):
        _require(column in frame, f"Missing metadata column: {column}")
    expected = {
        "male": frame.sex.astype(str).str.startswith("m").astype(int),
        "bmi": frame.weight / (frame.height / 100) ** 2,
        "med_his_yes": frame.med_his.astype(str).str.startswith("y").astype(int),
        "med_today_yes": frame.med_today.astype(str).str.startswith("y").astype(int),
        "med_type_num": pd.to_numeric(frame.med_type, errors="coerce"),
    }
    for name, values in expected.items():
        if name in frame:
            _require(np.array_equal(frame[name].to_numpy(dtype=np.float64),
                                    values.to_numpy(dtype=np.float64), equal_nan=True),
                     f"Precomputed metadata differs: {name}")
        else:
            frame[name] = values
    _require(not set(DERIVED + ["sbp_hat"]) & set(frame), "Input contains model-derived columns")
    _matrix(frame, DEMO + PPG + ECG + ACC + ECG_SHAPE)
    _require(np.isfinite(frame.age.to_numpy(dtype=np.float64)).all(), "Known ages must be finite")
    return frame


def _matrix(frame, columns):
    missing = set(columns) - set(frame)
    _require(not missing, f"Missing model features: {sorted(missing)}")
    values = frame.loc[:, columns].astype(np.float64)
    _require(not np.isinf(values.to_numpy()).any(), "Infinite predictors are unsupported")
    return values


def _model_features(frame, age):
    age = np.asarray(age, dtype=np.float64)
    _require(age.shape == (len(frame),) and np.isfinite(age).all(), "Invalid age-helper predictions")
    medicated = frame.med_today_yes == 1
    return frame.assign(vascular_age_gap=age - frame.age.to_numpy(dtype=np.float64),
                        age_if_medicated=frame.age.where(medicated),
                        age_if_unmedicated=frame.age.where(~medicated),
                        bmi_if_medicated=frame.bmi.where(medicated))


def _predict_model(model, frame, columns):
    _require(model.feature_name() == columns, "Saved model feature order differs")
    result = np.asarray(model.predict(_matrix(frame, columns), num_iteration=-1,
                                      num_threads=4, validate_features=True), dtype=np.float64)
    _require(result.shape == (len(frame),) and np.isfinite(result).all(), "Nonfinite model prediction")
    return result


def predict(raw, model_dir):
    """Return raw per-record SBP/DBP; never fit, impute, blend, or stretch."""
    import lightgbm as lgb

    frame = _frame(raw)
    directory = Path(model_dir) / "classical"
    schema = json.loads((directory / "feature_schema.json").read_text())
    _require(schema == feature_schema(), "Classical feature schema differs from this implementation")
    config = json.loads((directory / "parameters.json").read_text())
    _require(config["seeds"] == list(SEEDS) and config["age_params"] == AGE_PARAMS
             and config["bp_params"] == BP_PARAMS, "Classical recipe differs")
    expected_files = {AGE_MODEL} | {f"{target}_seed{seed}.txt" for target in TARGETS for seed in SEEDS}
    _require(set(config["model_sha256"]) == expected_files, "Incomplete classical model inventory")
    for filename, digest in config["model_sha256"].items():
        _require(_hash_file(directory / filename) == digest, f"Model checksum mismatch: {filename}")
    helper = lgb.Booster(model_file=str(directory / AGE_MODEL))
    features = _model_features(frame, _predict_model(helper, frame, AGE_FEATURES))
    predictions = []
    for seed in SEEDS:
        sbp_model = lgb.Booster(model_file=str(directory / f"sbp_seed{seed}.txt"))
        dbp_model = lgb.Booster(model_file=str(directory / f"dbp_seed{seed}.txt"))
        sbp = _predict_model(sbp_model, features, SBP_FEATURES)
        dbp = _predict_model(dbp_model, features.assign(sbp_hat=sbp), DBP_FEATURES)
        predictions.append(np.column_stack([sbp, dbp]))
    return np.stack(predictions).mean(axis=0, dtype=np.float64)


def grouped_folds(pids, n_splits, seed):
    """Frozen sorted-subject permutation/modulo recipe; preserve record order."""
    pids = np.asarray(list(pids), dtype=object)
    subjects = np.asarray(sorted(set(pids)), dtype=object)
    _require(len(subjects) >= n_splits, "Insufficient subjects for nested OOF folds")
    permuted = np.random.default_rng(seed).permutation(subjects)
    assigned = {pid: i % n_splits for i, pid in enumerate(permuted)}
    membership = np.asarray([assigned[pid] for pid in pids])
    return [(np.flatnonzero(membership != fold), np.flatnonzero(membership == fold))
            for fold in range(n_splits)]


def train(raw, model_dir, *, fixture_mode=False):
    """Fit the unchanged 96-model recipe on labelled training records only.

    ``fixture_mode`` only relaxes the official population-size guard; it does
    not change the seed, fold, feature, or estimator recipe. Existing output
    directories are refused. No validation or test frame is needed for fitting.
    """
    import lightgbm as lgb

    frame = _frame(raw)
    _require("split" in frame and (frame.split == "train").all(),
             "Fitting requires exclusively split=train; test records are forbidden")
    _require(set(TARGETS).issubset(frame), "Training BP labels are missing")
    _require(np.isfinite(frame[list(TARGETS)].to_numpy(dtype=np.float64)).all(),
             "Training BP labels must all be finite")
    if not fixture_mode:
        _require((len(frame), frame.pid.nunique()) == (3620, 900),
                 "Final fitting requires all 900 labelled subjects / 3620 recordings")
    # Validate the complete fold population before creating outputs or fitting.
    for seed in SEEDS:
        for fit, _ in grouped_folds(frame.pid, 4, 100 + seed):
            grouped_folds(frame.iloc[fit].pid, 5, 7)
    directory = Path(model_dir) / "classical"
    _require(not directory.exists(), "Classical output exists; choose a fresh model directory")
    directory.mkdir(parents=True)
    _write_json(directory / "feature_schema.json", feature_schema())
    records, diagnostics, model_hashes = [], {}, {}
    allowed_ids, allowed_subjects = set(frame.ID), set(frame.pid)
    started = time.monotonic()

    def fit_model(name, population, heldout, columns, target, parameters, role, filename=None):
        _require(set(population.ID) <= allowed_ids and set(population.pid) <= allowed_subjects,
                 "Fit contains records outside the labelled population")
        _require((population.split == "train").all(), "Test data reached a fitting operation")
        _require(not set(population.pid) & set(heldout.pid), "OOF fit and held-out subjects overlap")
        x, y = _matrix(population, columns), population[target].to_numpy(dtype=np.float64)
        _require(np.isfinite(y).all(), "Nonfinite fitting targets")
        record = {"name": name, "role": role, "target": target, "parameters": parameters,
                  "features": columns, "fit_ids": population.ID.tolist(),
                  "fit_subjects": sorted(set(population.pid)), "heldout_ids": heldout.ID.tolist(),
                  "heldout_subjects": sorted(set(heldout.pid)),
                  "fit_feature_sha256": _array_hash(x.to_numpy()), "fit_target_sha256": _array_hash(y)}
        print(f"Classical fit {len(records) + 1}/96: {name}", flush=True)
        estimator = lgb.LGBMRegressor(**parameters)
        estimator.fit(x, y)
        model = estimator.booster_
        _require(model.feature_name() == columns, "Fitted feature order differs")
        if not fixture_mode:
            _require(model.current_iteration() == parameters["n_estimators"], "Fixed iteration count differs")
        record["num_iterations"] = model.current_iteration()
        record["model_sha256"] = hashlib.sha256(model.model_to_string(num_iteration=-1).encode()).hexdigest()
        if filename:
            model.save_model(str(directory / filename), num_iteration=-1)
            model_hashes[filename] = _hash_file(directory / filename)
        records.append(record)
        with (directory / "fit_events.jsonl").open("a") as stream:
            stream.write(json.dumps({"fit": len(records), "name": name, "role": role}) + "\n")
        return model

    empty = frame.iloc[:0]

    def age_pipeline(population, heldout, scope, save_full=False):
        oof = np.full(len(population), np.nan, dtype=np.float64)
        for fold, (a, b) in enumerate(grouped_folds(population.pid, 5, 7)):
            model = fit_model(f"age_{scope}_fold{fold}", population.iloc[a], population.iloc[b],
                              AGE_FEATURES, "age", AGE_PARAMS, "age_oof")
            oof[b] = _predict_model(model, population.iloc[b], AGE_FEATURES)
        _require(np.isfinite(oof).all(), "Incomplete OOF age coverage")
        full = fit_model(f"age_{scope}_full", population, heldout, AGE_FEATURES, "age", AGE_PARAMS,
                         "age_full", AGE_MODEL if save_full else None)
        prediction = _predict_model(full, heldout, AGE_FEATURES) if len(heldout) else np.empty(0)
        return oof, prediction

    try:
        age_oof, _ = age_pipeline(frame, empty, "top", save_full=True)
        diagnostics["age_top_oof"] = age_oof
        training = _model_features(frame, age_oof)
        for seed in SEEDS:
            sbp_oof = np.full(len(frame), np.nan, dtype=np.float64)
            for fold, (a, b) in enumerate(grouped_folds(frame.pid, 4, 100 + seed)):
                inner, held = frame.iloc[a].reset_index(drop=True), frame.iloc[b].reset_index(drop=True)
                scope = f"chain_seed{seed}_fold{fold}"
                inner_age, held_age = age_pipeline(inner, held, scope)
                diagnostics[scope + "_age_oof"] = inner_age
                diagnostics[scope + "_age_heldout"] = held_age
                model = fit_model(f"sbp_seed{seed}_fold{fold}", _model_features(inner, inner_age),
                                  _model_features(held, held_age), SBP_FEATURES, "sbp",
                                  dict(BP_PARAMS, random_state=seed), "sbp_oof")
                sbp_oof[b] = _predict_model(model, _model_features(held, held_age), SBP_FEATURES)
            _require(np.isfinite(sbp_oof).all(), "Incomplete OOF SBP coverage")
            diagnostics[f"sbp_seed{seed}_oof"] = sbp_oof
            fit_model(f"sbp_seed{seed}", training, empty, SBP_FEATURES, "sbp",
                      dict(BP_PARAMS, random_state=seed), "final_bp", f"sbp_seed{seed}.txt")
            fit_model(f"dbp_seed{seed}", training.assign(sbp_hat=sbp_oof), empty, DBP_FEATURES, "dbp",
                      dict(BP_PARAMS, random_state=seed), "final_bp", f"dbp_seed{seed}.txt")
        counts = {"total": len(records), "age": sum(r["role"].startswith("age_") for r in records),
                  "sbp_oof": sum(r["role"] == "sbp_oof" for r in records),
                  "final_bp": sum(r["role"] == "final_bp" for r in records)}
        _require(counts == {"total": 96, "age": 78, "sbp_oof": 12, "final_bp": 6}, "Fit budget differs")
        medians = np.median(frame[list(TARGETS)].to_numpy(dtype=np.float64), axis=0).tolist()
        parameters = {"schema_version": 1, "seeds": list(SEEDS), "age_params": AGE_PARAMS,
                      "bp_params": BP_PARAMS, "target_medians": medians, "model_sha256": model_hashes,
                      "training_records": len(frame), "training_subjects": int(frame.pid.nunique())}
        _write_json(directory / "parameters.json", parameters)
        np.savez_compressed(directory / "oof_diagnostics.npz", **diagnostics)
        audit = {"status": "complete", "fixture_mode": bool(fixture_mode), "counts": counts,
                 "training_records": len(frame), "training_subjects": int(frame.pid.nunique()),
                 "training_ids": frame.ID.tolist(), "training_subject_ids": sorted(set(frame.pid)),
                 "row_order": "input order retained in every positional OOF assignment",
                 "test_data_used_for_fitting": False, "model_selection": False,
                 "target_medians": medians, "elapsed_seconds": time.monotonic() - started,
                 "environment": {name: importlib.metadata.version(name) for name in
                                 ("lightgbm", "numpy", "pandas", "scikit-learn")},
                 "fits": records, "inference_model_sha256": model_hashes}
        _write_json(directory / "training_audit.json", audit)
        return audit
    except BaseException as exc:
        _write_json(directory / "failure.json", {"error": str(exc), "completed_fits": len(records)})
        raise
