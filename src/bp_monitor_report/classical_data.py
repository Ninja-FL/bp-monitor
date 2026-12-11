"""Pinned, read-only inputs and fold plans for report_comparison_v1.

This module performs no fitting and never imports the upstream experiment
scripts.  The original CSV supplies every shared value; the updated CSV supplies
only its ten additional, per-record ECG-shape measurements.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INVENTORY = Path("dev_plans/report_comparison_v1/inventory.json")
SPLIT_PATH = Path("reproducibility/track1/subject_holdout_80_20_seed42.json")
MAIN_SEEDS = (0, 1, 2)
TARGETS = ("sbp", "dbp")
METADATA_COLUMNS = (
    "ID", "pid", "split", "round", "n_rounds", "sbp", "dbp", "age",
    "height", "weight", "sex", "med_his", "med_today", "med_type",
)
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
SIGNAL = PPG + ECG + ACC
GAP = ["vascular_age_gap"]
MED = ["age_if_medicated", "age_if_unmedicated", "bmi_if_medicated"]
AGE_FEATURES = [c for c in PPG + ECG if c not in ("ecg_ok", "ecg_guided")]
SCHEMAS = {
    "C00": [], "C01": DEMO.copy(), "C02": SIGNAL + ["round"],
    "C03": DEMO + PPG, "C04": DEMO + ECG, "C05": DEMO + ACC,
    "C06": DEMO + PPG + ECG, "C07": DEMO + SIGNAL,
    "C08": DEMO + SIGNAL + ECG_SHAPE,
    # The archived updated model has GAP/MED before ECG_SHAPE, not after C08.
    "C09": DEMO + SIGNAL + GAP + MED + ECG_SHAPE,
}
BP_PARAMS = dict(
    objective="huber", alpha=10.0, n_estimators=500, learning_rate=0.03,
    num_leaves=8, min_child_samples=40, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.5, reg_lambda=5.0, verbose=-1, n_jobs=4,
)
AGE_PARAMS = dict(
    objective="l2", n_estimators=400, learning_rate=0.03, num_leaves=8,
    min_child_samples=40, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.5, reg_lambda=5.0, verbose=-1, n_jobs=4,
    random_state=0,
)
PINNED_HASHES = {
    "old_features": "aaed5f58c43e1d674feaad2408ad5b71d375c546194d394c38ee514bf655b115",
    "updated_features": "4f70feff44e7fcae07448c5b4599dc059b734471a4250b9534f7e47b434e94cd",
    "split": "57a84f3927aee0e4c241b004d5d0c4a0204844b65714d0c1ee81b498560d267a",
}


@dataclass(frozen=True)
class CanonicalData:
    """Only development partitions are exposed to callers that fit models."""

    train: pd.DataFrame
    validation: pd.DataFrame
    provenance: dict


def hash_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve(root: Path, path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else root / path


def _require_columns(frame: pd.DataFrame, columns: Sequence[str], context: str) -> None:
    if frame.columns.duplicated().any():
        raise ValueError(f"{context}: duplicate column names")
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{context}: missing columns {sorted(missing)}")


def _check_ids(frame: pd.DataFrame, context: str) -> None:
    _require_columns(frame, ["ID", "pid"], context)
    for name in ("ID", "pid"):
        if frame[name].isna().any() or not frame[name].map(lambda x: isinstance(x, str) and bool(x)).all():
            raise ValueError(f"{context}: {name} must contain nonempty strings")
    if frame["ID"].duplicated().any():
        raise ValueError(f"{context}: duplicate recording IDs")


def canonical_table(original: pd.DataFrame, updated: pd.DataFrame) -> pd.DataFrame:
    """Join only ECG shape by ID, checking exact metadata/targets first.

    Input frames are never changed. Source row order may differ: output order
    and every shared scalar/dtype come from ``original``.
    """
    _check_ids(original, "original features")
    _check_ids(updated, "updated features")
    _require_columns(original, METADATA_COLUMNS, "original features")
    _require_columns(updated, METADATA_COLUMNS + tuple(ECG_SHAPE), "updated features")
    if set(original["ID"]) != set(updated["ID"]):
        raise ValueError("Feature sources do not have identical recording ID coverage")
    if set(ECG_SHAPE) & set(original.columns):
        raise ValueError("Original shared-value source unexpectedly already has ECG-shape columns")
    aligned = updated.set_index("ID", drop=False).loc[original["ID"].tolist()].reset_index(drop=True)
    source = original.reset_index(drop=True)
    for column in METADATA_COLUMNS:
        try:
            pd.testing.assert_series_equal(
                source[column], aligned[column], check_dtype=False,
                check_exact=True, check_names=False,
            )
        except AssertionError as exc:
            raise ValueError(f"Feature-source metadata/target mismatch: {column}") from exc
    additions = aligned[ECG_SHAPE].apply(pd.to_numeric, errors="raise")
    if np.isinf(additions.to_numpy(dtype=np.float64)).any():
        raise ValueError("ECG-shape features contain infinite values")
    joined = pd.concat([source.copy(deep=True), additions], axis=1)
    pd.testing.assert_frame_equal(joined[original.columns], source, check_exact=True)
    return joined


def add_metadata_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the original upstream deterministic metadata transformation."""
    required = ["sex", "height", "weight", "med_his", "med_today", "med_type"]
    _require_columns(frame, required, "metadata")
    extra = pd.DataFrame({
        "male": frame["sex"].astype(str).str.startswith("m").astype(int),
        "bmi": frame["weight"] / (frame["height"] / 100) ** 2,
        "med_his_yes": frame["med_his"].astype(str).str.startswith("y").astype(int),
        "med_today_yes": frame["med_today"].astype(str).str.startswith("y").astype(int),
        "med_type_num": pd.to_numeric(frame["med_type"], errors="coerce"),
    }, index=frame.index)
    if set(extra) & set(frame):
        raise ValueError("Metadata features already present; refusing to overwrite shared columns")
    return pd.concat([frame.copy(deep=True), extra], axis=1)


def medication_features(frame: pd.DataFrame) -> pd.DataFrame:
    _require_columns(frame, ["med_today_yes", "age", "bmi"], "medication features")
    medicated = frame["med_today_yes"] == 1
    return pd.DataFrame({
        "age_if_medicated": frame["age"].where(medicated),
        "age_if_unmedicated": frame["age"].where(~medicated),
        "bmi_if_medicated": frame["bmi"].where(medicated),
    }, index=frame.index)


def add_model_features(frame: pd.DataFrame, age_predictions: np.ndarray) -> pd.DataFrame:
    """Attach supplied age predictions and deterministic medication features.

    Age predictions must have already been made by the caller's appropriate
    training-only fit. This helper has no estimators and performs no fitting.
    """
    _require_columns(frame, ["age"], "age gap")
    predictions = np.asarray(age_predictions, dtype=np.float64)
    if predictions.shape != (len(frame),) or not np.isfinite(predictions).all():
        raise ValueError("Age predictions must be a finite vector aligned to the frame")
    ages = frame["age"].to_numpy(dtype=np.float64)
    if not np.isfinite(ages).all():
        raise ValueError("Known ages must be finite")
    if set(GAP + MED) & set(frame):
        raise ValueError("Model-derived features already present; refusing to overwrite")
    gap = pd.DataFrame({"vascular_age_gap": predictions - ages}, index=frame.index)
    return pd.concat([frame.copy(deep=True), gap, medication_features(frame)], axis=1)


def feature_columns(method_id: str, target: str = "sbp") -> list[str]:
    if method_id not in SCHEMAS:
        raise ValueError(f"Unknown classical method {method_id!r}")
    if target not in TARGETS:
        raise ValueError(f"Unknown target {target!r}")
    return list(SCHEMAS[method_id]) + (["sbp_hat"] if method_id == "C09" and target == "dbp" else [])


def feature_matrix(frame: pd.DataFrame, method_id: str, target: str = "sbp") -> pd.DataFrame:
    columns = feature_columns(method_id, target)
    _require_columns(frame, columns, f"{method_id}/{target}")
    matrix = frame.loc[:, columns].copy(deep=True)
    values = matrix.to_numpy(dtype=np.float64)
    if np.isinf(values).any():
        raise ValueError(f"{method_id}/{target}: infinite predictor values")
    return matrix


def partition_table(frame: pd.DataFrame, split: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select exactly the frozen IDs in manifest order; reject subject crossover."""
    _check_ids(frame, "canonical table")
    _require_columns(frame, ["split", "sbp", "dbp"], "canonical table")
    keys = ("train_ids", "validation_ids", "train_subjects", "validation_subjects")
    for key in keys:
        values = split.get(key)
        if not isinstance(values, list) or not values or len(values) != len(set(values)):
            raise ValueError(f"Invalid split manifest list {key}")
        if not all(isinstance(value, str) and value for value in values):
            raise ValueError(f"Invalid split manifest values in {key}")
    train_ids, val_ids = set(split["train_ids"]), set(split["validation_ids"])
    train_subjects, val_subjects = set(split["train_subjects"]), set(split["validation_subjects"])
    if train_ids & val_ids or train_subjects & val_subjects:
        raise ValueError("Training/validation overlap in split manifest")
    if not frame["split"].isin(["train", "test"]).all():
        raise ValueError("Unexpected source split labels")
    labelled = frame[frame["split"] == "train"]
    if set(labelled["ID"]) != train_ids | val_ids:
        raise ValueError("Frozen IDs do not exactly cover labelled development records")
    if set(frame.loc[frame["split"] == "test", "pid"]) & (train_subjects | val_subjects):
        raise ValueError("Competition-test subjects overlap development subjects")
    indexed = labelled.set_index("ID", drop=False)
    parts = []
    for ids, subjects, name in [(split["train_ids"], train_subjects, "train"),
                                 (split["validation_ids"], val_subjects, "validation")]:
        part = indexed.loc[ids].reset_index(drop=True).copy(deep=True)
        if set(part["pid"]) != subjects:
            raise ValueError(f"Frozen {name} subject membership mismatch")
        if not np.isfinite(part[list(TARGETS)].to_numpy(dtype=np.float64)).all():
            raise ValueError(f"Nonfinite {name} reference targets")
        parts.append(part)
    return parts[0], parts[1]


def _validate_inventory(inventory: dict) -> None:
    classical = inventory.get("classical", {})
    rows = classical.get("methods", [])
    if len(rows) != 10 or {row.get("protocol_row_id") for row in rows} != set(SCHEMAS):
        raise ValueError("Inventory does not contain exactly C00..C09")
    for row in rows:
        method = row["protocol_row_id"]
        if row.get("feature_columns", []) != SCHEMAS[method]:
            raise ValueError(f"Inventory feature order differs for {method}")
        if method != "C00" and row.get("planned_primary_seeds") != list(MAIN_SEEDS):
            raise ValueError(f"Inventory seed policy differs for {method}")
    if classical.get("feature_schema", {}).get("vascular_age_input_columns") != AGE_FEATURES:
        raise ValueError("Inventory vascular-age feature schema differs")
    if classical.get("original_seed0_reuse", {}).get("gbm_settings") != BP_PARAMS:
        raise ValueError("Inventory original BP parameters differ")


def load_canonical_data(root: str | Path = ROOT, inventory_path: str | Path | None = None) -> CanonicalData:
    """Verify pinned sources, join measurements, and return development rows.

    This loader does not create caches or directories. The caller owns all new
    output artifacts and must retain ``provenance`` alongside them.
    """
    root = Path(root).resolve()
    inventory_path = _resolve(root, inventory_path or DEFAULT_INVENTORY)
    inventory = json.loads(inventory_path.read_text())
    _validate_inventory(inventory)
    plan = inventory["classical"]["canonical_features_plan"]
    sources = {
        "old_features": _resolve(root, plan["old_features"]),
        "updated_features": _resolve(root, plan["updated_features"]),
        "split": root / SPLIT_PATH,
    }
    hashes = {}
    for name, path in sources.items():
        hashes[name] = hash_file(path)
        if hashes[name] != PINNED_HASHES[name]:
            raise ValueError(f"Pinned {name} source SHA-256 differs: {path}")
    original = pd.read_csv(sources["old_features"], dtype={"pid": str, "med_type": str})
    updated = pd.read_csv(sources["updated_features"], dtype={"pid": str, "med_type": str})
    if list(original.shape) != [4021, 172] or list(updated.shape) != [4021, 182]:
        raise ValueError("Pinned feature-table dimensions differ from the protocol")
    if set(updated.columns) - set(original.columns) != set(ECG_SHAPE):
        raise ValueError("Updated-only feature columns differ from the ten ECG-shape inputs")
    joined = canonical_table(original, updated)
    table = add_metadata_features(joined)
    _require_columns(table, SCHEMAS["C08"], "canonical model features")
    # This validates numeric conversion and preserves every missing-signal row.
    feature_matrix(table, "C08")
    split = json.loads(sources["split"].read_text())
    train, validation = partition_table(table, split)
    if (len(train), train["pid"].nunique(), len(validation), validation["pid"].nunique()) != (2896, 720, 724, 180):
        raise ValueError("Development partition sizes differ from the protocol")
    # Hash the actual joined CSV serialization, in addition to its pinned inputs.
    joined_sha = hashlib.sha256(joined.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    provenance = {
        "schema_version": 1,
        "study": "report_comparison_v1",
        "inventory": {"path": str(inventory_path), "sha256": hash_file(inventory_path)},
        "sources": {name: {"path": str(path), "sha256": hashes[name]} for name, path in sources.items()},
        "original_shape": list(original.shape), "updated_shape": list(updated.shape),
        "joined_shape": list(joined.shape), "joined_csv_sha256": joined_sha,
        "joined_csv_serialization": "pandas.to_csv(index=False, lineterminator='\\n'), UTF-8",
        "shared_columns": original.columns.tolist(), "appended_columns": ECG_SHAPE.copy(),
        "original_shared_values_preserved_exactly": True,
        "metadata_and_targets_equal_by_id": True,
        "train_ids": train["ID"].tolist(), "validation_ids": validation["ID"].tolist(),
        "train_subjects": sorted(train["pid"].unique().tolist()),
        "validation_subjects": sorted(validation["pid"].unique().tolist()),
        "test_records_exposed_for_fitting": 0,
        "schemas": {key: list(value) for key, value in SCHEMAS.items()},
        "age_features": AGE_FEATURES.copy(), "bp_params": BP_PARAMS.copy(), "age_params": AGE_PARAMS.copy(),
    }
    return CanonicalData(train=train, validation=validation, provenance=provenance)


def grouped_folds(pids: Iterable[str], n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Upstream's sorted-subject permutation/modulo fold recipe, positional indices."""
    pids = np.asarray(list(pids), dtype=object)
    if pids.ndim != 1 or not len(pids) or not all(isinstance(pid, str) and pid for pid in pids):
        raise ValueError("Fold subjects must be a nonempty one-dimensional string sequence")
    if not isinstance(n_splits, int) or isinstance(n_splits, bool) or n_splits < 2:
        raise ValueError("At least two subject folds are required")
    subjects = np.asarray(sorted(set(pids)), dtype=object)
    if len(subjects) < n_splits:
        raise ValueError("Not enough subjects for the requested fold count")
    permuted = np.random.default_rng(seed).permutation(subjects)
    assigned = {pid: index % n_splits for index, pid in enumerate(permuted)}
    membership = np.asarray([assigned[pid] for pid in pids])
    return [(np.flatnonzero(membership != fold), np.flatnonzero(membership == fold)) for fold in range(n_splits)]


def fold_plan(frame: pd.DataFrame, n_splits: int, seed: int) -> dict:
    """Serializable population identities and fit/holdout indices before fitting."""
    _check_ids(frame, "fold population")
    ids, pids = frame["ID"].tolist(), frame["pid"].tolist()
    folds = []
    for number, (fit, heldout) in enumerate(grouped_folds(pids, n_splits, seed)):
        folds.append({
            "fold": number, "train_indices": fit.tolist(), "heldout_indices": heldout.tolist(),
            "train_ids": [ids[i] for i in fit], "heldout_ids": [ids[i] for i in heldout],
            "train_subjects": sorted({pids[i] for i in fit}),
            "heldout_subjects": sorted({pids[i] for i in heldout}),
        })
    return {
        "index_basis": "position_in_population_ids", "n_splits": n_splits, "seed": seed,
        "population_ids": ids, "population_subjects": pids,
        "full_fit": {"train_indices": list(range(len(frame))), "train_ids": ids.copy(),
                     "train_subjects": sorted(set(pids))},
        "folds": folds,
    }


def nested_fold_plan(train: pd.DataFrame, main_seeds: Sequence[int] = MAIN_SEEDS) -> dict:
    """Declare every age and SBP fit population in the frozen C09 procedure."""
    if tuple(main_seeds) != MAIN_SEEDS:
        raise ValueError("The frozen primary main seeds are (0, 1, 2)")
    if "split" in train and not (train["split"] == "train").all():
        raise ValueError("Nested fitting population contains competition-test rows")
    top_age = fold_plan(train, 5, 7)
    sbp = {}
    for seed in main_seeds:
        plan = fold_plan(train, 4, 100 + seed)
        for fold in plan["folds"]:
            inner_train = train.iloc[fold["train_indices"]].reset_index(drop=True)
            fold["age"] = fold_plan(inner_train, 5, 7)
            fold["age"]["parent_train_indices"] = fold["train_indices"].copy()
        sbp[str(seed)] = plan
    return {
        "schema_version": 1, "index_basis": "position in each plan population_ids",
        "main_seeds": list(main_seeds), "top_age": top_age, "sbp": sbp,
        "fit_counts": {"age": 78, "sbp_oof": 12, "final_bp": 6},
        "age_learner_seed": 0,
        "age_inference_rule": "full fitting-population model; held-out subjects excluded from fitting",
    }
