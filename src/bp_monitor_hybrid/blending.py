"""Validation-selected blending and frozen training-set calibration.

All prediction arrays use positional row order and columns ``[SBP, DBP]``.
The numerical operations mirror the pinned upstream ``t1_common.py`` helpers;
calibration is deliberately separate so held-out labels cannot fit offsets or
the centre used by the optional high-BP prediction variant.
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd


TARGET_COLUMNS = ("sbp", "dbp")
HIGH_BP_FACTOR = 1.3
BLEND_WEIGHTS = tuple(float(w) for w in np.arange(0.0, 1.01, 0.1))


def _frame(df: pd.DataFrame, *, rounds: bool = False) -> pd.DataFrame:
    """Validate identifiers and return a positionally indexed grouping table."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Expected a non-empty recording DataFrame")
    required = ["ID", "pid"] + (["round"] if rounds else [])
    missing = [name for name in required if name not in df.columns]
    if missing:
        raise ValueError(f"Missing recording columns: {missing}")
    if not df.columns.is_unique:
        raise ValueError("Recording columns must be unique")
    rows = df[required].reset_index(drop=True).copy()
    for name in ("ID", "pid"):
        if rows[name].isna().any():
            raise ValueError(f"{name} must not contain missing identifiers")
        rows[name] = rows[name].astype(str)
        if rows[name].str.strip().eq("").any():
            raise ValueError(f"{name} must not contain empty identifiers")
    if not rows["ID"].is_unique:
        raise ValueError("Recording IDs must be unique")
    if rounds:
        try:
            values = pd.to_numeric(rows["round"], errors="raise").to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("round must contain positive integers") from exc
        if not np.isfinite(values).all() or np.any(values < 1) or np.any(values != np.floor(values)):
            raise ValueError("round must contain finite positive integers")
        if np.any(values > np.iinfo(np.int64).max):
            raise ValueError("round is outside the supported integer range")
        rows["round"] = values.astype(np.int64)
        if rows.duplicated(["pid", "round"]).any():
            raise ValueError("Each subject must have at most one recording per round")
    return rows


def _prediction(pred: Any, n_rows: int, name: str) -> np.ndarray:
    try:
        values = np.asarray(pred, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric [SBP, DBP] array") from exc
    if values.shape != (n_rows, 2):
        raise ValueError(f"{name} must have shape ({n_rows}, 2), got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values")
    return values.copy()


def _targets(df: pd.DataFrame) -> np.ndarray:
    missing = [name for name in TARGET_COLUMNS if name not in df.columns]
    if missing:
        raise ValueError(f"Missing target columns: {missing}")
    return _prediction(df[list(TARGET_COLUMNS)].to_numpy(), len(df), "Targets")


def _subject_average(rows: pd.DataFrame, pred: np.ndarray) -> np.ndarray:
    return pd.DataFrame(pred).groupby(rows["pid"].to_numpy()).transform("mean").to_numpy()


def _errors(target: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    sbp, dbp = np.abs(target - pred).mean(axis=0)
    if not np.isfinite([sbp, dbp]).all():
        raise ValueError("Metric calculation produced non-finite errors")
    return {"SBP_MAE": float(sbp), "DBP_MAE": float(dbp), "weighted_MAE": float(0.6 * sbp + 0.4 * dbp)}


def metrics(df: pd.DataFrame, pred: np.ndarray) -> dict[str, float]:
    """Return recording-weighted MAE, with competition weights 0.6/0.4."""
    _frame(df)
    return _errors(_targets(df), _prediction(pred, len(df), "Predictions"))


def fit_calibration(train_df: pd.DataFrame) -> dict[str, Any]:
    """Fit round offsets and recording-level target medians on training rows.

    Each round's offset is the median deviation from each subject's own mean.
    Recording IDs are retained to make the fitting population auditable. The
    result contains only JSON values and can be saved with ``allow_nan=False``.
    """
    rows = _frame(train_df, rounds=True)
    targets = _targets(train_df)
    deviations = targets - _subject_average(rows, targets)
    offsets = pd.DataFrame(deviations).groupby(rows["round"].to_numpy()).median()
    calibration = {
        "schema_version": 1,
        "target_order": list(TARGET_COLUMNS),
        "round_offsets": {str(int(r)): values.tolist() for r, values in offsets.iterrows()},
        "centre": np.median(targets, axis=0).tolist(),
        "high_bp_factor": HIGH_BP_FACTOR,
        "fit_recording_ids": rows["ID"].tolist(),
        "fit_subject_ids": rows["pid"].drop_duplicates().tolist(),
    }
    _calibration(calibration)
    return calibration


def _calibration(calibration: dict[str, Any]) -> tuple[dict[int, np.ndarray], np.ndarray]:
    try:
        json.dumps(calibration, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Calibration must contain finite JSON-serializable values") from exc
    if not isinstance(calibration, dict) or calibration.get("schema_version") != 1:
        raise ValueError("Unsupported calibration schema_version")
    if calibration.get("target_order") != list(TARGET_COLUMNS):
        raise ValueError("Calibration target_order must be ['sbp', 'dbp']")
    if calibration.get("high_bp_factor") != HIGH_BP_FACTOR:
        raise ValueError("The high-BP stretch factor must remain fixed at 1.3")
    centre = _prediction([calibration.get("centre")], 1, "Calibration centre")[0]
    raw_offsets = calibration.get("round_offsets")
    if not isinstance(raw_offsets, dict) or not raw_offsets:
        raise ValueError("Calibration round_offsets must be a non-empty mapping")
    offsets = {}
    for key, value in raw_offsets.items():
        if not isinstance(key, str) or not key.isascii() or not key.isdigit() or int(key) < 1 or str(int(key)) != key:
            raise ValueError("Calibration round keys must be canonical positive integer strings")
        offsets[int(key)] = _prediction([value], 1, f"Round {key} offset")[0]
    for name in ("fit_recording_ids", "fit_subject_ids"):
        ids = calibration.get(name)
        if not isinstance(ids, list) or not ids or any(not isinstance(i, str) or not i.strip() for i in ids):
            raise ValueError(f"Calibration {name} must list non-empty identifiers")
        if len(ids) != len(set(ids)):
            raise ValueError(f"Calibration {name} must contain unique identifiers")
    return offsets, centre


def select_blend(validation_df: pd.DataFrame, gbm: np.ndarray, nn: np.ndarray) -> dict[str, Any]:
    """Select the network weight using subject-averaged validation predictions.

    The eleven weights run from 0 to 1 in steps of 0.1. Round offsets and the
    high-BP stretch are excluded from selection. Improvements of at most 1e-9
    retain the previously selected, lower weight, matching upstream tie handling.
    """
    rows = _frame(validation_df)
    target = _targets(validation_df)
    gbm = _prediction(gbm, len(rows), "GBM predictions")
    nn = _prediction(nn, len(rows), "Fusion predictions")
    best_weight, best_score = 0.0, np.inf
    candidates = []
    for weight in BLEND_WEIGHTS:
        pred = _subject_average(rows, (1 - weight) * gbm + weight * nn)
        scores = _errors(target, pred)
        candidates.append({"weight": weight, **scores})
        if scores["weighted_MAE"] < best_score - 1e-9:
            best_weight, best_score = weight, scores["weighted_MAE"]
    return {"weight": best_weight, "candidates": candidates}


def apply_pipeline(
    df: pd.DataFrame,
    gbm: np.ndarray,
    nn: np.ndarray,
    weight: float,
    calibration: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Apply a frozen blend and calibration without reading any target columns.

    Missing rounds receive zero raw offset. Offsets are then recentered over
    the rounds actually present for each subject, preserving that subject's
    mean prediction even for incomplete sessions. High-BP stretching is a
    separate final variant and does not preserve the subject mean.
    """
    rows = _frame(df, rounds=True)
    gbm = _prediction(gbm, len(rows), "GBM predictions")
    nn = _prediction(nn, len(rows), "Fusion predictions")
    if not np.isscalar(weight):
        raise ValueError("Blend weight must be a finite scalar between 0 and 1")
    try:
        weight = float(weight)
    except (TypeError, ValueError) as exc:
        raise ValueError("Blend weight must be a finite scalar between 0 and 1") from exc
    if not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("Blend weight must be a finite scalar between 0 and 1")
    offsets, centre = _calibration(calibration)
    blend = (1 - weight) * gbm + weight * nn
    averaged = _subject_average(rows, blend)
    additions = np.stack([offsets.get(int(r), np.zeros(2)) for r in rows["round"]])
    corrected = averaged + (additions - _subject_average(rows, additions))
    high_bp = np.where(corrected > centre, centre + HIGH_BP_FACTOR * (corrected - centre), corrected)
    stages = {
        "gbm_raw": gbm,
        "fusion_raw": nn,
        "blend_raw": blend,
        "gbm_subject_average": _subject_average(rows, gbm),
        "fusion_subject_average": _subject_average(rows, nn),
        "blend_subject_average": averaged,
        "blend_round_corrected": corrected,
        "blend_high_bp": high_bp,
    }
    if any(not np.isfinite(values).all() for values in stages.values()):
        raise ValueError("Blend pipeline produced non-finite predictions")
    return stages
