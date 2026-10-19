"""The frozen M1/M4 development endpoint and subject-cluster bootstrap.

This module performs no fitting, checkpoint selection, postprocessing, data
loading or file writes. Its caller must verify the frozen validation IDs and
model provenance before supplying the six aligned prediction arrays.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


VARIANTS = ("matched_global_v1", "temporal_patch_v1")
SEEDS = (0, 1, 2)
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20261012
TOLERANCE = 1.0e-9
TARGET_WEIGHTS = np.array([0.6, 0.4], dtype=np.float64)
METRICS = ("sbp_mae", "dbp_mae", "weighted_mae")


def _array(value: Any, name: str, rows: int | None = None) -> np.ndarray:
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite floating-point N-by-2 array") from exc
    if array.ndim != 2 or array.shape[1] != 2 or array.shape[0] == 0:
        raise ValueError(f"{name} must be a nonempty N-by-2 array in SBP/DBP order")
    if rows is not None and array.shape[0] != rows:
        raise ValueError(f"{name} must have {rows} rows")
    if not np.issubdtype(array.dtype, np.floating):
        raise ValueError(f"{name} must contain real floating-point values")
    with np.errstate(over="ignore", invalid="ignore"):
        converted = array.astype(np.float64, copy=True)
    if not np.isfinite(converted).all():
        raise ValueError(f"{name} must be finite in float64")
    return converted


def _subject_indices(subjects: Sequence[Any], rows: int) -> tuple[np.ndarray, int]:
    if isinstance(subjects, (str, bytes)):
        raise ValueError("subjects must be an aligned sequence, not a scalar string")
    try:
        values = tuple(subjects)
    except TypeError as exc:
        raise ValueError("subjects must be an aligned sequence") from exc
    if len(values) != rows:
        raise ValueError("subjects and targets must have equal row counts")
    strings = all(isinstance(value, str) and bool(value) for value in values)
    integers = all(isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)) for value in values)
    if not strings and not integers:
        raise ValueError("subject IDs must be nonempty strings or integer IDs of a single kind")
    ordered = sorted(set(values))
    lookup = {subject: index for index, subject in enumerate(ordered)}
    return np.array([lookup[subject] for subject in values], dtype=np.int64), len(ordered)


def _absolute_errors(prediction: np.ndarray, targets: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        errors = np.abs(prediction - targets)
    if not np.isfinite(errors).all():
        raise ValueError("prediction errors overflow float64")
    return errors


def _metrics(errors: np.ndarray) -> dict[str, float]:
    with np.errstate(over="ignore", invalid="ignore"):
        target_mae = errors.mean(axis=0, dtype=np.float64)
        weighted = float(target_mae @ TARGET_WEIGHTS)
    if not np.isfinite(target_mae).all() or not np.isfinite(weighted):
        raise ValueError("metric aggregation overflows float64")
    return {"sbp_mae": float(target_mae[0]), "dbp_mae": float(target_mae[1]), "weighted_mae": weighted}


def _difference(temporal: Mapping[str, float], global_: Mapping[str, float]) -> dict[str, float]:
    return {key: float(temporal[key] - global_[key]) for key in METRICS}


def _decision(
    interval: Sequence[float], seed_differences: Sequence[float],
    ensemble_differences: Mapping[str, float],
) -> dict[str, Any]:
    lower, upper = interval
    improving_seeds = sum(delta < -TOLERANCE for delta in seed_differences)
    checks = {
        "upper_ci_below_negative_tolerance": bool(upper < -TOLERANCE),
        "at_least_two_seed_improvements": bool(improving_seeds >= 2),
        "neither_target_worsens": bool(
            ensemble_differences["sbp_mae"] <= TOLERANCE
            and ensemble_differences["dbp_mae"] <= TOLERANCE
        ),
        "lower_ci_above_positive_tolerance": bool(lower > TOLERANCE),
    }
    if all(checks[key] for key in (
        "upper_ci_below_negative_tolerance", "at_least_two_seed_improvements", "neither_target_worsens",
    )):
        outcome = "promising"
    elif checks["lower_ci_above_positive_tolerance"]:
        outcome = "negative"
    else:
        outcome = "inconclusive"
    return {
        "outcome": outcome,
        "tolerance": TOLERANCE,
        "improving_seed_count": int(improving_seeds),
        "checks": checks,
        "temporal_qualifies_for_separately_scoped_follow_up": outcome == "promising",
        "automatic_additional_training": False,
        "default_comparator": "matched_global_v1",
    }


def analyze(
    predictions: Mapping[str, Mapping[int, np.ndarray]],
    targets: np.ndarray,
    subjects: Sequence[Any],
    historical: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Return JSON-safe aggregate evidence and 10,000 paired bootstrap deltas.

    ``predictions`` must contain exactly the two frozen variants and integer
    seeds 0, 1 and 2. Every prediction and ``targets`` is an aligned, finite
    floating-point N-by-2 array in SBP/DBP order, measured in mmHg. ``subjects``
    contains an aligned, nonempty string or integer ID for each recording.
    Repeated subject IDs retain all recordings with their original weights.

    Seed predictions are converted to float64 before their arithmetic mean;
    this ensemble is scored, rather than averaging seed scores. Each bootstrap
    draw samples the sorted distinct subject inventory with replacement and
    divides summed errors by the sampled recording count, including subject
    multiplicity. Both ensembles share every draw. The historical array is
    raw upstream neural context only and never participates in the decision.

    The returned summary contains no subject identifiers, individual target
    values or predictions. The caller saves full-precision predictions and
    the returned float64 bootstrap array under its local artifact policy.
    """
    target = _array(targets, "targets")
    rows = len(target)
    subject_index, subject_count = _subject_indices(subjects, rows)
    if not isinstance(predictions, Mapping) or set(predictions) != set(VARIANTS):
        raise ValueError(f"predictions must contain exactly {VARIANTS}")
    all_predictions: dict[str, dict[int, np.ndarray]] = {}
    for variant in VARIANTS:
        by_seed = predictions[variant]
        if not isinstance(by_seed, Mapping) or any(type(seed) is not int for seed in by_seed) or set(by_seed) != set(SEEDS):
            raise ValueError(f"{variant} must contain exactly integer seeds 0, 1 and 2")
        all_predictions[variant] = {
            seed: _array(by_seed[seed], f"{variant}/seed{seed}", rows) for seed in SEEDS
        }
    historical_prediction = _array(historical, "historical", rows) if historical is not None else None

    variant_results = {}
    ensemble_errors = {}
    for variant in VARIANTS:
        per_seed = {
            str(seed): _metrics(_absolute_errors(all_predictions[variant][seed], target)) for seed in SEEDS
        }
        with np.errstate(over="ignore", invalid="ignore"):
            ensemble = np.stack([all_predictions[variant][seed] for seed in SEEDS]).mean(axis=0, dtype=np.float64)
        if not np.isfinite(ensemble).all():
            raise ValueError("ensemble prediction aggregation overflows float64")
        ensemble_errors[variant] = _absolute_errors(ensemble, target)
        variant_results[variant] = {"per_seed": per_seed, "ensemble": _metrics(ensemble_errors[variant])}

    global_result, temporal_result = (variant_results[name] for name in VARIANTS)
    per_seed_difference = {
        str(seed): _difference(temporal_result["per_seed"][str(seed)], global_result["per_seed"][str(seed)])
        for seed in SEEDS
    }
    ensemble_difference = _difference(temporal_result["ensemble"], global_result["ensemble"])

    # Sufficient statistics preserve recording weights, unlike an equally
    # weighted mean of subject MAEs. Subtract before aggregation to compute the
    # paired contrast on each common bootstrap draw without redundant arrays.
    record_deltas = (ensemble_errors[VARIANTS[1]] - ensemble_errors[VARIANTS[0]]) @ TARGET_WEIGHTS
    subject_delta_sums = np.bincount(subject_index, weights=record_deltas, minlength=subject_count)
    subject_record_counts = np.bincount(subject_index, minlength=subject_count)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, subject_count, size=(BOOTSTRAP_DRAWS, subject_count))
    with np.errstate(over="ignore", invalid="ignore"):
        deltas = subject_delta_sums[draws].sum(axis=1) / subject_record_counts[draws].sum(axis=1)
    if not np.isfinite(deltas).all():
        raise ValueError("bootstrap aggregation overflows float64")
    interval = np.quantile(deltas, [0.025, 0.975], method="linear").tolist()
    decision = _decision(interval, [per_seed_difference[str(seed)]["weighted_mae"] for seed in SEEDS], ensemble_difference)
    summary: dict[str, Any] = {
        "schema_version": 1,
        "stage": "development_selection",
        "counts": {"recordings": rows, "subjects": subject_count, "variants": 2, "seeds_per_variant": 3, "fits": 6},
        "metric_definition": {
            "unit": "mmHg", "target_order": ["sbp", "dbp"], "target_weights": [0.6, 0.4],
            "endpoint": "raw_recording_weighted_mae",
            "postprocessing": "none",
            "arithmetic": "float64 predictions, arithmetic seed-mean predictions, then recording-level absolute errors",
            "seed_metric_average_is_not_ensemble_metric": True,
        },
        "variants": variant_results,
        "contrast": {
            "direction": "temporal_patch_v1_minus_matched_global_v1",
            "negative_favors": "temporal_patch_v1",
            "per_seed": per_seed_difference,
            "ensemble": ensemble_difference,
            "bootstrap": {
                "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED,
                "rng": "numpy_default_rng", "unit": "subject",
                "subject_order": "sorted_distinct_subject_ids",
                "subjects_per_draw": subject_count,
                "replacement": True,
                "weighting": "recordings_with_sampled_subject_multiplicity",
                "statistic": "recording_weighted_mae_difference_of_fixed_seed_ensembles",
                "arithmetic": "float64 subject sums of paired record error differences divided by sampled recording count",
                "interval95": [float(value) for value in interval],
                "interval_method": "percentile_2.5_97.5_linear",
            },
            "decision": decision,
        },
        "historical": None if historical_prediction is None else {
            "role": "raw_upstream_neural_context_only",
            "selection_candidate": False,
            "metrics": _metrics(_absolute_errors(historical_prediction, target)),
        },
        "limitations": [
            "Development-selection evidence on a reused validation split; no independent-confirmation claim.",
            "The subject bootstrap conditions on the six fitted models and does not incorporate training-seed uncertainty.",
            "Seed differences are reported separately; no cross-validation or independent test evaluation is performed.",
            "The numerical tie tolerance is not a clinically meaningful effect threshold.",
            "A promising result permits consideration of a separately scoped study, not automatic promotion or additional fitting.",
        ],
    }
    return summary, np.asarray(deltas, dtype=np.float64)
