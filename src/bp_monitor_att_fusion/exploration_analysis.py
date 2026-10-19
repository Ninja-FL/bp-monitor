"""Pure analysis of the fixed M4 32-epoch learning-rate exploration.

No fitting or checkpoint loading occurs here. Every result is explicitly
exploratory development-selection evidence. The fixed final epoch is primary;
per-seed validation-selected epochs form a separately labelled secondary view.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

VARIANTS = ("matched_global_v1", "temporal_patch_v1")
RATES = {"lr_0p002": 0.002, "lr_0p004": 0.004, "lr_0p008": 0.008}
SEEDS = (0, 1, 2)
PARTITIONS = ("train", "validation")
EPOCHS = 32
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20261012
TOLERANCE = 1.0e-9
METRICS = ("sbp_mae", "dbp_mae", "weighted_mae")
WEIGHTS = np.array([0.6, 0.4], dtype=np.float64)


def _keys(value: Any, expected: Sequence[Any], name: str) -> None:
    if not isinstance(value, Mapping) or set(value) != set(expected):
        raise ValueError(f"{name} must contain exactly {tuple(expected)}")


def _array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    try:
        array = np.asarray(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be a finite floating-point array") from exc
    if array.shape != shape or not np.issubdtype(array.dtype, np.floating):
        raise ValueError(f"{name} must be a floating-point array with shape {shape}")
    with np.errstate(over="ignore", invalid="ignore"):
        result = array.astype(np.float64, copy=True)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite in float64")
    return result


def _metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    with np.errstate(over="ignore", invalid="ignore"):
        maes = np.abs(prediction - target).mean(axis=0, dtype=np.float64)
        values = (float(maes[0]), float(maes[1]), float(maes @ WEIGHTS))
    if not np.isfinite(values).all():
        raise ValueError("Metric arithmetic overflowed float64")
    return dict(zip(METRICS, values))


def _best_epoch(metrics: Sequence[Mapping[str, float]]) -> int:
    """One-based earliest epoch unless improvement exceeds the fixed tolerance."""
    best = 0
    for epoch in range(1, len(metrics)):
        if metrics[best]["weighted_mae"] - metrics[epoch]["weighted_mae"] > TOLERANCE:
            best = epoch
    return best + 1


def _subjects(subjects: Sequence[str], rows: int) -> tuple[np.ndarray, int]:
    if isinstance(subjects, (str, bytes)):
        raise ValueError("subjects must be an aligned sequence of nonempty strings")
    try:
        values = tuple(subjects)
    except TypeError as exc:
        raise ValueError("subjects must be an aligned sequence") from exc
    if len(values) != rows or not all(isinstance(x, str) and x for x in values):
        raise ValueError("subjects must contain one nonempty string per validation recording")
    distinct = sorted(set(values))
    lookup = {value: index for index, value in enumerate(distinct)}
    return np.array([lookup[x] for x in values], dtype=np.int64), len(distinct)


def _contrast(
    first: np.ndarray, second: np.ndarray, target: np.ndarray,
    subject_index: np.ndarray, subject_count: int, draws: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray]:
    """Difference first minus second on shared recording-weighted subject draws."""
    with np.errstate(over="ignore", invalid="ignore"):
        record_delta = np.abs(first - target) - np.abs(second - target)
    if not np.isfinite(record_delta).all():
        raise ValueError("Contrast arithmetic overflowed float64")
    subject_sums = np.stack([
        np.bincount(subject_index, weights=record_delta[:, target_index], minlength=subject_count)
        for target_index in range(2)
    ], axis=1)
    counts = np.bincount(subject_index, minlength=subject_count)
    with np.errstate(over="ignore", invalid="ignore"):
        target_deltas = subject_sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
        deltas = np.column_stack((target_deltas, target_deltas @ WEIGHTS))
    if not np.isfinite(deltas).all():
        raise ValueError("Bootstrap arithmetic overflowed float64")
    a, b = _metrics(first, target), _metrics(second, target)
    intervals = np.quantile(deltas, [0.025, 0.975], axis=0, method="linear")
    return {
        "difference": {name: a[name] - b[name] for name in METRICS},
        "interval95": {name: [float(x) for x in intervals[:, index]] for index, name in enumerate(METRICS)},
        "role": "exploratory_final_epoch_contrast",
        "multiplicity_adjustment": "none_pointwise_intervals",
        "formal_advancement_gate": None,
        "automatic_promotion": False,
    }, np.asarray(deltas, dtype=np.float64)


def analyze(
    predictions: Mapping[str, Mapping[str, Mapping[int, Mapping[str, np.ndarray]]]],
    targets: Mapping[str, np.ndarray], subjects: Sequence[str],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Return a JSON-safe summary and relative-path-keyed float64 array artifacts.

    Each rate / variant / seed supplies train and validation arrays with shape
    (32, recordings, 2), in mmHg and SBP/DBP order. Original target arrays have
    shape (recordings, 2). The caller establishes row identity and provenance.
    Inputs are not mutated; float32 stored predictions are converted to float64
    before seed averaging. Per-epoch train/validation scores use deterministic
    five-view inference supplied by the caller, never augmented batch losses.

    All seven final-epoch contrasts share the exact same 10,000 sampled subject
    inventories. Whole subjects are sampled with replacement; all associated
    recordings retain their weights and sampled multiplicity. Returned bootstrap
    columns are SBP, DBP, weighted differences, in that order. The secondary
    best-validation ensemble combines each seed's selected epoch and is not a
    common-epoch ensemble or an independent estimate of selection performance.
    """
    _keys(targets, PARTITIONS, "targets")
    truth = {}
    for partition in PARTITIONS:
        value = np.asarray(targets[partition])
        if value.ndim != 2 or value.shape[1] != 2 or value.shape[0] == 0:
            raise ValueError(f"{partition} targets must have nonempty shape (recordings, 2)")
        truth[partition] = _array(value, value.shape, f"targets/{partition}")
    subject_index, subject_count = _subjects(subjects, len(truth["validation"]))
    _keys(predictions, tuple(RATES), "predictions")
    arrays: dict[str, np.ndarray] = {}
    rates: dict[str, Any] = {}
    final_predictions = {}
    for rate, max_lr in RATES.items():
        _keys(predictions[rate], VARIANTS, rate)
        variants = {}
        for variant in VARIANTS:
            by_seed = predictions[rate][variant]
            _keys(by_seed, SEEDS, f"{rate}/{variant}")
            if any(type(seed) is not int for seed in by_seed):
                raise ValueError("Seed keys must be exactly integers 0, 1 and 2")
            data = {}
            per_seed = {}
            best_epochs = {}
            for seed in SEEDS:
                _keys(by_seed[seed], PARTITIONS, f"{rate}/{variant}/seed{seed}")
                data[seed] = {
                    partition: _array(by_seed[seed][partition], (EPOCHS, len(truth[partition]), 2),
                                      f"{rate}/{variant}/seed{seed}/{partition}")
                    for partition in PARTITIONS
                }
                epochs = [dict(epoch=index + 1, **{
                    partition: _metrics(data[seed][partition][index], truth[partition])
                    for partition in PARTITIONS
                }) for index in range(EPOCHS)]
                best = _best_epoch([epoch["validation"] for epoch in epochs])
                best_epochs[str(seed)] = best
                per_seed[str(seed)] = {
                    "epochs": epochs, "best_validation_epoch": best,
                    "best_validation": {partition: epochs[best - 1][partition] for partition in PARTITIONS},
                    "final": {partition: epochs[-1][partition] for partition in PARTITIONS},
                }
            ensemble, selected = {}, {}
            for partition in PARTITIONS:
                with np.errstate(over="ignore", invalid="ignore"):
                    ensemble[partition] = np.stack([data[seed][partition] for seed in SEEDS]).mean(axis=0, dtype=np.float64)
                    selected[partition] = np.stack([
                        data[seed][partition][best_epochs[str(seed)] - 1] for seed in SEEDS
                    ]).mean(axis=0, dtype=np.float64)
                if not np.isfinite(ensemble[partition]).all() or not np.isfinite(selected[partition]).all():
                    raise ValueError("Ensemble arithmetic overflowed float64")
                arrays[f"ensembles/{rate}/{variant}/{partition}.npy"] = ensemble[partition]
                arrays[f"ensembles/{rate}/{variant}/best_{partition}.npy"] = selected[partition]
            ensemble_epochs = [dict(epoch=index + 1, **{
                partition: _metrics(ensemble[partition][index], truth[partition]) for partition in PARTITIONS
            }) for index in range(EPOCHS)]
            variants[variant] = {
                "per_seed": per_seed,
                "ensemble": {
                    "epochs": ensemble_epochs,
                    "final": {partition: ensemble_epochs[-1][partition] for partition in PARTITIONS},
                    "best_validation_selected": {
                        "role": "secondary_validation_selected_not_primary",
                        "epochs_by_seed": best_epochs,
                        **{partition: _metrics(selected[partition], truth[partition]) for partition in PARTITIONS},
                    },
                },
            }
            final_predictions[(rate, variant)] = ensemble["validation"][-1]
        rates[rate] = {"max_learning_rate": max_lr, "variants": variants}

    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, subject_count, size=(BOOTSTRAP_DRAWS, subject_count),
    )
    contrasts = {}
    specifications = [
        (f"architecture_{rate}", (rate, VARIANTS[1]), (rate, VARIANTS[0])) for rate in RATES
    ] + [
        (f"learning_rate_{variant}_{rate}_minus_lr_0p002", (rate, variant), ("lr_0p002", variant))
        for variant in VARIANTS for rate in tuple(RATES)[1:]
    ]
    for name, first, second in specifications:
        result, delta = _contrast(final_predictions[first], final_predictions[second], truth["validation"],
                                  subject_index, subject_count, draws)
        result.update({"first": {"rate": first[0], "variant": first[1]},
                       "second": {"rate": second[0], "variant": second[1]},
                       "direction": "first_minus_second", "negative_favors": "first",
                       "bootstrap_array": f"bootstrap/{name}.npy"})
        contrasts[name] = result
        arrays[result["bootstrap_array"]] = delta

    ranking = [
        {"rate": rate, "max_learning_rate": RATES[rate], "mean_architecture_final_weighted_mae": float(np.mean([
            rates[rate]["variants"][variant]["ensemble"]["final"]["validation"]["weighted_mae"] for variant in VARIANTS
        ], dtype=np.float64))}
        for rate in RATES
    ]
    ranking.sort(key=lambda item: (item["mean_architecture_final_weighted_mae"], item["max_learning_rate"]))
    summary = {
        "schema_version": 1, "kind": "att_fusion_m4_extra_analysis", "stage": "development_selection",
        "counts": {"train_recordings": len(truth["train"]), "validation_recordings": len(truth["validation"]),
                   "validation_subjects": subject_count, "rates": 3, "variants": 2, "seeds_per_condition": 3,
                   "epochs_per_fit": EPOCHS, "fits": 18},
        "metric_definition": {
            "unit": "mmHg", "target_order": ["sbp", "dbp"], "weights": [0.6, 0.4],
            "postprocessing": "none", "endpoint": "raw_recording_weighted_mae",
            "inference": "deterministic_five_view_average_without_augmentation_or_dropout",
            "ensemble_arithmetic": "convert_seed_predictions_to_float64_then_mean_then_score",
            "optimization_loss_is_not_training_evaluation": True,
        },
        "checkpoint_policy": {
            "primary": "fixed_final_epoch_32", "secondary": "per_seed_best_validation_weighted_mae",
            "selection_tolerance": TOLERANCE, "selection_rule": "improvement_greater_than_tolerance_otherwise_retain_earlier_epoch",
            "secondary_ensemble": "mean_predictions_of_each_seeds_independently_selected_epoch",
            "early_stopping": False,
        },
        "rates": rates, "contrasts": contrasts,
        "bootstrap": {
            "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "rng": "numpy_default_rng",
            "unit": "subject", "subject_order": "sorted_distinct_subject_ids", "subjects_per_draw": subject_count,
            "replacement": True, "weighting": "recordings_with_sampled_subject_multiplicity",
            "same_draws_for_all_contrasts": True, "array_columns": list(METRICS),
            "interval_method": "percentile_2.5_97.5_linear", "multiplicity_adjustment": "none_pointwise_intervals",
            "conditioned_on": "fixed_fitted_final_epoch_ensembles",
        },
        "common_rate_ranking": {"role": "exploratory_only_no_recipe_freeze", "rows": ranking,
                                "automatic_promotion": False, "m5_recipe_selected": False},
        "limitations": [
            "All results reuse the development-validation split and are development-selection evidence.",
            "Pointwise intervals are exploratory and do not adjust for multiple learning rates, targets or contrasts.",
            "Bootstrap intervals condition on the fitted models and do not include training-seed or hyperparameter-selection uncertainty.",
            "Per-seed best-validation checkpoints use the reported validation labels; their secondary scores are selection-optimistic.",
            "An interval overlapping zero does not establish equivalence or clinical acceptability.",
            "This exploration applies no original M4 advancement gate and does not automatically select an M5 recipe.",
        ],
    }
    return summary, arrays
