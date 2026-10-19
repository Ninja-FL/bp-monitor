"""Pure, paired 2-by-2 analysis of the M5 CLS-only readout study.

The caller verifies model/input provenance and recording identity. This module
never fits, loads checkpoints, reselects an ensemble epoch or writes artifacts.
Final epoch 32 is primary; per-seed best-validation selection is secondary.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

READOUTS = ("cls_plus_globals", "cls_only")
VARIANTS = ("matched_global_v1", "temporal_patch_v1")
SEEDS = (0, 1, 2)
PARTITIONS = ("train", "validation")
POLICIES = ("final", "best_validation_selected")
EPOCHS = 32
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20261012
TOLERANCE = 1.0e-9
METRICS = ("sbp_mae", "dbp_mae", "weighted_mae")
WEIGHTS = np.array([0.6, 0.4], dtype=np.float64)
PARAMETER_COUNTS = {"cls_plus_globals": 417218, "cls_only": 361794}
# A signed sum of cell MAEs, not the error of a signed sum of predictions.
CONTRASTS = {
    "readout_global": (("cls_only", VARIANTS[0], 1), ("cls_plus_globals", VARIANTS[0], -1)),
    "readout_temporal": (("cls_only", VARIANTS[1], 1), ("cls_plus_globals", VARIANTS[1], -1)),
    "tokens_cls_plus_globals": (("cls_plus_globals", VARIANTS[1], 1), ("cls_plus_globals", VARIANTS[0], -1)),
    "tokens_cls_only": (("cls_only", VARIANTS[1], 1), ("cls_only", VARIANTS[0], -1)),
    "interaction": (("cls_only", VARIANTS[1], 1), ("cls_plus_globals", VARIANTS[1], -1),
                    ("cls_only", VARIANTS[0], -1), ("cls_plus_globals", VARIANTS[0], 1)),
}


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
    """One-based incumbent; a later epoch must improve by more than 1e-9."""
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
    if len(values) != rows or not all(isinstance(value, str) and value for value in values):
        raise ValueError("subjects must contain one nonempty string per validation recording")
    distinct = sorted(set(values))
    lookup = {value: index for index, value in enumerate(distinct)}
    return np.array([lookup[value] for value in values], dtype=np.int64), len(distinct)


def _negative_favors(name: str) -> str:
    if name.startswith("readout_"):
        return "cls_only"
    if name.startswith("tokens_"):
        return "temporal_patch_v1"
    return "cls_only_effect_more_favorable_in_temporal_than_global"


def _metric_contrast(cells: Mapping, expression: Sequence) -> dict[str, float]:
    result = {metric: float(sum(coefficient * cells[(readout, variant)][metric]
                               for readout, variant, coefficient in expression)) for metric in METRICS}
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Metric contrast overflowed float64")
    return result


def _bootstrap(
    cell_errors: Mapping, expression: Sequence, subject_index: np.ndarray,
    subject_count: int, draws: np.ndarray,
) -> np.ndarray:
    # Interaction is formed directly from all four cells' record errors on each
    # shared draw. Subtracting independent confidence-interval endpoints would
    # discard covariance and does not estimate an interaction interval.
    with np.errstate(over="ignore", invalid="ignore"):
        record_delta = sum(coefficient * cell_errors[(readout, variant)]
                           for readout, variant, coefficient in expression)
        subject_sums = np.stack([
            np.bincount(subject_index, weights=record_delta[:, target], minlength=subject_count)
            for target in range(2)
        ], axis=1)
        counts = np.bincount(subject_index, minlength=subject_count)
        target_delta = subject_sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
        result = np.column_stack((target_delta, target_delta @ WEIGHTS))
    if not np.isfinite(result).all():
        raise ValueError("Bootstrap contrast overflowed float64")
    return np.asarray(result, dtype=np.float64)


def analyze(
    predictions: Mapping[str, Mapping[str, Mapping[int, Mapping[str, np.ndarray]]]],
    targets: Mapping[str, np.ndarray], subjects: Sequence[str],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Return JSON-safe evidence and relative-path-keyed float64 artifacts.

    ``predictions[readout][variant][seed][partition]`` has shape (32, N, 2)
    in SBP/DBP order and mmHg. ``targets`` contains original train/validation
    N-by-2 values, and subjects align with validation rows. The four cells have
    exactly three seeds each; both readouts use the same checkpoint policies.

    Each seed's best epoch minimizes validation weighted MAE with the fixed
    earliest-tie rule. Its selected prediction is applied to both partitions.
    Secondary ensembles mix these possibly different per-seed epochs. Neither
    a common ensemble epoch nor a checkpoint within bootstrap draws is selected.
    All ten policy/contrast pairs reuse the same 10,000 subject draws. Bootstrap
    arrays have columns SBP, DBP and weighted differences, in that order.
    """
    _keys(targets, PARTITIONS, "targets")
    truth = {}
    for partition in PARTITIONS:
        try:
            value = np.asarray(targets[partition])
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{partition} targets must be a finite array") from exc
        if value.ndim != 2 or value.shape[1] != 2 or value.shape[0] == 0:
            raise ValueError(f"{partition} targets must have nonempty shape (recordings, 2)")
        truth[partition] = _array(value, value.shape, f"targets/{partition}")
    subject_index, subject_count = _subjects(subjects, len(truth["validation"]))
    _keys(predictions, READOUTS, "predictions")
    arrays: dict[str, np.ndarray] = {}
    readouts: dict[str, Any] = {}
    policy_predictions = {policy: {} for policy in POLICIES}
    seed_policy_metrics = {policy: {seed: {} for seed in SEEDS} for policy in POLICIES}
    for readout in READOUTS:
        _keys(predictions[readout], VARIANTS, readout)
        variants = {}
        for variant in VARIANTS:
            by_seed = predictions[readout][variant]
            _keys(by_seed, SEEDS, f"{readout}/{variant}")
            if any(type(seed) is not int for seed in by_seed):
                raise ValueError("Seed keys must be exactly integers 0, 1 and 2")
            data, per_seed, best_epochs = {}, {}, {}
            for seed in SEEDS:
                _keys(by_seed[seed], PARTITIONS, f"{readout}/{variant}/seed{seed}")
                data[seed] = {
                    partition: _array(by_seed[seed][partition], (EPOCHS, len(truth[partition]), 2),
                                      f"{readout}/{variant}/seed{seed}/{partition}")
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
                seed_policy_metrics["final"][seed][(readout, variant)] = epochs[-1]["validation"]
                seed_policy_metrics["best_validation_selected"][seed][(readout, variant)] = epochs[best - 1]["validation"]
            ensemble, selected = {}, {}
            for partition in PARTITIONS:
                with np.errstate(over="ignore", invalid="ignore"):
                    ensemble[partition] = np.stack([data[seed][partition] for seed in SEEDS]).mean(axis=0, dtype=np.float64)
                    selected[partition] = np.stack([
                        data[seed][partition][best_epochs[str(seed)] - 1] for seed in SEEDS
                    ]).mean(axis=0, dtype=np.float64)
                if not np.isfinite(ensemble[partition]).all() or not np.isfinite(selected[partition]).all():
                    raise ValueError("Ensemble arithmetic overflowed float64")
                arrays[f"ensembles/{readout}/{variant}/{partition}.npy"] = ensemble[partition]
                arrays[f"ensembles/{readout}/{variant}/best_{partition}.npy"] = selected[partition]
            ensemble_epochs = [dict(epoch=index + 1, **{
                partition: _metrics(ensemble[partition][index], truth[partition]) for partition in PARTITIONS
            }) for index in range(EPOCHS)]
            variants[variant] = {
                "per_seed": per_seed,
                "ensemble": {
                    "epochs": ensemble_epochs,
                    "final": {partition: ensemble_epochs[-1][partition] for partition in PARTITIONS},
                    "best_validation_selected": {
                        "role": "secondary_validation_selected_not_primary", "epochs_by_seed": best_epochs,
                        **{partition: _metrics(selected[partition], truth[partition]) for partition in PARTITIONS},
                    },
                },
            }
            policy_predictions["final"][(readout, variant)] = ensemble["validation"][-1]
            policy_predictions["best_validation_selected"][(readout, variant)] = selected["validation"]
        readouts[readout] = {"active_trainable_parameters_per_model": PARAMETER_COUNTS[readout],
                            "provenance_role": "reused_verified_m4_extra_controls" if readout == "cls_plus_globals" else "new_m5_fits",
                            "variants": variants}

    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, subject_count, (BOOTSTRAP_DRAWS, subject_count))
    contrasts = {}
    for policy in POLICIES:
        cell_metrics = {cell: _metrics(prediction, truth["validation"])
                        for cell, prediction in policy_predictions[policy].items()}
        with np.errstate(over="ignore", invalid="ignore"):
            cell_errors = {cell: np.abs(prediction - truth["validation"])
                           for cell, prediction in policy_predictions[policy].items()}
        if not all(np.isfinite(value).all() for value in cell_errors.values()):
            raise ValueError("Cell error arithmetic overflowed float64")
        contrasts[policy] = {}
        for name, expression in CONTRASTS.items():
            delta = _bootstrap(cell_errors, expression, subject_index, subject_count, draws)
            interval = np.quantile(delta, [0.025, 0.975], axis=0, method="linear")
            path = f"bootstrap/{policy}/{name}.npy"
            arrays[path] = delta
            contrasts[policy][name] = {
                "difference": _metric_contrast(cell_metrics, expression),
                "per_seed": {str(seed): _metric_contrast(seed_policy_metrics[policy][seed], expression) for seed in SEEDS},
                "interval95": {metric: [float(value) for value in interval[:, index]] for index, metric in enumerate(METRICS)},
                "expression": [{"readout": readout, "variant": variant, "coefficient": coefficient}
                               for readout, variant, coefficient in expression],
                "negative_favors": _negative_favors(name), "bootstrap_array": path,
                "checkpoint_policy": policy,
                "role": "primary_fixed_final_epoch_32" if policy == "final" else "secondary_validation_selected",
                "multiplicity_adjustment": "none_pointwise_intervals",
                "formal_advancement_gate": None, "automatic_promotion": False,
            }
    summary = {
        "schema_version": 1, "kind": "att_fusion_m5_readout_analysis", "stage": "development_selection",
        "counts": {"train_recordings": len(truth["train"]), "validation_recordings": len(truth["validation"]),
                   "validation_subjects": subject_count, "readouts": 2, "variants": 2, "seeds_per_cell": 3,
                   "epochs_per_fit": EPOCHS, "models": 12, "new_fits": 6, "reused_control_fits": 6,
                   "contrast_definitions": 5, "checkpoint_policies": 2},
        "metric_definition": {
            "unit": "mmHg", "target_order": ["sbp", "dbp"], "weights": [0.6, 0.4],
            "postprocessing": "none", "endpoint": "raw_recording_weighted_mae",
            "inference": "deterministic_five_view_average_without_augmentation_or_dropout",
            "ensemble_arithmetic": "convert_seed_predictions_to_float64_then_mean_then_score",
            "seed_metric_average_is_not_ensemble_metric": True,
            "optimization_loss_is_not_training_evaluation": True,
        },
        "checkpoint_policy": {
            "primary": "fixed_final_epoch_32", "secondary": "per_seed_best_validation_weighted_mae",
            "selection_tolerance": TOLERANCE, "selection_rule": "improvement_greater_than_tolerance_otherwise_retain_earlier_epoch",
            "secondary_ensemble": "mean_predictions_of_each_seeds_independently_selected_epoch",
            "identical_policy_across_cells": True, "early_stopping": False,
            "ensemble_epoch_selected": False, "checkpoint_reselected_in_bootstrap": False,
        },
        "design": {
            "maximum_learning_rate": 0.002, "primary_comparison": "two_readouts_by_two_token_designs",
            "active_parameters": PARAMETER_COUNTS.copy(), "parameter_reduction_cls_only": 55424,
            "equal_capacity_claim": False,
            "interaction": "(cls_only_temporal-minus-bypass_temporal)-(cls_only_global-minus-bypass_global)",
            "interaction_equivalent": "temporal-minus-global_under_cls_only_minus_temporal-minus-global_under_bypass",
        },
        "readouts": readouts, "contrasts": contrasts,
        "bootstrap": {
            "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "rng": "numpy_default_rng",
            "unit": "subject", "subject_order": "sorted_distinct_subject_ids", "subjects_per_draw": subject_count,
            "replacement": True, "weighting": "recordings_with_sampled_subject_multiplicity",
            "same_draws_for_all_cells_contrasts_metrics_and_policies": True, "array_columns": list(METRICS),
            "interval_method": "percentile_2.5_97.5_linear", "multiplicity_adjustment": "none_pointwise_intervals",
            "interaction_construction": "signed_sum_of_four_cells_record_absolute_errors_before_subject_resampling",
            "conditioned_on": "fixed_fitted_models_and_checkpoint_selections",
        },
        "selection": {"formal_advancement_gate": None, "automatic_promotion": False, "recipe_selected": False},
        "limitations": [
            "Development-selection evidence on the reused validation split; maximum LR 0.002 was chosen after the earlier exploration on this split.",
            "Intervals are exploratory and pointwise; they do not adjust for multiple targets, contrasts or checkpoint policies.",
            "Bootstrap conditions on the fitted models and checkpoint selections; it excludes training-seed, learning-rate-selection and checkpoint-selection uncertainty.",
            "Secondary best-validation checkpoints use the reported labels, can differ in epoch across seeds/cells, and produce selection-optimistic scores.",
            "Intervals crossing zero do not establish equivalence, CLS sufficiency, noninferiority or clinical acceptability.",
            "Removing the bypass changes active parameter count; this is the implemented readout intervention, not an equal-capacity test.",
            "Prediction accuracy and interaction estimates do not establish a physiological mechanism or prove attention has learned temporal signal relations.",
            "The original M4 advancement gate is not applied and no method is automatically promoted or refitted.",
        ],
    }
    return summary, arrays
