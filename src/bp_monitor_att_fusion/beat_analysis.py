"""Pure, frozen BS4 individual-beat comparison; no fitting or file access.

All metric arithmetic uses original mmHg targets and float64 predictions.
The caller owns recording identity and source/checksum verification.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import numpy as np

VARIANTS = ("average_waveform", "mean_beat_embeddings", "unordered_beat_attention", "timed_beat_attention")
SEEDS = (0, 1, 2)
PARTITIONS = ("train", "validation")
POLICIES = ("final", "best_validation_selected")
METRICS = ("sbp_mae", "dbp_mae", "weighted_mae")
EPOCHS, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 32, 10000, 20261012
TOLERANCE = 1e-9
WEIGHTS = np.array([.6, .4], dtype=np.float64)
PARAMETER_COUNTS = dict(zip(VARIANTS, (495554, 495554, 529026, 529026)))
CONTRASTS = {
    "retention_B_minus_A": (VARIANTS[1], VARIANTS[0]),
    "timing_D_minus_C": (VARIANTS[3], VARIANTS[2]),
    "attention_C_minus_B": (VARIANTS[2], VARIANTS[1]),
    "full_D_minus_A": (VARIANTS[3], VARIANTS[0]),
}
PRIMARY_CONTRASTS = ("retention_B_minus_A", "timing_D_minus_C")


def _keys(value, expected, name):
    if not isinstance(value, Mapping) or set(value) != set(expected):
        raise ValueError(f"{name} must contain exactly {tuple(expected)}")


def _array(value, shape, name):
    try:
        array = np.asarray(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be a finite floating-point array") from exc
    if array.shape != shape or not np.issubdtype(array.dtype, np.floating):
        raise ValueError(f"{name} must be floating-point with shape {shape}")
    with np.errstate(over="ignore", invalid="ignore"):
        array = array.astype(np.float64, copy=True)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite in float64")
    return array


def metrics(prediction, target):
    with np.errstate(over="ignore", invalid="ignore"):
        mae = np.abs(prediction - target).mean(axis=0, dtype=np.float64)
        result = dict(zip(METRICS, (float(mae[0]), float(mae[1]), float(mae @ WEIGHTS))))
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Metric arithmetic overflowed float64")
    return result


def best_epoch(epochs):
    """One-based earliest incumbent, requiring improvement strictly > 1e-9."""
    best = 0
    for index in range(1, len(epochs)):
        if epochs[best]["weighted_mae"] - epochs[index]["weighted_mae"] > TOLERANCE:
            best = index
    return best + 1


def classify(difference, interval, seed_differences):
    """The prespecified advancement rule, only used for primary final contrasts."""
    improved = sum(value["weighted_mae"] < -TOLERANCE for value in seed_differences.values())
    neither_target_worse = all(difference[key] <= TOLERANCE for key in METRICS[:2])
    low, high = interval["weighted_mae"]
    if high < -TOLERANCE and improved >= 2 and neither_target_worse:
        outcome = "promising"
    elif low > TOLERANCE:
        outcome = "negative"
    else:
        outcome = "inconclusive"
    return {"outcome": outcome, "improving_seeds": int(improved),
            "neither_ensemble_target_worsens": bool(neither_target_worse),
            "tolerance": TOLERANCE, "automatic_promotion": False}


def _subject_indices(subjects: Sequence[str], rows):
    if isinstance(subjects, (str, bytes)):
        raise ValueError("subjects must be a recording-aligned string sequence")
    try:
        values = tuple(subjects)
    except TypeError as exc:
        raise ValueError("subjects must be a sequence") from exc
    if len(values) != rows or not all(isinstance(value, str) and value for value in values):
        raise ValueError("subjects must contain one nonempty string per validation recording")
    distinct = sorted(set(values))
    lookup = {value: index for index, value in enumerate(distinct)}
    return np.asarray([lookup[value] for value in values], dtype=np.int64), len(distinct)


def analyze(predictions, targets, subjects):
    """Return JSON-safe metrics and relative-path-keyed float64 arrays.

    predictions[variant][seed][partition]: (32, recordings, 2) mmHg, SBP/DBP.
    targets: original train/validation targets; subjects: validation row IDs.
    Final epoch 32 is primary. Best validation is chosen independently per
    seed and applied to both partitions; no ensemble epoch is selected.
    """
    _keys(targets, PARTITIONS, "targets")
    truth = {}
    for partition in PARTITIONS:
        value = np.asarray(targets[partition])
        if value.ndim != 2 or value.shape[1] != 2 or value.shape[0] == 0:
            raise ValueError("Targets require nonempty (recordings, 2) arrays")
        truth[partition] = _array(value, value.shape, f"targets/{partition}")
    subject_index, subject_count = _subject_indices(subjects, len(truth["validation"]))
    _keys(predictions, VARIANTS, "predictions")
    variants, arrays = {}, {}
    policy_predictions = {policy: {} for policy in POLICIES}
    seed_metrics = {policy: {seed: {} for seed in SEEDS} for policy in POLICIES}
    for variant in VARIANTS:
        by_seed = predictions[variant]
        _keys(by_seed, SEEDS, variant)
        if any(type(seed) is not int for seed in by_seed):
            raise ValueError("Seeds must be exactly integer 0, 1 and 2")
        data, per_seed, best_epochs = {}, {}, {}
        for seed in SEEDS:
            _keys(by_seed[seed], PARTITIONS, f"{variant}/seed{seed}")
            data[seed] = {part: _array(by_seed[seed][part], (EPOCHS, len(truth[part]), 2),
                                     f"{variant}/seed{seed}/{part}") for part in PARTITIONS}
            epochs = [{"epoch": epoch+1, **{part: metrics(data[seed][part][epoch], truth[part])
                       for part in PARTITIONS}} for epoch in range(EPOCHS)]
            best = best_epoch([row["validation"] for row in epochs])
            best_epochs[str(seed)] = best
            per_seed[str(seed)] = {"epochs": epochs, "best_validation_epoch": best,
                "final": {part: epochs[-1][part] for part in PARTITIONS},
                "best_validation": {part: epochs[best-1][part] for part in PARTITIONS}}
            for part in PARTITIONS:
                arrays[f"predictions/{variant}/seed{seed}/{part}.npy"] = data[seed][part]
            seed_metrics["final"][seed][variant] = epochs[-1]["validation"]
            seed_metrics["best_validation_selected"][seed][variant] = epochs[best-1]["validation"]
        ensemble, selected = {}, {}
        for part in PARTITIONS:
            with np.errstate(over="ignore", invalid="ignore"):
                ensemble[part] = np.stack([data[seed][part] for seed in SEEDS]).mean(axis=0, dtype=np.float64)
                selected[part] = np.stack([data[seed][part][best_epochs[str(seed)]-1]
                                          for seed in SEEDS]).mean(axis=0, dtype=np.float64)
            if not np.isfinite(ensemble[part]).all() or not np.isfinite(selected[part]).all():
                raise ValueError("Ensemble arithmetic overflowed float64")
            arrays[f"ensembles/{variant}/{part}.npy"] = ensemble[part]
            arrays[f"ensembles/{variant}/best_{part}.npy"] = selected[part]
        epochs = [{"epoch": epoch+1, **{part: metrics(ensemble[part][epoch], truth[part])
                   for part in PARTITIONS}} for epoch in range(EPOCHS)]
        variants[variant] = {"active_trainable_parameters": PARAMETER_COUNTS[variant],
            "per_seed": per_seed, "ensemble": {"epochs": epochs,
            "final": {part: epochs[-1][part] for part in PARTITIONS},
            "best_validation_selected": {"epochs_by_seed": best_epochs,
                **{part: metrics(selected[part], truth[part]) for part in PARTITIONS}}}}
        policy_predictions["final"][variant] = ensemble["validation"][-1]
        policy_predictions["best_validation_selected"][variant] = selected["validation"]

    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, subject_count, (BOOTSTRAP_DRAWS, subject_count))
    counts = np.bincount(subject_index, minlength=subject_count)
    denominators = counts[draws].sum(axis=1)[:, None]
    contrasts = {}
    for policy in POLICIES:
        cell_metrics = {name: metrics(prediction, truth["validation"])
                        for name, prediction in policy_predictions[policy].items()}
        contrasts[policy] = {}
        for name, (first, second) in CONTRASTS.items():
            with np.errstate(over="ignore", invalid="ignore"):
                delta = (np.abs(policy_predictions[policy][first] - truth["validation"])
                         - np.abs(policy_predictions[policy][second] - truth["validation"]))
                sums = np.stack([np.bincount(subject_index, weights=delta[:, i], minlength=subject_count)
                                 for i in range(2)], axis=1)
                sampled = sums[draws].sum(axis=1) / denominators
                boot = np.column_stack((sampled, sampled @ WEIGHTS))
            if not np.isfinite(boot).all():
                raise ValueError("Bootstrap arithmetic overflowed float64")
            interval = np.quantile(boot, [.025, .975], axis=0, method="linear")
            path = f"bootstrap/{policy}/{name}.npy"
            arrays[path] = boot
            difference = {key: cell_metrics[first][key] - cell_metrics[second][key] for key in METRICS}
            per_seed = {str(seed): {key: seed_metrics[policy][seed][first][key] - seed_metrics[policy][seed][second][key]
                                   for key in METRICS} for seed in SEEDS}
            intervals = {key: [float(v) for v in interval[:, i]] for i, key in enumerate(METRICS)}
            primary = policy == "final" and name in PRIMARY_CONTRASTS
            contrasts[policy][name] = {"first": first, "second": second, "negative_favors": first,
                "difference": difference, "per_seed": per_seed, "interval95": intervals,
                "bootstrap_array": path, "checkpoint_policy": policy,
                "role": "primary" if primary else "secondary_descriptive",
                "classification": classify(difference, intervals, per_seed) if primary else None,
                "automatic_promotion": False}
    summary = {"schema_version": 1, "kind": "att_fusion_bs4_beat_analysis", "stage": "development_selection",
        "counts": {"train_recordings": len(truth["train"]), "validation_recordings": len(truth["validation"]),
            "validation_subjects": subject_count, "variants": 4, "seeds_per_variant": 3,
            "epochs_per_fit": EPOCHS, "models": 12, "contrast_definitions": 4, "checkpoint_policies": 2},
        "metric_definition": {"unit": "mmHg", "target_order": ["sbp", "dbp"], "weights": [.6, .4],
            "postprocessing": "none", "endpoint": "raw_recording_weighted_mae",
            "inference": "five_context_views_with_identical_deterministic_beat_sequence",
            "ensemble_arithmetic": "convert_seed_predictions_to_float64_then_mean_then_score",
            "optimization_loss_is_not_clean_training_evaluation": True},
        "checkpoint_policy": {"primary": "fixed_final_epoch_32", "secondary": "per_seed_best_validation_weighted_mae",
            "selection_tolerance": TOLERANCE, "early_stopping": False, "ensemble_epoch_selected": False,
            "checkpoint_reselected_in_bootstrap": False},
        "design": {"maximum_learning_rate": .002, "primary_contrasts": list(PRIMARY_CONTRASTS),
            "active_parameters": PARAMETER_COUNTS, "equal_capacity_claim": False, "joint_training": True},
        "variants": variants, "contrasts": contrasts,
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "rng": "numpy_default_rng",
            "unit": "subject", "subject_order": "sorted_distinct_subject_ids", "subjects_per_draw": subject_count,
            "replacement": True, "weighting": "recordings_with_sampled_subject_multiplicity",
            "same_draws_for_all_contrasts_targets_and_policies": True, "array_columns": list(METRICS),
            "interval_method": "percentile_2.5_97.5_linear", "multiplicity_adjustment": "none_pointwise_intervals",
            "conditioned_on": "fixed_fitted_models_and_checkpoint_selections"},
        "selection": {"formal_advancement_gate": "separate_primary_final_contrasts_only", "automatic_promotion": False,
            "best_cannot_replace_primary": True, "recipe_selected": False},
        "limitations": [
            "Exploratory development-selection results on a repeatedly used validation split; LR 0.002 follows earlier exploration.",
            "Pointwise intervals do not adjust for multiple contrasts, targets or checkpoint policies.",
            "Bootstrap conditions on fitted models and fixed checkpoint selections; seed and selection uncertainty are excluded.",
            "Best-validation results use the reporting labels for checkpoint selection and can be optimistic.",
            "An interval crossing zero does not establish equivalence or noninferiority.",
            "Attention changes parameter count; prediction errors cannot establish a physiological mechanism.",
            "No result automatically starts hybrid integration, final refitting or test prediction."]}
    return summary, arrays


def coverage_metrics(arrays, targets, beat_counts):
    """Descriptive all-recording subgroup metrics; never drop or select a cohort."""
    result = {}
    for part in PARTITIONS:
        count = np.asarray(beat_counts[part])
        if count.shape != (len(targets[part]),) or not np.issubdtype(count.dtype, np.integer) or (count < 0).any():
            raise ValueError("Beat counts require one nonnegative integer per recording")
        masks = {"full_32_or_more": count >= 32, "short_1_to_31": (count > 0) & (count < 32), "unavailable_0": count == 0}
        result[part] = {}
        for name, mask in masks.items():
            cells = {}
            for variant in VARIANTS:
                cells[variant] = {}
                for policy in POLICIES:
                    key = f"ensembles/{variant}/{'best_' if policy != 'final' else ''}{part}.npy"
                    prediction = arrays[key] if policy != "final" else arrays[key][-1]
                    cells[variant][policy] = metrics(prediction[mask], np.asarray(targets[part])[mask]) if mask.any() else None
            result[part][name] = {"recordings": int(mask.sum()), "variants": cells}
    return result
