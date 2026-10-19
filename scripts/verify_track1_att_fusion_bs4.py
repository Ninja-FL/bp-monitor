#!/usr/bin/env python3
"""Independent BS4 artifact, statistics and saved-model acceptance; never fit.

The frozen BS3 loader and inference implementation are used only for input and
model replay. Metrics, selection, grouped bootstrap and advancement decisions
below are independently implemented without importing the analysis module.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from bp_monitor_att_fusion.runtime import atomic_json, hash_file, hash_json, output_lock, read_json

VARIANTS = ("average_waveform", "mean_beat_embeddings", "unordered_beat_attention", "timed_beat_attention")
SEEDS = (0, 1, 2)
METRICS = ("sbp_mae", "dbp_mae", "weighted_mae")
CONTRASTS = {"retention_B_minus_A": (1, 0), "timing_D_minus_C": (3, 2),
             "attention_C_minus_B": (2, 1), "full_D_minus_A": (3, 0)}
POLICIES = ("final", "best_validation_selected")
TOLERANCE = 1e-9


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metric_values(prediction, target):
    prediction, target = np.asarray(prediction, np.float64), np.asarray(target, np.float64)
    require(prediction.ndim == 2 and prediction.shape[1] == 2 and prediction.shape == target.shape
            and len(target) and np.isfinite(prediction).all() and np.isfinite(target).all(),
            "Invalid finite prediction/target pairs")
    errors = np.abs(prediction - target).sum(axis=0) / len(target)
    return {"sbp_mae": float(errors[0]), "dbp_mae": float(errors[1]),
            "weighted_mae": float(.6 * errors[0] + .4 * errors[1])}


def earliest_best(scores):
    values = np.asarray(scores, np.float64)
    require(values.ndim == 1 and len(values) and np.isfinite(values).all(), "Invalid selection scores")
    index, best = 0, float(values[0])
    for candidate, value in enumerate(values[1:], start=1):
        if best - float(value) > TOLERANCE:
            index, best = candidate, float(value)
    return index + 1


def close_values(actual, expected, location="value"):
    """Comparison tolerance covers independent float64 reduction order only."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict), f"Expected mapping: {location}")
        for key, value in expected.items():
            require(key in actual, f"Missing {location}.{key}")
            close_values(actual[key], value, location + "." + key)
    elif isinstance(expected, (list, tuple)):
        require(isinstance(actual, (list, tuple)) and len(actual) == len(expected), f"Shape differs: {location}")
        for i, (left, right) in enumerate(zip(actual, expected)):
            close_values(left, right, f"{location}[{i}]")
    elif isinstance(expected, float):
        require(isinstance(actual, (float, int)) and not isinstance(actual, bool)
                and math.isfinite(actual) and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12),
                f"Numerical value differs: {location}")
    else:
        require(type(actual) is type(expected) and actual == expected, f"Value differs: {location}")


def bootstrap_difference(left, right, target, subjects, *, draws=10000, seed=20261012):
    """Resample whole subjects and retain every recording with multiplicity."""
    left, right, target = (np.asarray(value, np.float64) for value in (left, right, target))
    require(left.shape == right.shape == target.shape and target.ndim == 2 and target.shape[1] == 2
            and len(target) == len(subjects) and len(target) > 0
            and all(np.isfinite(value).all() for value in (left, right, target)), "Invalid bootstrap inputs")
    subjects = np.asarray(subjects, str)
    ordered = sorted(set(subjects.tolist()))
    groups = [np.flatnonzero(subjects == subject) for subject in ordered]
    error_difference = np.abs(left - target) - np.abs(right - target)
    sums = np.stack([error_difference[indices].sum(axis=0) for indices in groups])
    counts = np.asarray([len(indices) for indices in groups], np.int64)
    # Reinitialize to the declared seed for each contrast: all contrasts share draws.
    sampled = np.random.default_rng(seed).integers(0, len(groups), size=(draws, len(groups)))
    difference = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)[:, None]
    distribution = np.column_stack((difference, .6 * difference[:, 0] + .4 * difference[:, 1]))
    intervals = np.percentile(distribution, [2.5, 97.5], axis=0, method="linear")
    return distribution, {key: [float(intervals[0, i]), float(intervals[1, i])]
                          for i, key in enumerate(METRICS)}


def classification(difference, per_seed, interval95):
    low, high = interval95["weighted_mae"]
    improves = sum(value["weighted_mae"] < -TOLERANCE for value in per_seed.values())
    if (high < -TOLERANCE and improves >= 2
            and difference["sbp_mae"] <= TOLERANCE and difference["dbp_mae"] <= TOLERANCE):
        return "promising"
    if low > TOLERANCE:
        return "negative"
    return "inconclusive"


def _difference(left, right):
    return {key: left[key] - right[key] for key in METRICS}


def recompute(predictions, targets, subjects):
    """Independent epoch, ensemble, contrast and bootstrap results."""
    result = {"variants": {}, "contrasts": {policy: {} for policy in POLICIES}}
    arrays, selected = {}, {}
    for variant in VARIANTS:
        seed_results, selected[variant] = {}, {}
        for seed in SEEDS:
            data = predictions[variant][seed]
            epochs = [{name: metric_values(data[name][epoch], targets[name]) for name in ("train", "validation")}
                      for epoch in range(32)]
            best = earliest_best([value["validation"]["weighted_mae"] for value in epochs])
            seed_results[str(seed)] = {"epochs": epochs, "best_validation_epoch": best,
                                      "final": epochs[-1], "best_validation": epochs[best - 1]}
            selected[variant][seed] = best
            for name in ("train", "validation"):
                arrays[f"predictions/{variant}/seed{seed}/{name}.npy"] = data[name].astype(np.float64)
        ensemble_epochs = {}
        ensemble_best = {}
        for name in ("train", "validation"):
            ensemble_epochs[name] = np.mean(np.stack([predictions[variant][seed][name].astype(np.float64)
                                                      for seed in SEEDS]), axis=0)
            ensemble_best[name] = np.mean(np.stack([predictions[variant][seed][name][selected[variant][seed] - 1].astype(np.float64)
                                                    for seed in SEEDS]), axis=0)
            arrays[f"ensembles/{variant}/{name}.npy"] = ensemble_epochs[name]
            arrays[f"ensembles/{variant}/best_{name}.npy"] = ensemble_best[name]
        epoch_scores = [{name: metric_values(ensemble_epochs[name][epoch], targets[name])
                         for name in ("train", "validation")} for epoch in range(32)]
        result["variants"][variant] = {"per_seed": seed_results,
            "ensemble": {"epochs": epoch_scores, "final": epoch_scores[-1],
                         "best_validation_selected": {name: metric_values(ensemble_best[name], targets[name])
                                                       for name in ("train", "validation")}}}
    for policy in POLICIES:
        for contrast, (left_index, right_index) in CONTRASTS.items():
            left, right = VARIANTS[left_index], VARIANTS[right_index]
            policy_key = "final" if policy == "final" else "best_validation"
            difference = _difference(result["variants"][left]["ensemble"][policy]["validation"],
                                     result["variants"][right]["ensemble"][policy]["validation"])
            seed_differences = {str(seed): _difference(result["variants"][left]["per_seed"][str(seed)][policy_key]["validation"],
                                                     result["variants"][right]["per_seed"][str(seed)][policy_key]["validation"])
                                for seed in SEEDS}
            suffix = "validation.npy" if policy == "final" else "best_validation.npy"
            left_pred, right_pred = (arrays[f"ensembles/{variant}/{suffix}"] for variant in (left, right))
            if policy == "final":
                left_pred, right_pred = left_pred[-1], right_pred[-1]
            distribution, interval = bootstrap_difference(left_pred, right_pred, targets["validation"], subjects)
            arrays[f"bootstrap/{policy}/{contrast}.npy"] = distribution
            entry = {"difference": difference, "per_seed": seed_differences, "interval95": interval}
            if policy == "final" and contrast in ("retention_B_minus_A", "timing_D_minus_C"):
                entry["classification"] = {"outcome": classification(difference, seed_differences, interval),
                    "improving_seeds": sum(value["weighted_mae"] < -TOLERANCE for value in seed_differences.values()),
                    "neither_ensemble_target_worsens": all(difference[key] <= TOLERANCE for key in METRICS[:2]),
                    "tolerance": TOLERANCE, "automatic_promotion": False}
            else:
                entry["classification"] = None
            result["contrasts"][policy][contrast] = entry
    return result, arrays


def checked_file(root, relative, digest):
    root, candidate = Path(root).resolve(), Path(root) / relative
    require(not candidate.is_symlink() and candidate.resolve().is_relative_to(root), "Artifact escapes its root")
    require(candidate.is_file() and hash_file(candidate) == digest, f"Artifact checksum differs: {relative}")
    return candidate


def verify_files(root, mapping, *, exclusions=(), exact=True):
    require(isinstance(mapping, dict) and bool(mapping), "Empty artifact inventory")
    for relative, digest in mapping.items():
        checked_file(root, relative, digest)
    if exact:
        actual = {str(path.relative_to(root)) for path in Path(root).rglob("*") if path.is_file()
                  and str(path.relative_to(root)) not in exclusions}
        require(actual == set(mapping), "Artifact file inventory differs")


def sealed(path):
    value = read_json(path)
    field = "manifest_sha256" if "manifest_sha256" in value else "sha256"
    require(value.get(field) == hash_json({key: item for key, item in value.items() if key != field}),
            f"JSON seal differs: {path}")
    return value


def preservation(before_path):
    before = read_json(before_path)
    for relative, digest in before["files"].items():
        checked_file(ROOT, relative, digest)
    paths = [entry for entry in sys.path if Path(entry).resolve() != ROOT / "src"]
    packages = {distribution.metadata["Name"]: distribution.version
                for distribution in importlib.metadata.distributions(path=paths)}
    require(packages == before["packages"], "Installed package versions changed")
    return {"snapshot_sha256": hash_file(before_path), "protected_files": len(before["files"]),
            "installed_distributions": len(packages), "all_unchanged": True}


def verify_schedule(steps):
    require(len(steps) == 1472, "Wrong optimizer update count")
    for index, step in enumerate(steps):
        epoch = index // 46 + 1
        require(step["step"] == index + 1 and step["epoch"] == epoch
                and step["rows"] == (16 if index % 46 == 45 else 64), "Step population or order differs")
        for position, name in ((index, "learning_rate_used"), (index + 1, "learning_rate_next")):
            turning = .15 * 1472 - 1.
            if position <= turning:
                fraction, start, end = position / turning, .002 / 25, .002
                beta_start, beta_end = .95, .85
            else:
                fraction = (position - turning) / (1471 - turning)
                start, end, beta_start, beta_end = .002, .002 / 25 / 10000, .85, .95
            coefficient = (math.cos(math.pi * fraction) + 1) / 2
            require(math.isclose(step[name], end + (start - end) * coefficient, rel_tol=1e-13, abs_tol=1e-15),
                    f"Scheduler differs at step {index + 1}")
            if name == "learning_rate_used":
                require(math.isclose(step["beta1_used"], beta_end + (beta_start - beta_end) * coefficient,
                                     rel_tol=1e-13, abs_tol=1e-15), "Momentum schedule differs")
        require(step["all_gradients_finite"] is True and all(np.isfinite(value) and value >= 0
                for value in step["gradients"].values()), "Invalid gradients")
        require(math.isclose(step["augmented_training_weighted_mae_mmhg"],
                             step["weighted_loss_standardized"] * 12., rel_tol=1e-13, abs_tol=1e-15),
                "Training loss target scale differs")


def _source_map(mapping):
    require(isinstance(mapping, dict) and mapping, "Missing source identity")
    for relative, digest in mapping.items():
        checked_file(ROOT, relative, digest)


def reconstruct_training_features(feature_csv, training_ids, columns):
    """Independently reconstruct the upstream load-time demographic fields.

    The persisted CSV contains raw metadata; male/BMI/medication numbers are
    derived by t1_common.load_data before normalization. Match that loader's
    default CSV number parser (original target replay remains separate).
    """
    import pandas as pd
    frame = pd.read_csv(feature_csv, dtype={"ID": str, "pid": str, "med_type": str})
    raw_metadata = {"ID", "pid", "age", "sex", "height", "weight", "med_his", "med_today", "med_type", "round"}
    require(raw_metadata.issubset(frame.columns) and frame["ID"].is_unique,
            "Raw upstream metadata or recording identity differs")
    require(len(set(training_ids)) == len(training_ids) and set(training_ids).issubset(set(frame["ID"])),
            "Training normalization IDs are missing or duplicated")
    frame = frame.set_index("ID").loc[list(training_ids)].copy()
    derived = {
        "male": np.asarray([int(str(value).startswith("m")) for value in frame["sex"]]),
        "bmi": frame["weight"] / (frame["height"] / 100) ** 2,
        "med_his_yes": np.asarray([int(str(value).startswith("y")) for value in frame["med_his"]]),
        "med_today_yes": np.asarray([int(str(value).startswith("y")) for value in frame["med_today"]]),
        "med_type_num": pd.to_numeric(frame["med_type"], errors="coerce"),
    }
    require(not set(derived) & set(frame.columns), "Cache unexpectedly contains load-time demographic fields")
    for name, values in derived.items():
        frame[name] = values
    for name in columns:
        if name not in frame:
            # The upstream loader fills absent signal-feature columns with NaN.
            # All raw metadata and derived demographic fields were checked above.
            frame[name] = np.nan
    return frame


def check_training_normalization(feature_csv, training_ids, state):
    columns = list(dict.fromkeys(name for branch in ("tab", "acc") for name in state["stats"][branch]["columns"]))
    frame = reconstruct_training_features(feature_csv, training_ids, columns)
    for branch in ("tab", "acc"):
        entry = state["stats"][branch]
        features = frame[entry["columns"]].to_numpy(dtype=np.float64)
        means, scales = [], []
        for column in features.T:
            observed = column[np.isfinite(column)]
            means.append(float(observed.mean()) if len(observed) else None)
            scales.append(float(observed.std(ddof=1) + 1e-6) if len(observed) > 1 else None)
        close_values(entry["mean"], means, f"training_normalization.{branch}.mean")
        close_values(entry["std_plus_epsilon"], scales, f"training_normalization.{branch}.scale")


def check_inputs(study, context):
    with np.load(study / "inputs.npz", allow_pickle=False) as saved:
        values = {key: saved[key].copy() for key in saved.files}
    expected_keys = {part + "_" + key for part in ("train", "validation")
                     for key in ("targets", "ids", "subjects", "beat_counts")}
    require(set(values) == expected_keys, "Unexpected saved input or test population")
    targets = {}
    for name, rows, subjects in (("train", 2896, 720), ("validation", 724, 180)):
        part = context["partitions"][name]
        require(len(part.ids) == rows and len(set(part.subjects)) == subjects, "Frozen population differs")
        targets[name] = values[name + "_targets"]
        require(targets[name].dtype == np.float64 and np.array_equal(targets[name], context["targets_by_partition"][name]),
                "Original target alignment differs")
        require(np.array_equal(values[name + "_ids"], part.ids)
                and np.array_equal(values[name + "_subjects"], part.subjects), "Frozen row order differs")
        require(values[name + "_beat_counts"].dtype == np.int64 and np.array_equal(
            values[name + "_beat_counts"], [len(value) for value in part.waveforms]), "Beat coverage differs")
    require(not set(values["train_ids"]) & set(values["validation_ids"])
            and not set(values["train_subjects"]) & set(values["validation_subjects"]), "Partition overlap")
    state = context["preprocessing"]
    require(state["training_rows"] == 2896 and state["training_subjects"] == 720
            and state["training_ids_sha256"] == hash_json(list(context["partitions"]["train"].ids)),
            "Preprocessing training population differs")
    center = np.asarray(targets["train"].mean(axis=0), np.float32)
    require(state["bp_scale"] == 12.0 and np.array_equal(center, np.asarray(state["bp_center"], np.float32)),
            "Training-only target transform differs")
    # The accepted BS2 state is additionally source- and manifest-bound by the
    # exact loader replay. Check its tabular means/scales against training rows.
    check_training_normalization(context["paths"]["parent_cache"] / "features.csv",
                                 list(context["partitions"]["train"].ids), state)
    return values, targets


def check_fit(path, entry, context, study_identity, canonical, targets):
    from bp_monitor_att_fusion import beat_engine
    manifest = sealed(path / "manifest.json")
    require(hash_file(path / "manifest.json") == entry["manifest_sha256"], "Fit manifest binding differs")
    beat_engine.verify_run(path)
    started = sealed(path / "started.json")
    require(started["optimizer"] == {"name": "AdamW", "weight_decay": .05, "betas": [.9, .999], "eps": 1e-8,
            "amsgrad": False, "gradient_clip_norm": 1.0}, "Optimizer settings differ")
    require(started["scheduler"] == {"name": "OneCycleLR", "max_lr": .002, "total_steps": 1472,
            "pct_start": .15, "anneal_strategy": "cos", "cycle_momentum": True, "base_momentum": .85,
            "max_momentum": .95, "div_factor": 25., "final_div_factor": 10000., "three_phase": False},
            "Scheduler settings differ")
    require(started["batch_size"] == 64 and started["canonical_batch_hashes_sha256"] == hash_json(canonical)
            and manifest["identity_sha256"] == started["sha256"]
            and manifest["readout"] == "cls_plus_five_context_summaries", "Started fit recipe differs")
    variant, seed = entry["variant"], entry["seed"]
    external = {"context": context["identity"], "variant": variant, "seed": seed, "mode": "development",
        "train_ids": list(context["partitions"]["train"].ids),
        "validation_ids": list(context["partitions"]["validation"].ids),
        "canonical_batch_hashes_sha256": hash_json(canonical), "study_identity_sha256": hash_json(study_identity)}
    require(manifest["external_identity"] == manifest["identity"] == external
            and manifest["external_identity_sha256"] == hash_json(external), "Fit provenance differs")
    require(manifest["variant"] == variant and manifest["seed"] == seed and manifest["epochs"] == 32
            and manifest["max_lr"] == .002 and manifest["completed_steps"] == manifest["scheduled_steps"] == 1472
            and manifest["qa_training_only"] is False and manifest["qa_monitoring_disabled"] is False
            and manifest["canonical_sampled_inputs_exact"] is True
            and manifest["monitoring_preserved_model_and_rng"] is True, "Frozen fit policy differs")
    require(manifest["backend"] == context["backend"] and manifest["target_state"] == context["preprocessing"],
            "Fit backend or preprocessing differs")
    require(manifest["parameter_count"] == (495554 if variant in VARIANTS[:2] else 529026), "Parameter count differs")
    require(manifest["best_selection"] == {"metric": "per_fit_validation_weighted_mae", "tolerance": 1e-9,
            "tie": "earliest_epoch", "early_stopping": False}, "Checkpoint selection policy differs")
    models = {"best.pt", "final.pt", "latest.pt"}
    pt_files = {item.name for item in path.glob("*.pt")}
    require(models <= pt_files and all(name in models or re.fullmatch(r"mismatch_attempt[1-9][0-9]*_step[1-9][0-9]*\.pt", name)
                                      for name in pt_files), "Checkpoint storage policy differs")
    for name in ("train", "validation"):
        part = context["partitions"][name]
        record = manifest["partitions"][name]
        require(record["ids"] == list(part.ids) and record["subjects"] == list(part.subjects)
                and record["targets_sha256"] == hashlib.sha256(targets[name].tobytes()).hexdigest()
                and record["inputs_sha256"] == beat_engine.partition_sha256(part), "Fit partition identity differs")
    history = read_json(path / "history.json")
    require(history["sampled_data_sha256"] == canonical
            and [step["sampled_data_sha256"] for step in history["steps"]] == canonical, "Canonical batches differ")
    verify_schedule(history["steps"])
    require(len(history["epochs"]) == 32 and history["initialization"] == manifest["initialization"],
            "Epoch count or initialization record differs")
    with np.load(path / "predictions.npz", allow_pickle=False) as archive:
        require(set(archive.files) == {"train", "validation"}, "Unexpected prediction population")
        predictions = {name: archive[name].copy() for name in archive.files}
    best_score, best_epoch = float("inf"), None
    for epoch, record in enumerate(history["epochs"], start=1):
        require(record["epoch"] == epoch and record["rows_seen"] == 2896 and record["optimizer_steps"] == 46
                and record["complete_epoch"] is True and record["monitoring_performed"] is True
                and record["monitoring_preserved_model_and_rng"] is True, "Epoch or monitoring policy differs")
        for name in ("train", "validation"):
            require(predictions[name].dtype == np.float32
                    and predictions[name].shape == (32, len(targets[name]), 2)
                    and np.isfinite(predictions[name]).all(), "Saved prediction shape or precision differs")
            close_values(record[name], metric_values(predictions[name][epoch - 1], targets[name]), f"epoch{epoch}.{name}")
        score = metric_values(predictions["validation"][epoch - 1], targets["validation"])["weighted_mae"]
        improved = best_score - score > TOLERANCE
        if improved:
            best_score, best_epoch = score, epoch
        require(record["best_epoch_so_far"] == best_epoch and record["best_validation_so_far"] == improved,
                "Earliest best-validation history differs")
    require(manifest["best_epoch"] == best_epoch == entry["best_epoch"], "Selected checkpoint epoch differs")
    for policy, epoch in (("final", 32), ("best", best_epoch)):
        for name in ("train", "validation"):
            close_values(manifest[policy + "_metrics"][name], metric_values(predictions[name][epoch - 1], targets[name]),
                         policy + "_metrics." + name)
    resources = manifest["resources"]
    attempts = read_json(path / "attempts.json")
    diagnostics = diagnostic_accounting(path, attempts, canonical)
    expected_resources = {"committed_training_seconds": sum(value["training_seconds"] for value in history["epochs"]),
        "committed_monitoring_seconds": sum(value["monitoring_seconds"] for value in history["epochs"]),
        "recorded_attempt_seconds": sum(value["elapsed_seconds"] or 0 for value in attempts),
        "attempts_with_unknown_elapsed": sum(value["elapsed_seconds"] is None for value in attempts),
        "attempt_count": len(attempts),
        "peak_cuda_allocated_bytes": max((value.get("peak_cuda_allocated_bytes") or 0 for value in attempts), default=0)}
    close_values(resources, expected_resources, "resources")
    require(resources == entry["resources"], "Study resource summary differs")
    require(all(value["training_seconds"] >= 0 and value["monitoring_seconds"] >= 0 for value in history["epochs"]),
            "Negative elapsed time")
    return manifest, predictions, {**resources, "checkpoint_bytes": {name: (path / name).stat().st_size
                                  for name in ("final.pt", "best.pt", "latest.pt")}, "diagnostics": diagnostics}


def diagnostic_accounting(path, attempts, canonical):
    """Validate retained pre-update failures separately from model checkpoints."""
    from bp_monitor_att_fusion import engine
    records = []
    by_attempt = {value["attempt"]: value for value in attempts}
    require(len(by_attempt) == len(attempts), "Duplicate fit attempt numbers")
    for diagnostic_path in sorted(Path(path).glob("mismatch_attempt*_step*.pt")):
        match = re.fullmatch(r"mismatch_attempt([1-9][0-9]*)_step([1-9][0-9]*)\.pt", diagnostic_path.name)
        require(match is not None, "Invalid retained diagnostic filename")
        attempt, step = map(int, match.groups())
        require(attempt in by_attempt, "Diagnostic refers to an absent fit attempt")
        attempt_record = by_attempt[attempt]
        error = f"ValueError: Canonical sampled training input mismatch at step {step}; batch and RNG saved"
        require(attempt_record["status"] == "interrupted" and attempt_record.get("error") == error,
                "Diagnostic and interrupted attempt disagree")
        diagnostic = torch.load(diagnostic_path, map_location="cpu", weights_only=False)
        require(1 <= step <= len(canonical) and diagnostic["step"] == step
                and diagnostic["epoch"] == (step - 1) // 46 + 1
                and diagnostic["expected"] == canonical[step - 1]
                and diagnostic["actual"] != diagnostic["expected"], "Canonical diagnostic identity differs")
        durable = attempt_record["last_committed_epoch"] * 46
        discarded = step - 1 - durable
        require(0 <= discarded < 46, "Diagnostic recovery boundary differs")
        # The failure was raised before forward/backward/optimizer.step. The
        # CPU clone's observed digest is deliberately not equated to the
        # original transient digest; that discrepancy is retained evidence.
        saved_hash = engine.batch_sha256(diagnostic["batch"])
        records.append({"name": diagnostic_path.name, "attempt": attempt, "step": step,
            "sha256": hash_file(diagnostic_path), "bytes": diagnostic_path.stat().st_size,
            "durable_updates": durable, "registered_successful_updates": step - 1,
            "discarded_successful_updates": discarded,
            "expected_batch_sha256": diagnostic["expected"], "original_observed_batch_sha256": diagnostic["actual"],
            "saved_CPU_clone_batch_sha256": saved_hash, "rejected_before_optimizer_update": True})
    identified = {record["attempt"] for record in records}
    require(len(identified) == len(records), "Multiple pre-update failures assigned to one fit attempt")
    for attempt in attempts:
        if attempt.get("error", "").startswith("ValueError: Canonical sampled training input mismatch"):
            require(attempt["attempt"] in identified, "Missing retained canonical mismatch diagnostic")
    return records


def resume_replay(path, identity):
    """A replay is reusable only after its complete receipt and payload verify."""
    path = Path(path)
    receipt = sealed(path / "replay.json")
    require(receipt["status"] == "passed" and receipt["identity"] == identity, "Replay provenance differs")
    verify_files(path, receipt["files"], exclusions=("replay.json",))
    return receipt


def replay_checkpoint(path, destination, policy, manifest, predictions, context, identity, *, resume=False):
    from bp_monitor_att_fusion import beat_engine, engine
    if destination.exists():
        require(resume, "Replay destination exists")
        return resume_replay(destination, identity)
    destination.mkdir(parents=True)
    epoch = 32 if policy == "final" else manifest["best_epoch"]
    started = time.perf_counter()
    checkpoint = torch.load(path / (policy + ".pt"), map_location="cpu", weights_only=False)
    selection = "final_epoch" if policy == "final" else "best_validation_weighted_mae_earliest_tie"
    require(checkpoint["epoch"] == epoch and checkpoint["selection"] == selection
            and checkpoint["target_state"] == context["preprocessing"]
            and checkpoint["variant"] == manifest["variant"] and checkpoint["seed"] == manifest["seed"]
            and checkpoint["max_lr"] == .002 and checkpoint["qa_training_only"] is False,
            "Saved checkpoint metadata differs")
    require(engine.state_dict_sha256(checkpoint["state_dict"]) == manifest[policy + "_state_sha256"],
            "Saved checkpoint model state differs")
    del checkpoint
    model = beat_engine.load_checkpoint(path / (policy + ".pt"), device=context["backend"]["device"])
    arrays = {}
    for name in ("train", "validation"):
        prediction, views = beat_engine.predict(model, context["partitions"][name], context["preprocessing"],
            device=context["backend"]["device"], return_views=True)
        require(prediction.dtype == np.float32 and np.array_equal(prediction, predictions[name][epoch - 1]),
                f"Saved-model replay differs: {path.name}/{policy}/{name}")
        reconstructed = views.mean(axis=0, dtype=np.float32) * np.float32(12) + np.asarray(context["preprocessing"]["bp_center"], np.float32)
        require(views.shape == (5, len(prediction), 2) and views.dtype == np.float32
                and np.array_equal(reconstructed, prediction), "Five-view averaging arithmetic differs")
        arrays[name] = prediction
    del model
    torch.cuda.empty_cache()
    with (destination / "predictions.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    receipt = {"status": "passed", "identity": identity, "epoch": epoch,
               "final_or_best_predictions_exact": True, "five_view_arithmetic_exact": True,
               "optimizer_updates": 0, "elapsed_seconds": time.perf_counter() - started,
               "files": {"predictions.npz": hash_file(destination / "predictions.npz")}}
    receipt["sha256"] = hash_json(receipt)
    atomic_json(destination / "replay.json", receipt)
    return receipt


def check_report(report, study, inputs, expected, arrays, resources):
    manifest = sealed(report / "manifest.json")
    require(manifest["status"] == "complete" and manifest["kind"] == "att_fusion_bs4_analysis_report"
            and manifest["study_manifest_sha256"] == hash_file(study / "study_manifest.json")
            and manifest["training_performed"] is False and manifest["inference_performed"] is False,
            "Report provenance differs")
    verify_files(report, manifest["files"], exclusions=("manifest.json",))
    _source_map(manifest["source_hashes"])
    summary = read_json(report / "metrics.json")
    close_values(summary, expected, "independent_analysis")
    require(summary["stage"] == "development_selection" and summary["selection"]["automatic_promotion"] is False
            and summary["checkpoint_policy"]["ensemble_epoch_selected"] is False
            and summary["checkpoint_policy"]["checkpoint_reselected_in_bootstrap"] is False,
            "Analysis reporting/selection scope differs")
    npy_files = {str(path.relative_to(report)) for path in report.rglob("*.npy")}
    require(npy_files == set(arrays), "Analysis array inventory differs")
    for relative, expected_array in arrays.items():
        actual = np.load(report / relative, allow_pickle=False)
        require(actual.dtype == np.float64 and actual.shape == expected_array.shape
                and np.allclose(actual, expected_array, rtol=1e-12, atol=1e-12), f"Analysis array differs: {relative}")
    coverage = {}
    for part in ("train", "validation"):
        count = inputs[part + "_beat_counts"]
        masks = {"full_32_or_more": count >= 32, "short_1_to_31": (count > 0) & (count < 32), "unavailable_0": count == 0}
        coverage[part] = {}
        for label, mask in masks.items():
            variants = {}
            for variant in VARIANTS:
                variants[variant] = {}
                for policy in POLICIES:
                    prefix = "" if policy == "final" else "best_"
                    prediction = arrays[f"ensembles/{variant}/{prefix}{part}.npy"]
                    if policy == "final":
                        prediction = prediction[-1]
                    variants[variant][policy] = metric_values(prediction[mask], inputs[part + "_targets"][mask]) if mask.any() else None
            coverage[part][label] = {"recordings": int(mask.sum()), "variants": variants}
    close_values(read_json(report / "coverage_metrics.json"), coverage, "coverage")
    resource_summary = {"planned_fits": 12, "accepted_updates": 17664, "checkpoint_count": 36,
        "checkpoint_bytes": sum(sum(value["checkpoint_bytes"].values()) for value in resources.values()),
        "recorded_attempts": sum(value["attempt_count"] for value in resources.values()),
        "study_bytes": sum(path.stat().st_size for path in study.rglob("*") if path.is_file()), "fits": {},
        "diagnostics": [], "interruptions": [], "identified_discarded_successful_updates": 0,
        "interruptions_unknown_discarded_updates": 0}
    for key, record in resources.items():
        resource_summary["fits"][key] = {**{name: value for name, value in record.items() if name != "diagnostics"},
            "checkpoint_bytes": sum(record["checkpoint_bytes"].values()),
            "parameters": 495554 if key.split("/")[0] in VARIANTS[:2] else 529026}
        by_attempt = {value["attempt"]: value for value in record["diagnostics"]}
        for attempt in read_json(study / "fits" / key / "attempts.json"):
            if attempt["status"] == "interrupted":
                item = {"fit": key, **attempt, "discarded_successful_updates": None}
                if attempt["attempt"] in by_attempt:
                    diagnostic = by_attempt[attempt["attempt"]]
                    item["discarded_successful_updates"] = diagnostic["discarded_successful_updates"]
                    item["diagnostic"] = {"fit": key, "attempt": diagnostic["attempt"], "step": diagnostic["step"],
                        "path": f"fits/{key}/{diagnostic['name']}", "bytes": diagnostic["bytes"], "sha256": diagnostic["sha256"],
                        "role": "retained_preupdate_batch_rng_diagnostic_not_model_checkpoint"}
                    resource_summary["diagnostics"].append(item["diagnostic"])
                    resource_summary["identified_discarded_successful_updates"] += diagnostic["discarded_successful_updates"]
                else:
                    resource_summary["interruptions_unknown_discarded_updates"] += 1
                resource_summary["interruptions"].append(item)
    resource_summary["diagnostic_count"] = len(resource_summary["diagnostics"])
    resource_summary["diagnostic_bytes"] = sum(item["bytes"] for item in resource_summary["diagnostics"])
    resource_summary["total_successful_updates_lower_bound"] = 17664 + resource_summary["identified_discarded_successful_updates"]
    close_values(read_json(report / "resources.json"), resource_summary, "resources")
    for part in ("train", "validation"):
        with (report / f"{part}_recordings.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        require([row["ID"] for row in rows] == inputs[part + "_ids"].tolist()
                and [row["subject"] for row in rows] == inputs[part + "_subjects"].tolist(), "Reporting CSV IDs differ")
        require(np.array_equal(np.asarray([[float(row["sbp_target"]), float(row["dbp_target"])] for row in rows]),
                               inputs[part + "_targets"]), "Reporting CSV targets differ")
        for variant in VARIANTS:
            for seed in (*SEEDS, "ensemble"):
                for policy in POLICIES:
                    if seed == "ensemble":
                        prefix = "" if policy == "final" else "best_"
                        desired = arrays[f"ensembles/{variant}/{prefix}{part}.npy"]
                        if policy == "final":
                            desired = desired[-1]
                    else:
                        epoch = 32 if policy == "final" else expected["variants"][variant]["per_seed"][str(seed)]["best_validation_epoch"]
                        desired = arrays[f"predictions/{variant}/seed{seed}/{part}.npy"][epoch - 1]
                    with (report / "csv" / variant / str(seed) / f"{policy}_{part}.csv").open(newline="") as stream:
                        rows = list(csv.DictReader(stream))
                    require([row["ID"] for row in rows] == inputs[part + "_ids"].tolist()
                            and [row["subject"] for row in rows] == inputs[part + "_subjects"].tolist(), "Prediction CSV IDs differ")
                    require(np.array_equal(np.asarray([[float(row["sbp"]), float(row["dbp"])] for row in rows]), desired),
                            "Prediction CSV precision or order differs")
    anchor = read_json(report / "historical_reference.json")
    anchor_path = ROOT / anchor["study"]
    anchor_manifest = sealed(anchor_path / "manifest.json")
    require(hash_file(anchor_path / "manifest.json") == anchor["manifest_sha256"]
            and anchor["role"] == "descriptive_reference_only_not_a_matched_beat_control", "Historical reference identity differs")
    anchor_exclusions = ["manifest.json", *[str(path.relative_to(anchor_path)) for path in anchor_path.rglob(".fit.lock")
                                            if str(path.relative_to(anchor_path)) not in anchor_manifest["files"]]]
    verify_files(anchor_path, anchor_manifest["files"], exclusions=anchor_exclusions)
    require(np.array_equal(np.load(anchor_path / "targets_validation.npy", allow_pickle=False), inputs["validation_targets"]),
            "Historical reference target alignment differs")
    final, best, best_epochs = [], [], {}
    for seed in SEEDS:
        directory = anchor_path / f"fits/lr_0p002/matched_global_v1/seed{seed}"
        fit = sealed(directory / "manifest.json")
        fit_started = sealed(directory / "started.json")
        require(fit_started["partitions"]["validation"]["ids"] == inputs["validation_ids"].tolist()
                and fit_started["partitions"]["validation"]["subjects"] == inputs["validation_subjects"].tolist(), "Reference ID order differs")
        with np.load(directory / "predictions.npz", allow_pickle=False) as archive:
            prediction = archive["validation"].astype(np.float64)
        best_epoch = earliest_best([metric_values(value, inputs["validation_targets"])["weighted_mae"] for value in prediction])
        require(best_epoch == fit["best_epoch"] == anchor["best_epochs"][str(seed)], "Reference best epoch differs")
        require(hash_file(directory / "manifest.json") == anchor["seeds"][str(seed)]["manifest_sha256"]
                and hash_file(directory / "predictions.npz") == anchor["seeds"][str(seed)]["predictions_sha256"], "Reference fit binding differs")
        final.append(prediction[-1]); best.append(prediction[best_epoch - 1]); best_epochs[str(seed)] = best_epoch
    close_values(anchor, {"final": metric_values(np.mean(final, axis=0), inputs["validation_targets"]),
        "best_validation_selected": metric_values(np.mean(best, axis=0), inputs["validation_targets"]),
        "best_epochs": best_epochs}, "historical_reference")
    return {"independent_metrics": True, "original_float64_targets": True,
        "per_epoch_prediction_pairs_checked": 12 * 32 * 2, "array_artifacts_checked": len(arrays),
        "bootstrap_contrasts_checked": 8, "draws_per_contrast": 10000,
        "whole_subject_multiplicity": True, "checkpoint_selection_independent": True,
        "recording_and_prediction_CSVs_exact": True, "historical_reference_independently_recomputed": True,
        "resource_totals": {key: value for key, value in resource_summary.items() if key != "fits"}}


def check_incident_update_accounting(review, audit_counts, *, durable, discarded, prior_discarded):
    """Count all successful updates, including previously discarded attempts.

    The first retained review predates the cumulative field and therefore uses
    its backward-compatible zero default. Later reviews must explicitly bind
    the sum independently established from preceding reviewed incidents.
    """
    require(all(type(value) is int and value >= 0 for value in (durable, discarded, prior_discarded)),
            "Invalid incident update counters")
    require(review.get("prior_discarded_successful_updates", 0) == prior_discarded
            and audit_counts.get("prior_discarded_successful_updates", 0) == prior_discarded,
            "Prior discarded-update accounting differs")
    successful_total = durable + discarded + prior_discarded
    require(review["committed_optimizer_updates_before_resume"] == durable
            and review["discarded_successful_updates"] == discarded
            and review["successful_optimizer_updates_before_resume"] == successful_total
            and review["rejected_step_optimizer_updates"] == 0, "Recovery review update accounting differs")
    close_values(audit_counts, {"discarded_updates_requiring_replay": discarded,
        "durable_updates_before_stop": durable, "new_optimizer_updates_in_this_audit": 0,
        "total_optimizer_updates_executed_before_stop": successful_total}, "incident_audit.counts")
    return {"durable_updates": durable, "current_discarded_successful_updates": discarded,
            "prior_discarded_successful_updates": prior_discarded, "successful_updates_total": successful_total}


def compare_artifact_bytes(damaged, original):
    """Inspect retained bytes and ZIP CRC without deserializing a checkpoint."""
    bad, good = Path(damaged).read_bytes(), Path(original).read_bytes()
    require(len(bad) == len(good), "Restored artifact size differs from original")
    bad_values, good_values = np.frombuffer(bad, np.uint8), np.frombuffer(good, np.uint8)
    offsets = np.flatnonzero(bad_values != good_values)
    differences = [{"offset": int(offset), "expected_byte": int(good_values[offset]),
        "observed_byte": int(bad_values[offset]), "xor": int(bad_values[offset] ^ good_values[offset]),
        "changed_bits": int(bad_values[offset] ^ good_values[offset]).bit_count()} for offset in offsets]
    with zipfile.ZipFile(damaged) as archive:
        before = archive.testzip()
    with zipfile.ZipFile(original) as archive:
        after = archive.testzip()
    return {"bytes": len(bad), "byte_differences": differences,
            "zip_bad_member_before": before, "zip_bad_member_after": after}


def check_artifact_restoration(study, post_archive, post_incident, review, audit, study_identity):
    """One explicitly linked rejection/restoration pair; zero fitting updates."""
    from bp_monitor_att_fusion import beat_engine
    reference = review["artifact_repair"]
    path = Path(reference["path"])
    require(hash_file(path) == reference["sha256"], "Artifact repair receipt binding differs")
    repair = sealed(path)
    require(repair["kind"] == "att_fusion_bs4_exact_artifact_restoration" and repair["status"] == "exact_bytes_restored"
            and Path(repair["study_path"]).resolve() == study.resolve()
            and post_incident["stage"] == "completed_artifact_restored"
            and review["event_kind"] == "completed_artifact_restoration"
            and repair["optimizer_updates"] == repair["discarded_updates"] == 0
            and repair["all_other_bound_files_unchanged"] is True and repair["root_cause_resolved"] is False,
            "Artifact restoration scope differs")
    original_path = Path(repair["original_incident"]["path"])
    original_digest = repair["original_incident"]["sha256"]
    require(original_path.resolve().parent == (study / "incidents").resolve()
            and hash_file(original_path) == original_digest, "Original artifact incident binding differs")
    original = sealed(original_path)
    require(original["same_call_training_progress"] is None
            and original["error"] == "ValueError: Completed fit artifact inventory or checksum mismatch"
            and original["automatic_retry"] is False and original["sources"] == study_identity["sources"],
            "Original completed-artifact rejection differs")
    archive = Path(repair["damaged_archive"]["path"])
    require(hash_file(archive / "manifest.json") == repair["damaged_archive"]["manifest_sha256"],
            "Damaged artifact archive binding differs")
    archive_manifest = sealed(archive / "manifest.json")
    require(archive_manifest["kind"] == "att_fusion_bs4_incident_archive" and archive_manifest["status"] == "preserved"
            and archive_manifest["incident_sha256"] == original_digest, "Damaged archive scope differs")
    verify_files(archive, archive_manifest["files"], exclusions=("manifest.json",))
    verify_files(archive, original["files"], exact=False)
    checked_file(archive, str(original_path.relative_to(study)), original_digest)
    require(repair["audit"] == review["audit"] and audit["incident_sha256"] == original_digest
            and audit["event_kind"] == "completed_artifact_rejection"
            and audit["counts"]["new_optimizer_updates_in_rejected_attempt"] == 0,
            "Artifact rejection audit differs")
    verify_files(archive, audit["files"], exact=False)
    relative = repair["restored_file"]
    require(Path(relative).name == "latest.pt" and Path(relative).parts[0] == "fits", "Repair exceeds recovery-artifact scope")
    damaged = checked_file(archive, relative, repair["damaged_sha256"])
    restored = checked_file(study, relative, repair["expected_sha256"])
    checked_file(post_archive, relative, repair["expected_sha256"])
    require(repair["damaged_sha256"] != repair["expected_sha256"], "Repair did not restore distinct original bytes")
    for name, digest in archive_manifest["files"].items():
        if name != relative:
            checked_file(post_archive, name, digest)
    for name in ("source_backup", "supporting_backup"):
        backup = repair[name]
        backup_path = Path(backup["path"])
        archive_path = Path(backup["archive_manifest"]["path"])
        require(hash_file(archive_path) == backup["archive_manifest"]["sha256"], "Original backup archive binding differs")
        backup_manifest = sealed(archive_path)
        backup_relative = str(backup_path.resolve().relative_to(archive_path.resolve().parent))
        require(backup["sha256"] == repair["expected_sha256"] == backup_manifest["files"][backup_relative],
                "Original backup identity differs")
        checked_file(archive_path.parent, backup_relative, repair["expected_sha256"])
        with zipfile.ZipFile(backup_path) as zip_archive:
            require(zip_archive.testzip() is None, "Original backup ZIP CRC differs")
    require(Path(repair["source_backup"]["path"]).resolve() != Path(repair["supporting_backup"]["path"]).resolve(),
            "Two original backup paths required")
    comparison = compare_artifact_bytes(damaged, restored)
    close_values(repair, comparison, "artifact_repair.byte_comparison")
    require(len(comparison["byte_differences"]) == 1 and comparison["byte_differences"][0]["xor"] == 0x40
            and comparison["zip_bad_member_before"] == "archive/data.pkl" and comparison["zip_bad_member_after"] is None,
            "Restoration does not match the reviewed single-bit corruption")
    fit = restored.parent
    require(hash_file(fit / "manifest.json") == repair["fit_manifest_sha256"]
            and hash_file(fit / "latest.json") == repair["latest_receipt_sha256"], "Original completed-fit receipts changed")
    manifest, latest = sealed(fit / "manifest.json"), sealed(fit / "latest.json")
    require(manifest["files"]["latest.pt"] == latest["file_sha256"] == repair["expected_sha256"]
            and manifest["status"] == "complete" and manifest["completed_steps"] == 1472,
            "Restored bytes are not the original completed checkpoint")
    beat_engine.verify_run(fit)
    for name in ("final.pt", "best.pt"):
        require(hash_file(fit / name) == hash_file(archive / Path(relative).parent / name)
                == manifest["files"][name], "Prediction weights changed during artifact restoration")
    reporting = {"receipt": reference, "status": repair["status"], "original_incident": repair["original_incident"],
        "damaged_archive": repair["damaged_archive"],
        "damaged_archive_bytes": sum(item.stat().st_size for item in archive.rglob("*") if item.is_file()),
        "restored_file": relative, "expected_sha256": repair["expected_sha256"], "damaged_sha256": repair["damaged_sha256"],
        "source_backup": repair["source_backup"], "supporting_backup": repair["supporting_backup"],
        "optimizer_updates": 0, "discarded_updates": 0, **comparison,
        "interpretation": "Exact restoration of a checksum-bound artifact; no new scientific fit or optimizer update; cause unresolved."}
    return {"receipt": reference, "original_incident": repair["original_incident"],
        "damaged_archive": repair["damaged_archive"], "damaged_archived_files": len(archive_manifest["files"]),
        "damaged_archive_bytes": sum(item.stat().st_size for item in archive.rglob("*") if item.is_file()),
        "restored_file": relative, "expected_sha256": repair["expected_sha256"], "damaged_sha256": repair["damaged_sha256"],
        "optimizer_updates": 0, "discarded_updates": 0, "root_cause_resolved": False,
        "final_and_best_weights_unchanged": True, **comparison, "report_repair": reporting}


def check_archive_copy_rejection(study, reference, post_incident_sha256):
    """A rejected diagnostic copy cannot substitute for the accepted archive."""
    path = Path(reference["path"])
    require(hash_file(path) == reference["sha256"], "Archive-copy rejection receipt differs")
    receipt = sealed(path)
    require(receipt["kind"] == "att_fusion_bs4_archive_copy_rejection" and receipt["status"] == "rejected"
            and receipt["optimizer_updates"] == 0 and receipt["root_cause_resolved"] is False
            and receipt["source_unchanged_and_matches_fit_manifest"] is True,
            "Archive-copy rejection scope differs")
    source_incident = Path(receipt["source_incident"]["path"])
    require(source_incident.resolve().parent == (study / "incidents").resolve()
            and hash_file(source_incident) == receipt["source_incident"]["sha256"] == post_incident_sha256,
            "Archive-copy rejection incident binding differs")
    original = sealed(source_incident)
    partial = Path(receipt["partial_archive_path"])
    require(not (partial / "manifest.json").exists(), "Rejected partial archive cannot have an acceptance manifest")
    verify_files(partial, receipt["files"])
    relative = receipt["relative_file"]
    source = checked_file(study, relative, receipt["expected_sha256"])
    require(Path(receipt["source_file"]).resolve() == source.resolve()
            and original["files"][relative] == receipt["expected_sha256"], "Archive-copy source identity differs")
    require(all(digest == original["files"].get(name) for name, digest in receipt["files"].items()
                if name != relative), "Other partial-archive bytes differ from the original incident")
    damaged = checked_file(partial, relative, receipt["observed_copy_sha256"])
    fit = sealed(source.parent / "manifest.json")
    require(fit["files"][source.name] == receipt["expected_sha256"], "Archive-copy source is not the original completed artifact")
    comparison = compare_artifact_bytes(damaged, source)
    differences = [{key: item[key] for key in ("offset", "expected_byte", "observed_byte", "xor")}
                   for item in comparison["byte_differences"]]
    require(comparison["bytes"] == receipt["bytes"] and len(differences) == receipt["different_bytes"] == 1
            and differences == receipt["first_differences"] and differences[0]["xor"] == 0x40
            and comparison["zip_bad_member_before"] == receipt["copy_zip_first_bad_crc_member"] == "archive/data.pkl"
            and comparison["zip_bad_member_after"] is None, "Archive-copy byte/CRC evidence differs")
    partial_bytes = sum(item.stat().st_size for item in partial.rglob("*") if item.is_file())
    reporting = {"receipt": reference, "status": "rejected", "source_incident": receipt["source_incident"],
        "partial_archive_path": str(partial), "partial_archive_bytes": partial_bytes,
        "archived_files": len(receipt["files"]), "relative_file": relative,
        "expected_sha256": receipt["expected_sha256"], "observed_copy_sha256": receipt["observed_copy_sha256"],
        "bytes": comparison["bytes"], "different_bytes": len(differences), "first_differences": differences,
        "copy_zip_first_bad_crc_member": comparison["zip_bad_member_before"], "optimizer_updates": 0,
        "interpretation": "Rejected partial evidence copy; intact source retained; no model fitting or optimizer updates; cause unresolved."}
    return {"receipt": reference, "status": "rejected", "partial_archive_path": str(partial),
        "partial_archive_files": len(receipt["files"]),
        "partial_archive_bytes": partial_bytes,
        "relative_file": relative, "expected_sha256": receipt["expected_sha256"],
        "observed_copy_sha256": receipt["observed_copy_sha256"], "optimizer_updates": 0,
        "source_unchanged_and_matches_fit_manifest": True, "root_cause_resolved": False,
        "source_incident": receipt["source_incident"], **comparison, "report_copy_rejection": reporting}


def recovery_resource_accounting(incidents):
    """Count unique evidence directories separately from model checkpoints."""
    recoveries = [item["report_recovery"] for item in incidents]
    archives, damaged_archives, rejected_archives, repairs, rejections = {}, {}, {}, {}, {}

    def record_directory(mapping, path, size):
        path = str(Path(path).resolve())
        require(type(size) is int and size >= 0, "Invalid evidence archive size")
        require(path not in mapping or mapping[path] == size, "Conflicting evidence archive sizes")
        mapping[path] = size

    def record_receipt(mapping, value):
        digest = value["receipt"]["sha256"]
        require(digest not in mapping or mapping[digest] == value, "Conflicting recovery receipt metadata")
        require(value["optimizer_updates"] == 0, "Evidence restoration cannot add optimizer updates")
        mapping[digest] = value

    for recovery in recoveries:
        record_directory(archives, recovery["incident_archive"]["path"], recovery["archive_bytes"])
        if "artifact_repair" in recovery:
            repair = recovery["artifact_repair"]
            record_receipt(repairs, repair)
            record_directory(damaged_archives, repair["damaged_archive"]["path"], repair["damaged_archive_bytes"])
        if "artifact_archive_copy_rejection" in recovery:
            rejection = recovery["artifact_archive_copy_rejection"]
            record_receipt(rejections, rejection)
            record_directory(rejected_archives, rejection["partial_archive_path"], rejection["partial_archive_bytes"])
    for extra in (damaged_archives, rejected_archives):
        for path, size in extra.items():
            record_directory(archives, path, size)
    return {"reviewed_recoveries": recoveries, "artifact_repairs": list(repairs.values()),
        "artifact_repair_count": len(repairs), "artifact_repair_optimizer_updates": 0,
        "damaged_artifact_archive_bytes": sum(damaged_archives.values()),
        "archive_copy_rejections": list(rejections.values()), "archive_copy_rejection_count": len(rejections),
        "archive_copy_rejection_optimizer_updates": 0, "rejected_archive_bytes": sum(rejected_archives.values()),
        "incident_archive_count": len(archives), "incident_archive_bytes": sum(archives.values())}


def check_incidents(study, resources, canonical, study_identity):
    """Verify archived failure bytes and explicit review before recovery."""
    from bp_monitor_att_fusion import beat_engine, engine
    reviewed = []
    prior_discarded = 0
    starts = [sealed(path) for path in sorted((study / "attempts").glob("attempt_*_started.json"))]
    linked_restorations = {}
    for started in starts:
        if not started.get("resume"):
            continue
        reference = started["review"]
        require(hash_file(Path(reference["path"])) == reference["sha256"], "Recovery review checksum differs")
        review = sealed(Path(reference["path"]))
        if "artifact_repair" in review:
            repair_reference = review["artifact_repair"]
            require(hash_file(Path(repair_reference["path"])) == repair_reference["sha256"], "Repair link checksum differs")
            repair = sealed(Path(repair_reference["path"]))
            original = repair["original_incident"]["sha256"]
            require(original not in linked_restorations and original != review["incident_sha256"],
                    "Artifact restoration links are duplicate or self-referential")
            linked_restorations[original] = review["incident_sha256"]
    verified_links = {}
    for incident_path in sorted((study / "incidents").glob("incident_*.json")):
        incident, digest = sealed(incident_path), hash_file(incident_path)
        require(incident["automatic_retry"] is False and incident["sources"] == study_identity["sources"],
                "Incident source or retry policy differs")
        resumed = [value for value in starts if value.get("resume") is True
                   and value.get("review", {}).get("incident_sha256") == digest]
        if digest in linked_restorations:
            require(not resumed, "A damaged artifact incident cannot also resume before restoration")
            continue
        require(len(resumed) == 1, "Incident requires exactly one bound technical recovery review")
        reference = resumed[0]["review"]
        review_path = Path(reference["path"])
        require(hash_file(review_path) == reference["sha256"] and Path(reference["incident_path"]).resolve() == incident_path.resolve(),
                "Recovery review reference differs")
        review = sealed(review_path)
        require(review["action"] == "resume_bs4" and review["reviewed"] is True
                and Path(review["study_path"]).resolve() == study.resolve() and review["incident_sha256"] == digest
                and review["sources_and_tolerances_unchanged"] is True, "Recovery review scope differs")
        archive = Path(review["incident_archive"]["path"])
        require(hash_file(archive / "manifest.json") == review["incident_archive"]["manifest_sha256"], "Incident archive binding differs")
        archive_manifest = sealed(archive / "manifest.json")
        require(archive_manifest["kind"] == "att_fusion_bs4_incident_archive"
                and archive_manifest["status"] == "preserved" and archive_manifest["incident_sha256"] == digest,
                "Incident archive scope differs")
        verify_files(archive, archive_manifest["files"], exclusions=("manifest.json",))
        verify_files(archive, incident["files"], exact=False)
        checked_file(archive, str(incident_path.relative_to(study)), digest)
        audit_path = Path(review["audit"]["path"])
        require(hash_file(audit_path) == review["audit"]["sha256"], "Incident audit binding differs")
        audit = sealed(audit_path)
        require(audit["status"] == "evidence_verified"
                and audit["engine_sources"] == beat_engine.source_hashes()
                and audit["study_sources"] == study_identity["sources"], "Incident audit provenance differs")
        if "artifact_repair" in review:
            repair = check_artifact_restoration(study, archive, incident, review, audit, study_identity)
            original_digest = repair["original_incident"]["sha256"]
            require(linked_restorations.get(original_digest) == digest, "Restoration event is not linked to its rejection")
            verified_links[original_digest] = digest
            durable_total = sum(value["committed_updates"] for value in incident["committed_fits"].values())
            accounting = check_incident_update_accounting(review, audit["counts"], durable=durable_total,
                discarded=0, prior_discarded=prior_discarded)
            started_path = study / "attempts" / f"attempt_{resumed[0]['attempt']:04d}_started.json"
            recovery_reporting = {"study_attempt": resumed[0]["attempt"], "started_path": str(started_path.relative_to(study)),
                "started_sha256": hash_file(started_path), "review": reference, "decision": review.get("decision"),
                "incident_archive": review["incident_archive"], "audit": review["audit"],
                "archived_files": len(archive_manifest["files"]),
                "archive_bytes": sum(path.stat().st_size for path in archive.rglob("*") if path.is_file()),
                "discarded_successful_updates": 0, "sources_and_tolerances_unchanged": True,
                "reason": review["reason"], "artifact_repair": repair["report_repair"]}
            copy_evidence = {}
            if "artifact_archive_copy_rejection" in review:
                rejection = check_archive_copy_rejection(study, review["artifact_archive_copy_rejection"], digest)
                recovery_reporting["artifact_archive_copy_rejection"] = rejection["report_copy_rejection"]
                copy_evidence["artifact_archive_copy_rejection"] = rejection
            reviewed.append({"incident": str(incident_path), "incident_sha256": digest,
                "archive_manifest_sha256": hash_file(archive / "manifest.json"), "review_sha256": hash_file(review_path),
                "audit_sha256": hash_file(audit_path), "archived_files_checked": len(archive_manifest["files"]),
                "event_kind": "completed_artifact_restoration", "artifact_repair": repair,
                "discarded_successful_updates": 0, "root_cause_resolved": False,
                "sources_settings_and_exact_guards_unchanged": True, "report_recovery": recovery_reporting,
                "cumulative_update_accounting": accounting, **copy_evidence})
            continue
        require(audit["incident_sha256"] == digest, "Batch incident audit binding differs")
        verify_files(archive, audit["files"], exact=False)
        matches = [(key, value) for key, records in resources.items() for value in records["diagnostics"]
                   if incident["stage"] == "fit_" + key.replace("/", "_")
                   and f"fits/{key}/{value['name']}" in incident["files"]
                   and incident["error"] == f"ValueError: Canonical sampled training input mismatch at step {value['step']}; batch and RNG saved"]
        require(len(matches) == 1, "Incident and pre-update diagnostic are not uniquely matched")
        key, diagnostic = matches[0]
        progress = incident["same_call_training_progress"]
        require(progress["same_call_traceback"] is True and progress["step"] == diagnostic["step"]
                and progress["history_registered_steps"] == progress["scheduler_last_epoch"] == diagnostic["step"] - 1
                and progress["completed_epochs_in_memory"] * 46 == diagnostic["durable_updates"],
                "Same-call successful-update counters differ")
        archived_fit = archive / "fits" / key
        latest_receipt = sealed(archived_fit / "latest.json")
        require(hash_file(archived_fit / "latest.pt") == latest_receipt["file_sha256"], "Archived recovery checkpoint checksum differs")
        latest = torch.load(archived_fit / "latest.pt", map_location="cpu", weights_only=False)
        history = read_json(archived_fit / "history.json")
        seed = int(key.rsplit("seed", 1)[1])
        require(latest["completed_epochs"] * 46 == latest["scheduler_state"]["last_epoch"] == diagnostic["durable_updates"]
                and len(history["steps"]) == diagnostic["durable_updates"]
                and history["sampled_data_sha256"] == canonical[seed][:diagnostic["durable_updates"]]
                and engine.state_dict_sha256(latest["model_state"]) == history["epochs"][-1]["model_state_sha256"],
                "Archived durable training boundary differs")
        require(all(float(value["step"]) == diagnostic["durable_updates"]
                    for value in latest["optimizer_state"]["state"].values()), "Archived optimizer update count differs")
        failed = sealed(archive / "attempts" / f"attempt_{incident['attempt']:04d}_failed.json")
        require(failed["same_call_training_progress"] == progress and failed["error"] == incident["error"],
                "Archived exception and incident counters differ")
        durable_total = sum(value["committed_updates"] for value in incident["committed_fits"].values())
        accounting = check_incident_update_accounting(review, audit["counts"], durable=durable_total,
            discarded=diagnostic["discarded_successful_updates"], prior_discarded=prior_discarded)
        captured = audit["captured_batch"]
        require(captured["expected"] == diagnostic["expected_batch_sha256"]
                and captured["recorded_first_observation_actual"] == diagnostic["original_observed_batch_sha256"]
                and all(value == diagnostic["saved_CPU_clone_batch_sha256"] for value in captured["saved_clone_hashes"]),
                "Saved diagnostic observation audit differs")
        started_path = study / "attempts" / f"attempt_{resumed[0]['attempt']:04d}_started.json"
        recovery_reporting = {"study_attempt": resumed[0]["attempt"], "started_path": str(started_path.relative_to(study)),
            "started_sha256": hash_file(started_path), "review": reference, "decision": review.get("decision"),
            "incident_archive": review["incident_archive"], "audit": review["audit"],
            "archived_files": len(archive_manifest["files"]),
            "archive_bytes": sum(path.stat().st_size for path in archive.rglob("*") if path.is_file()),
            "discarded_successful_updates": diagnostic["discarded_successful_updates"],
            "sources_and_tolerances_unchanged": True, "reason": review["reason"]}
        reviewed.append({"incident": str(incident_path), "incident_sha256": digest,
            "archive_manifest_sha256": hash_file(archive / "manifest.json"), "review_sha256": hash_file(review_path),
            "audit_sha256": hash_file(audit_path), "archived_files_checked": len(archive_manifest["files"]),
            "fit": key, **diagnostic, "root_cause_resolved": False,
            "sources_settings_and_exact_guards_unchanged": True, "report_recovery": recovery_reporting,
            "cumulative_update_accounting": accounting})
        prior_discarded += diagnostic["discarded_successful_updates"]
    require(sum("artifact_repair" not in value for value in reviewed) == sum(len(value["diagnostics"]) for value in resources.values()),
            "Retained diagnostics require complete incident/archive/review evidence")
    require(verified_links == linked_restorations, "Unverified artifact-rejection/restoration linkage")
    return reviewed


def verify(output, *, study, report, device="cuda:0", resume_from=None):
    from bp_monitor_att_fusion import beat_model_runs as runs, beat_study
    output, study, report = (Path(path).resolve() for path in (output, study, report))
    require(str(device).startswith("cuda"), "BS4 saved-model acceptance requires the original CUDA backend")
    require(not output.exists(), "Acceptance requires a fresh output directory; prior failures are retained")
    study_record, study_manifest = sealed(study / "study.json"), sealed(study / "study_manifest.json")
    report_manifest = sealed(report / "manifest.json")
    require(study_manifest["status"] == "complete" and study_manifest["milestone"] == "BS4"
            and study_manifest["fit_count"] == 12 and study_manifest["optimizer_updates"] == 17664
            and study_manifest["test_predictions"] is False, "Study completion or scope differs")
    require(study_manifest["study_sha256"] == hash_file(study / "study.json")
            and study_manifest["identity"] == study_record["identity"], "Study identity differs")
    identity = {"study_manifest_sha256": hash_file(study / "study_manifest.json"),
        "report_manifest_sha256": hash_file(report / "manifest.json"),
        "verifier_sha256": hash_file(Path(__file__)), "device": device,
        "study_identity_sha256": hash_json(study_record["identity"])}
    protected = [study, report, Path(study_record["prepared"]), Path(study_record["config_path"]),
                 Path(study_record["acceptance_path"]), Path(study_record["preservation_before"])]
    runs.beat_runtime.separate_output(output, protected)
    resume_from = Path(resume_from).resolve() if resume_from else None
    if resume_from:
        require(resume_from != output and (resume_from / "started.json").is_file(), "Resume source is not a retained acceptance attempt")
        require(sealed(resume_from / "started.json")["identity"] == identity, "Resume acceptance provenance differs")
    with output_lock(output):
        output.mkdir(parents=True, exist_ok=False)
        started = {"identity": identity, "created_utc": datetime.now(timezone.utc).isoformat(),
                   "optimizer_updates": 0, "resume_from": str(resume_from) if resume_from else None}
        atomic_json(output / "started.json", {**started, "sha256": hash_json(started)})
        began = time.perf_counter()
        try:
            exclusions = ["study_manifest.json", *[str(path.relative_to(study)) for path in study.rglob(".fit.lock")]]
            verify_files(study, study_manifest["files"], exclusions=exclusions)
            _source_map(study_record["identity"]["sources"])
            _source_map(report_manifest["source_hashes"])
            before = preservation(study_record["preservation_before"])
            context = beat_study.load_context_observed(Path(study_record["prepared"]), output / "input_replay_diagnostic",
                config_path=Path(study_record["config_path"]), device=device)
            require(context["identity"] == study_record["identity"]["context"], "Input/source/backend context differs")
            runs.guard_output(output, context, study, report)
            acceptance = Path(study_record["acceptance_path"])
            require(hash_file(acceptance) == study_record["identity"]["bs3_acceptance_sha256"], "BS3 acceptance binding differs")
            runs.check_development_acceptance(acceptance, context)
            require(hash_file(study_record["preservation_before"]) == study_record["identity"]["preservation_before_sha256"],
                    "Preservation snapshot binding differs")
            expected_settings = {"variants": list(VARIANTS), "seeds": list(SEEDS), "epochs": 32,
                "max_lr": .002, "batch_size": 64, "fits": 12, "updates_per_fit": 1472,
                "total_optimizer_updates": 17664, "primary_checkpoint": "final", "secondary_checkpoint": "best_validation",
                "prediction_views": 5, "training_subjects": 720, "training_recordings": 2896,
                "validation_subjects": 180, "validation_recordings": 724,
                "test_predictions": False, "hyperparameter_search": False, "postprocessing": False, "final_refit": False}
            require(study_record["identity"]["settings"] == expected_settings, "Frozen study settings differ")
            inputs, targets = check_inputs(study, context)
            canonical = {}
            for seed in SEEDS:
                record = sealed(study / "canonical" / f"seed{seed}.json")
                require(record["seed"] == seed and record["epochs"] == 32
                        and record["study_identity_sha256"] == hash_json(study_record["identity"])
                        and record["training_ids_sha256"] == hash_json(inputs["train_ids"].tolist())
                        and len(record["batch_hashes"]) == 1472
                        and record["batch_hashes_sha256"] == hash_json(record["batch_hashes"]), "Canonical stream binding differs")
                canonical[seed] = record["batch_hashes"]
            entries = {(entry["variant"], entry["seed"]): entry for entry in study_manifest["fits"]}
            require(len(study_manifest["fits"]) == len(entries) == 12
                    and set(entries) == {(variant, seed) for variant in VARIANTS for seed in SEEDS}, "Fit matrix differs")
            predictions, manifests, resources = {variant: {} for variant in VARIANTS}, {}, {}
            for variant in VARIANTS:
                for seed in SEEDS:
                    entry = entries[(variant, seed)]
                    key = f"{variant}/seed{seed}"
                    require(entry["path"] == "fits/" + key and entry["completed_steps"] == 1472, "Fit path/update binding differs")
                    manifest, prediction, resource = check_fit(study / entry["path"], entry, context,
                        study_record["identity"], canonical[seed], targets)
                    predictions[variant][seed], manifests[key], resources[key] = prediction, manifest, resource
            for seed in SEEDS:
                initialization = [manifests[f"{variant}/seed{seed}"]["initialization"] for variant in VARIANTS]
                for field in ("shared_state_sha256", "beat_encoder_sha256", "beat_type_missing_sha256", "initialization_policy"):
                    require(all(value[field] == initialization[0][field] for value in initialization), "Matched initialization differs")
                require(initialization[2]["full_state_sha256"] == initialization[3]["full_state_sha256"], "C/D initial states differ")
            expected, arrays = recompute(predictions, targets, inputs["validation_subjects"])
            incidents = check_incidents(study, resources, canonical, study_record["identity"])
            stats = check_report(report, study, inputs, expected, arrays, resources)
            recovery_resources = recovery_resource_accounting(incidents)
            close_values(read_json(report / "resources.json"), recovery_resources,
                "recovery_resource_reporting")
            replays = {}
            for variant in VARIANTS:
                for seed in SEEDS:
                    key = f"{variant}/seed{seed}"
                    for policy in ("final", "best"):
                        relative = f"replays/{key}/{policy}"
                        replay_identity = {**identity, "fit_manifest_sha256": hash_file(study / "fits" / key / "manifest.json"),
                                           "variant": variant, "seed": seed, "policy": policy}
                        destination = output / relative
                        if resume_from and (resume_from / relative / "replay.json").is_file():
                            resume_replay(resume_from / relative, replay_identity)
                            shutil.copytree(resume_from / relative, destination)
                        print(f"BS4 saved-model acceptance: {key}/{policy}", flush=True)
                        replays[key + "/" + policy] = replay_checkpoint(study / "fits" / key, destination, policy,
                            manifests[key], predictions[variant][seed], context, replay_identity, resume=destination.exists())
            require(identity["verifier_sha256"] == hash_file(Path(__file__))
                    and identity["study_manifest_sha256"] == hash_file(study / "study_manifest.json")
                    and identity["report_manifest_sha256"] == hash_file(report / "manifest.json"), "Source artifacts changed during acceptance")
            after = preservation(study_record["preservation_before"])
            require(before == after, "Preservation receipt changed")
            receipt = {"schema_version": 1, "milestone": "BS4", "status": "passed", "identity": identity,
                "created_utc": datetime.now(timezone.utc).isoformat(), "context": context["identity"],
                "fit_count": 12, "committed_optimizer_updates_verified": 17664, "verification_optimizer_updates": 0,
                "saved_models_replayed": 24, "partitions_per_replay": ["train", "validation"],
                "test_prediction_or_final_refit": False, "independent_analysis": stats,
                "reviewed_incidents": incidents,
                "recovery_resources": recovery_resources,
                "identified_discarded_successful_updates": sum(value["discarded_successful_updates"] for value in incidents),
                "primary_outcomes": {name: expected["contrasts"]["final"][name]["classification"]
                                     for name in ("retention_B_minus_A", "timing_D_minus_C")},
                "replays": replays, "preservation": after, "elapsed_seconds": time.perf_counter() - began,
                "files": {str(path.relative_to(output)): hash_file(path) for path in sorted(output.rglob("*")) if path.is_file()}}
            receipt["sha256"] = hash_json(receipt)
            atomic_json(output / "verification.json", receipt)
            return receipt
        except BaseException as error:
            failure = {"status": "failed", "identity": identity, "error_type": type(error).__name__,
                "message": str(error), "automatic_retry": False, "optimizer_updates": 0,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "files": {str(path.relative_to(output)): hash_file(path) for path in sorted(output.rglob("*")) if path.is_file()}}
            atomic_json(output / "failure.json", {**failure, "sha256": hash_json(failure)})
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume-from", type=Path)
    arguments = parser.parse_args()
    result = verify(arguments.output, study=arguments.study, report=arguments.report,
                    device=arguments.device, resume_from=arguments.resume_from)
    print(f"BS4 acceptance passed: {result['fit_count']} fits, {result['saved_models_replayed']} saved models", flush=True)
