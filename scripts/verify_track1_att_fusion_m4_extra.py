#!/usr/bin/env python3
"""Independent acceptance of the 32-epoch attention-fusion LR exploration.

Metrics use original labels and saved predictions. Bootstrap draws explicitly
expand sampled subjects into recording indices. Checkpoint replay never fits.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_att_fusion import data, engine, preparation
from bp_monitor_att_fusion.runtime import atomic_json, hash_file, hash_json, output_lock, read_json

VARIANTS = ("matched_global_v1", "temporal_patch_v1")
RATES = ("lr_0p002", "lr_0p004", "lr_0p008")
SEEDS = (0, 1, 2)
PARTITIONS = ("train", "validation")
METRICS = ("sbp_mae", "dbp_mae", "weighted_mae")
ATOL = 1e-10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value, shape, label, dtype=None):
    value = np.asarray(value)
    require(value.shape == shape and np.issubdtype(value.dtype, np.floating)
            and np.isfinite(value).all(), f"Invalid finite array: {label}")
    if dtype is not None:
        require(value.dtype == np.dtype(dtype), f"Invalid array precision: {label}")
    return value


def metrics(prediction, targets):
    truth = np.asarray(targets, dtype=np.float64)
    require(truth.ndim == 2 and truth.shape[1] == 2 and len(truth) > 0 and np.isfinite(truth).all(), "Invalid original targets")
    values = finite(prediction, truth.shape, "predictions").astype(np.float64)
    sbp = float(np.mean(np.abs(values[:, 0] - truth[:, 0]), dtype=np.float64))
    dbp = float(np.mean(np.abs(values[:, 1] - truth[:, 1]), dtype=np.float64))
    return {"sbp_mae": sbp, "dbp_mae": dbp, "weighted_mae": 0.6 * sbp + 0.4 * dbp}


def best_epoch(scores):
    require(len(scores) == 32 and np.isfinite(scores).all(), "Best selection requires all 32 finite epoch scores")
    chosen = 0
    for index, value in enumerate(scores):
        if scores[chosen] - value > 1e-9:
            chosen = index
    return chosen + 1


def contrast_specs():
    return [(f"architecture_{rate}", (rate, VARIANTS[1]), (rate, VARIANTS[0])) for rate in RATES] + [
        (f"learning_rate_{variant}_{rate}_minus_lr_0p002", (rate, variant), (RATES[0], variant))
        for variant in VARIANTS for rate in RATES[1:]]


def independent_analysis(predictions, targets, subjects, *, draws=10000):
    """Recompute every epoch, seed-selected view, and seven contrasts."""
    require(set(predictions) == set(RATES) and set(targets) == set(PARTITIONS), "Exploration inventory differs")
    require(type(draws) is int and draws > 0, "Invalid number of subject draws")
    require(len(subjects) == len(targets["validation"]) and all(isinstance(value, str) and value for value in subjects), "Invalid subject identities")
    report = {"rates": {}, "contrasts": {}}
    arrays = {}
    final = {}
    for rate_index, rate in enumerate(RATES):
        require(set(predictions[rate]) == set(VARIANTS), "Variant inventory differs")
        report["rates"][rate] = {"max_learning_rate": (0.002, 0.004, 0.008)[rate_index], "variants": {}}
        for variant in VARIANTS:
            supplied = predictions[rate][variant]
            require(set(supplied) == set(SEEDS) and all(type(seed) is int for seed in supplied), "Seed inventory differs")
            values, seeds, chosen = {}, {}, {}
            for seed in SEEDS:
                require(set(supplied[seed]) == set(PARTITIONS), "Prediction partition inventory differs")
                values[seed] = {part: finite(supplied[seed][part], (32, len(targets[part]), 2), f"{rate}/{variant}/{seed}/{part}").astype(np.float64) for part in PARTITIONS}
                epochs = [{"epoch": epoch + 1, **{part: metrics(values[seed][part][epoch], targets[part]) for part in PARTITIONS}} for epoch in range(32)]
                selected = best_epoch([item["validation"]["weighted_mae"] for item in epochs])
                chosen[str(seed)] = selected
                seeds[str(seed)] = {"epochs": epochs, "best_validation_epoch": selected,
                    "best_validation": {part: epochs[selected - 1][part] for part in PARTITIONS},
                    "final": {part: epochs[-1][part] for part in PARTITIONS}}
            ensemble = {part: (values[0][part] + values[1][part] + values[2][part]) / 3 for part in PARTITIONS}
            selected = {part: np.stack([values[seed][part][chosen[str(seed)] - 1] for seed in SEEDS]).mean(axis=0, dtype=np.float64) for part in PARTITIONS}
            ensemble_epochs = [{"epoch": epoch + 1, **{part: metrics(ensemble[part][epoch], targets[part]) for part in PARTITIONS}} for epoch in range(32)]
            report["rates"][rate]["variants"][variant] = {"per_seed": seeds, "ensemble": {"epochs": ensemble_epochs,
                "final": {part: ensemble_epochs[-1][part] for part in PARTITIONS},
                "best_validation_selected": {"role": "secondary_validation_selected_not_primary", "epochs_by_seed": chosen,
                    **{part: metrics(selected[part], targets[part]) for part in PARTITIONS}}}}
            for part in PARTITIONS:
                arrays[f"ensembles/{rate}/{variant}/{part}.npy"] = ensemble[part]
                arrays[f"ensembles/{rate}/{variant}/best_{part}.npy"] = selected[part]
            final[rate, variant] = ensemble["validation"][-1]
    specs = contrast_specs()
    truth = np.asarray(targets["validation"], dtype=np.float64)
    deltas = np.stack([np.abs(final[first] - truth) - np.abs(final[second] - truth) for _, first, second in specs])
    ordered = sorted(set(subjects))
    membership = np.asarray(subjects)
    groups = [np.flatnonzero(membership == subject) for subject in ordered]
    selected_subjects = np.random.default_rng(20261012).integers(0, len(groups), size=(draws, len(groups)))
    bootstrap = np.empty((draws, len(specs), 3), dtype=np.float64)
    for index, draw in enumerate(selected_subjects):
        rows = np.concatenate([groups[int(subject)] for subject in draw])
        target_differences = deltas[:, rows, :].mean(axis=1, dtype=np.float64)
        bootstrap[index, :, :2] = target_differences
        bootstrap[index, :, 2] = 0.6 * target_differences[:, 0] + 0.4 * target_differences[:, 1]
    for index, (name, first, second) in enumerate(specs):
        a, b = metrics(final[first], truth), metrics(final[second], truth)
        interval = np.quantile(bootstrap[:, index], [0.025, 0.975], axis=0, method="linear")
        report["contrasts"][name] = {
            "first": {"rate": first[0], "variant": first[1]}, "second": {"rate": second[0], "variant": second[1]},
            "direction": "first_minus_second", "difference": {metric: a[metric] - b[metric] for metric in METRICS},
            "interval95": {metric: interval[:, column].tolist() for column, metric in enumerate(METRICS)},
            "formal_advancement_gate": None, "automatic_promotion": False,
            "bootstrap_array": f"bootstrap/{name}.npy"}
        arrays[f"bootstrap/{name}.npy"] = bootstrap[:, index]
    return report, arrays


def compare_nested(actual, expected, path="root"):
    """Require all independently recomputed fields, allowing descriptive fields."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(expected).issubset(actual), f"Missing independent fields: {path}")
        return max([compare_nested(actual[key], value, f"{path}/{key}") for key, value in expected.items()] or [0.])
    if isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), f"Independent list length differs: {path}")
        return max([compare_nested(left, right, f"{path}/{index}") for index, (left, right) in enumerate(zip(actual, expected))] or [0.])
    if isinstance(expected, (float, np.floating)):
        require(isinstance(actual, (float, int)) and np.isfinite(actual) and abs(actual - expected) <= ATOL, f"Independent numerical mismatch: {path}")
        return float(abs(actual - expected))
    require(type(actual) is type(expected) and actual == expected, f"Independent field mismatch: {path}")
    return 0.


def safe_path(root, name):
    require(isinstance(name, str) and not Path(name).is_absolute(), "Artifact path must be relative")
    result = (root / name).resolve()
    require(result.is_relative_to(root.resolve()), "Artifact path escapes exploration")
    return result


def sealed(value, label):
    require(value.get("sha256") == hash_json({key: item for key, item in value.items() if key != "sha256"}), f"{label} self-checksum differs")


def verify_file_manifest(root, expected_kind, *, excluded=()):
    manifest = read_json(root / "manifest.json")
    require(manifest.get("kind") == expected_kind and manifest.get("status") == "complete", "Incomplete or incompatible exploration manifest")
    sealed(manifest, "Manifest")
    files = manifest.get("files")
    require(isinstance(files, dict), "Missing artifact checksum inventory")
    require(not any(path.is_symlink() for path in root.rglob("*")), "Symbolic links are not immutable artifacts")
    actual = {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file() and str(path.relative_to(root)) not in excluded}
    require(actual == set(files) | {"manifest.json"}, "Artifact file inventory differs")
    for name, digest in files.items():
        path = safe_path(root, name)
        require(not (root / name).is_symlink() and hash_file(path) == digest, f"Artifact checksum differs: {name}")
    return manifest


def verify_array_artifacts(root, expected):
    maximum = 0.
    for relative, values in expected.items():
        actual = finite(np.load(safe_path(root, relative), allow_pickle=False), values.shape, relative, "float64")
        if relative.startswith("ensembles/"):
            require(np.array_equal(actual, values), f"Saved ensemble arithmetic differs: {relative}")
        else:
            difference = float(np.abs(actual - values).max())
            require(difference <= ATOL, f"Independent bootstrap differs: {relative}")
            maximum = max(maximum, difference)
    return maximum


def verify_extra_cuda_acceptance(bundle, context, source_receipt=None):
    """Bind the prerequisite GPU evidence to the exact fitted source/input."""
    from bp_monitor_att_fusion import exploration
    source_receipt = Path(source_receipt or exploration.DEFAULT_EXTRA_ACCEPTANCE).resolve()
    copied = read_json(bundle / "cuda_acceptance.json")
    require(copied == read_json(source_receipt), "Copied CUDA acceptance differs from original prerequisite receipt")
    require(copied.get("status") == "passed" and copied.get("schema_version") == 1
            and copied.get("scope") == "training_only_cuda_prerequisite"
            and copied.get("sources") == exploration.sources() == context["exploration_identity"]["sources"]
            and copied.get("backend") == context["backend"]
            and copied.get("prepared_manifest_sha256") == hash_file(context["prepared"] / "manifest.json")
            and copied.get("preprocessing_state_sha256") == context["preprocessing"]["state_sha256"],
            "CUDA prerequisite source/backend/input identity differs")
    require(copied.get("total_training_only_fits") == 6 and copied.get("total_optimizer_updates") == 24
            and copied.get("validation_subjects_used_for_fitting_or_monitoring") is False
            and copied.get("qa_final_scores_not_development_results") is True
            and copied.get("script_sha256") == hash_file(ROOT / "scripts/verify_track1_att_fusion_m4_extra_cuda.py"),
            "CUDA prerequisite scope or verification script differs")
    require(set(copied["checks"]) == set(VARIANTS), "CUDA acceptance requires both model variants")
    expected = {"exact_epoch_boundary_resume": True, "monitoring_on_off_identical_training": True,
        "final_and_best_saved_predictions_exact": True, "checkpoint_file_count_each": 3,
        "initialization_matches_M4": True, "completed_training_only_fits": 3,
        "optimizer_updates": 12, "intentional_interruption_after_epoch": 1}
    for variant in VARIANTS:
        require(copied["checks"][variant] == expected, "CUDA resume/monitoring/replay acceptance differs")
    directory = source_receipt.parent
    require(not any(path.is_symlink() for path in directory.rglob("*")), "CUDA prerequisite contains symbolic links")
    actual = {str(path.relative_to(directory)) for path in directory.rglob("*") if path.is_file()}
    require(actual == set(copied["files"]) | {source_receipt.name}, "CUDA prerequisite artifact inventory differs")
    for name, digest in copied["files"].items():
        require(hash_file(safe_path(directory, name)) == digest, f"CUDA prerequisite artifact changed: {name}")
    return {"source_receipt_sha256": hash_file(source_receipt),
            "copied_receipt_sha256": hash_file(bundle / "cuda_acceptance.json"),
            "artifact_files": len(copied["files"]), "training_only_fits": 6, "optimizer_updates": 24,
            "source_input_backend_exact": True, "resume_monitoring_and_prediction_checks_passed": True}


def verify_rows(bundle, context):
    for part, expected_count, subject_count in (("train", 2896, 720), ("validation", 724, 180)):
        partition = context["partitions"][part]
        target = finite(context["targets_by_partition"][part], (expected_count, 2), "original labels", "float64")
        require(len(partition.ids) == expected_count and len(set(partition.ids)) == expected_count
                and len(set(partition.subjects)) == subject_count, "Frozen partition counts differ")
        rows = pd.read_csv(bundle / f"rows_{part}.csv", dtype={"ID": str, "pid": str}, float_precision="round_trip")
        require(list(rows.columns) == ["ID", "pid", "SBP", "DBP"]
                and tuple(rows.ID) == partition.ids and tuple(rows.pid) == partition.subjects,
                "Saved recording/subject order differs from frozen assignments")
        require(np.array_equal(rows[["SBP", "DBP"]].to_numpy(dtype=np.float64), target),
                "Saved CSV targets differ from original labels")
        saved = finite(np.load(bundle / f"targets_{part}.npy", allow_pickle=False), target.shape, "saved labels", "float64")
        require(np.array_equal(saved, target), "Saved NPY targets differ from original labels")
    require(not set(context["partitions"]["train"].subjects) & set(context["partitions"]["validation"].subjects)
            and not set(context["partitions"]["train"].ids) & set(context["partitions"]["validation"].ids),
            "Frozen partitions overlap")


def verify_canonical(bundle, context):
    canonical = {}
    for seed in SEEDS:
        value = read_json(bundle / "canonical" / f"seed{seed}.json")
        sealed(value, "Canonical inputs")
        require(value["seed"] == seed and value["epochs"] == 32 and value["updates"] == 1472
                and value["two_replays_exact"] is True and value["first_368_match_accepted_M4"] is True
                and value["prepared_identity"] == context["prepared_manifest"]["identity"],
                "Canonical input scope/provenance differs")
        hashes = value["batch_hashes"]
        require(len(hashes) == 1472 and all(isinstance(digest, str) and len(digest) == 64
                and all(char in "0123456789abcdef" for char in digest) for digest in hashes),
                "Canonical batch hash inventory differs")
        old_stage = context["accepted_m4_manifest"]["stages"][f"matched_global_v1/seed{seed}"]
        old_path = context["accepted_m4"] / old_stage["model_path"] / "history.json"
        require(hash_file(old_path) == value["prior_history_sha256"]
                and read_json(old_path)["sampled_data_sha256"] == hashes[:368],
                "Canonical inputs differ from accepted eight-epoch M4 inputs")
        canonical[seed] = value
    return canonical


def _schedule(max_lr):
    """Independent scalar cosine formula for OneCycle's two phases."""
    result = []
    first_end = 0.15 * 1472 - 1
    for step in range(1473):
        if step <= first_end:
            fraction = step / first_end
            start, end, momentum_start, momentum_end = max_lr / 25, max_lr, 0.95, 0.85
        else:
            fraction = (step - first_end) / (1471 - first_end)
            start, end, momentum_start, momentum_end = max_lr, max_lr / 25 / 10000, 0.85, 0.95
        cosine = np.cos(np.pi * fraction)
        lr = end + (start - end) * (1 + cosine) / 2
        momentum = momentum_end + (momentum_start - momentum_end) * (1 + cosine) / 2
        result.append((float(lr), float(momentum)))
    return result


def verify_history(history, predictions, targets, canonical, manifest):
    require(len(history["epochs"]) == 32 and len(history["steps"]) == 1472
            and history["sampled_data_sha256"] == canonical["batch_hashes"],
            "Fit did not complete all 32 epochs with canonical paired inputs")
    require(history["initial_state_sha256"] == manifest["initial_state_sha256"]
            and history["backend"] == manifest["backend"]
            and history["qa_training_only"] is False, "History identity differs")
    rates = _schedule(manifest["max_lr"])
    best, incumbent, maximum = 0, np.inf, 0.
    for index, epoch in enumerate(history["epochs"]):
        require(epoch["epoch"] == index + 1 and epoch["rows_seen"] == 2896
                and epoch["optimizer_steps"] == 46 and epoch["complete_epoch"] is True
                and epoch["monitoring_preserved_model_and_rng"] is True,
                "Incomplete epoch or monitoring mutation")
        scores = {part: metrics(predictions[part][index], targets[part]) for part in PARTITIONS}
        maximum = max(maximum, compare_nested(epoch, scores, f"epoch{index+1}"))
        improved = incumbent - scores["validation"]["weighted_mae"] > 1e-9
        if improved:
            best, incumbent = index + 1, scores["validation"]["weighted_mae"]
        require(epoch["best_validation_so_far"] is bool(improved) and epoch["best_epoch_so_far"] == best,
                "Epoch best-checkpoint decision differs from earliest strict improvement")
        rows, weighted_loss = 0, 0.
        for offset, step in enumerate(history["steps"][index * 46:(index + 1) * 46]):
            position = index * 46 + offset
            expected_rows = 16 if offset == 45 else 64
            require(step["step"] == position + 1 and step["epoch"] == index + 1
                    and step["rows"] == expected_rows and step["all_gradients_finite"] is True
                    and step["sampled_data_sha256"] == canonical["batch_hashes"][position],
                    "Step inventory or sampled inputs differ")
            for key in ("weighted_loss_standardized", "gradient_norm_before_clip"):
                require(np.isfinite(step[key]) and step[key] >= 0, "Nonfinite loss or gradient evidence")
            require(abs(step["learning_rate_used"] - rates[position][0]) <= 1e-14
                    and abs(step["learning_rate_next"] - rates[position + 1][0]) <= 1e-14
                    and abs(step["beta1_used"] - rates[position][1]) <= 1e-14,
                    "OneCycle schedule differs from the fixed 1472-update schedule")
            require(abs(step["augmented_training_weighted_mae_mmhg"] - 12 * step["weighted_loss_standardized"]) <= ATOL,
                    "Training loss scale differs")
            rows += expected_rows
            weighted_loss += expected_rows * step["weighted_loss_standardized"]
        require(abs(epoch["augmented_training_weighted_mae_mmhg"] - 12 * weighted_loss / rows) <= ATOL
                and abs(epoch["learning_rate_next"] - rates[(index + 1) * 46][0]) <= 1e-14,
                "Epoch optimization summary differs")
    expected_best = best_epoch([metrics(predictions["validation"][index], targets["validation"])["weighted_mae"] for index in range(32)])
    require(manifest["best_epoch"] == expected_best == best
            and manifest["final_data_generator_sha256"] == canonical["final_data_generator_sha256"]
            == history["epochs"][-1]["data_generator_sha256"], "Best selection or final data RNG differs")
    maximum = max(maximum, compare_nested(manifest, {
        "best_validation_weighted_mae": incumbent,
        "final_metrics": {part: metrics(predictions[part][-1], targets[part]) for part in PARTITIONS},
        "best_metrics": {part: metrics(predictions[part][best - 1], targets[part]) for part in PARTITIONS}}))
    return maximum



def verify_attempts(directory, fit, history):
    """Audit execution attempts separately from committed optimizer updates."""
    attempts = read_json(directory / "attempts.json")
    require(isinstance(attempts, list) and attempts, "Missing execution attempt history")
    require(attempts[0]["completed_epoch_at_start"] == 0, "The original fit must start from its declared seed")
    for index, attempt in enumerate(attempts):
        completed = attempt["completed_epoch_at_start"]
        require(attempt["attempt"] == index + 1 and type(completed) is int and 0 <= completed <= 32
                and attempt["start_epoch"] == completed + 1
                and attempt["status"] in ("running", "interrupted", "complete"),
                "Invalid execution attempt or recovery epoch")
        elapsed = attempt["elapsed_seconds"]
        require(elapsed is None or (np.isfinite(elapsed) and elapsed >= 0), "Invalid attempt duration")
        require(np.isfinite(attempt["started_unix"]), "Invalid attempt timestamp")
        if "last_committed_epoch" in attempt:
            committed = attempt["last_committed_epoch"]
            require(type(committed) is int and completed <= committed <= 32, "Invalid committed recovery boundary")
        if index and "last_committed_epoch" in attempts[index - 1]:
            require(completed == attempts[index - 1]["last_committed_epoch"], "Resume skipped or repeated a committed epoch")
        if attempt["status"] == "interrupted":
            require(isinstance(attempt.get("error"), str) and bool(attempt["error"])
                    and elapsed is not None, "Caught interruption lacks its error or resource record")
        if attempt["status"] == "complete":
            require(attempt["last_committed_epoch"] == 32 and elapsed is not None,
                    "Completed attempt lacks all epochs")
        if attempt["status"] == "running":
            require(index < len(attempts) - 1 and elapsed is None, "Unfinished attempt cannot complete the study")
    require(attempts[-1]["status"] == "complete" and fit["resumed_from_epoch"] == attempts[-1]["completed_epoch_at_start"],
            "Final fit recovery boundary differs")
    expected = {
        "committed_training_seconds": sum(epoch["training_seconds"] for epoch in history["epochs"]),
        "committed_monitoring_seconds": sum(epoch["monitoring_seconds"] for epoch in history["epochs"]),
        "recorded_attempt_seconds": sum(attempt["elapsed_seconds"] or 0 for attempt in attempts),
        "attempts_with_unknown_elapsed": sum(attempt["elapsed_seconds"] is None for attempt in attempts),
        "attempt_count": len(attempts),
        "peak_cuda_allocated_bytes": max(attempt.get("peak_cuda_allocated_bytes") or 0 for attempt in attempts),
    }
    require(all(np.isfinite(value) and value >= 0 for key, value in expected.items()
                if key.endswith("_seconds")), "Nonfinite committed resource evidence")
    compare_nested(fit["resources"], expected, "fit execution resources")
    return {"attempts": len(attempts), "resumed_from_epoch": fit["resumed_from_epoch"],
            "committed_updates": 1472, "interrupted_attempts": sum(a["status"] == "interrupted" for a in attempts),
            "attempts_with_unknown_elapsed": expected["attempts_with_unknown_elapsed"]}


def verify_checkpoint_metadata(directory, context, fit, history, predictions):
    """Inspect the exact three checkpoints and their recovery linkage."""
    expected = {"latest.pt", "best.pt", "final.pt"}
    require({path.name for path in directory.glob("*.pt")} == expected,
            "Expected only final, best and one rolling recovery checkpoint")
    checkpoint_state = {}
    for name, epoch, selection in (("best.pt", fit["best_epoch"], "best_validation_weighted_mae_earliest_tie"),
                                    ("final.pt", 32, "final_epoch")):
        value = torch.load(directory / name, map_location="cpu", weights_only=False)
        require(value["kind"] == "att_fusion_m4_extra_fit_weights" and value["epoch"] == epoch
                and value["selection"] == selection and value["identity_sha256"] == fit["identity_sha256"]
                and value["variant"] == fit["variant"] and value["seed"] == fit["seed"]
                and value["max_lr"] == fit["max_lr"] and value["target_state"] == context["preprocessing"],
                "Saved weights metadata/selection differs")
        digest = engine.state_dict_sha256(value["state_dict"])
        require(digest == fit["best_state_sha256" if name == "best.pt" else "final_state_sha256"]
                == history["epochs"][epoch - 1]["model_state_sha256"], "Saved model state differs from chosen epoch")
        require(all(not tensor.is_floating_point() or bool(torch.isfinite(tensor).all())
                    for tensor in value["state_dict"].values()), "Nonfinite saved weights")
        checkpoint_state[name] = digest
    receipt = read_json(directory / "latest.json")
    sealed(receipt, "Recovery checkpoint")
    require(receipt["file"] == "latest.pt" and receipt["epoch"] == 32
            and receipt["file_sha256"] == hash_file(directory / "latest.pt")
            and receipt["identity_sha256"] == fit["identity_sha256"], "Rolling recovery receipt differs")
    latest = torch.load(directory / "latest.pt", map_location="cpu", weights_only=False)
    require(latest["kind"] == "att_fusion_m4_extra_fit_recovery"
            and latest["completed_epochs"] == 32 and latest["identity_sha256"] == fit["identity_sha256"]
            and latest["variant"] == fit["variant"] and latest["seed"] == fit["seed"]
            and latest["max_lr"] == fit["max_lr"] and latest["target_state"] == context["preprocessing"]
            and latest["history"] == history, "Rolling recovery identity/history differs")
    require(engine.state_dict_sha256(latest["model_state"]) == checkpoint_state["final.pt"]
            and engine.state_dict_sha256(latest["best_state"]) == checkpoint_state["best.pt"]
            and latest["best_epoch"] == fit["best_epoch"]
            and latest["best_score"] == fit["best_validation_weighted_mae"], "Recovery model selection differs")
    require(latest["scheduler_state"]["last_epoch"] == 1472
            and latest["scheduler_state"]["total_steps"] == 1472
            and all(int(value["step"]) == 1472 for value in latest["optimizer_state"]["state"].values()),
            "Recovery optimizer/scheduler did not complete all updates")
    require(set(latest["rng_state"]) == {"python", "numpy", "torch_cpu", "torch_cuda", "data_generator"}
            and len(latest["rng_state"]["torch_cuda"]) > 0
            and engine.tensor_sha256(latest["rng_state"]["data_generator"]) == fit["final_data_generator_sha256"],
            "Full recovery RNG state is missing or differs")
    for part in PARTITIONS:
        require(np.array_equal(np.stack(latest["predictions"][part]), predictions[part]),
                "Recovery epoch predictions differ from published predictions")


def audit_artifacts(bundle, manifest, context):
    from bp_monitor_att_fusion import exploration_engine as fitting
    require(manifest["identity"] == context["exploration_identity"], "Source/configuration/input/backend identity differs")
    identity = context["exploration_identity"]
    require(read_json(bundle / "config.json") == context["extra_config"]
            and read_json(bundle / "base_config.json") == context["config"]
            and read_json(bundle / "preprocessing.json") == context["preprocessing"],
            "Saved configuration or preprocessing differs")
    require(read_json(bundle / "environment.json") == {
        "backend": context["backend"], "gpu_inventory": context["study_identity"]["gpu_inventory"],
        "installed_distributions": context["study_identity"]["installed_distributions"]},
        "Saved environment/GPU identity differs")
    started_root = read_json(bundle / "started.json")
    sealed(started_root, "Exploration start")
    require(started_root["identity"] == identity, "Root start identity differs")
    require(context["backend"]["device_type"] == "cuda" and context["backend"]["precision"] == "float32"
            and context["backend"]["deterministic_algorithms"] is True, "GPU float32 backend required")
    verify_rows(bundle, context)
    canonical = verify_canonical(bundle, context)
    expected_initial = {}
    for seed in SEEDS:
        prior = context["accepted_m4_manifest"]["stages"][f"matched_global_v1/seed{seed}"]
        expected_initial[seed] = read_json(context["accepted_m4"] / prior["model_path"] / "history.json")["initial_state_sha256"]
    keys = {f"{rate}/{variant}/seed{seed}" for rate in RATES for variant in VARIANTS for seed in SEEDS}
    require(set(manifest["fits"]) == keys, "Exactly 18 declared fits are required")
    paths = {manifest["fits"][key]["path"] for key in keys}
    require(paths == {f"fits/{key}" for key in keys}, "Declared fit paths differ")
    require({str(path.parent.relative_to(bundle)) for path in (bundle / "fits").rglob("manifest.json")} == paths,
            "Additional or missing fitted model manifests")
    predictions, details, initial, maximum = {}, {}, {}, 0.
    for rate_index, rate in enumerate(RATES):
        predictions[rate] = {}
        for variant in VARIANTS:
            predictions[rate][variant] = {}
            for seed in SEEDS:
                key = f"{rate}/{variant}/seed{seed}"
                directory = safe_path(bundle, manifest["fits"][key]["path"])
                fit = verify_file_manifest(directory, "att_fusion_m4_extra_fit", excluded=(".fit.lock",))
                require(hash_file(directory / "manifest.json") == manifest["fits"][key]["manifest_sha256"],
                        "Study fit receipt checksum differs")
                stage = read_json(bundle / "stages" / f"{rate}_{variant}_seed{seed}.json")
                sealed(stage, "Completed fit stage")
                require({key: value for key, value in stage.items() if key != "sha256"} == manifest["fits"][key],
                        "Completed fit stage differs from study receipt")
                external = {"study": identity, "rate_tag": rate, "max_lr": (0.002, 0.004, 0.008)[rate_index],
                            "variant": variant, "seed": seed, "canonical_sha256": hash_json(canonical[seed])}
                started = read_json(directory / "started.json")
                sealed(started, "Fit start")
                require(started["external_identity"] == external
                        and started["external_identity_sha256"] == hash_json(external) == fit["external_identity_sha256"]
                        and started["sha256"] == fit["identity_sha256"]
                        and fit["engine_source_sha256"] == hash_file(Path(fitting.__file__))
                        and started["engine_source_sha256"] == fit["engine_source_sha256"],
                        "Fit source/provenance differs")
                for value in (started, fit):
                    require(value["variant"] == variant and value["seed"] == seed and value["max_lr"] == external["max_lr"]
                            and value["epochs"] == 32 and value["qa_training_only"] is False
                            and value["backend"] == context["backend"], "Fit recipe or backend differs")
                require(started["total_steps"] == 1472 and started["batch_size"] == 64
                        and started["target_state"] == context["preprocessing"]
                        and started["canonical_batch_hashes_sha256"] == hash_json(canonical[seed]["batch_hashes"]),
                        "Fitting inputs or training transform differ")
                require(started["optimizer"] == {"name": "AdamW", "weight_decay": 0.05, "betas": [0.9, 0.999],
                        "eps": 1e-8, "amsgrad": False, "gradient_clip_norm": 1.0}
                        and started["scheduler"] == {"name": "OneCycleLR", "max_lr": external["max_lr"], "total_steps": 1472,
                        "pct_start": 0.15, "anneal_strategy": "cos", "cycle_momentum": True, "base_momentum": 0.85,
                        "max_momentum": 0.95, "div_factor": 25.0, "final_div_factor": 10000.0, "three_phase": False},
                        "Fixed optimizer/scheduler settings differ")
                require(fit["completed_steps"] == fit["scheduled_steps"] == 1472
                        and fit["parameter_count"] == 417218 and fit["canonical_sampled_inputs_exact"] is True
                        and fit["monitoring_preserved_model_and_rng"] is True, "Fit acceptance flags differ")
                for part in PARTITIONS:
                    partition = context["partitions"][part]
                    require(started["partitions"][part] == {"ids": list(partition.ids), "subjects": list(partition.subjects),
                        "targets_sha256": hashlib.sha256(context["targets_by_partition"][part].tobytes()).hexdigest()},
                        "Fit partition/target binding differs")
                with np.load(directory / "predictions.npz", allow_pickle=False) as saved:
                    require(set(saved.files) == set(PARTITIONS), "Prediction partitions differ")
                    prediction = {part: finite(saved[part], (32, len(context["partitions"][part].ids), 2),
                        f"{key}/{part}", "float32").copy() for part in PARTITIONS}
                history = read_json(directory / "history.json")
                require(history["variant"] == variant and history["seed"] == seed
                        and history["max_lr"] == external["max_lr"], "History model identity differs")
                maximum = max(maximum, verify_history(history, prediction, context["targets_by_partition"], canonical[seed], fit))
                attempts = verify_attempts(directory, fit, history)
                if seed in initial:
                    require(initial[seed] == fit["initial_state_sha256"], "Same-seed initialization differs across rate/variant")
                require(fit["initial_state_sha256"] == expected_initial[seed], "Initialization differs from accepted original seed")
                initial[seed] = fit["initial_state_sha256"]
                verify_checkpoint_metadata(directory, context, fit, history, prediction)
                predictions[rate][variant][seed] = prediction
                details[key] = {"manifest_sha256": hash_file(directory / "manifest.json"),
                    "best_epoch": fit["best_epoch"], "final_epoch": 32, "sampled_inputs_exact": True,
                    "initial_state_sha256": fit["initial_state_sha256"], "execution": attempts}
    return predictions, details, maximum



def audit_technical_incident(bundle, manifest, context):
    """Bind every interrupted fit attempt to retained epoch recovery evidence."""
    repeated = {}
    for key, entry in manifest["fits"].items():
        attempts = read_json(safe_path(bundle, entry["path"]) / "attempts.json")
        if len(attempts) > 1:
            repeated[key] = attempts
    if not repeated:
        return {"used": False, "discarded_uncommitted_optimizer_updates": 0}
    directories = sorted(path for path in bundle.parent.glob("input_mismatch_diagnostic*") if path.is_dir())
    require(directories, "Missing or invalid retained incident evidence")
    observed, records = set(), []
    for directory in directories:
        relocation = read_json(directory / "relocation.json")
        original_fit = safe_path(ROOT, relocation["original_path"]).parent
        matches = [key for key, value in manifest["fits"].items()
                   if safe_path(bundle, value["path"]) == original_fit]
        require(len(matches) == 1 and matches[0] in repeated,
                "Retained technical incident does not identify an interrupted study fit")
        key = matches[0]
        record = _audit_one_incident(bundle, manifest, context, directory, key, repeated[key])
        binding = (key, record["interrupted_attempt"])
        require(binding not in observed, "Duplicate technical incident attempt receipt")
        observed.add(binding)
        records.append(record)
    expected = {(key, index + 1) for key, attempts in repeated.items() for index in range(len(attempts) - 1)}
    require(observed == expected, "An interrupted attempt lacks complete incident evidence")
    return {"used": True, "incident_count": len(records), "incidents": records,
            "discarded_uncommitted_optimizer_updates": sum(row["discarded_uncommitted_optimizer_updates"] for row in records)}


def _audit_one_incident(bundle, manifest, context, directory, key, attempts):
    require(directory.is_dir() and not any(path.is_symlink() for path in directory.rglob("*")),
            "Missing or invalid retained incident evidence")
    inventory = {str(path.relative_to(directory)): hash_file(path) for path in directory.rglob("*") if path.is_file()}
    replay_paths = list(directory.glob("replay_step*.json"))
    require(len(replay_paths) == 1, "Each incident requires exactly one diagnosis receipt")
    replay = read_json(replay_paths[0])
    failure, committed = replay["failure_at_step"], replay["committed_epochs"]
    require(type(failure) is int and type(committed) is int and 0 < committed < 32
            and committed * 46 < failure <= (committed + 1) * 46,
            "Incident update lies outside its uncommitted epoch")
    committed_updates, discarded = committed * 46, failure - 1 - committed * 46
    matching_attempts = [index for index, attempt in enumerate(attempts[:-1])
        if attempt["status"] == "interrupted" and f"step {failure};" in attempt["error"]
        and attempt["last_committed_epoch"] == committed]
    require(len(matching_attempts) == 1, "Diagnosis does not identify exactly one interrupted attempt")
    attempt_index = matching_attempts[0]
    require(attempts[attempt_index + 1]["completed_epoch_at_start"] == committed,
            "Recorded incident does not match exact committed-epoch continuation")
    relocation = read_json(directory / "relocation.json")
    fit_directory = safe_path(bundle, manifest["fits"][key]["path"])
    original = fit_directory / f"mismatch_step{failure}.pt"
    retained = safe_path(ROOT, relocation["retained_path"])
    digest = hash_file(retained)
    require(relocation["kind"] == "m4_extra_incident_artifact_relocation"
            and safe_path(ROOT, relocation["original_path"]) == original.resolve()
            and retained == (directory / f"retained_fit_mismatch_step{failure}.pt").resolve()
            and not original.exists() and relocation["sha256"] == digest
            == hash_file(directory / f"original_mismatch_step{failure}.pt") == replay["source_sha256"]
            == replay["diagnostic_copy_sha256"], "Incident relocation changed or lost diagnostic evidence")
    require(replay["kind"] == f"m4_extra_step{failure}_read_only_diagnosis"
            and replay["status"] == "passed_replay_root_cause_unknown"
            and replay["source_unchanged"] is True and replay["training_performed"] is False
            and replay["committed_updates"] == committed_updates
            and replay["discarded_uncommitted_optimizer_updates"] == discarded
            and replay["failure_before_optimizer_update"] is True
            and replay["saved_batch_rehash_matches_canonical"] is True
            and replay["saved_batch_rehash_differs_from_recorded_transient"] is True
            and replay["root_cause"].startswith("Unknown.")
            and replay["script_sha256"] == hash_file(directory / f"replay_step{failure}.py"),
            "Incident scope, replay evidence or unknown-cause disclosure differs")
    seed = read_json(fit_directory / "manifest.json")["seed"]
    canonical = read_json(bundle / "canonical" / f"seed{seed}.json")
    diagnostic = torch.load(retained, map_location="cpu", weights_only=False)
    require(diagnostic["step"] == failure and diagnostic["epoch"] == committed + 1
            and diagnostic["expected"] == canonical["batch_hashes"][failure - 1] == replay["canonical_expected"]
            == replay["saved_diagnostic_batch_rehash"] == engine.batch_sha256(diagnostic["batch"])
            and diagnostic["actual"] == replay["recorded_transient_actual"] != diagnostic["expected"],
            "Retained batch does not match the canonical input or recorded transient incident")
    require(len(replay["replays"]) == 2, "Both original read-only diagnosis replays are required")
    for index, record in enumerate(replay["replays"]):
        require(record["repeat"] == index and record["step"] == failure
                and record["batch_sha256"] == diagnostic["expected"]
                and all(record[name] is True for name in (f"first{failure}_canonical_hashes_exact",
                    "generator_before_batch_exact", "generator_after_batch_exact", "generator_epoch_start_exact"))
                and set(record["keys"]) == set(diagnostic["batch"]), "Original diagnosis replay differs")
        for name, value in diagnostic["batch"].items():
            evidence = record["keys"][name]
            require(evidence["values_exact"] is True, "Original diagnosis input comparison differs")
            if isinstance(value, torch.Tensor):
                require(evidence["raw_bytes_exact"] is True
                        and evidence["saved_sha256"] == evidence["replayed_sha256"] == engine.tensor_sha256(value)
                        and evidence["dtype"] == str(value.dtype) and evidence["shape"] == list(value.shape)
                        and (not value.is_floating_point() or evidence["signbits_exact"] is True),
                        "Retained diagnostic tensor evidence differs")
    preserved = directory / f"pre_resume_epoch{committed}"
    snapshot = read_json(preserved / "snapshot.json")
    require(snapshot["kind"] == f"m4_extra_preresume_epoch{committed}_snapshot"
            and snapshot["source_unchanged"] is True and snapshot["training_performed"] is False
            and Path(snapshot["source"]).resolve() == fit_directory.resolve(),
            "Original recovery checkpoint snapshot identity differs")
    require({str(path.relative_to(preserved)) for path in preserved.rglob("*") if path.is_file()}
            == set(snapshot["files"]) | {"snapshot.json"}, "Original recovery snapshot inventory differs")
    for name, expected in snapshot["files"].items():
        require(hash_file(safe_path(preserved, name)) == expected, "Original recovery checkpoint evidence changed")
    original_receipt = read_json(preserved / "latest.json")
    sealed(original_receipt, "Original committed recovery checkpoint")
    require(original_receipt["epoch"] == committed and original_receipt["file_sha256"] == hash_file(preserved / "latest.pt")
            and hash_file(preserved / "started.json") == hash_file(fit_directory / "started.json")
            and read_json(preserved / "attempts.json") == attempts[:attempt_index + 1], "Original recovery provenance differs")
    old = torch.load(preserved / "latest.pt", map_location="cpu", weights_only=False)
    old_history, history = read_json(preserved / "history.json"), read_json(fit_directory / "history.json")
    require(old["completed_epochs"] == committed and old["history"] == old_history
            and len(old_history["epochs"]) == committed and len(old_history["steps"]) == committed_updates
            and old_history["epochs"] == history["epochs"][:committed]
            and old_history["steps"] == history["steps"][:committed_updates]
            and old_history["sampled_data_sha256"] == history["sampled_data_sha256"][:committed_updates]
            and engine.state_dict_sha256(old["model_state"]) == history["epochs"][committed - 1]["model_state_sha256"]
            and old["scheduler_state"]["last_epoch"] == committed_updates
            and torch.equal(old["rng_state"]["data_generator"], diagnostic["generator_epoch_start"]),
            "Final run did not preserve the exact committed epoch prefix")
    with np.load(preserved / "predictions.npz", allow_pickle=False) as first, np.load(fit_directory / "predictions.npz", allow_pickle=False) as final:
        require(all(np.array_equal(first[name], final[name][:committed]) for name in PARTITIONS),
                "Final run changed the committed epoch predictions")
    # A third independent data-only reconstruction checks all actual values,
    # raw bytes and generator positions. It performs no model update/inference.
    from bp_monitor_att_fusion.sampling import epoch_batches, make_data_generator
    generator, step = make_data_generator(seed), 0
    for epoch in range(1, committed + 2):
        epoch_start = generator.get_state().clone()
        batches = iter(epoch_batches(context["partitions"]["train"], generator=generator, batch_size=64, device="cpu"))
        while step < failure:
            before = generator.get_state().clone()
            try:
                batch = next(batches)
            except StopIteration:
                break
            step += 1
            require(engine.batch_sha256(batch) == canonical["batch_hashes"][step - 1],
                    "Independent incident replay input digest differs")
            if step == failure:
                require(torch.equal(before, diagnostic["generator_before_batch"])
                        and torch.equal(generator.get_state(), diagnostic["generator_after_batch"])
                        and torch.equal(epoch_start, diagnostic["generator_epoch_start"]), "Independent incident RNG replay differs")
                for name, expected in diagnostic["batch"].items():
                    actual = batch[name]
                    if isinstance(expected, torch.Tensor):
                        require(actual.dtype == expected.dtype and actual.shape == expected.shape
                                and actual.contiguous().numpy().tobytes() == expected.contiguous().numpy().tobytes(),
                                "Independent incident raw tensor replay differs")
                    else:
                        require(actual == expected, "Independent incident recording metadata differs")
                break
        if step == failure:
            break
    require(step == failure, "Independent incident replay did not reach the interrupted batch")
    require(inventory == {str(path.relative_to(directory)): hash_file(path) for path in directory.rglob("*") if path.is_file()},
            "Incident evidence changed during read-only verification")
    return {"fit": key, "interrupted_attempt": attempt_index + 1, "directory": str(directory), "files": inventory,
            "committed_checkpoint_epoch": committed, "failure_before_update": failure,
            "discarded_uncommitted_optimizer_updates": discarded,
            "independent_input_replay_exact_through_failure": True, "committed_epoch_prefix_preserved_exact": True,
            "root_cause": "unknown; serialized inputs and RNG states reproduce canonical data, not the transient hash"}


def replay_checkpoints(bundle, manifest, context, predictions):
    from bp_monitor_att_fusion import exploration_engine as fitting
    checks = {}
    for rate in RATES:
        for variant in VARIANTS:
            for seed in SEEDS:
                key = f"{rate}/{variant}/seed{seed}"
                directory = safe_path(bundle, manifest["fits"][key]["path"])
                fit = read_json(directory / "manifest.json")
                checks[key] = {}
                for name, epoch in (("final.pt", 32), ("best.pt", fit["best_epoch"])):
                    print(f"Independent GPU replay {key}/{name}, epoch {epoch}", flush=True)
                    model = fitting.load_checkpoint(directory / name, device=context["backend"]["device"])
                    checks[key][name] = {}
                    for part in PARTITIONS:
                        actual = engine.predict(model, context["partitions"][part], context["preprocessing"],
                                                device=context["backend"]["device"])
                        expected = predictions[rate][variant][seed][part][epoch - 1]
                        require(actual.dtype == np.float32 and np.array_equal(actual, expected),
                                f"Saved-model {part} prediction replay differs: {key}/{name}")
                        checks[key][name][part] = {"exact": True, "rows": len(actual),
                            "prediction_sha256": engine.tensor_sha256(torch.from_numpy(actual))}
                    del model
    return checks


def preservation(before_path):
    before = read_json(before_path)
    require(len(before["files"]) == 4700 and len(before["packages"]) == 63,
            "Unexpected pre-exploration preservation scope")
    for name, digest in before["files"].items():
        require(hash_file(safe_path(ROOT, name)) == digest, f"Historical file changed: {name}")
    installed = {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()
                 if not Path(dist.locate_file("")).resolve().is_relative_to(ROOT)}
    require(installed == before["packages"], "Installed packages changed from preservation snapshot")
    return {"files": len(before["files"]), "packages": len(installed), "unchanged": True,
            "snapshot_sha256": hash_file(before_path),
            "package_scope": "Installed environment distributions; repository-local metadata excluded"}


def verify_report_metadata(report, expected):
    require(report["kind"] == "att_fusion_m4_extra_analysis" and report["stage"] == "development_selection"
            and report["counts"] == {"train_recordings": 2896, "validation_recordings": 724,
                "validation_subjects": 180, "rates": 3, "variants": 2, "seeds_per_condition": 3,
                "epochs_per_fit": 32, "fits": 18}, "Report scope differs")
    require(set(report["contrasts"]) == {name for name, _, _ in contrast_specs()}
            and "decision" not in report, "Unexpected contrasts or automatic advancement gate")
    require(report["metric_definition"]["weights"] == [0.6, 0.4]
            and report["metric_definition"]["target_order"] == ["sbp", "dbp"]
            and report["metric_definition"]["postprocessing"] == "none"
            and report["checkpoint_policy"]["primary"] == "fixed_final_epoch_32"
            and report["checkpoint_policy"]["selection_tolerance"] == 1e-9
            and report["checkpoint_policy"]["early_stopping"] is False, "Metric/checkpoint policy differs")
    bootstrap = report["bootstrap"]
    require(bootstrap["draws"] == 10000 and bootstrap["seed"] == 20261012
            and bootstrap["unit"] == "subject" and bootstrap["subjects_per_draw"] == 180
            and bootstrap["subject_order"] == "sorted_distinct_subject_ids"
            and bootstrap["same_draws_for_all_contrasts"] is True and bootstrap["replacement"] is True
            and bootstrap["array_columns"] == list(METRICS)
            and bootstrap["weighting"] == "recordings_with_sampled_subject_multiplicity"
            and bootstrap["interval_method"] == "percentile_2.5_97.5_linear"
            and bootstrap["multiplicity_adjustment"] == "none_pointwise_intervals", "Bootstrap specification differs")
    ranking = [{"rate": rate, "max_learning_rate": (0.002, 0.004, 0.008)[index],
                "mean_architecture_final_weighted_mae": float(np.mean([
                    expected["rates"][rate]["variants"][variant]["ensemble"]["final"]["validation"]["weighted_mae"]
                    for variant in VARIANTS], dtype=np.float64))}
               for index, rate in enumerate(RATES)]
    ranking.sort(key=lambda row: (row["mean_architecture_final_weighted_mae"], row["max_learning_rate"]))
    compare_nested(report["common_rate_ranking"], {"rows": ranking, "automatic_promotion": False, "m5_recipe_selected": False})


def verify(bundle, output, *, prepared=None, config_path=None, device="cuda:0", cuda_acceptance=None,
           extra_cuda_acceptance=None, preservation_before=None, data_root=None, cache_dir=None, split_path=None):
    from bp_monitor_att_fusion import exploration, exploration_engine as fitting, model_runs
    bundle, output = Path(bundle).resolve(), Path(output).resolve()
    require(not output.exists() or (output.is_dir() and not any(output.iterdir())), "Verification needs a fresh output directory")
    manifest = verify_file_manifest(bundle, "att_fusion_m4_extra_study")
    config_path = exploration.DEFAULT_EXTRA_CONFIG if config_path is None else Path(config_path)
    prepared = exploration.DEFAULT_PREPARED if prepared is None else Path(prepared)
    with ExitStack() as guards:
        for module, name in ((engine, "fit_model"), (fitting, "fit_run"), (fitting, "_fit_impl"),
                             (data, "fit_preprocessing"), (preparation, "fit_preprocessing")):
            guards.enter_context(patch.object(module, name, side_effect=AssertionError("Independent verification cannot fit")))
        context = exploration.load_context(prepared, config_path=config_path, device=device, cuda_acceptance=cuda_acceptance,
            data_root=data_root, cache_dir=cache_dir, split_path=split_path)
        model_runs._guard_output(output, context, bundle)
        require(manifest["identity"] == context["exploration_identity"], "Current provenance differs from the study")
        before = ROOT / context["extra_config"]["preservation_before"] if preservation_before is None else Path(preservation_before)
        preserved = preservation(before)
        prerequisite = verify_extra_cuda_acceptance(bundle, context, extra_cuda_acceptance)
        with output_lock(output):
            require(not output.exists() or (output.is_dir() and not any(output.iterdir())), "Verification output is not fresh")
            predictions, fits, history_error = audit_artifacts(bundle, manifest, context)
            incident = audit_technical_incident(bundle, manifest, context)
            independent, arrays = independent_analysis(predictions, context["targets_by_partition"], context["subjects"])
            report = read_json(bundle / "metrics.json")
            verify_report_metadata(report, independent)
            summary_error = compare_nested(report, independent)
            bootstrap_error = verify_array_artifacts(bundle, arrays)
            replays = replay_checkpoints(bundle, manifest, context, predictions)
            require(verify_file_manifest(bundle, "att_fusion_m4_extra_study") == manifest, "Study changed during verification")
            require(preservation(before) == preserved, "Preservation changed during verification")
            for record in incident.get("incidents", []):
                directory = Path(record["directory"])
                require(record["files"] == {str(path.relative_to(directory)): hash_file(path)
                    for path in directory.rglob("*") if path.is_file()},
                    "Retained technical incident changed during model replay")
            output.mkdir(parents=True, exist_ok=True)
            for name, array in arrays.items():
                if name.startswith("bootstrap/"):
                    path = output / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("xb") as handle:
                        np.save(handle, array, allow_pickle=False)
            result = {"schema_version": 1, "kind": "att_fusion_m4_extra_independent_verification", "status": "passed",
                "created_utc": datetime.now(timezone.utc).isoformat(), "study": str(bundle),
                "study_manifest_sha256": hash_file(bundle / "manifest.json"),
                "verification_script_sha256": hash_file(Path(__file__)),
                "fits": 18, "weight_checkpoints_replayed": 36, "partition_replays": 72,
                "epochs_per_fit": 32, "updates_per_fit": 1472, "training_performed": False,
                "preprocessing_fitted": False, "original_targets_and_partition_ids_exact": True,
                "canonical_inputs_and_seed_initialization_exact": True, "all_saved_model_predictions_exact": True,
                "best_selection_rule": "earliest_epoch_with_improvement_strictly_greater_than_1e-9",
                "independent_bootstrap": {"draws_per_contrast": 10000, "contrasts": 7,
                    "metrics": list(METRICS), "method": "explicit_sampled_subject_recording_row_expansion",
                    "absolute_tolerance": ATOL, "maximum_array_difference": bootstrap_error},
                "maximum_history_metric_difference": history_error, "maximum_summary_metric_difference": summary_error,
                "backend": context["backend"], "preservation": preserved, "cuda_prerequisite": prerequisite,
                "technical_incident": incident, "model_receipts": fits,
                "checkpoint_replays": replays, "files": {str(path.relative_to(output)): hash_file(path)
                    for path in output.rglob("*") if path.is_file()}}
            result["sha256"] = hash_json(result)
            atomic_json(output / "verification.json", result)
            return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", "--bundle", dest="study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cuda-acceptance", type=Path)
    parser.add_argument("--extra-cuda-acceptance", type=Path)
    parser.add_argument("--preservation-before", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--split", type=Path)
    args = parser.parse_args()
    result = verify(args.study, args.output, prepared=args.prepared, config_path=args.config,
        device=args.device, cuda_acceptance=args.cuda_acceptance, extra_cuda_acceptance=args.extra_cuda_acceptance,
        preservation_before=args.preservation_before,
        data_root=args.data_root, cache_dir=args.cache, split_path=args.split)
    print(json.dumps({"status": result["status"], "output": str(args.output.resolve())}, indent=2))


if __name__ == "__main__":
    main()
