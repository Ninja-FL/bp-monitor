#!/usr/bin/env python3
"""Independently audit completed M4 models, predictions and subject bootstrap.

No fit is dispatched. Numerical verification expands each sampled subject back
to all original recording rows rather than using the production comparison's
subject sufficient statistics. Absolute comparison tolerance is 1e-10 mmHg;
identity, saved prediction arrays and checkpoint checksums require exactness.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_att_fusion import data, engine, preparation
from bp_monitor_att_fusion.runtime import (DEFAULT_CONFIG, atomic_json, configuration,
    hash_file, hash_json, output_lock, read_json)

VARIANTS = ("matched_global_v1", "temporal_patch_v1")
SEEDS = (0, 1, 2)
METRICS = ("sbp_mae", "dbp_mae", "weighted_mae")
ATOL = 1e-10
HISTORICAL_BUNDLE_SHA256 = "369494637b8bd7a80fcaee6aae6ac7be7d0d99232374e89f3e89398ec108403a"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_array(value, shape, name, *, dtype=None):
    array = np.asarray(value)
    require(array.shape == shape and np.issubdtype(array.dtype, np.floating)
            and np.isfinite(array).all(), f"Invalid {name} shape, type or values")
    if dtype is not None:
        require(array.dtype == dtype, f"Invalid {name} precision")
    return array


def independent_metrics(targets, prediction):
    """Compute each target separately in float64, then the declared weighted sum."""
    target = np.asarray(targets, dtype=np.float64)
    values = finite_array(prediction, target.shape, "prediction").astype(np.float64)
    require(target.ndim == 2 and target.shape[1] == 2 and len(target) > 0
            and np.isfinite(target).all(), "Invalid targets")
    sbp = float(np.abs(values[:, 0] - target[:, 0]).mean(dtype=np.float64))
    dbp = float(np.abs(values[:, 1] - target[:, 1]).mean(dtype=np.float64))
    return {"sbp_mae": sbp, "dbp_mae": dbp, "weighted_mae": 0.6 * sbp + 0.4 * dbp}


def independent_decision(interval, per_seed, ensemble):
    epsilon = 1e-9
    improving = sum(float(value) < -epsilon for value in per_seed)
    checks = {
        "upper_ci_below_negative_tolerance": bool(interval[1] < -epsilon),
        "at_least_two_seed_improvements": bool(improving >= 2),
        "neither_target_worsens": bool(ensemble["sbp_mae"] <= epsilon and ensemble["dbp_mae"] <= epsilon),
        "lower_ci_above_positive_tolerance": bool(interval[0] > epsilon),
    }
    promising = checks["upper_ci_below_negative_tolerance"] and checks["at_least_two_seed_improvements"] and checks["neither_target_worsens"]
    outcome = "promising" if promising else ("negative" if checks["lower_ci_above_positive_tolerance"] else "inconclusive")
    return {"outcome": outcome, "improving_seed_count": improving, "checks": checks}


def independent_statistics(predictions, targets, subjects, historical=None, *, draws=10000):
    """Recompute ensembles and bootstrap by expanding sampled recording indices."""
    target = np.asarray(targets, dtype=np.float64)
    require(target.ndim == 2 and target.shape[1] == 2 and len(target) > 0
            and np.isfinite(target).all(), "Invalid targets")
    require(len(subjects) == len(target) and all(isinstance(subject, str) and subject for subject in subjects),
            "Invalid subject assignments")
    require(set(predictions) == set(VARIANTS), "Independent verification requires both variants")
    require(type(draws) is int and draws > 0, "Invalid bootstrap draw count")
    ensemble, results = {}, {}
    for variant in VARIANTS:
        require(set(predictions[variant]) == set(SEEDS), "Independent verification requires seeds 0, 1 and 2")
        arrays = [finite_array(predictions[variant][seed], target.shape, "seed prediction").astype(np.float64)
                  for seed in SEEDS]
        ensemble[variant] = (arrays[0] + arrays[1] + arrays[2]) / 3.0
        results[variant] = {"per_seed": {str(seed): independent_metrics(target, arrays[seed]) for seed in SEEDS},
                            "ensemble": independent_metrics(target, ensemble[variant])}
    per_seed = {str(seed): {name: results[VARIANTS[1]]["per_seed"][str(seed)][name]
                                - results[VARIANTS[0]]["per_seed"][str(seed)][name]
                           for name in METRICS} for seed in SEEDS}
    difference = {name: results[VARIANTS[1]]["ensemble"][name] - results[VARIANTS[0]]["ensemble"][name]
                  for name in METRICS}
    ordered = sorted(set(subjects))
    membership = np.asarray(subjects)
    groups = [np.flatnonzero(membership == subject) for subject in ordered]
    sampled = np.random.default_rng(20261012).integers(0, len(groups), size=(draws, len(groups)))
    absolute = {variant: np.abs(ensemble[variant] - target) for variant in VARIANTS}
    delta = np.empty(draws, dtype=np.float64)
    for i, draw in enumerate(sampled):
        rows = np.concatenate([groups[int(subject)] for subject in draw])
        # Separate target means make the recording weights explicit, including
        # repeated subjects and unequal 4/5-record clusters.
        g = absolute[VARIANTS[0]][rows].mean(axis=0, dtype=np.float64)
        t = absolute[VARIANTS[1]][rows].mean(axis=0, dtype=np.float64)
        delta[i] = (0.6 * t[0] + 0.4 * t[1]) - (0.6 * g[0] + 0.4 * g[1])
    interval = np.quantile(delta, [0.025, 0.975], method="linear").tolist()
    result = {"variants": results, "contrast": {"per_seed": per_seed, "ensemble": difference,
        "interval95": interval, "decision": independent_decision(interval,
            [per_seed[str(seed)]["weighted_mae"] for seed in SEEDS], difference)},
        "historical": None if historical is None else independent_metrics(target, historical)}
    return result, delta, ensemble


def compare_numbers(actual, expected, label):
    a, b = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and np.allclose(a, b, atol=ATOL, rtol=0), f"Independent numerical mismatch: {label}")
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def verify_statistics(report, independent, deltas, saved_deltas):
    differences = []
    for variant in VARIANTS:
        for scope in [str(seed) for seed in SEEDS] + ["ensemble"]:
            left = report["variants"][variant]["ensemble"] if scope == "ensemble" else report["variants"][variant]["per_seed"][scope]
            right = independent["variants"][variant]["ensemble"] if scope == "ensemble" else independent["variants"][variant]["per_seed"][scope]
            differences.append(compare_numbers([left[name] for name in METRICS], [right[name] for name in METRICS], f"{variant}/{scope}"))
    for scope in [str(seed) for seed in SEEDS] + ["ensemble"]:
        left = report["contrast"]["ensemble"] if scope == "ensemble" else report["contrast"]["per_seed"][scope]
        right = independent["contrast"]["ensemble"] if scope == "ensemble" else independent["contrast"]["per_seed"][scope]
        differences.append(compare_numbers([left[name] for name in METRICS], [right[name] for name in METRICS], f"contrast/{scope}"))
    differences.append(compare_numbers(report["contrast"]["bootstrap"]["interval95"], independent["contrast"]["interval95"], "interval"))
    differences.append(compare_numbers(saved_deltas, deltas, "10,000 bootstrap draws"))
    for key, value in independent["contrast"]["decision"].items():
        require(report["contrast"]["decision"][key] == value, f"Independent decision differs: {key}")
    if independent["historical"] is not None:
        differences.append(compare_numbers([report["historical"]["metrics"][name] for name in METRICS],
            [independent["historical"][name] for name in METRICS], "historical metrics"))
    return max(differences)


def safe_path(directory, name):
    require(isinstance(name, str) and not Path(name).is_absolute(), "Artifact path must be relative")
    path = (directory / name).resolve()
    require(path.is_relative_to(directory.resolve()), "Artifact path escapes bundle")
    return path


def verify_manifest(directory):
    """Independently verify the complete nested study file inventory."""
    path = directory / "manifest.json"
    require(path.is_file(), "A complete M4 study is required before numerical verification")
    manifest = read_json(path)
    require(manifest.get("kind") == "att_fusion_m4_study" and manifest.get("status") == "complete",
            "Incomplete or incompatible study")
    require(manifest.get("manifest_sha256") == hash_json({key: value for key, value in manifest.items() if key != "manifest_sha256"}),
            "Study manifest checksum differs")
    files = manifest.get("files")
    require(isinstance(files, dict), "Invalid study file inventory")
    actual = {str(path.relative_to(directory)) for path in directory.rglob("*") if path.is_file()}
    require(actual == set(files) | {"manifest.json"}, "Study file inventory differs")
    for name, digest in files.items():
        path = safe_path(directory, name)
        require(path.is_file() and hash_file(path) == digest, f"Study artifact checksum differs: {name}")
    return manifest


def _csv_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _fresh(path):
    require(not path.exists() or (path.is_dir() and not any(path.iterdir())), "Verification output exists; use a fresh directory")


def _sealed(value, label):
    require(value.get("sha256") == hash_json({key: item for key, item in value.items() if key != "sha256"}),
            f"{label} checksum differs")


def _file_binding(directory, manifest):
    require(manifest.get("manifest_sha256") == hash_json({key: value for key, value in manifest.items() if key != "manifest_sha256"}),
            "Model manifest checksum differs")
    actual = {str(path.relative_to(directory)) for path in directory.rglob("*") if path.is_file()}
    require(actual == set(manifest["files"]) | {"manifest.json"}, "Model file inventory differs")
    for name, digest in manifest["files"].items():
        require(hash_file(safe_path(directory, name)) == digest, f"Model file checksum differs: {name}")


def _historical_reference(config, ids, subjects, targets):
    base = ROOT / config["historical_run"] / "development"
    require(hash_file(base / "bundle.json") == HISTORICAL_BUNDLE_SHA256, "Historical anchor bundle changed")
    bundle = read_json(base / "bundle.json")
    for name in ("validation_predictions.csv", "validation_predictions.npz"):
        require(hash_file(base / name) == bundle["files"][name], "Historical prediction checksum differs")
    rows = _csv_rows(base / "validation_predictions.csv")
    require(len(rows) == len(ids) and len({row["ID"] for row in rows}) == len(ids), "Historical inventory differs")
    require([row["ID"] for row in rows] == bundle["recording_ids"], "Historical NPZ row identity differs")
    lookup = {row["ID"]: index for index, row in enumerate(rows)}
    require(set(lookup) == set(ids), "Historical IDs differ from frozen validation")
    order = [lookup[recording] for recording in ids]
    require([rows[index]["pid"] for index in order] == list(subjects), "Historical subject alignment differs")
    original_targets = np.array([[float(rows[index][name]) for name in ("sbp", "dbp")] for index in order], dtype=np.float64)
    require(np.array_equal(original_targets, targets), "Historical targets differ from original cache labels")
    with np.load(base / "validation_predictions.npz", allow_pickle=False) as stored:
        prediction = finite_array(stored["fusion"], (len(ids), 2), "historical raw fusion", dtype=np.dtype("float32"))[order].copy()
    return prediction, {"bundle_sha256": HISTORICAL_BUNDLE_SHA256,
        "predictions_sha256": hash_file(base / "validation_predictions.npz"), "original_targets_exact": True}


def audit_recovery(directory, manifest, histories):
    """Audit optional technical-restart lineage without reading excluded scores.

    This incident-specific check establishes one additional same-seed fit, five
    byte-identical retained fits, and preservation of all original evidence.
    Repeated canonical data draws do not establish the transient failure's cause.
    """
    receipt_path = directory / "recovery.json"
    if not receipt_path.exists():
        return {"used": False}
    receipt = read_json(receipt_path)
    _sealed(receipt, "Recovery")
    identity = manifest["identity"]
    require(receipt.get("schema_version") == 1 and receipt.get("kind") == "att_fusion_m4_technical_recovery"
            and receipt.get("status") == "prepared" and receipt.get("training_performed") is False
            and receipt.get("validation_scores_computed") is False
            and receipt.get("root_cause") == "unresolved; original anomalous batch tensors unavailable",
            "Recovery scope or unresolved-cause disclosure differs")
    require(receipt["study_identity_sha256"] == hash_json(identity)
            and receipt["model_sources"] == identity["model_sources"]
            and receipt["study_sources"] == identity["study_sources"]
            and receipt["recovery_script_sha256"] == hash_file(ROOT / "scripts/recover_track1_att_fusion_m4.py"),
            "Recovery scientific identity or helper source differs")
    original = Path(receipt["original_study"])
    require(original.is_absolute() and original.is_dir() and original.resolve() != directory.resolve()
            and not original.resolve().is_relative_to(directory.resolve())
            and not directory.resolve().is_relative_to(original.resolve()), "Recovery original root is not separate")
    original_files = receipt["original_files"]
    require(receipt["original_files_sha256"] == hash_json(original_files), "Recovery original inventory hash differs")
    actual = {str(path.relative_to(original)) for path in original.rglob("*") if path.is_file()}
    require(actual == set(original_files), "Recovery original file inventory changed")
    for name, digest in original_files.items():
        require(hash_file(safe_path(original, name)) == digest, f"Recovery original file changed: {name}")
    require(not any(name in original_files for name in ("manifest.json", "metrics.json", "bootstrap_delta.npy")),
            "Recovery original study had already been scored or completed")
    original_started = read_json(original / "started.json")
    _sealed(original_started, "Original study start")
    require(original_started["identity"] == identity, "Recovery changed the original scientific identity")
    evidence = {}
    for name in ("failure_record", "canonical_data_replay"):
        binding = receipt[name]
        path = Path(binding["path"])
        require(path.is_absolute() and path.is_file() and hash_file(path) == binding["sha256"],
                f"Recovery evidence changed: {name}")
        evidence[name] = read_json(path)
    failure, replay = evidence["failure_record"], evidence["canonical_data_replay"]
    require(failure.get("files") == original_files and failure.get("kind") == "technical_pairing_guard_failure"
            and failure.get("all_six_final_fits_complete") is True and failure.get("validation_scores_computed") is False
            and failure.get("study_manifest_created") is False and failure.get("guard_weakened") is False,
            "Recovery pre-scoring failure evidence differs")
    mismatch = failure["mismatch"]
    require({key: mismatch.get(key) for key in ("seed", "step", "epoch", "batch_in_epoch")}
            == {"seed": 0, "step": 291, "epoch": 7, "batch_in_epoch": 15}, "Recovery incident differs")
    require(replay.get("status") == "completed" and replay.get("training_performed") is False
            and replay.get("validation_metrics_computed") is False and replay.get("backend") == identity["backend"]
            and replay.get("source") == identity["model_sources"], "Recovery canonical replay provenance differs")

    expected = {f"{variant}/seed{seed}" for variant in VARIANTS for seed in SEEDS}
    excluded = "matched_global_v1/seed0"
    retained = receipt["retained_stages"]
    require(set(manifest["stages"]) == expected and set(retained) == expected - {excluded},
            "Recovery must retain exactly five of six selected stages")
    require(receipt["planned_restart"] == {"variant": VARIANTS[0], "seed": 0,
            "additional_full_fits": 1, "settings_changed": False}, "Recovery restart budget or settings differ")
    original_histories, original_stages = {}, {}
    expected_copied = {"started.json", "config.json", "environment.json", "locations.json"}
    for variant in VARIANTS:
        for seed in SEEDS:
            key = f"{variant}/seed{seed}"
            stage_name = f"stages/{variant}_seed{seed}.json"
            stage = read_json(original / stage_name)
            _sealed(stage, "Original stage")
            require(stage["variant"] == variant and stage["seed"] == seed and stage["status"] == "complete",
                    "Recovery original stage identity differs")
            model_path = safe_path(original, stage["model_path"])
            prediction_path = safe_path(original, stage["prediction_path"])
            require(hash_file(model_path / "manifest.json") == stage["model_manifest_sha256"]
                    and hash_file(prediction_path / "prediction.json") == stage["prediction_receipt_sha256"],
                    "Recovery original stage receipt bindings differ")
            model_manifest = read_json(model_path / "manifest.json")
            _file_binding(model_path, model_manifest)
            require(model_manifest["status"] == "complete" and model_manifest["final_epoch_checkpoint"] is True
                    and model_manifest["completed_updates"] == 368
                    and model_manifest["identity"]["variant"] == variant and model_manifest["identity"]["seed"] == seed
                    and model_manifest["identity"]["run_kind"] == "development",
                    "Recovery original fit was not a complete frozen development fit")
            original_histories[key] = read_json(model_path / "history.json")
            original_stages[key] = stage
            if key == excluded:
                continue
            binding = retained[key]
            require(binding["stage_path"] == stage_name and binding["stage_sha256"] == hash_file(original / stage_name)
                    and binding["stage_sha256"] == hash_file(directory / stage_name)
                    and binding["model_manifest_sha256"] == stage["model_manifest_sha256"]
                    and binding["prediction_receipt_sha256"] == stage["prediction_receipt_sha256"]
                    and manifest["stages"][key] == stage, "Recovery retained stage differs from original")
            expected_copied.add(stage_name)
            prefixes = (f"models/{variant}/seed{seed}/", f"validation/{variant}/seed{seed}/")
            expected_copied.update(name for name in original_files if name.startswith(prefixes))
    copied = receipt["copied_files"]
    require(set(copied) == expected_copied, "Recovery copied inventory is not exactly five retained stages and metadata")
    for name, digest in copied.items():
        require(original_files[name] == digest and hash_file(safe_path(directory, name)) == digest,
                f"Recovery retained artifact changed: {name}")
    excluded_record = receipt["excluded_stage"]
    require(excluded_record == {"variant": VARIANTS[0], "seed": 0,
            "reason": "step291 input digest differs from three canonical replays",
            "original_stage_sha256": hash_file(original / "stages/matched_global_v1_seed0.json")},
            "Recovery excluded fit or reason differs")
    require(len(list((directory / "models").rglob("manifest.json"))) == 6
            and len(list((original / "models").rglob("manifest.json"))) == 6
            and manifest["stages"][excluded]["model_manifest_sha256"] != original_stages[excluded]["model_manifest_sha256"],
            "Recovery requires six selected fits with exactly one new fit")

    for seed in SEEDS:
        left, right = (original_histories[f"{variant}/seed{seed}"] for variant in VARIANTS)
        require(left["initial_state_sha256"] == right["initial_state_sha256"]
                and left["final_data_generator_sha256"] == right["final_data_generator_sha256"],
                "Recovery original seed initialization or generator differs")
        a, b = left["sampled_data_sha256"], right["sampled_data_sha256"]
        require(len(a) == len(b) == 368 and [i + 1 for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]]
                == ([291] if seed == 0 else []), "Recovery original data difference is not isolated to step 291")
    old_global = original_histories[excluded]
    canonical = original_histories["temporal_patch_v1/seed0"]
    require(old_global["sampled_data_sha256"][290] == mismatch["global_sha256"]
            and canonical["sampled_data_sha256"][290] == mismatch["temporal_sha256"], "Recovery failure batch digests differ")
    records = replay.get("records", [])
    require(len(records) == 3 and [record.get("repeat") for record in records] == [0, 1, 2],
            "Recovery requires three complete canonical replays")
    for record in records:
        require(record.get("hashes") == canonical["sampled_data_sha256"]
                and record.get("final_generator_sha256") == canonical["final_data_generator_sha256"]
                and record.get("cpu_cuda_transfer_differences") == []
                and record.get("mismatch_steps") == {VARIANTS[0]: [291], VARIANTS[1]: []},
                "Recovery canonical replay does not isolate the original failed fit")
    for variant in VARIANTS:
        for field in ("initial_state_sha256", "sampled_data_sha256", "final_data_generator_sha256"):
            require(histories[variant][0][field] == canonical[field], "Recovery selected seed-0 data differs from canonical replay")
    return {"used": True, "recovery_receipt_sha256": hash_file(receipt_path),
        "original_files_verified": len(original_files), "retained_fits": 5, "selected_fits": 6,
        "additional_technical_fits": 1, "total_full_fits_including_excluded": 7,
        "excluded_variant": VARIANTS[0], "excluded_seed": 0,
        "three_canonical_replays_and_selected_seed0_data_exact": True,
        "original_artifacts_unchanged": True, "root_cause": receipt["root_cause"]}


def audit_artifacts(directory, manifest, prepared, config, paths):
    """Read completed artifacts and original labels; never fit or select models."""
    identity = manifest["identity"]
    frozen = read_json(paths["split_manifest"])
    ids = frozen["validation_ids"]
    require(len(ids) == 724 and len(set(ids)) == 724 and len(frozen["validation_subjects"]) == 180,
            "Frozen validation inventory differs")
    require(identity["backend"]["device_type"] == "cuda" and identity["fits"] == 6
            and identity["seeds"] == [0, 1, 2] and identity["variants"] == list(VARIANTS)
            and identity["updates_per_fit"] == 368, "Study backend or fit budget differs")
    require(identity["config_sha256"] == hash_json(config), "Study configuration differs")
    prepared_manifest = read_json(prepared / "manifest.json")
    preprocessing = read_json(prepared / "preprocessing.json")
    require(identity["prepared_manifest_sha256"] == hash_file(prepared / "manifest.json")
            and identity["prepared_identity"] == prepared_manifest["identity"]
            and identity["preprocessing_state_sha256"] == preprocessing["state_sha256"],
            "Study prepared-state identity differs")
    require(preprocessing["training_rows"] == 2896 and preprocessing["training_subjects"] == 720
            and preprocessing["training_ids_sha256"] == hash_json(frozen["train_ids"])
            and preprocessing["bp_scale"] == 12.0, "Preprocessing training partition differs")
    for sources in (identity["model_sources"], identity["study_sources"],
                    prepared_manifest["identity"]["adapter_sources"], prepared_manifest["identity"]["parent_sources"]):
        for name, digest in sources.items():
            require(hash_file(safe_path(ROOT, name)) == digest, f"Scientific source differs: {name}")

    cached = _csv_rows(paths["parent_cache"] / "features.csv")
    require(len({row["ID"] for row in cached}) == len(cached), "Cache recording IDs repeat")
    lookup = {row["ID"]: row for row in cached}
    require(all(recording in lookup for recording in ids), "Validation recording missing from cache")
    subjects = [lookup[recording]["pid"] for recording in ids]
    require(set(subjects) == set(frozen["validation_subjects"]), "Original validation subjects differ")
    targets = np.array([[float(lookup[recording][name]) for name in ("sbp", "dbp")] for recording in ids], dtype=np.float64)
    finite_array(targets, (724, 2), "original labels", dtype=np.dtype("float64"))
    require(np.array_equal(np.load(directory / "targets.npy", allow_pickle=False), targets), "Saved labels differ from original cache targets")
    rows = _csv_rows(directory / "validation_rows.csv")
    require([row["ID"] for row in rows] == ids and [row["pid"] for row in rows] == subjects,
            "Validation row inventory differs")
    require(np.array_equal(np.array([[float(row["SBP"]), float(row["DBP"])] for row in rows]), targets),
            "Validation CSV target values differ")
    require(identity["validation_ids_sha256"] == hash_json(ids)
            and identity["validation_subjects_sha256"] == hash_json(subjects)
            and identity["validation_targets_sha256"] == engine.tensor_sha256(torch.from_numpy(targets)),
            "Validation identity hashes differ")
    historical, historical_checks = _historical_reference(config, ids, subjects, targets)
    require(np.array_equal(np.load(directory / "historical_fusion.npy", allow_pickle=False), historical), "Saved historical anchor differs")

    expected_stages = {f"{variant}/seed{seed}" for variant in VARIANTS for seed in SEEDS}
    require(set(manifest["stages"]) == expected_stages, "Exactly six completed model stages are required")
    predictions = {variant: {} for variant in VARIANTS}
    histories = {variant: {} for variant in VARIANTS}
    checks = []
    for variant in VARIANTS:
        for seed in SEEDS:
            stage = manifest["stages"][f"{variant}/seed{seed}"]
            _sealed(stage, "Stage")
            require(stage["variant"] == variant and stage["seed"] == seed and stage["status"] == "complete", "Stage assignment differs")
            require(read_json(directory / "stages" / f"{variant}_seed{seed}.json") == stage, "Persisted stage receipt differs")
            model_path = safe_path(directory, stage["model_path"])
            prediction_path = safe_path(directory, stage["prediction_path"])
            require(hash_file(model_path / "manifest.json") == stage["model_manifest_sha256"], "Model stage binding differs")
            model_manifest = read_json(model_path / "manifest.json")
            _file_binding(model_path, model_manifest)
            model_identity = model_manifest["identity"]
            require(model_manifest["kind"] == "att_fusion_m3_model_run" and model_manifest["status"] == "complete"
                    and model_manifest["final_epoch_checkpoint"] is True and model_manifest["completed_updates"] == 368
                    and model_identity["run_kind"] == "development" and model_identity["variant"] == variant
                    and model_identity["seed"] == seed and model_identity["backend"] == identity["backend"],
                    "Model is not the expected final development checkpoint")
            for field in ("prepared_manifest_sha256", "prepared_identity", "preprocessing_state_sha256", "config_sha256", "model_sources"):
                require(model_identity[field] == identity[field], f"Model/study provenance differs: {field}")
            require(read_json(model_path / "preprocessing.json") == preprocessing and read_json(model_path / "config.json") == config,
                    "Model preprocessing or recipe differs")
            history = read_json(model_path / "history.json")
            require(history["variant"] == variant and history["seed"] == seed and history["partition"] == "train"
                    and history["validation_used"] is False and history["smoke"] is False
                    and history["full_training_complete"] is True and history["checkpoint"] == "final_epoch"
                    and history["completed_steps"] == 368 and history["scheduled_steps"] == 368
                    and history["training_rows"] == 2896 and history["training_subjects"] == 720
                    and history["backend"] == identity["backend"], "Training history scope differs")
            require(len(history["epochs"]) == 8 and len(history["steps"]) == 368, "Training history is incomplete")
            for epoch, value in enumerate(history["epochs"], 1):
                require(value["epoch"] == epoch and value["complete_epoch"] is True and value["rows_seen"] == 2896
                        and value["optimizer_steps"] == 46, "Full training epoch differs")
            for index, step in enumerate(history["steps"]):
                require(step["step"] == index + 1 and step["epoch"] == index // 46 + 1
                        and step["rows"] == (16 if index % 46 == 45 else 64)
                        and step["all_gradients_finite"] is True, "Training update shape or completion differs")
            require(history["sampled_data_sha256"] == [step["sampled_data_sha256"] for step in history["steps"]],
                    "Training data draw history differs")
            weights = torch.load(model_path / "model.pt", map_location="cpu", weights_only=True)
            require(engine.state_dict_sha256(weights) == history["final_state_sha256"], "Checkpoint tensor state differs")
            require(all(bool(torch.isfinite(value).all()) for value in weights.values() if value.is_floating_point()), "Checkpoint contains nonfinite values")
            parameter_count = sum(value.numel() for name, value in weights.items()
                if name != "position" and not name.endswith(("running_mean", "running_var", "num_batches_tracked")))
            require(parameter_count == 417218, "Checkpoint parameter inventory differs")
            require(all(int(value) == 368 for name, value in weights.items() if name.endswith("num_batches_tracked")),
                    "BatchNorm did not observe exactly the training updates")
            require(hash_file(prediction_path / "prediction.json") == stage["prediction_receipt_sha256"], "Prediction stage binding differs")
            receipt = read_json(prediction_path / "prediction.json")
            require(receipt["status"] == "complete" and receipt["partition"] == "validation" and receipt["rows"] == 724
                    and receipt["ids_sha256"] == hash_json(ids) and receipt["training_performed"] is False
                    and receipt["model_manifest_sha256"] == stage["model_manifest_sha256"], "Prediction receipt differs")
            for name, digest in receipt["files"].items():
                require(hash_file(safe_path(prediction_path, name)) == digest, "Prediction file checksum differs")
            values = finite_array(np.load(prediction_path / "predictions.npy", allow_pickle=False), (724, 2), "validation predictions", dtype=np.dtype("float32"))
            csv_rows = _csv_rows(prediction_path / "predictions.csv")
            require([row["ID"] for row in csv_rows] == ids and np.array_equal(
                np.array([[float(row["SBP"]), float(row["DBP"])] for row in csv_rows]), values.astype(np.float64)),
                "Unrounded prediction CSV differs")
            predictions[variant][seed] = values
            histories[variant][seed] = history
            checks.append({"variant": variant, "seed": seed, "epochs": 8, "updates": 368,
                           "parameter_count": parameter_count, "tensor_state_sha256": history["final_state_sha256"]})
    for seed in SEEDS:
        for field in ("initial_state_sha256", "sampled_data_sha256", "final_data_generator_sha256"):
            require(histories[VARIANTS[0]][seed][field] == histories[VARIANTS[1]][seed][field],
                    f"Paired-seed initialization or data differs: {seed}/{field}")
    recovery = audit_recovery(directory, manifest, histories)
    independent, bootstrap, ensembles = independent_statistics(predictions, targets, subjects, historical)
    for variant, values in ensembles.items():
        saved = finite_array(np.load(directory / "ensembles" / f"{variant}.npy", allow_pickle=False),
                             (724, 2), "ensemble", dtype=np.dtype("float64"))
        require(np.array_equal(saved, values), "Ensemble is not the exact float64 seed prediction mean")
        csv_rows = _csv_rows(directory / "ensembles" / f"{variant}.csv")
        require([row["ID"] for row in csv_rows] == ids and np.array_equal(
            np.array([[float(row["SBP"]), float(row["DBP"])] for row in csv_rows]), values), "Ensemble CSV differs")
    report = read_json(directory / "metrics.json")
    require(report["counts"] == {"recordings": 724, "subjects": 180, "variants": 2, "seeds_per_variant": 3, "fits": 6}
            and report["stage"] == "development_selection" and report["metric_definition"]["postprocessing"] == "none"
            and report["metric_definition"]["target_order"] == ["sbp", "dbp"]
            and report["metric_definition"]["target_weights"] == [0.6, 0.4], "Reported endpoint differs")
    specification = report["contrast"]["bootstrap"]
    require(specification["draws"] == 10000 and specification["seed"] == 20261012 and specification["unit"] == "subject"
            and specification["subject_order"] == "sorted_distinct_subject_ids" and specification["subjects_per_draw"] == 180
            and specification["replacement"] is True and specification["interval_method"] == "percentile_2.5_97.5_linear"
            and report["contrast"]["direction"] == "temporal_patch_v1_minus_matched_global_v1", "Reported bootstrap specification differs")
    saved_bootstrap = finite_array(np.load(directory / "bootstrap_delta.npy", allow_pickle=False), (10000,), "bootstrap", dtype=np.dtype("float64"))
    max_difference = verify_statistics(report, independent, bootstrap, saved_bootstrap)
    return {"status": "passed", "model_checks": checks, "historical": historical_checks, "technical_recovery": recovery,
        "frozen_validation_ids_subjects_original_targets_exact": True, "paired_seed_initialization_and_data_exact": True,
        "saved_preprocessing_reused_without_fitting": True, "float64_seed_prediction_means_exact": True,
        "independent_bootstrap": {"draws": 10000, "seed": 20261012, "method": "expand sampled subjects to original recording rows",
            "absolute_tolerance_mmhg": ATOL, "relative_tolerance": 0, "maximum_numerical_difference_mmhg": max_difference},
        "independent_metrics": independent}, bootstrap


def verify(bundle, output, *, prepared, device="cuda:0", cuda_acceptance=None,
           config_path=DEFAULT_CONFIG, data_root=None, cache_dir=None, split_path=None):
    from bp_monitor_att_fusion import model_runs, study
    bundle, output, prepared = Path(bundle).resolve(), Path(output).resolve(), Path(prepared).resolve()
    cuda_acceptance = study.DEFAULT_ACCEPTANCE if cuda_acceptance is None else Path(cuda_acceptance).resolve()
    _fresh(output)
    # A complete immutable six-fit manifest is required before reading scores.
    manifest = verify_manifest(bundle)
    config, paths = configuration(config_path, data_root=data_root, cache_dir=cache_dir, split_path=split_path)
    model_runs._guard_output(output, {"paths": paths, "prepared": prepared}, bundle, cuda_acceptance)
    with output_lock(output):
        _fresh(output)
        with ExitStack() as stack:
            stack.enter_context(patch.object(engine, "fit_model", side_effect=AssertionError("Independent verification cannot train")))
            for module in (data, preparation):
                stack.enter_context(patch.object(module, "fit_preprocessing", side_effect=AssertionError("Independent verification cannot refit preprocessing")))
            replay = study.verify_study(bundle, output / "model_replay", prepared=prepared, device=device,
                cuda_acceptance=cuda_acceptance, config_path=config_path, data_root=data_root, cache_dir=cache_dir, split_path=split_path)
            require(replay["models_verified"] == 6 and replay["model_validation_replay_exact"] is True
                    and replay["training_performed"] is False and replay["preprocessing_fitted"] is False,
                    "Saved-model replay did not establish all six frozen predictions")
            result, bootstrap = audit_artifacts(bundle, manifest, prepared, config, paths)
        require(verify_manifest(bundle) == manifest, "Completed study changed during verification")
        with (output / "independent_bootstrap_delta.npy").open("xb") as handle:
            np.save(handle, bootstrap, allow_pickle=False)
        result.update(created_utc=datetime.now(timezone.utc).isoformat(), training_performed=False,
            preprocessing_fitted=False, model_validation_replay_exact=True,
            study_manifest_sha256=hash_file(bundle / "manifest.json"),
            verification_script_sha256=hash_file(Path(__file__)),
            files={name: hash_file(output / name) for name in
                ("model_replay/verification.json", "independent_bootstrap_delta.npy")})
        atomic_json(output / "verification.json", result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cuda-acceptance", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--split", type=Path)
    args = parser.parse_args()
    result = verify(args.study, args.output, prepared=args.prepared, device=args.device, cuda_acceptance=args.cuda_acceptance,
        config_path=args.config, data_root=args.data_root, cache_dir=args.cache, split_path=args.split)
    print(json.dumps({"status": result["status"], "output": str(args.output.resolve())}, indent=2))


if __name__ == "__main__":
    main()
