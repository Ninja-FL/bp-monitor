#!/usr/bin/env python3
"""Independent acceptance checks for the Mean Beats full-data submission.

The scientific calculations in this file are deliberately independent of the
training adapter and upstream blending implementation. No target selection,
model fitting or competition feedback is performed here.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("gbm_raw", "fusion_raw", "blend_raw", "gbm_subject_average",
          "fusion_subject_average", "blend_subject_average",
          "blend_round_corrected", "blend_high_bp")
SEEDS = (1000, 1001, 1002, 1003, 1004)
WEIGHT = float(np.arange(0., 1.01, .1)[7])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def sealed(path, key="sha256"):
    value = read_json(path)
    require(isinstance(value, dict) and key in value, f"Missing seal: {path}")
    require(value[key] == hash_json({name: item for name, item in value.items() if name != key}),
            f"JSON seal differs: {path}")
    return value


def checked_file(root, relative, digest):
    root, relative = Path(root).resolve(), Path(relative)
    path = root / relative
    require(not relative.is_absolute() and path.resolve().is_relative_to(root)
            and not path.is_symlink(), f"Bound file escapes root: {relative}")
    require(path.is_file() and hash_file(path) == digest, f"Bound checksum differs: {path}")
    return path


def verify_files(root, files, *, exact=False, exclusions=()):
    require(isinstance(files, dict) and bool(files), "Expected nonempty checksum mapping")
    for relative, digest in files.items():
        checked_file(root, relative, digest)
    if exact:
        actual = {str(path.relative_to(root)) for path in Path(root).rglob("*") if path.is_file()}
        require(actual - set(exclusions) == set(files), f"Bound inventory differs: {root}")


def array_equal(actual, expected, name, *, atol=0.):
    actual, expected = np.asarray(actual), np.asarray(expected)
    require(actual.shape == expected.shape, f"Array shape differs: {name}")
    if np.issubdtype(expected.dtype, np.number):
        require(np.isfinite(actual).all() and np.isfinite(expected).all(), f"Nonfinite array: {name}")
        matched = (np.array_equal(actual, expected) if atol == 0.
                   else np.allclose(actual, expected, rtol=0., atol=atol))
    else:
        matched = np.array_equal(actual, expected)
    require(matched, f"Array values differ: {name}")


def prediction(values, count=None):
    values = np.asarray(values, dtype=np.float64)
    require(values.ndim == 2 and values.shape[1] == 2 and len(values) > 0
            and (count is None or len(values) == count) and np.isfinite(values).all(),
            "Predictions must be finite nonempty (N,2) [SBP,DBP]")
    return values


def subject_average(values, subjects):
    values = prediction(values)
    subjects = np.asarray(subjects, dtype=str)
    require(subjects.shape == (len(values),) and np.all(subjects != ""), "Invalid subject identities")
    result = np.empty_like(values)
    for subject in np.unique(subjects):
        mask = subjects == subject
        result[mask] = values[mask].mean(axis=0)
    return result


def rounds_and_ids(subjects, rounds, ids):
    subjects, ids = np.asarray(subjects, str), np.asarray(ids, str)
    values = np.asarray(rounds, dtype=np.float64)
    require(subjects.ndim == 1 and len(subjects) > 0 and ids.shape == values.shape == subjects.shape
            and len(set(ids.tolist())) == len(ids) and np.all(ids != "") and np.all(subjects != ""),
            "Invalid recording/subject identity inventory")
    require(np.isfinite(values).all() and np.all(values > 0) and np.all(values == np.floor(values)),
            "Recording rounds must be finite positive integers")
    require(len(set(zip(subjects.tolist(), values.tolist()))) == len(values), "Duplicate subject/round")
    return values.astype(np.int64)


def validate_cohorts(train_ids, train_subjects, train_rounds, train_targets,
                     test_ids, test_subjects, test_rounds, official_ids, *,
                     frozen_train_ids, frozen_validation_ids, full=True):
    train_ids, test_ids = np.asarray(train_ids, str), np.asarray(test_ids, str)
    train_subjects, test_subjects = np.asarray(train_subjects, str), np.asarray(test_subjects, str)
    rounds_and_ids(train_subjects, train_rounds, train_ids)
    rounds_and_ids(test_subjects, test_rounds, test_ids)
    prediction(train_targets, len(train_ids))
    require(not (set(train_ids) & set(test_ids)) and not (set(train_subjects) & set(test_subjects)),
            "Training and competition-test partitions overlap")
    require(set(train_ids) == set(frozen_train_ids) | set(frozen_validation_ids)
            and not set(frozen_train_ids) & set(frozen_validation_ids),
            "Full training inventory differs from frozen development union")
    array_equal(test_ids, np.asarray(official_ids, str), "official competition order")
    if full:
        require((len(train_ids), len(set(train_subjects)), len(test_ids), len(set(test_subjects)))
                == (3620, 900, 401, 100), "Full-data cohort counts differ")
    return {"train_recordings": len(train_ids), "train_subjects": len(set(train_subjects)),
            "test_recordings": len(test_ids), "test_subjects": len(set(test_subjects))}


def fit_calibration(targets, subjects, rounds, ids):
    targets = prediction(targets)
    numbers = rounds_and_ids(subjects, rounds, ids)
    require(len(numbers) == len(targets), "Calibration target identity mismatch")
    residual = targets - subject_average(targets, subjects)
    offsets = {str(int(number)): np.median(residual[numbers == number], axis=0).tolist()
               for number in sorted(set(numbers.tolist()))}
    return {"schema_version": 1, "target_order": ["sbp", "dbp"], "round_offsets": offsets,
            "centre": np.median(targets, axis=0).tolist(), "high_bp_factor": 1.3,
            "fit_recording_ids": list(np.asarray(ids, str)),
            "fit_subject_ids": list(dict.fromkeys(np.asarray(subjects, str).tolist()))}


def preprocessing_statistics(frame, columns):
    """Independent column loops: missing-aware sample standard deviations."""
    result = {}
    for branch in ("tab", "acc"):
        means, stds = [], []
        for column in columns[branch]:
            finite = np.asarray(frame[column], dtype=np.float64)
            require(not np.isinf(finite).any(), "Infinite fitted feature values")
            finite = finite[~np.isnan(finite)]
            means.append(float(finite.mean()) if len(finite) else None)
            stds.append(float(finite.std(ddof=1) + 1e-6) if len(finite) > 1 else None)
        result[branch] = {"columns": columns[branch], "mean": means, "std_plus_epsilon": stds}
    return result


def verify_preprocessing(state, frame, *, full=True):
    require(state["bp_scale"] == 12.0 and state["training_rows"] == len(frame)
            and state["training_subjects"] == len(set(frame["pid"]))
            and state["training_ids_sha256"] == hash_json(list(frame["ID"])),
            "Fitted preprocessing partition or target scale differs")
    if full:
        require(len(frame) == 3620 and len(set(frame["pid"])) == 900, "Preprocessing did not fit all labelled rows")
    targets = prediction(np.column_stack((frame["sbp"], frame["dbp"])))
    array_equal(state["bp_center"], targets.mean(axis=0).astype(np.float32), "training target centering")
    expected = preprocessing_statistics(frame, state["columns"])
    for branch in expected:
        require(state["stats"][branch]["columns"] == expected[branch]["columns"], "Feature order differs")
        for field in ("mean", "std_plus_epsilon"):
            saved, wanted = state["stats"][branch][field], expected[branch][field]
            require(len(saved) == len(wanted), "Preprocessing statistic shape differs")
            for actual, value in zip(saved, wanted):
                if value is None:
                    require(actual is None, "Missing-feature statistic differs")
                else:
                    require(actual is not None and np.isclose(actual, value, rtol=1e-12, atol=1e-12),
                            "Training-only preprocessing statistic differs")
    return {"training_only_statistics": True, "training_target_center": state["bp_center"], "target_scale": 12.0}


def neural_ensemble(standardized_views, per_seed, target_state):
    views = np.asarray(standardized_views)
    saved = np.asarray(per_seed)
    require(views.dtype == np.float32 and saved.dtype == np.float32
            and views.ndim == 4 and views.shape[:2] == (5, 5) and views.shape[3] == 2
            and views.shape[2] > 0 and saved.shape == (5, views.shape[2], 2)
            and np.isfinite(views).all() and np.isfinite(saved).all(),
            "Require five seeds by five float32 standardized views")
    require(target_state["bp_scale"] == 12.0, "Target scale differs")
    centre = np.asarray(target_state["bp_center"], dtype=np.float32)
    require(centre.shape == (2,) and np.isfinite(centre).all(), "Invalid target center")
    reconstructed = views.mean(axis=1) * np.float32(12.) + centre
    array_equal(saved, reconstructed, "five-view float32 inverse target arithmetic")
    return saved.astype(np.float64).mean(axis=0)


def schedule_value(update_index, *, total_steps=1824):
    """Independent two-phase cosine OneCycle prefix, index0 is first update."""
    require(type(update_index) is int and 0 <= update_index <= total_steps, "Invalid scheduler update index")
    first_end = .15 * total_steps - 1
    if update_index <= first_end:
        fraction = update_index / first_end
        start, end = .002 / 25., .002
        beta_start, beta_end = .95, .85
    else:
        fraction = (update_index - first_end) / (total_steps - 1 - first_end)
        start, end = .002, .002 / 25. / 10000.
        beta_start, beta_end = .85, .95
    cosine = (1. + np.cos(np.pi * fraction)) / 2.
    return {"learning_rate": float(end + (start - end) * cosine),
            "beta1": float(beta_end + (beta_start - beta_end) * cosine)}


def verify_history(history, *, full=True):
    require(len(history["epochs"]) == 11 and len(history["steps"]) == 627, "Final fit history budget differs")
    for index, step in enumerate(history["steps"]):
        require(step["step"] == index + 1 and step["epoch"] == index // 57 + 1,
                "Final fit step/epoch sequence differs")
        expected, next_value = schedule_value(index), schedule_value(index + 1)
        for key, wanted in (("learning_rate_used", expected["learning_rate"]),
                            ("learning_rate_next", next_value["learning_rate"]),
                            ("beta1_used", expected["beta1"])):
            require(np.isclose(step[key], wanted, rtol=1e-12, atol=1e-15),
                    "Learning-rate/momentum history is not the 32-epoch schedule prefix")
        require(step["rows"] == (36 if index % 57 == 56 else 64), "Final fit batch size/drop-last differs")
    for index, epoch in enumerate(history["epochs"]):
        require(epoch["epoch"] == index + 1 and epoch["rows_seen"] == 3620
                and epoch["optimizer_steps"] == 57 and epoch["complete_epoch"] is True
                and epoch["validation"] is None and epoch["test_metrics"] is None,
                "Epoch history has incomplete rows or validation/test selection")
    return {"epochs": 11, "optimizer_updates": 627, "scheduled_updates": 1824,
            "schedule_prefix_exact": True}


def pipeline(subjects, rounds, ids, gbm, neural, calibration, *, weight=WEIGHT):
    gbm, neural = prediction(gbm), prediction(neural)
    require(gbm.shape == neural.shape, "Blend prediction shapes differ")
    numbers = rounds_and_ids(subjects, rounds, ids)
    require(len(numbers) == len(gbm) and weight == WEIGHT, "Frozen validation-selected blend differs")
    require(calibration["target_order"] == ["sbp", "dbp"] and calibration["high_bp_factor"] == 1.3,
            "High-BP transform differs")
    blend = (1. - weight) * gbm + weight * neural
    averaged = subject_average(blend, subjects)
    offsets = np.array([calibration["round_offsets"].get(str(number), [0., 0.]) for number in numbers], np.float64)
    corrected = averaged + offsets - subject_average(offsets, subjects)
    centre = prediction([calibration["centre"]])[0]
    high = corrected + .3 * np.maximum(corrected - centre, 0.)
    # Use upstream expression for exact binary rounding after independently
    # verifying the equivalent additive expression above.
    high_expression = np.where(corrected > centre, centre + 1.3 * (corrected - centre), corrected)
    array_equal(high, high_expression, "equivalent high-BP expression", atol=1e-12)
    return dict(zip(STAGES, (gbm, neural, blend, subject_average(gbm, subjects),
                            subject_average(neural, subjects), averaged, corrected, high_expression)))


def verify_submission(path, official_ids, values):
    values = prediction(values, len(official_ids))
    require(np.all(values[:, 0] > values[:, 1]), "Unrounded SBP must exceed DBP")
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == ["ID", "Predicted_SBP", "Predicted_DBP"], "Official submission columns differ")
        rows = list(reader)
    array_equal([row["ID"] for row in rows], official_ids, "submission ID order")
    numeric = prediction([[float(row["Predicted_SBP"]), float(row["Predicted_DBP"])] for row in rows], len(values))
    require(np.all(numeric[:, 0] > numeric[:, 1]), "Rounded SBP must exceed DBP")
    array_equal(numeric, np.round(values, 2), "two-decimal official submission")
    return {"rows": len(rows), "sha256": hash_file(path), "finite": True, "sbp_gt_dbp": True,
            "official_order": True, "rounding_decimals": 2}


def preservation(snapshot):
    value = read_json(snapshot)
    verify_files(ROOT, value["files"])
    paths = [path for path in sys.path if Path(path).resolve() != ROOT / "src"]
    packages = {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions(path=paths)}
    require(packages == value["packages"], "Installed package versions changed")
    return {"snapshot_sha256": hash_file(snapshot), "protected_files": len(value["files"]),
            "installed_distributions": len(packages), "all_unchanged": True}


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def check_config(path):
    import yaml
    require(hash_file(path) == "0c30691bd328ba16fcb812a35d06c64f01cdb2abf5db86569850e5053f161d4a",
            "Frozen full-data configuration checksum differs")
    config = yaml.safe_load(Path(path).read_text())
    require(config["schema_version"] == 1 and config["method"] == "m6_mean_beat_final_v1", "Frozen method differs")
    verify_files(ROOT, config["expected_hashes"])
    require(config["settings"] == {
        "variant": "mean_beat_embeddings", "seeds": list(SEEDS), "epochs": 11, "schedule_epochs": 32,
        "batch_size": 64, "updates_per_epoch": 57, "updates_per_fit": 627, "total_updates": 3135,
        "scheduled_steps_per_fit": 1824, "max_learning_rate": .002, "target_scale": 12.,
        "blend_weight": WEIGHT, "high_bp_factor": 1.3, "checkpoint": "fixed_final_epoch",
        "precision": "float32", "inference_views": 5,
        "ensemble_arithmetic": "float64_mean_of_float32_per_seed_mmHg_predictions",
        "train_subjects": 900, "train_recordings": 3620, "test_subjects": 100, "test_recordings": 401,
        "gbm_seeds": list(range(5)), "test_selection": False, "upload": False},
        "Frozen full-data settings differ")
    return config


def reconstruct_features(path, signal_columns):
    """Rebuild load-time metadata with the pinned loader's default CSV parser.

    The feature cache stores sex and medication strings. The five numerical
    columns below are created when loading it, before the neural statistics
    are fitted. Missing signal predictors are appended as NaNs in schema order.
    """
    import pandas as pd
    frame = pd.read_csv(path, dtype={"ID": str, "pid": str, "med_type": str})
    require({"ID", "pid", "sex", "height", "weight", "med_his", "med_today", "med_type"}
            .issubset(frame.columns) and frame.ID.is_unique, "Cached raw metadata schema differs")
    derived = {
        "male": np.array([int(str(value).startswith("m")) for value in frame["sex"]]),
        "bmi": frame["weight"] / (frame["height"] / 100) ** 2,
        "med_his_yes": np.array([int(str(value).startswith("y")) for value in frame["med_his"]]),
        "med_today_yes": np.array([int(str(value).startswith("y")) for value in frame["med_today"]]),
        "med_type_num": pd.to_numeric(frame["med_type"], errors="coerce"),
    }
    require(not set(derived).intersection(frame.columns), "Cache unexpectedly contains load-time metadata fields")
    for name, values in derived.items():
        frame[name] = values
    for name in signal_columns:
        if name not in frame:
            frame[name] = np.nan
    return frame


def check_prepared(run, config):
    import pandas as pd
    directory = Path(run) / "prepared"
    manifest = sealed(directory / "manifest.json", "manifest_sha256")
    verify_files(directory, manifest["files"], exact=True, exclusions=("manifest.json",))
    require(manifest["status"] == "complete" and manifest["training_performed"] is False
            and manifest["test_targets_present"] is False, "Preparation is not complete or contains test targets")
    train, test = (pd.read_csv(directory / f"{name}_frame.csv", dtype={"ID": str, "pid": str, "med_type": str},
                              float_precision="round_trip") for name in ("train", "test"))
    require("sbp" not in test and "dbp" not in test, "Competition test labels are forbidden")
    require(train["split"].eq("train").all() and test["split"].eq("test").all(), "Prepared public partition labels differ")
    parent = ROOT / config["paths"]["parent_cache"]
    feature_schema = read_json(parent / "feature_schema.json")
    require(feature_schema["feature_count"] == 161 and feature_schema["feature_names"][:9]
            == ["age", "male", "height", "weight", "bmi", "med_his_yes", "med_today_yes", "med_type_num", "round"],
            "Upstream feature schema/ordering differs")
    original = reconstruct_features(parent / "features.csv", feature_schema["feature_names"][9:])
    for role, frame in (("train", train), ("test", test)):
        accepted = original.loc[original.split == role].reset_index(drop=True)
        if role == "test":
            accepted = accepted.drop(columns=["sbp", "dbp"])
        require(list(frame.columns) == list(accepted.columns) and len(frame) == len(accepted),
                f"Prepared {role} feature schema differs from accepted cache")
        for column in frame:
            left, right = frame[column].to_numpy(), accepted[column].to_numpy()
            numeric = np.issubdtype(right.dtype, np.number)
            require(np.array_equal(left, right, equal_nan=True) if numeric
                    else np.all((left == right) | (pd.isna(left) & pd.isna(right))),
                    f"Prepared {role} feature/target differs from accepted cache: {column}")
    frozen = read_json(ROOT / config["paths"]["split_manifest"])
    official = pd.read_csv(ROOT / config["paths"]["data_root"] / "Sample_Submission.csv", dtype={"ID": str})
    counts = validate_cohorts(train.ID, train.pid, train["round"], train[["sbp", "dbp"]],
        test.ID, test.pid, test["round"], official.ID, frozen_train_ids=frozen["train_ids"],
        frozen_validation_ids=frozen["validation_ids"])
    state = sealed(directory / "preprocessing.json", "state_sha256")
    proof = verify_preprocessing(state, train)
    for role, frame in (("train", train), ("test", test)):
        data = load_npz(directory / f"{role}.npz")
        array_equal(data["ids"], frame.ID, f"prepared {role} IDs")
        array_equal(data["subjects"], frame.pid, f"prepared {role} subjects")
        require(("context__y" in data) == (role == "train"), "Prepared targets leak across train/test roles")
        require(data["availability"].shape == (len(frame),) and len(data["offsets"]) == len(frame) + 1,
                "Prepared beat inventory lost recordings")
        if role == "train":
            expected = ((train[["sbp", "dbp"]].to_numpy(dtype=np.float64)
                - np.asarray(state["bp_center"], dtype=np.float32)) / 12.).astype(np.float32)
            array_equal(data["context__y"], expected, "all-labelled transformed targets")
    return train, test, state, {"counts": counts, "preprocessing": proof,
                               "manifest_sha256": hash_file(directory / "manifest.json")}


def check_fit(run, seed, state, train, test):
    directory = Path(run) / "fits" / f"seed{seed}"
    manifest = sealed(directory / "manifest.json")
    verify_files(directory, manifest["files"], exact=True, exclusions=("manifest.json", ".fit.lock"))
    require(manifest["status"] == "complete" and manifest["seed"] == seed
            and manifest["epochs"] == 11 and manifest["schedule_epochs"] == 32
            and manifest["completed_steps"] == 627 and manifest["scheduled_steps"] == 1824
            and manifest["max_lr"] == .002 and manifest["variant"] == "mean_beat_embeddings"
            and manifest["selection"] == "fixed_epoch_no_validation"
            and manifest["validation_labels_used"] is False and manifest["test_labels_used"] is False
            and manifest["qa_synthetic"] is False and manifest["parameter_count"] == 495554,
            "Final fit differs from frozen architecture/duration/no-selection recipe")
    require(manifest["canonical_sampled_inputs_exact"] and manifest["canonical_inference_inputs_exact"]
            and manifest["monitoring_preserved_model_and_rng"], "Fit integrity checks were not passed")
    for name in ("bp_center", "bp_scale"):
        require(manifest["target_state"][name] == state[name], "Neural target transform differs from full training")
    for name, frame in (("train", train), ("test", test)):
        array_equal(manifest["partitions"][name]["ids"], frame.ID, f"fit {name} IDs")
        array_equal(manifest["partitions"][name]["subjects"], frame.pid, f"fit {name} subjects")
    for relative, digest in manifest["source_hashes"].items():
        path = ROOT / relative if "/" in relative else ROOT / "src/bp_monitor_att_fusion" / relative
        require(path.is_file() and hash_file(path) == digest, f"Fit source changed: {path}")
    values = load_npz(directory / "predictions.npz")
    require(set(values) == {"train", "test", "train_views", "test_views"}, "Fit saved predictions differ")
    history = read_json(directory / "history.json")
    verify_history(history)
    return manifest, values


def check_test_extraction(run, config, test):
    directory = Path(run) / "prepared/test_cache"
    manifest = sealed(directory / "manifest.json", "manifest_sha256")
    verify_files(directory, manifest["files"], exact=True, exclusions=("manifest.json",))
    require(manifest["status"] == "complete" and manifest["subjects"] == 100
            and manifest["recordings"] == 401 and manifest["target_access"] is False
            and manifest["training_performed"] is False, "Test extraction cohort/status differs")
    identifiers, unavailable = [], 0
    for entry in manifest["identity"]["raw_inputs"]:
        checked_file(ROOT / config["paths"]["data_root"], entry["path"], entry["sha256"])
        shard = load_npz(directory / "parts" / f"test_{entry['subject_id']}.npz")
        rows = [json.loads(str(value)) for value in shard["rows"]]
        require([row["ID"] for row in rows] == entry["record_ids"], "Test shard ID order differs")
        identifiers.extend(entry["record_ids"])
        for index, row in enumerate(rows):
            require(row["partition"] == "test" and row["subject_id"] == entry["subject_id"]
                    and not {"sbp", "dbp", "y", "targets"}.intersection(row), "Test cache targets or identity differ")
            proof = row["guard_proof"]
            require(proof["status"] == "passed" and proof["pass_count"] == proof["call_count"] == 2
                    and proof["policy"] == "two_independent_official_loads_exact_replay_v1"
                    and proof["raw_arrays_exact_before"] is True and proof["raw_arrays_unchanged"] is True,
                    "Test extraction lacks both exact independent passes")
            before = proof["raw_before_hashes"]
            require(before["a"] == before["b"] and proof["raw_after_hashes"] == before
                    and all(proof["raw_after_each_call_hashes"][call] == before for call in ("a", "b"))
                    and proof["raw_digests"] == {name: hash_json(value) for name, value in before.items()},
                    "Test extraction raw inputs changed between independent loads/passes")
            require(proof["evidence_hashes"]["a"] == proof["evidence_hashes"]["b"] == row["evidence_hashes"]
                    and proof["output_hashes"]["a"] == proof["output_hashes"]["b"],
                    "Test extraction independent outputs differ")
            sl = slice(int(shard["offsets"][index]), int(shard["offsets"][index + 1]))
            candidate = slice(int(shard["candidate_offsets"][index]), int(shard["candidate_offsets"][index + 1]))
            stored = {key: shard[key][candidate if key == "candidate_centers" else sl]
                      for key in proof["stored_array_hashes"]}
            for name, values in stored.items():
                digest = hashlib.sha256(f"{values.dtype.str}:{values.shape}:".encode() + values.tobytes(order="C")).hexdigest()
                require(digest == proof["stored_array_hashes"][name] == proof["output_hashes"]["a"][name],
                        "Stored test arrays differ from guarded extraction")
            for difference in proof["parent_scalar_differences"]:
                delta = abs(difference["actual"] - difference["expected"])
                require(difference["finite_pair"] is True and np.isfinite(delta)
                        and delta == difference["absolute_difference"]
                        and delta <= 1e-12 + 1e-10 * abs(difference["expected"]),
                        "Test extraction parent parity exceeds accepted tolerance")
            unavailable += not row["available"]
    array_equal(identifiers, test.ID, "extracted test inventory including unavailable rows")
    return {"subjects": 100, "recordings": 401, "guarded_passes_per_recording": 2,
            "unavailable_recordings_retained": unavailable,
            "manifest_sha256": hash_file(directory / "manifest.json")}


def check_final_arrays(run, config, train, test, state, per_seed, views):
    directory = Path(run) / "final"
    bundle = sealed(directory / "bundle.json")
    verify_files(directory, bundle["files"], exact=True, exclusions=("bundle.json",))
    require(bundle["status"] == "complete" and bundle["method"] == config["method"]
            and bundle["weight"] == WEIGHT and bundle["seeds"] == list(SEEDS)
            and bundle["epochs"] == 11 and bundle["schedule_epochs"] == 32
            and bundle["training_rows"] == 3620 and bundle["training_subjects"] == 900
            and bundle["test_rows"] == 401 and bundle["test_subjects"] == 100
            and bundle["test_targets_used"] is False and bundle["target_order"] == ["SBP", "DBP"],
            "Final bundle does not preserve the frozen recipe")
    verify_files(ROOT, bundle["source_hashes"])
    require(read_json(directory / "preprocessing.json") == state, "Final saved preprocessing differs")
    arrays = load_npz(directory / "test_predictions.npz")
    for key, expected in (("test_ids", test.ID), ("test_subjects", test.pid), ("test_rounds", test["round"])):
        array_equal(arrays[key], expected, key)
    array_equal(arrays["neural_per_seed"], per_seed, "saved per-seed neural predictions")
    array_equal(arrays["neural_views"], views, "saved five views for all neural seeds")
    neural = neural_ensemble(views, per_seed, state)
    array_equal(arrays["neural"], neural, "float64 five-seed neural mean")
    upstream = ROOT / config["paths"]["upstream_run"] / "final"
    original_bundle = sealed(upstream / "bundle.json", "metadata_sha256")
    verify_files(upstream, original_bundle["files"])
    original_models = read_json(upstream / "models/manifest.json")
    require(original_models["complete"] is True and original_models["stage"] == "final"
            and original_models["training_rows"] == 3620 and original_models["training_subjects"] == 900
            and original_models["seeds"]["gbm"] == list(range(5)), "Upstream GBM is not the accepted full-data five-seed fit")
    historical = load_npz(upstream / "test_predictions.npz")
    array_equal(original_bundle["recording_ids"], test.ID, "reused GBM ID order")
    array_equal(arrays["gbm_per_seed"], historical["gbm_per_seed"], "reused five GBM pairs")
    require(arrays["gbm_per_seed"].dtype == np.float64 and arrays["gbm_per_seed"].shape == (5, 401, 2),
            "Reused GBM prediction dtype/shape differs")
    array_equal(arrays["gbm"], arrays["gbm_per_seed"].mean(axis=0), "GBM five-seed average")
    array_equal(arrays["gbm"], historical["gbm"], "historical GBM ensemble")
    calibration = fit_calibration(train[["sbp", "dbp"]], train.pid, train["round"], train.ID)
    for path in (directory / "calibration.json", upstream / "calibration.json"):
        saved = read_json(path)
        for name in ("schema_version", "target_order", "high_bp_factor", "fit_recording_ids", "fit_subject_ids"):
            require(saved[name] == calibration[name], "Calibration training membership differs")
        array_equal(saved["centre"], calibration["centre"], "full-training target medians")
        require(saved["round_offsets"].keys() == calibration["round_offsets"].keys(), "Calibration rounds differ")
        for number in calibration["round_offsets"]:
            array_equal(saved["round_offsets"][number], calibration["round_offsets"][number], "round median deviation", atol=1e-12)
    stages = pipeline(test.pid, test["round"], test.ID, arrays["gbm"], neural, calibration)
    for name, values in stages.items():
        array_equal(arrays["stage_" + name], values, name, atol=1e-12)
    import pandas as pd
    csv_values = pd.read_csv(directory / "test_predictions.csv", dtype={"ID": str, "pid": str}, float_precision="round_trip")
    require(list(csv_values.columns) == ["ID", "pid", "round"]
            + [stage + "_" + target for stage in STAGES for target in ("SBP", "DBP")],
            "Unrounded output CSV schema differs")
    for name in ("ID", "pid", "round"):
        array_equal(csv_values[name], test[name], "unrounded output identity")
    for stage in STAGES:
        array_equal(csv_values[[stage + "_SBP", stage + "_DBP"]], arrays["stage_" + stage],
                    "unrounded output " + stage)
    submissions = {name: verify_submission(directory / name, test.ID,
                    stages[stage]) for name, stage in (("sub_blend.csv", "blend_round_corrected"),
                                                       ("sub_blend_aami.csv", "blend_high_bp"))}
    return arrays, {"bundle_sha256": hash_file(directory / "bundle.json"), "blend_weight": WEIGHT,
                    "target_medians": calibration["centre"], "submissions": submissions,
                    "postprocessing_stages_checked": len(stages), "gbm_reused_pairs": 5}


def check_replay(run, config, directory, *, expected_updates):
    directory = Path(directory)
    receipt = sealed(directory / "replay.json")
    require(receipt["status"] == "passed" and receipt["new_training_updates"] == expected_updates
            and receipt["verification_optimizer_updates"] == 0, "Replay receipt includes new fitting or failed checks")
    require(len(receipt["neural"]) == 5 and [entry["seed"] for entry in receipt["neural"]] == list(SEEDS),
            "Replay did not cover all five neural models")
    for entry in receipt["neural"]:
        fit = Path(run) / "fits" / f"seed{entry['seed']}"
        require(entry["manifest_sha256"] == hash_file(fit / "manifest.json")
                and entry["model_sha256"] == hash_file(fit / "final.pt")
                and entry["state_sha256"] == sealed(fit / "manifest.json")["final_state_sha256"]
                and entry["train_exact"] is True and entry["test_exact"] is True
                and entry["five_view_arithmetic_exact"] is True,
                "Saved neural model replay identity or exact predictions differ")
    gbm = receipt["gbm"]
    require(gbm["saved_model_count"] == 10 and gbm["saved_predictions_exact"] is True
            and gbm["fitted_again"] is False, "Saved GBM replay does not cover all ten reused models")
    expected_names = {str(Path(config["paths"]["upstream_run"]) / "final/models" / f"gbm_seed{seed}_{target}.txt")
                      for seed in range(5) for target in ("sbp", "dbp")}
    require(set(gbm["model_files"]) == expected_names, "Reused GBM artifact identity differs")
    verify_files(ROOT, gbm["model_files"])
    return {"receipt_sha256": hash_file(directory / "replay.json"), "neural_models": 5,
            "gbm_models": 10, "all_train_test_predictions_and_views_exact": True,
            "verification_optimizer_updates": 0}


def check_prediction_replay(run, config, replay, arrays):
    replay = Path(replay).resolve()
    require(replay != (Path(run) / "final").resolve() and not replay.is_relative_to(Path(run).resolve()),
            "Separate saved-pipeline replay must be outside the training run")
    bundle = sealed(replay / "bundle.json")
    verify_files(replay, bundle["files"], exact=True, exclusions=("bundle.json",))
    original_bundle = sealed(Path(run) / "final/bundle.json")
    require({k: v for k, v in bundle.items() if k not in ("sha256", "files")}
            == {k: v for k, v in original_bundle.items() if k not in ("sha256", "files")},
            "Saved-pipeline replay bundle recipe differs")
    replay_arrays = load_npz(replay / "test_predictions.npz")
    require(set(replay_arrays) == set(arrays), "Saved-pipeline replay array inventory differs")
    for key, values in arrays.items():
        array_equal(replay_arrays[key], values, "separate saved-pipeline replay " + key)
    for name in ("sub_blend.csv", "sub_blend_aami.csv", "test_predictions.csv", "preprocessing.json", "calibration.json"):
        require(hash_file(replay / name) == hash_file(Path(run) / "final" / name),
                "Saved-pipeline replay changed output bytes: " + name)
    return {"path": str(replay), "bundle_sha256": hash_file(replay / "bundle.json"),
            **check_replay(run, config, replay, expected_updates=0), "all_output_arrays_exact": True,
            "both_submission_bytes_exact": True}


def completed_run(run, config):
    run = Path(run).resolve()
    receipt = sealed(run / "complete.json")
    require(receipt["status"] == "complete" and receipt["method"] == config["method"]
            and receipt["new_model_fits"] == 5 and receipt["completed_steps"] == 3135
            and receipt["test_rows"] == 401 and receipt["test_targets_used"] is False
            and receipt["configuration_sha256"] == hash_file(run / "configuration.yaml"),
            "Completed run recipe/status differs")
    files = {str(path.relative_to(run)) for path in run.rglob("*")
             if path.is_file() and not path.name.endswith(".lock") and path.name != "complete.json"}
    require(files == set(receipt["files"]), "Completed run artifact inventory differs")
    verify_files(run, receipt["files"])
    verify_files(ROOT, receipt["source_hashes"])
    started = sealed(run / "run.json")
    require(started["identity"]["source_hashes"] == receipt["source_hashes"]
            and started["identity"]["settings"] == config["settings"]
            and started["identity"]["configuration_sha256"] == receipt["configuration_sha256"],
            "Run source/configuration identity changed")
    return receipt


def write_json(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def verify(run, output, config_path, prediction_replay):
    run, output = Path(run).resolve(), Path(output).resolve()
    require(not output.exists() and not output.is_relative_to(run),
            "Independent verification needs a fresh output outside the completed run")
    output.mkdir(parents=True)
    try:
        config = check_config(config_path)
        before = preservation(ROOT / config["paths"]["preservation_before"])
        completed = completed_run(run, config)
        print("Checking full-data inputs and guarded test extraction", flush=True)
        train, test, state, preparation = check_prepared(run, config)
        extraction = check_test_extraction(run, config, test)
        manifests, predictions = [], []
        for seed in SEEDS:
            manifest, values = check_fit(run, seed, state, train, test)
            manifests.append(manifest)
            predictions.append(values)
        require(sum(value["completed_steps"] for value in manifests) == 3135, "Total fitting update budget differs")
        print("Checking ensembles, frozen blend, postprocessing and submissions", flush=True)
        per_seed = np.stack([value["test"] for value in predictions])
        views = np.stack([value["test_views"] for value in predictions])
        # The training prediction view arithmetic is checked too, without
        # treating training error as held-out performance.
        neural_ensemble(np.stack([value["train_views"] for value in predictions]),
                        np.stack([value["train"] for value in predictions]), state)
        arrays, final = check_final_arrays(run, config, train, test, state, per_seed, views)
        immediate_replay = check_replay(run, config, run / "final", expected_updates=3135)
        separate_replay = check_prediction_replay(run, config, prediction_replay, arrays)
        after = preservation(ROOT / config["paths"]["preservation_before"])
        require(before == after, "Historical preservation changed during verification")
        completed_run(run, config)
        check_config(config_path)
        result = {"schema_version": 1, "method": config["method"], "status": "passed",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "identity": {"run": str(run), "complete_sha256": hash_file(run / "complete.json"),
                "configuration_sha256": hash_file(config_path), "verifier_sha256": hash_file(__file__),
                "protocol_sha256": config["protocol_sha256"]},
            "preparation": preparation, "extraction": extraction, "final": final,
            "immediate_saved_model_replay": immediate_replay, "separate_saved_pipeline_replay": separate_replay,
            "training": {"seeds": list(SEEDS), "fits": 5, "epochs_per_fit": 11, "schedule_epochs": 32,
                "optimizer_updates": 3135, "fixed_epoch_no_validation": True,
                "schedule_prefix_independently_checked": True},
            "preservation": after, "new_verification_fits": 0, "verification_optimizer_updates": 0,
            "test_targets_used": False, "test_selection": False, "submission_upload": False,
            "test_performance_available": False,
            "numerical_checks_independent_of_pipeline": True}
        result["sha256"] = hash_json(result)
        write_json(output / "verification.json", result)
        return result
    except Exception as error:
        import traceback
        failure = {"status": "failed", "error": repr(error), "traceback": traceback.format_exc(),
                   "verifier_sha256": hash_file(__file__), "verification_optimizer_updates": 0}
        failure["sha256"] = hash_json(failure)
        write_json(output / "failure.json", failure)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prediction-replay", type=Path, required=True,
                        help="Separate output from the saved-pipeline predict command (zero fitting)")
    parser.add_argument("--config", type=Path,
                        default=ROOT / "configs/methods/att_fusion/mean_beat_final_v1.yaml")
    args = parser.parse_args()
    result = verify(args.run, args.output, args.config, args.prediction_replay)
    print(json.dumps({"status": result["status"], "test_rows": result["preparation"]["counts"]["test_recordings"],
                      "training_updates": result["training"]["optimizer_updates"]}), flush=True)
