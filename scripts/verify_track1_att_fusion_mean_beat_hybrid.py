#!/usr/bin/env python3
"""Independent saved-prediction M6 acceptance; no fitting or model inference.

All scientific operations below use NumPy independently of the analysis and
hybrid implementations. Historical checkpoints are checksum-bound, never loaded
as models. Only the two predeclared neural ensembles and their selected blends
are compared; validation selection is not an unbiased test evaluation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bp_monitor_att_fusion.runtime import atomic_json, hash_file, hash_json, output_lock, read_json

METRICS = ("SBP_MAE", "DBP_MAE", "weighted_MAE")
STAGES = ("gbm_raw", "fusion_raw", "blend_raw", "gbm_subject_average", "fusion_subject_average",
          "blend_subject_average", "blend_round_corrected", "blend_high_bp")
PAIRED_STAGES = tuple(name for name in STAGES if not name.startswith("gbm_"))
ARMS = ("original", "candidate")
WEIGHTS = tuple(float(value) for value in np.arange(0., 1.01, .1))
TOLERANCE = 1e-9


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sealed(path, key="sha256"):
    value = read_json(path)
    require(isinstance(value, dict) and key in value, f"Missing seal: {path}")
    require(value[key] == hash_json({name: item for name, item in value.items() if name != key}),
            f"JSON seal differs: {path}")
    return value


def checked_file(root, relative, digest):
    root, relative = Path(root).resolve(), Path(relative)
    path = root / relative
    require(not relative.is_absolute() and path.resolve().is_relative_to(root) and not path.is_symlink(),
            f"Bound file escapes root: {relative}")
    require(path.is_file() and hash_file(path) == digest, f"Bound file checksum differs: {path}")
    return path


def verify_files(root, files, *, exact=False, exclusions=()):
    require(isinstance(files, dict), "Expected checksum mapping")
    for relative, digest in files.items():
        checked_file(root, relative, digest)
    if exact:
        actual = {str(path.relative_to(root)) for path in Path(root).rglob("*") if path.is_file()}
        require(actual - set(exclusions) == set(files), f"Bound inventory differs: {root}")


def close_values(actual, expected, name="value"):
    if isinstance(expected, dict):
        require(isinstance(actual, dict), f"Expected mapping: {name}")
        for key, value in expected.items():
            require(key in actual, f"Missing field: {name}.{key}")
            close_values(actual[key], value, name + "." + key)
    elif isinstance(expected, (list, tuple)):
        require(isinstance(actual, (list, tuple)) and len(actual) == len(expected), f"Sequence differs: {name}")
        for index, (left, right) in enumerate(zip(actual, expected)):
            close_values(left, right, f"{name}[{index}]")
    elif isinstance(expected, float):
        require(isinstance(actual, (int, float)) and not isinstance(actual, bool)
                and np.isfinite(actual) and np.isclose(actual, expected, rtol=1e-12, atol=1e-12),
                f"Numerical value differs: {name}")
    else:
        require(type(actual) is type(expected) and actual == expected, f"Value differs: {name}")


def prediction(value, rows=None):
    values = np.asarray(value, dtype=np.float64)
    require(values.ndim == 2 and values.shape[1] == 2 and len(values) > 0 and np.isfinite(values).all()
            and (rows is None or len(values) == rows), "Invalid finite [SBP, DBP] array")
    return values


def groups(subjects, n_rows):
    values = np.asarray(subjects, dtype=str)
    require(values.shape == (n_rows,) and np.all(np.char.strip(values) != ""), "Invalid subject alignment")
    return [np.flatnonzero(values == subject) for subject in sorted(set(values.tolist()))]


def subject_average(values, subjects):
    values = prediction(values)
    output = np.empty_like(values)
    for rows in groups(subjects, len(values)):
        output[rows] = values[rows].sum(axis=0) / len(rows)
    return output


def metrics(targets, predictions):
    targets = prediction(targets)
    errors = np.abs(targets - prediction(predictions, len(targets))).sum(axis=0) / len(targets)
    return dict(zip(METRICS, (float(errors[0]), float(errors[1]), float(.6 * errors[0] + .4 * errors[1]))))


def round_values(rounds, subjects, n_rows):
    values = np.asarray(rounds, dtype=np.float64)
    require(values.shape == (n_rows,) and np.isfinite(values).all() and np.all(values >= 1)
            and np.all(values == np.floor(values)), "Recording rounds must be positive integers")
    require(len(set(zip(np.asarray(subjects, str).tolist(), values.tolist()))) == n_rows,
            "Duplicate subject/round recording")
    return values.astype(np.int64)


def fit_calibration(targets, subjects, rounds, recording_ids):
    targets = prediction(targets)
    rounds = round_values(rounds, subjects, len(targets))
    ids = np.asarray(recording_ids, dtype=str).tolist()
    require(len(ids) == len(targets) and len(set(ids)) == len(ids), "Calibration recording identity differs")
    deviations = targets - subject_average(targets, subjects)
    offsets = {str(int(number)): np.median(deviations[rounds == number], axis=0).tolist()
               for number in sorted(set(rounds.tolist()))}
    return {"schema_version": 1, "target_order": ["sbp", "dbp"], "round_offsets": offsets,
            "centre": np.median(targets, axis=0).tolist(), "high_bp_factor": 1.3,
            "fit_recording_ids": ids, "fit_subject_ids": list(dict.fromkeys(np.asarray(subjects, str).tolist()))}


def select_weight(targets, subjects, gbm, neural):
    targets = prediction(targets)
    gbm, neural = prediction(gbm, len(targets)), prediction(neural, len(targets))
    candidates, best_weight, best_score = [], 0., np.inf
    for weight in WEIGHTS:
        values = subject_average((1. - weight) * gbm + weight * neural, subjects)
        score = metrics(targets, values)
        candidates.append({"weight": weight, **score})
        if best_score - score["weighted_MAE"] > TOLERANCE:
            best_weight, best_score = weight, score["weighted_MAE"]
    return {"weight": best_weight, "candidates": candidates}


def pipeline(subjects, rounds, gbm, neural, weight, calibration):
    gbm = prediction(gbm)
    neural = prediction(neural, len(gbm))
    rounds = round_values(rounds, subjects, len(gbm))
    require(weight in WEIGHTS and calibration["high_bp_factor"] == 1.3
            and calibration["target_order"] == ["sbp", "dbp"], "Frozen blend/calibration settings differ")
    blend = (1. - weight) * gbm + weight * neural
    averaged = subject_average(blend, subjects)
    offsets = np.asarray([calibration["round_offsets"].get(str(number), [0., 0.]) for number in rounds], np.float64)
    corrected = averaged + (offsets - subject_average(offsets, subjects))
    centre = np.asarray(calibration["centre"], np.float64)
    require(centre.shape == (2,) and np.isfinite(centre).all(), "High-BP centre differs")
    high = np.where(corrected > centre, centre + 1.3 * (corrected - centre), corrected)
    values = (gbm, neural, blend, subject_average(gbm, subjects), subject_average(neural, subjects), averaged, corrected, high)
    require(all(np.isfinite(value).all() for value in values), "Postprocessing produced nonfinite values")
    return dict(zip(STAGES, values))


def bootstrap(targets, first, second, subjects, *, draws=10000, seed=20261012):
    """First minus second; resample whole sorted subjects with multiplicity."""
    targets = prediction(targets)
    differences = np.abs(prediction(first, len(targets)) - targets) - np.abs(prediction(second, len(targets)) - targets)
    rows_by_subject = groups(subjects, len(targets))
    totals = np.stack([differences[rows].sum(axis=0) for rows in rows_by_subject])
    sizes = np.asarray([len(rows) for rows in rows_by_subject])
    sample = np.random.default_rng(seed).integers(0, len(sizes), size=(draws, len(sizes)))
    values = totals[sample].sum(axis=1) / sizes[sample].sum(axis=1)[:, None]
    values = np.column_stack((values, .6 * values[:, 0] + .4 * values[:, 1]))
    interval = np.percentile(values, [2.5, 97.5], axis=0, method="linear")
    return values, {name: interval[:, index].tolist() for index, name in enumerate(METRICS)}


def recompute(targets, subjects, rounds, gbm, neural_by_arm, seeds_by_arm, calibration):
    require(set(neural_by_arm) == set(seeds_by_arm) == set(ARMS), "Only the two frozen neural arms are allowed")
    result, arrays, stages_by_arm = {}, {}, {}
    for arm in ARMS:
        selected = select_weight(targets, subjects, gbm, neural_by_arm[arm])
        stages = pipeline(subjects, rounds, gbm, neural_by_arm[arm], selected["weight"], calibration)
        stages_by_arm[arm] = stages
        seed_results = {}
        require(set(seeds_by_arm[arm]) == {0, 1, 2}, "Frozen seed matrix differs")
        for seed in range(3):
            values = pipeline(subjects, rounds, gbm, seeds_by_arm[arm][seed], selected["weight"], calibration)
            seed_results[str(seed)] = {name: metrics(targets, value) for name, value in values.items()}
            for stage, value in values.items():
                arrays[f"per_seed/{arm}/seed{seed}/{stage}"] = value
        result[arm] = {"selection": selected, "ensemble": {name: metrics(targets, value) for name, value in stages.items()},
                       "per_seed": seed_results}
        for stage, value in stages.items():
            arrays[f"ensemble/{arm}/{stage}"] = value
    contrasts = {}
    for stage in PAIRED_STAGES:
        samples, intervals = bootstrap(targets, stages_by_arm[ARMS[1]][stage], stages_by_arm[ARMS[0]][stage], subjects)
        differences = {name: result[ARMS[1]]["ensemble"][stage][name] - result[ARMS[0]]["ensemble"][stage][name] for name in METRICS}
        per_seed = {str(seed): {name: result[ARMS[1]]["per_seed"][str(seed)][stage][name]
                    - result[ARMS[0]]["per_seed"][str(seed)][stage][name] for name in METRICS} for seed in range(3)}
        contrasts[stage] = {"difference": differences, "interval95": intervals,
                            "per_seed": per_seed}
        arrays[f"bootstrap/{stage}"] = samples
    return {"arms": result, "contrasts": contrasts, "primary_stage": "blend_round_corrected"}, arrays


def preservation(snapshot):
    value = read_json(snapshot)
    verify_files(ROOT, value["files"])
    paths = [path for path in sys.path if Path(path).resolve() != ROOT / "src"]
    packages = {distribution.metadata["Name"]: distribution.version
                for distribution in importlib.metadata.distributions(path=paths)}
    require(packages == value["packages"], "Installed package versions changed")
    return {"snapshot_sha256": hash_file(snapshot), "protected_files": len(value["files"]),
            "installed_distributions": len(packages), "all_unchanged": True}


def load_npz(path):
    with np.load(path, allow_pickle=False) as values:
        return {name: values[name].copy() for name in values.files}


def check_config(config_path):
    import yaml
    require(hash_file(config_path) == "2b3f650c99215892c11dec8288373b0a74ff06c49e54a4e29227114765175406",
            "Frozen configuration checksum differs")
    with Path(config_path).open() as stream:
        config = yaml.safe_load(stream)
    require(config["schema_version"] == 1 and config["method"] == "m6_mean_beat_hybrid_v1", "Frozen method differs")
    settings = {"candidate_variant": "mean_beat_embeddings", "seeds": [0, 1, 2], "candidate_epochs": [11, 23, 9],
        "target_order": ["SBP", "DBP"], "metric_weights": [.6, .4], "blend_weights": [index/10 for index in range(11)],
        "selection_tolerance": 1e-9, "primary_stage": "blend_round_corrected", "bootstrap_draws": 10000,
        "bootstrap_seed": 20261012, "bootstrap_percentiles": [2.5, 97.5], "new_model_fits": 0,
        "test_predictions": False, "final_refit": False}
    require(config["settings"] == settings, "Frozen saved-prediction protocol settings differ")
    verify_files(ROOT, config["expected_hashes"])
    require(hash_file(ROOT / config["protocol"]) == config["protocol_sha256"], "Protocol identity differs")
    return config


def load_bound_inputs(config):
    """Bind both historical arms to original arrays and the same frozen rows."""
    import pandas as pd
    split = read_json(ROOT / config["split_manifest"])
    upstream = ROOT / config["upstream_run"]
    original_run = read_json(upstream / "run.json")
    original_complete = read_json(upstream / "complete.json")
    require(original_complete["identity_sha256"] == hash_json(original_run["identity"]), "Original run identity differs")
    verify_files(ROOT, original_run["identity"]["sources"])
    for name, version in original_run["identity"]["environment"]["packages"].items():
        require(importlib.metadata.version(name) == version, f"Historical numerical dependency changed: {name}")
    development = upstream / "development"
    bundle = read_json(development / "bundle.json")
    require(bundle["metadata_sha256"] == hash_json({name: value for name, value in bundle.items() if name != "metadata_sha256"}),
            "Original development bundle seal differs")
    verify_files(development, bundle["files"])
    for name, digest in original_complete["files"].items():
        if name.startswith("development/"):
            checked_file(upstream, name, digest)
    original_models = read_json(development / "models/manifest.json")
    verify_files(development / "models", original_models["files"])
    require(original_models["complete"] is True and original_models["stage"] == "development"
            and original_models["training_rows"] == 2896 and original_models["training_subjects"] == 720
            and original_models["seeds"] == {"fusion": [0, 1, 2], "gbm": [0]}
            and original_models["settings"]["fusion"]["epochs"] == 8
            and original_models["settings"]["fusion"]["modalities"] == ["tab", "ppg", "ecg", "acc"]
            and original_models["settings"]["fusion"]["fusion"] == "attention", "Original model recipe differs")
    require(bundle["recording_ids"] == split["validation_ids"], "Original validation IDs differ")
    for name in ("train_ids", "validation_ids", "train_subjects", "validation_subjects"):
        require(original_models["identity"]["split"][name] == split[name], "Original model training/validation membership differs")
    cache = Path(original_run["cache_dir"])
    feature_path = cache / "features.csv"
    relative_feature = str(feature_path.resolve().relative_to(ROOT))
    checked_file(ROOT, relative_feature, config["expected_hashes"][relative_feature])
    frame = pd.read_csv(feature_path, dtype={"ID": str, "pid": str}, float_precision="round_trip")
    require(frame["ID"].is_unique, "Cache recording IDs are duplicated")
    frame = frame.set_index("ID")
    inputs = {}
    for part, count, n_subjects in (("train", 2896, 720), ("validation", 724, 180)):
        rows = frame.loc[split[part + "_ids"]]
        require(len(rows) == count and rows["pid"].nunique() == n_subjects
                and set(rows["pid"]) == set(split[part + "_subjects"])
                and (rows["split"] == "train").all(), "Frozen labelled cohort differs")
        inputs[part + "_ids"] = rows.index.to_numpy(dtype=str)
        inputs[part + "_subjects"] = rows["pid"].to_numpy(dtype=str)
        inputs[part + "_rounds"] = round_values(rows["round"].to_numpy(), rows["pid"], len(rows))
        inputs[part + "_targets"] = prediction(rows[["sbp", "dbp"]].to_numpy(dtype=np.float64))
    require(not set(inputs["train_ids"]) & set(inputs["validation_ids"])
            and not set(inputs["train_subjects"]) & set(inputs["validation_subjects"]), "Frozen partitions overlap")
    calibration = fit_calibration(inputs["train_targets"], inputs["train_subjects"], inputs["train_rounds"], inputs["train_ids"])
    close_values(read_json(development / "calibration.json"), calibration, "training_only_calibration")
    original = load_npz(development / "validation_predictions.npz")
    require(original["fusion"].dtype == original["fusion_per_seed"].dtype == np.float32
            and original["fusion_per_seed"].shape == (3, 724, 2)
            and np.array_equal(original["fusion"], original["fusion_per_seed"].mean(axis=0)),
            "Original float32 neural ensemble arithmetic differs")
    require(original["gbm"].dtype == np.float64 and original["gbm_per_seed"].shape == (1, 724, 2)
            and np.array_equal(original["gbm"], original["gbm_per_seed"][0]), "Shared single-seed LightGBM differs")
    inputs.update(gbm=original["gbm"], original_nn=original["fusion"], original_per_seed=original["fusion_per_seed"])
    bs4 = ROOT / config["beat_study"]
    study_manifest, study = sealed(bs4 / "study_manifest.json"), sealed(bs4 / "study.json")
    require(study_manifest["status"] == "complete" and study_manifest["fit_count"] == 12
            and study_manifest["study_sha256"] == hash_file(bs4 / "study.json"), "BS4 completion identity differs")
    verify_files(ROOT, study["identity"]["sources"])
    accepted = sealed(ROOT / config["bs4_acceptance"])
    require(accepted["status"] == "passed" and accepted["milestone_complete"] is True
            and accepted["saved_models_replayed"] == 24, "BS4 accepted model replay is required")
    verification_path = ROOT / accepted["independent_verification"]["path"]
    require(hash_file(verification_path) == accepted["independent_verification"]["sha256"], "BS4 verification reference differs")
    receipt = sealed(verification_path)
    require(receipt["status"] == "passed" and receipt["saved_models_replayed"] == 24
            and receipt["verification_optimizer_updates"] == 0
            and receipt["identity"]["study_manifest_sha256"] == hash_file(bs4 / "study_manifest.json"),
            "BS4 saved-model acceptance differs")
    checked_file(ROOT, "scripts/verify_track1_att_fusion_bs4.py", receipt["identity"]["verifier_sha256"])
    previous_inputs = load_npz(bs4 / "inputs.npz")
    for part in ("train", "validation"):
        for key in ("ids", "subjects", "targets"):
            require(np.array_equal(inputs[part + "_" + key], previous_inputs[part + "_" + key]), "BS4 frozen input alignment differs")
    candidate = []
    for seed, epoch in enumerate((11, 23, 9)):
        relative = f"fits/mean_beat_embeddings/seed{seed}"
        path = bs4 / relative
        manifest, started = sealed(path / "manifest.json"), sealed(path / "started.json")
        require(study_manifest["files"][relative + "/manifest.json"] == hash_file(path / "manifest.json"), "BS4 fit binding differs")
        verify_files(path, manifest["files"])
        verify_files(ROOT / "src/bp_monitor_att_fusion", started["source_hashes"])
        require(manifest["status"] == "complete" and manifest["best_epoch"] == epoch and manifest["completed_steps"] == 1472
                and started["epochs"] == 32 and started["seed"] == seed and started["variant"] == "mean_beat_embeddings",
                "Candidate frozen seed or checkpoint differs")
        for part in ("train", "validation"):
            require(started["partitions"][part]["ids"] == inputs[part + "_ids"].tolist()
                    and started["partitions"][part]["subjects"] == inputs[part + "_subjects"].tolist(), "Candidate fitted partition differs")
        predictions = load_npz(path / "predictions.npz")["validation"]
        require(predictions.dtype == np.float32 and predictions.shape == (32, 724, 2), "Candidate prediction tensor differs")
        replay_name = f"mean_beat_embeddings/seed{seed}/best"
        replay = receipt["replays"][replay_name]
        require(replay["status"] == "passed" and replay["epoch"] == epoch
                and replay["final_or_best_predictions_exact"] is True and replay["five_view_arithmetic_exact"] is True,
                "Candidate checkpoint has not passed exact saved-model acceptance")
        replay_dir = verification_path.parent / "replays" / replay_name
        verify_files(replay_dir, replay["files"])
        replay_values = load_npz(replay_dir / "predictions.npz")
        require(np.array_equal(replay_values["validation"], predictions[epoch - 1]), "Candidate replay/prediction alignment differs")
        candidate.append(predictions[epoch - 1].astype(np.float64))
    inputs["candidate_per_seed"] = np.stack(candidate)
    inputs["candidate_nn"] = inputs["candidate_per_seed"].mean(axis=0)
    return inputs, calibration, original, bundle


def arrays_close(actual, expected, name, *, exact=False):
    actual, expected = np.asarray(actual), np.asarray(expected)
    require(actual.shape == expected.shape, f"Array shape differs: {name}")
    if exact or expected.dtype.kind in "US":
        require(np.array_equal(actual, expected), f"Exact array differs: {name}")
    else:
        require(np.isfinite(actual).all() and np.allclose(actual, expected, rtol=1e-12, atol=1e-12),
                f"Independent numerical array differs: {name}")


def completed_study(study):
    manifest = sealed(study / "manifest.json")
    require(manifest["status"] == "complete" and manifest["method"] == "m6_mean_beat_hybrid_v1",
            "M6 comparison is not complete")
    verify_files(study, manifest["files"], exact=True, exclusions=("manifest.json",))
    verify_files(ROOT, manifest["source_hashes"])
    provenance = read_json(study / "provenance.json")
    require(provenance["source_hashes"] == manifest["source_hashes"]
            and provenance["config"]["sha256"] == manifest["config_sha256"], "M6 source identity differs")
    for reference in provenance["references"]:
        path = Path(reference["path"])
        require(path.is_file() and not path.is_symlink() and path.stat().st_size == reference["bytes"]
                and hash_file(path) == reference["sha256"], f"M6 input reference changed: {path}")
    for key in ("new_model_fits", "model_forward_passes", "optimizer_updates"):
        require(manifest[key] == 0, "M6 must consume saved predictions only")
    return manifest


def check_csvs(study, inputs, arrays):
    import pandas as pd
    for arm in ARMS:
        for label in ("ensemble", "seed0", "seed1", "seed2"):
            frame = pd.read_csv(study / f"validation_{arm}_{label}.csv",
                                dtype={"ID": str, "pid": str}, float_precision="round_trip")
            require(list(frame.columns) == ["ID", "pid", "round", "sbp", "dbp"]
                    + [stage + "_" + target for stage in STAGES for target in ("SBP", "DBP")],
                    "Validation CSV schema differs")
            for column, key in (("ID", "ids"), ("pid", "subjects"), ("round", "rounds")):
                arrays_close(frame[column], inputs["validation_" + key], column, exact=True)
            arrays_close(frame[["sbp", "dbp"]], inputs["validation_targets"], "CSV targets", exact=True)
            prefix = arm + "__" + ("" if label == "ensemble" else label + "__")
            for stage in STAGES:
                arrays_close(frame[[stage + "_SBP", stage + "_DBP"]], arrays[prefix + stage],
                             "CSV " + prefix + stage, exact=True)


def check_report(report, study, manifest, summary):
    import csv
    receipt = sealed(report / "manifest.json", "manifest_sha256")
    require(receipt["status"] == "complete" and receipt["study_manifest_sha256"] == hash_file(study / "manifest.json")
            and receipt["training_performed"] is False and receipt["model_inference_performed"] is False,
            "Report binding differs")
    checked_file(ROOT, "scripts/report_track1_att_fusion_mean_beat_hybrid.py", receipt["report_script_sha256"])
    verify_files(report, receipt["files"], exact=True, exclusions=("manifest.json",))
    close_values(receipt["source_identity"], {key: manifest[key] for key in ("config_sha256", "source_hashes", "environment")})
    require(read_json(report / "metrics.json") == summary, "Report metrics differ")
    with (report / "stage_metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 64, "Report stage table is incomplete")
    seen = set()
    for row in rows:
        identity = row["arm"], row["scope"], row["seed"], row["stage"]
        require(identity not in seen, "Duplicate report stage row")
        seen.add(identity)
        cell = summary["arms"][row["arm"]][row["scope"]]
        cell = cell[row["seed"]] if row["scope"] == "per_seed" else cell
        close_values({key: float(row[key]) for key in METRICS}, cell[row["stage"]], "report metric")
    with (report / "stage_differences.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 32, "Report difference table is incomplete")
    seen = set()
    for row in rows:
        identity = row["scope"], row["seed"], row["stage"]
        require(identity not in seen, "Duplicate report difference row")
        seen.add(identity)
        cells = {arm: summary["arms"][arm][row["scope"]] for arm in ARMS}
        if row["scope"] == "per_seed":
            cells = {arm: cell[row["seed"]] for arm, cell in cells.items()}
        expected = {key: cells["candidate"][row["stage"]][key]-cells["original"][row["stage"]][key] for key in METRICS}
        close_values({key: float(row[key]) for key in METRICS}, expected, "report difference")
    return {"path": str(report / "manifest.json"), "sha256": hash_file(report / "manifest.json"),
            "metric_rows": 64, "difference_rows": 32}


def verify(study, output, config_path, report):
    study, output, report = Path(study).resolve(), Path(output).resolve(), Path(report).resolve()
    with output_lock(output):
        require(not output.exists(), "Verification output exists; use a fresh directory")
        output.mkdir(parents=True)
        start = time.monotonic()
        try:
            config = check_config(config_path)
            before = preservation(ROOT / config["preservation_before"])
            manifest = completed_study(study)
            require(hash_file(study / "configuration.yaml") == hash_file(config_path), "Saved configuration differs")
            require(read_json(study / "resolved_configuration.json") == config, "Resolved configuration differs")
            inputs, calibration, original, bundle = load_bound_inputs(config)
            saved_inputs = load_npz(study / "inputs.npz")
            require(set(saved_inputs) == set(inputs), "Saved input schema differs")
            for key, values in inputs.items():
                arrays_close(saved_inputs[key], values, "input " + key, exact=True)
            close_values(read_json(study / "calibration.json"), calibration, "saved training calibration")
            expected, arrays = recompute(inputs["validation_targets"], inputs["validation_subjects"],
                inputs["validation_rounds"], inputs["gbm"], {arm: inputs[arm + "_nn"] for arm in ARMS},
                {arm: {seed: inputs[arm + "_per_seed"][seed] for seed in range(3)} for arm in ARMS}, calibration)
            summary = read_json(study / "metrics.json")
            close_values(summary, expected, "independent metrics")
            close_values(summary, {"evaluation_scope": "development-selection", "primary_metric": "weighted_MAE",
                "counts": {"validation_recordings": 724, "validation_subjects": 180},
                "new_model_fits": 0, "model_forward_passes": 0, "optimizer_updates": 0,
                "test_predictions": False, "final_refit": False, "automatic_promotion": False})
            close_values(read_json(study / "selection.json"), {arm: expected["arms"][arm]["selection"] for arm in ARMS})
            predictions, samples = load_npz(study / "predictions.npz"), load_npz(study / "bootstrap.npz")
            mapped = {}
            for name, values in arrays.items():
                parts = name.split("/")
                if parts[0] == "bootstrap":
                    arrays_close(samples[parts[1]], values, name)
                else:
                    key = "__".join(parts[1:])
                    mapped[key] = values
                    arrays_close(predictions[key], values, name)
            require(set(predictions) == set(mapped) and set(samples) == set(PAIRED_STAGES), "Output array inventory differs")
            for stage in STAGES:
                arrays_close(predictions["original__" + stage], original["stage_" + stage], "historical " + stage, exact=True)
            development = ROOT / config["upstream_run"] / "development"
            close_values(expected["arms"]["original"]["selection"], read_json(development / "selection.json"), "historical selection")
            close_values(expected["arms"]["original"]["ensemble"], read_json(development / "validation_metrics.json"), "historical metrics")
            check_csvs(study, inputs, predictions)
            report_receipt = check_report(report, study, manifest, summary)
            np.savez(output / "independent_predictions.npz", **mapped)
            atomic_json(output / "independent_metrics.json", expected)
            require(completed_study(study) == manifest, "Completed study changed during verification")
            after = preservation(ROOT / config["preservation_before"])
            require(before == after, "Preservation changed during verification")
            receipt = {"schema_version": 1, "method": config["method"], "status": "passed",
                "created_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.monotonic()-start,
                "study_manifest": {"path": str(study / "manifest.json"), "sha256": hash_file(study / "manifest.json")},
                "report_manifest": report_receipt, "verifier_sha256": hash_file(Path(__file__)),
                "config_sha256": hash_file(config_path), "preservation": after,
                "prediction_arrays_verified": len(mapped), "bootstrap_arrays_verified": len(samples),
                "bootstrap_draws_per_stage": 10000, "historical_pipeline_reproduced_exactly": True,
                "validation_recordings": 724, "validation_subjects": 180,
                "new_model_fits": 0, "model_forward_passes": 0, "optimizer_updates": 0,
                "test_predictions": False, "final_refit": False,
                "numerical_tolerance": {"absolute": 1e-12, "relative": 1e-12},
                "files": {path.name: hash_file(path) for path in sorted(output.iterdir()) if path.is_file()}}
            atomic_json(output / "verification.json", {**receipt, "sha256": hash_json(receipt)})
            return receipt
        except Exception as error:
            import traceback
            failure = {"status": "failed", "error": repr(error), "traceback": traceback.format_exc(),
                       "verifier_sha256": hash_file(Path(__file__)), "new_model_fits": 0, "optimizer_updates": 0}
            atomic_json(output / "failure.json", {**failure, "sha256": hash_json(failure)})
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/methods/att_fusion/mean_beat_hybrid_v1.yaml")
    args = parser.parse_args()
    receipt = verify(args.study, args.output, args.config, args.report)
    print(json.dumps({key: receipt[key] for key in ("status", "prediction_arrays_verified", "bootstrap_arrays_verified", "preservation")}, indent=2))
