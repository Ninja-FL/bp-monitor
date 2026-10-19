"""Saved-prediction comparison of updated LightGBM and Mean Beats.

This module does not import a trainer or load a model. Source-file checksums,
record identities and numerical validity are checked once at ingestion. There
are no regenerated-tensor hashes and no numerical repeatability diagnostics in
the calculation path.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import yaml

from bp_monitor_hybrid import blending
from bp_monitor_hybrid.runtime import atomic_json, environment, hash_file, hash_json, read_json
from .runtime import ROOT, output_lock


METHOD = "updated_gbm_mean_beats_v1"
DEFAULT_CONFIG = ROOT / "configs/methods/att_fusion/updated_gbm_mean_beats_v1.yaml"
CONFIG_SHA256 = "3c6e0e3f9a10bcaa13526b0c4fe2fa3721feed7ec4c84e76e6f2694711457f4d"
ARMS = ("original_gbm_mean_beats", "updated_gbm_fusion", "updated_gbm_mean_beats")
ARM_SOURCES = {
    "original_gbm_mean_beats": ("original_gbm", "mean_beats"),
    "updated_gbm_fusion": ("updated_gbm", "updated_fusion"),
    "updated_gbm_mean_beats": ("updated_gbm", "mean_beats"),
}
STAGES = ("gbm_raw", "fusion_raw", "blend_raw", "gbm_subject_average",
          "fusion_subject_average", "blend_subject_average", "blend_round_corrected",
          "blend_high_bp_1_3", "blend_high_bp_1_7")
METRICS = ("SBP_MAE", "DBP_MAE", "weighted_MAE")
WEIGHTS = tuple(float(w) for w in np.arange(0., 1.01, .1))
PRIMARY_STAGE = "blend_round_corrected"
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 10000, 20261019
CONTRASTS = {"primary": "updated_gbm_fusion", "secondary": "original_gbm_mean_beats"}
SUBMISSIONS = {"sub_blend.csv": "blend_round_corrected",
               "sub_blend_aami.csv": "blend_high_bp_1_3",
               "sub_blend_stretch_k1_7.csv": "blend_high_bp_1_7"}


def seal(value):
    return {**value, "sha256": hash_json(value)}


def read_sealed(path):
    value = read_json(path)
    if value.get("sha256") != hash_json({k: v for k, v in value.items() if k != "sha256"}):
        raise ValueError(f"JSON seal mismatch: {path}")
    return value


def sources():
    names = ("src/bp_monitor_att_fusion/updated_gbm_mean_beats.py",
             "scripts/run_track1_att_fusion_updated_gbm_mean_beats.py",
             "src/bp_monitor_hybrid/blending.py", "src/bp_monitor_hybrid/runtime.py",
             "src/bp_monitor_att_fusion/runtime.py")
    return {name: hash_file(ROOT / name) for name in names}


def _path(value):
    value = Path(value)
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


def _same(actual, expected, name):
    if not np.array_equal(np.asarray(actual), np.asarray(expected)):
        raise ValueError(f"Identity/value mismatch: {name}")


def _frame(arrays, partition):
    result = pd.DataFrame({"ID": arrays[f"{partition}_ids"],
                           "pid": arrays[f"{partition}_subjects"],
                           "round": arrays[f"{partition}_rounds"]})
    if partition != "test":
        result[["sbp", "dbp"]] = arrays[f"{partition}_targets"]
    return result


def validate_arrays(arrays, *, full=True):
    """Check partition, row and target semantics without recomputing array hashes."""
    frames = {p: _frame(arrays, p) for p in ("train", "validation", "all_labelled", "test")}
    for name, rows in frames.items():
        blending._frame(rows, rounds=True)
        if name != "test":
            targets = blending._targets(rows)
            if not (targets[:, 0] > targets[:, 1]).all():
                raise ValueError(f"SBP/DBP target ordering: {name}")
    for a, b in (("train", "validation"), ("all_labelled", "test")):
        if set(frames[a].ID) & set(frames[b].ID) or set(frames[a].pid) & set(frames[b].pid):
            raise ValueError(f"Partition overlap: {a}/{b}")
    if set(frames["all_labelled"].ID) != set(frames["train"].ID) | set(frames["validation"].ID):
        raise ValueError("All-labelled population must equal the train/validation union")
    indexed = frames["all_labelled"].set_index("ID")
    for name in ("train", "validation"):
        rows = frames[name]
        for col in ("pid", "round", "sbp", "dbp"):
            _same(rows[col].to_numpy(), indexed.loc[rows.ID, col].to_numpy(), name + " " + col)
    if "test_targets" in arrays:
        raise ValueError("Test labels are not permitted")
    if full:
        expected = {"train": (2896, 720), "validation": (724, 180),
                    "all_labelled": (3620, 900), "test": (401, 100)}
        for partition, rows in frames.items():
            if (len(rows), rows.pid.nunique()) != expected[partition]:
                raise ValueError(f"Wrong frozen population: {partition}")
    for partition in ("validation", "test"):
        for source in ("original_gbm", "updated_gbm", "updated_fusion", "mean_beats"):
            pred = blending._prediction(arrays[f"{source}_{partition}"], len(frames[partition]), source)
            if not (pred[:, 0] > pred[:, 1]).all():
                raise ValueError(f"SBP/DBP prediction ordering: {source}/{partition}")
    return frames


def stages(rows, gbm, neural, weight, calibration):
    """Raw, averaged, round-corrected and two prospectively fixed stretches."""
    original = blending.apply_pipeline(rows, gbm, neural, weight, calibration)
    result = {k: original[k] for k in STAGES[:7]}
    corrected = original[PRIMARY_STAGE]
    centre = np.asarray(calibration["centre"], dtype=np.float64)
    for factor, name in ((1.3, "blend_high_bp_1_3"), (1.7, "blend_high_bp_1_7")):
        result[name] = np.where(corrected > centre, centre + factor * (corrected - centre), corrected)
    if any(not np.isfinite(v).all() for v in result.values()):
        raise ValueError("Non-finite stage prediction")
    return result


def select_weight(validation, gbm, neural, calibration):
    """Select on subject averaging PLUS training-derived round correction.

    Both high-BP alternatives are excluded. An improvement must exceed 1e-9,
    otherwise the earlier/lower neural weight is retained.
    """
    best_weight, best_score, candidates = 0., float("inf"), []
    for weight in WEIGHTS:
        prediction = stages(validation, gbm, neural, weight, calibration)[PRIMARY_STAGE]
        score = blending.metrics(validation, prediction)
        candidates.append({"weight": weight, **score})
        if score["weighted_MAE"] < best_score - 1e-9:
            best_weight, best_score = weight, score["weighted_MAE"]
    return {"weight": best_weight, "candidates": candidates}


def bootstrap(validation, predictions, *, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Paired subject resampling; no checkpoint or blend reselection in draws."""
    subjects = np.asarray(sorted(validation.pid.unique()), dtype=str)
    lookup = {subject: i for i, subject in enumerate(subjects)}
    groups = np.array([lookup[s] for s in validation.pid], dtype=np.int64)
    counts = np.bincount(groups, minlength=len(subjects))
    indices = np.random.default_rng(seed).integers(0, len(subjects), size=(draws, len(subjects)))
    denominator = counts[indices].sum(axis=1)
    target = validation[["sbp", "dbp"]].to_numpy(dtype=np.float64)
    summed = {}
    points = {}
    for arm in ARMS:
        pred = predictions[f"validation__{arm}__{PRIMARY_STAGE}"]
        errors = np.abs(target - pred)
        sums = np.zeros((len(subjects), 2), dtype=np.float64)
        np.add.at(sums, groups, errors)
        summed[arm] = sums[indices].sum(axis=1) / denominator[:, None]
        points[arm] = blending.metrics(validation, pred)
    saved = {"indices": indices, "subject_ids": subjects}
    summaries = {}
    candidate = "updated_gbm_mean_beats"
    for name, reference in CONTRASTS.items():
        delta = summed[candidate] - summed[reference]
        delta = np.column_stack([delta, delta @ np.array([.6, .4])])
        low, high = np.percentile(delta, [2.5, 97.5], axis=0)
        saved[name] = delta
        summaries[name] = {
            "candidate": candidate, "reference": reference, "stage": PRIMARY_STAGE,
            "point_delta": {m: points[candidate][m] - points[reference][m] for m in METRICS},
            "ci_low": dict(zip(METRICS, low.tolist())), "ci_high": dict(zip(METRICS, high.tolist())),
            "bootstrap_draws": draws, "bootstrap_seed": seed,
            "conditional_on_selected_models_and_weights": True,
        }
    return summaries, saved


def analyze(inputs, *, full=True, bootstrap_draws=BOOTSTRAP_DRAWS):
    """Pure calculation from saved source arrays; no disk writes or fitting."""
    arrays = inputs["arrays"] if "arrays" in inputs else inputs
    frames = validate_arrays(arrays, full=full)
    calibration = {"development": blending.fit_calibration(frames["train"]),
                   "final": blending.fit_calibration(frames["all_labelled"])}
    selection = {"schema_version": 1, "selection_stage": PRIMARY_STAGE, "arms": {}}
    predictions, scores = {}, {}
    for arm, (gbm, neural) in ARM_SOURCES.items():
        selected = select_weight(frames["validation"], arrays[f"{gbm}_validation"],
                                 arrays[f"{neural}_validation"], calibration["development"])
        selection["arms"][arm] = selected
        for partition, calibration_key in (("validation", "development"), ("test", "final")):
            calculated = stages(frames[partition], arrays[f"{gbm}_{partition}"],
                                arrays[f"{neural}_{partition}"], selected["weight"], calibration[calibration_key])
            predictions.update({f"{partition}__{arm}__{stage}": pred for stage, pred in calculated.items()})
            if partition == "validation":
                scores[arm] = {stage: blending.metrics(frames[partition], pred) for stage, pred in calculated.items()}
    contrasts, samples = bootstrap(frames["validation"], predictions, draws=bootstrap_draws)
    return {"selection": selection, "calibration": calibration, "predictions": predictions,
            "metrics": {"schema_version": 1, "validation": scores, "contrasts": contrasts},
            "bootstrap": samples}


def submission_frame(ids, prediction):
    prediction = blending._prediction(prediction, len(ids), "Submission predictions")
    if len(set(ids)) != len(ids) or not (prediction[:, 0] > prediction[:, 1]).all():
        raise ValueError("Submission ID or SBP/DBP ordering failure")
    rounded = np.round(prediction, 2)
    if not (rounded[:, 0] > rounded[:, 1]).all():
        raise ValueError("Rounded submission SBP/DBP ordering failure")
    return pd.DataFrame({"ID": np.asarray(ids, dtype=str), "Predicted_SBP": rounded[:, 0],
                         "Predicted_DBP": rounded[:, 1]})


def _load_npz(path):
    with np.load(path, allow_pickle=False) as saved:
        return {k: saved[k].copy() for k in saved.files}


def _table(path):
    return pd.read_csv(path, dtype={"ID": str, "pid": str}, float_precision="round_trip")


def _align(source_ids, wanted_ids, name):
    source_ids, wanted_ids = list(source_ids), list(wanted_ids)
    if len(set(source_ids)) != len(source_ids) or len(set(wanted_ids)) != len(wanted_ids):
        raise ValueError(f"Duplicate alignment IDs: {name}")
    if set(source_ids) != set(wanted_ids):
        raise ValueError(f"Alignment population mismatch: {name}")
    lookup = {value: i for i, value in enumerate(source_ids)}
    return np.array([lookup[value] for value in wanted_ids], dtype=np.int64)


def checked_source(reference, *, original_archive=None, destination=None):
    """Verify bytes at the original or relocated archive-relative location."""
    path = _path(reference["path"])
    if original_archive is not None and path.is_relative_to(original_archive):
        path = Path(destination) / path.relative_to(original_archive)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or symbolic source file: {path}")
    actual = hash_file(path)
    if actual != reference["sha256"]:
        raise ValueError(f"Input checksum mismatch: {path}")
    return path, {"path": str(path), "sha256": actual, "bytes": path.stat().st_size}


def load_inputs(config=DEFAULT_CONFIG, *, upstream_root=None):
    """Read checksum-pinned sources; align every prediction by explicit IDs.

    Upstream arrays contain no IDs, so their immutable features table and split
    file are the row-order witnesses. Project arrays carry their own IDs. Every
    permutation is recorded in provenance rather than silently assumed equal.
    """
    config_path = _path(config)
    if hash_file(config_path) != CONFIG_SHA256:
        raise ValueError("Configuration differs from the pre-score frozen protocol")
    cfg = yaml.safe_load(config_path.read_text())
    if cfg.get("schema_version") != 1 or cfg.get("method") != METHOD:
        raise ValueError("Unsupported comparison configuration")
    setting = cfg["settings"]
    if (not np.allclose(setting["weights"], WEIGHTS, atol=1e-15, rtol=0)
            or setting["tie_tolerance"] != 1e-9
            or setting["bootstrap_iterations"] != BOOTSTRAP_DRAWS
            or setting["bootstrap_seed"] != BOOTSTRAP_SEED
            or setting["high_bp_factors"] != [1.3, 1.7]):
        raise ValueError("Configuration changed the fixed comparison recipe")
    original_archive = _path(cfg["frozen_inputs"]["upstream_features"]["path"]).parent.parent
    destination = Path(upstream_root).resolve() if upstream_root is not None else original_archive
    references, paths = {}, {}

    def bind(role, reference, relocate=False):
        path, record = checked_source(reference, original_archive=original_archive if relocate else None,
                                      destination=destination)
        paths[role] = path
        references[role] = record

    for role, ref in cfg["frozen_inputs"].items():
        bind(role, ref, relocate=True)
    bind("protocol", cfg["protocol"])
    bind("preservation_before", cfg["preservation_before"])
    references["configuration"] = {"path": str(config_path), "sha256": hash_file(config_path),
                                    "bytes": config_path.stat().st_size}

    historical = read_sealed(paths["historical_manifest"])
    old_acceptance = read_sealed(paths["historical_acceptance"])
    final = read_sealed(paths["mean_final_complete"])
    bundle = read_sealed(paths["mean_final_bundle"])
    accepted = read_sealed(paths["mean_final_acceptance"])
    verified = read_sealed(paths["mean_final_verification"])
    if (historical["status"] != "complete" or old_acceptance["status"] != "passed"
            or old_acceptance["study_manifest"]["sha256"] != hash_file(paths["historical_manifest"])
            or historical["files"]["inputs.npz"] != hash_file(paths["historical_inputs"])
            or historical["files"]["provenance.json"] != hash_file(paths["historical_provenance"])):
        raise ValueError("Historical development predictions are not bound to accepted results")
    if (final["status"] != "complete" or bundle["status"] != "complete" or accepted["status"] != "complete"
            or verified["status"] != "passed"
            or final["files"]["final/test_predictions.npz"] != hash_file(paths["mean_final_predictions"])
            or final["files"]["final/bundle.json"] != hash_file(paths["mean_final_bundle"])
            or bundle["files"]["test_predictions.npz"] != hash_file(paths["mean_final_predictions"])
            or verified["identity"]["complete_sha256"] != hash_file(paths["mean_final_complete"])):
        raise ValueError("Full-data predictions are not bound to accepted saved-model replay")
    if (bundle["training_rows"], bundle["training_subjects"], bundle["test_rows"], bundle["test_subjects"],
        bundle["epochs"], bundle["schedule_epochs"], bundle["seeds"]) != (
            3620, 900, 401, 100, 11, 32, [1000, 1001, 1002, 1003, 1004]):
        raise ValueError("Unexpected Mean Beats full-data refit recipe")
    if (final.get("test_targets_used") or bundle.get("test_targets_used") or verified.get("test_targets_used")
            or verified.get("verification_optimizer_updates") != 0):
        raise ValueError("Saved final inference used test labels or optimizer updates")

    upstream_split = read_json(paths["upstream_split"])
    project_split = read_json(paths["project_split"])
    for name in ("train_ids", "validation_ids", "train_subjects", "validation_subjects"):
        _same(upstream_split[name], project_split[name], "frozen split " + name)
    all_rows = _table(paths["upstream_features"])
    blending._frame(all_rows, rounds=True)
    if len(all_rows) != 4021 or set(all_rows["split"]) != {"train", "test"}:
        raise ValueError("Unexpected upstream feature inventory")
    labelled = all_rows.loc[all_rows.split == "train"].reset_index(drop=True)
    upstream_test = all_rows.loc[all_rows.split == "test"].reset_index(drop=True)
    upstream_validation = labelled.loc[labelled.pid.isin(upstream_split["validation_subjects"])].reset_index(drop=True)
    if upstream_test[["sbp", "dbp"]].notna().any().any():
        raise ValueError("Upstream test targets must be absent")
    index = labelled.set_index("ID", drop=False)
    train = index.loc[project_split["train_ids"]].reset_index(drop=True)
    validation = index.loc[project_split["validation_ids"]].reset_index(drop=True)
    sample = _table(paths["sample_submission"])
    test_order = _align(upstream_test.ID, sample.ID, "upstream test/sample submission")
    test = upstream_test.iloc[test_order].reset_index(drop=True)
    val_order = _align(upstream_validation.ID, validation.ID, "upstream validation/project")
    old = _load_npz(paths["historical_inputs"])
    mean_final = _load_npz(paths["mean_final_predictions"])
    for name, rows in (("train", train), ("validation", validation)):
        for column, suffix in (("ID", "ids"), ("pid", "subjects"), ("round", "rounds")):
            _same(rows[column].to_numpy(), old[name + "_" + suffix], "historical " + name + " " + suffix)
        _same(rows[["sbp", "dbp"]].to_numpy(dtype=np.float64), old[name + "_targets"], "historical " + name + " targets")
    mean_order = _align(mean_final["test_ids"], test.ID, "Mean Beats final/sample submission")
    _same(mean_final["test_subjects"][mean_order], test.pid.to_numpy(), "Mean Beats test subjects")
    _same(mean_final["test_rounds"][mean_order], test["round"].to_numpy(), "Mean Beats test rounds")
    _same(old["candidate_nn"], old["candidate_per_seed"].mean(axis=0, dtype=np.float64), "development Mean Beats ensemble")
    _same(mean_final["neural"], mean_final["neural_per_seed"].mean(axis=0, dtype=np.float64), "final Mean Beats ensemble")
    _same(mean_final["gbm"], mean_final["gbm_per_seed"].mean(axis=0, dtype=np.float64), "final original GBM ensemble")
    arrays = {}
    for name, frame in (("train", train), ("validation", validation), ("all_labelled", labelled), ("test", test)):
        arrays.update({name + "_ids": frame.ID.to_numpy(dtype=str), name + "_subjects": frame.pid.to_numpy(dtype=str),
                       name + "_rounds": frame["round"].to_numpy(dtype=np.int64)})
        if name != "test":
            arrays[name + "_targets"] = frame[["sbp", "dbp"]].to_numpy(dtype=np.float64)
    for partition, order, source_rows in (("validation", val_order, upstream_validation), ("test", test_order, upstream_test)):
        for role in ("updated_gbm", "updated_fusion"):
            values = np.load(paths[f"{role}_{partition}"], allow_pickle=False)
            arrays[f"{role}_{partition}"] = blending._prediction(values, len(source_rows), role)[order]
    arrays.update({"original_gbm_validation": old["gbm"].copy(), "mean_beats_validation": old["candidate_nn"].copy(),
                   "original_gbm_test": mean_final["gbm"][mean_order].copy(),
                   "mean_beats_test": mean_final["neural"][mean_order].copy()})
    validate_arrays(arrays)
    archive_submissions = {}
    for role, stage in (("upstream_standard_csv", PRIMARY_STAGE), ("upstream_high13_csv", "blend_high_bp_1_3"),
                        ("upstream_high17_csv", "blend_high_bp_1_7")):
        frame = _table(paths[role])
        if frame.columns.tolist() != ["ID", "Predicted_SBP", "Predicted_DBP"]:
            raise ValueError("Unexpected archived submission schema")
        _same(frame.ID.to_numpy(), test.ID.to_numpy(), "archive submission IDs " + role)
        archive_submissions[stage] = frame
    provenance = {
        "schema_version": 1, "method": METHOD, "config": references["configuration"],
        "protocol": references["protocol"], "frozen_inputs": references, "references": references,
        "source_hashes": sources(), "environment": environment(), "upstream_commit": cfg["upstream_commit"],
        "upstream_root": str(destination),
        "alignment": {"upstream_validation_to_project": val_order.tolist(), "upstream_test_to_sample": test_order.tolist(),
                      "mean_final_test_to_sample": mean_order.tolist(),
                      "upstream_validation_source_ids": upstream_validation.ID.tolist(),
                      "upstream_test_source_ids": upstream_test.ID.tolist(),
                      "mean_final_test_source_ids": mean_final["test_ids"].tolist()},
        "selected_development_checkpoints": read_json(paths["historical_provenance"])["selected_checkpoints"],
        "scope": "saved predictions only; development-selection results; no model fitting or forward passes",
        "test_targets_used": False, "test_score_used_for_selection": False,
        "upstream_high17_has_public_leaderboard_informed_origin": True,
    }
    return {"arrays": arrays, "config": cfg, "config_path": config_path, "provenance": provenance,
            "archive_submissions": archive_submissions}


def run(config=DEFAULT_CONFIG, output=None, *, upstream_root=None):
    """Create one immutable saved-prediction comparison and candidate submissions."""
    if output is None:
        raise ValueError("A fresh output directory is required")
    output = _path(output)
    with output_lock(output):
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite an existing output: {output}")
        inputs = load_inputs(config, upstream_root=upstream_root)
        result = analyze(inputs)
        parity = {}
        for stage, archived in inputs["archive_submissions"].items():
            prediction = result["predictions"][f"test__updated_gbm_fusion__{stage}"]
            rebuilt = submission_frame(inputs["arrays"]["test_ids"], prediction)
            _same(rebuilt.ID.to_numpy(), archived.ID.to_numpy(), "reproduced upstream submission IDs")
            _same(rebuilt[["Predicted_SBP", "Predicted_DBP"]].to_numpy(),
                  archived[["Predicted_SBP", "Predicted_DBP"]].to_numpy(), "reproduced upstream " + stage)
            parity[stage] = {"numeric_csv_values_exact": True, "rows": len(rebuilt)}
        output.mkdir(parents=True)
        shutil.copyfile(inputs["config_path"], output / "configuration.yaml")
        atomic_json(output / "provenance.json", inputs["provenance"])
        np.savez_compressed(output / "inputs.npz", **inputs["arrays"])
        np.savez_compressed(output / "predictions.npz", **result["predictions"])
        np.savez_compressed(output / "bootstrap.npz", **result["bootstrap"])
        for name in ("selection", "metrics", "calibration"):
            atomic_json(output / (name + ".json"), result[name])
        atomic_json(output / "upstream_reproduction.json", parity)
        (output / "final").mkdir()
        for filename, stage in SUBMISSIONS.items():
            pred = result["predictions"][f"test__updated_gbm_mean_beats__{stage}"]
            submission_frame(inputs["arrays"]["test_ids"], pred).to_csv(output / "final" / filename, index=False)
        files = {str(p.relative_to(output)): hash_file(p) for p in sorted(output.rglob("*")) if p.is_file()}
        complete = seal({"schema_version": 1, "method": METHOD, "status": "complete", "files": files,
                         "created_utc": datetime.now(timezone.utc).isoformat(),
                         "configuration_sha256": hash_file(inputs["config_path"]),
                         "protocol_sha256": inputs["provenance"]["protocol"]["sha256"], "source_hashes": sources(),
                         "new_model_fits": 0, "model_forward_passes": 0, "optimizer_updates": 0,
                         "test_targets_used": False, "test_performance_available": False,
                         "submission_upload": False, "test_rows": 401, "validation_rows": 724})
        atomic_json(output / "complete.json", complete)
    verify(output)
    return complete


def verify(output):
    """Checksum-verify a completed run without regenerating numerical inputs."""
    output = Path(output).resolve()
    manifest = read_sealed(output / "complete.json")
    if manifest.get("status") != "complete" or manifest.get("method") != METHOD:
        raise ValueError("Unsupported or incomplete comparison")
    actual = {str(p.relative_to(output)) for p in output.rglob("*") if p.is_file()}
    if actual != set(manifest["files"]) | {"complete.json"}:
        raise ValueError("Completed comparison inventory mismatch")
    for name, expected in manifest["files"].items():
        path = output / name
        if path.is_symlink() or not path.resolve().is_relative_to(output) or hash_file(path) != expected:
            raise ValueError(f"Completed artifact checksum mismatch: {name}")
    return manifest


verify_completed = verify
