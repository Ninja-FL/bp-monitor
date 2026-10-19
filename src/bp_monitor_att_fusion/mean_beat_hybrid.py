"""M6 saved-prediction comparison; no preparation, inference or model fitting."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import shutil
import traceback

import numpy as np
import pandas as pd
import yaml

from bp_monitor_hybrid import blending
from bp_monitor_hybrid.runtime import atomic_json, environment, hash_file, hash_json, read_json
from .runtime import ROOT, output_lock

DEFAULT_CONFIG = ROOT / "configs/methods/att_fusion/mean_beat_hybrid_v1.yaml"
CONFIG_SHA256 = "2b3f650c99215892c11dec8288373b0a74ff06c49e54a4e29227114765175406"
METHOD = "m6_mean_beat_hybrid_v1"
STAGES = ("gbm_raw", "fusion_raw", "blend_raw", "gbm_subject_average",
          "fusion_subject_average", "blend_subject_average", "blend_round_corrected", "blend_high_bp")
CONTRAST_STAGES = tuple(s for s in STAGES if not s.startswith("gbm_"))
METRICS = ("SBP_MAE", "DBP_MAE", "weighted_MAE")
ARMS = ("original", "candidate")
SEEDS = (0, 1, 2)
EPOCHS = (11, 23, 9)
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 10000, 20261012


def seal(value):
    return {**value, "sha256": hash_json(value)}


def read_sealed(path, key="sha256"):
    value = read_json(path)
    if value.get(key) != hash_json({k: v for k, v in value.items() if k != key}):
        raise ValueError(f"JSON seal mismatch: {path}")
    return value


def sources():
    paths = ("src/bp_monitor_att_fusion/mean_beat_hybrid.py",
             "scripts/run_track1_att_fusion_mean_beat_hybrid.py",
             "src/bp_monitor_hybrid/blending.py", "src/bp_monitor_hybrid/runtime.py",
             "src/bp_monitor_att_fusion/runtime.py")
    return {name: hash_file(ROOT / name) for name in paths}


def _path(value):
    value = Path(value)
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


def _same(actual, expected, name):
    if not np.array_equal(np.asarray(actual), np.asarray(expected)):
        raise ValueError(f"Exact alignment/value mismatch: {name}")


def _close(actual, expected, name):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f"Schema mismatch: {name}")
        for key in expected:
            _close(actual[key], expected[key], f"{name}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"Schema mismatch: {name}")
        for index, (a, b) in enumerate(zip(actual, expected)):
            _close(a, b, f"{name}.{index}")
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not np.isfinite(actual) or abs(actual - expected) > 1e-12:
            raise ValueError(f"Numerical reproduction mismatch: {name}")
    elif actual != expected:
        raise ValueError(f"Value mismatch: {name}")


def _table(path, columns=None):
    return pd.read_csv(path, dtype={"ID": str, "pid": str},
                       usecols=columns, float_precision="round_trip")


def validate_alignment(train, validation, split, beat_inputs, calibration, *, full=True):
    """No reordering: every source must already have the frozen recording order."""
    for name, frame in (("train", train), ("validation", validation)):
        blending._frame(frame, rounds=True)
        _same(frame.ID.to_numpy(), split[name + "_ids"], name + " frozen IDs")
        _same(frame.ID.to_numpy(), beat_inputs[name + "_ids"], name + " BS4 IDs")
        _same(frame.pid.to_numpy(), beat_inputs[name + "_subjects"], name + " subjects")
        _same(frame[["sbp", "dbp"]].to_numpy(dtype=np.float64),
              beat_inputs[name + "_targets"], name + " targets")
        if not np.isfinite(frame[["sbp", "dbp"]].to_numpy(dtype=np.float64)).all():
            raise ValueError("Targets must be finite original mmHg")
        _same(sorted(frame.pid.unique()), sorted(split[name + "_subjects"]), name + " frozen subjects")
    if set(train.pid) & set(validation.pid) or set(train.ID) & set(validation.ID):
        raise ValueError("Training and validation overlap")
    if full and (len(train), train.pid.nunique(), len(validation), validation.pid.nunique()) != (2896, 720, 724, 180):
        raise ValueError("Not the frozen 720/180 subject comparison")
    _same(calibration["fit_recording_ids"], train.ID.tolist(), "calibration training IDs")
    _same(calibration["fit_subject_ids"], train.pid.drop_duplicates().tolist(), "calibration training subjects")
    # This is a verification calculation only: the pipeline reuses the saved calibration.
    _close(blending.fit_calibration(train), calibration, "saved training-only calibration")


def load_inputs(config=DEFAULT_CONFIG, *, upstream_run=None, beat_study=None, beat_report=None):
    """Verify frozen sources and load saved validation predictions only."""
    config_path = Path(config).resolve()
    if hash_file(config_path) != CONFIG_SHA256:
        raise ValueError("M6 configuration differs from its frozen protocol")
    cfg = yaml.safe_load(config_path.read_text())
    replacements = {key: _path(override if override is not None else cfg[key])
                    for key, override in (("upstream_run", upstream_run),
                                          ("beat_study", beat_study), ("beat_report", beat_report))}
    references = {}

    def resolve(logical):
        value = _path(logical)
        for key, destination in replacements.items():
            original = _path(cfg[key])
            if value.is_relative_to(original):
                return destination / value.relative_to(original)
        return value

    def bind(path, expected=None, logical=None):
        raw = Path(path)
        if raw.is_symlink():
            raise ValueError(f"Unsafe symbolic input: {raw}")
        path = raw.resolve()
        key = str(path)
        if key not in references:
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Missing/unsafe input: {path}")
            references[key] = {"path": key, "sha256": hash_file(path), "bytes": path.stat().st_size}
        if expected is not None and references[key]["sha256"] != expected:
            raise ValueError(f"Input checksum mismatch: {logical or path}")
        return references[key]["sha256"]

    def inventory(directory, files):
        directory = Path(directory).resolve()
        for name, expected in files.items():
            value = (directory / name).resolve()
            if not value.is_relative_to(directory):
                raise ValueError("Input manifest escapes its directory")
            bind(value, expected)

    bind(config_path, CONFIG_SHA256)
    for logical, expected in cfg["expected_hashes"].items():
        bind(resolve(logical), expected, logical)
    if cfg["method"] != METHOD or cfg["settings"]["candidate_epochs"] != list(EPOCHS):
        raise ValueError("Unsupported M6 contract")
    bind(resolve(cfg["protocol"]), cfg["protocol_sha256"])
    bind(resolve(cfg["preservation_before"]))
    upstream, study, report = (replacements[k] for k in ("upstream_run", "beat_study", "beat_report"))
    dev = upstream / "development"
    bundle = read_sealed(dev / "bundle.json", "metadata_sha256")
    if bundle["stage"] != "development":
        raise ValueError("Only the upstream development bundle is permitted")
    inventory(dev, bundle["files"])
    models = read_json(dev / "models/manifest.json")
    if not models["complete"] or models["stage"] != "development" or models["seeds"] != {"fusion": [0, 1, 2], "gbm": [0]}:
        raise ValueError("Unexpected upstream model identity")
    for name, expected in models["identity"]["sources"].items():
        bind(ROOT / name, expected)
    env = environment()
    if any(env[key] != models["identity"]["environment"][key] for key in ("python", "packages")):
        raise ValueError("Numerical environment differs from accepted upstream environment")

    sm = read_sealed(study / "study_manifest.json")
    study_meta = read_sealed(study / "study.json")
    if sm["status"] != "complete" or sm["identity"] != study_meta["identity"]:
        raise ValueError("BS4 study is not the accepted complete identity")
    inventory(study, sm["files"])
    bind(study / "study.json", sm["study_sha256"])
    rm = read_sealed(report / "manifest.json", "manifest_sha256")
    if rm["status"] != "complete" or rm["study_manifest_sha256"] != hash_file(study / "study_manifest.json"):
        raise ValueError("BS4 report/study binding differs")
    inventory(report, rm["files"])
    for name, expected in rm["source_hashes"].items():
        bind(ROOT / name, expected)
    acceptance = read_sealed(resolve(cfg["bs4_acceptance"]))
    if acceptance["status"] != "passed" or not acceptance["milestone_complete"] or acceptance["saved_models_replayed"] != 24:
        raise ValueError("BS4 saved-model replay acceptance is incomplete")
    for key, actual in (("study_manifest", study / "study_manifest.json"),
                        ("report_manifest", report / "manifest.json")):
        bind(actual, acceptance[key]["sha256"])
    replay_ref = acceptance["independent_verification"]
    replay_path = resolve(replay_ref["path"])
    bind(replay_path, replay_ref["sha256"])
    replay = read_sealed(replay_path)
    if replay["status"] != "passed" or replay["saved_models_replayed"] != 24 or replay["verification_optimizer_updates"] != 0:
        raise ValueError("Accepted BS4 replay is not a successful zero-update verification")

    frozen = read_json(resolve(cfg["split_manifest"]))
    bind(upstream / "split.json")
    upstream_split = read_json(upstream / "split.json")
    for key in ("train_ids", "validation_ids", "train_subjects", "validation_subjects"):
        _same(upstream_split[key], frozen[key], "upstream " + key)
    feature_paths = [resolve(name) for name in cfg["expected_hashes"] if name.endswith("/features.csv")]
    if len(feature_paths) != 1:
        raise ValueError("One checksum-pinned parent feature table is required")
    columns = ["ID", "pid", "round", "sbp", "dbp"]
    all_rows = _table(feature_paths[0], columns)
    if not all_rows.ID.is_unique:
        raise ValueError("Duplicate parent recording identity")
    # Selection is an explicit frozen-ID lookup, followed by exact cross-source checks.
    train = all_rows.set_index("ID", drop=False).loc[frozen["train_ids"]].reset_index(drop=True)
    validation = _table(dev / "validation_predictions.csv")
    parent_val = all_rows.set_index("ID", drop=False).loc[frozen["validation_ids"]].reset_index(drop=True)
    for column in columns:
        _same(validation[column].to_numpy(), parent_val[column].to_numpy(), "parent validation " + column)
    with np.load(study / "inputs.npz", allow_pickle=False) as saved:
        beat_inputs = {key: saved[key].copy() for key in saved.files}
    calibration = read_json(dev / "calibration.json")
    validate_alignment(train, validation, frozen, beat_inputs, calibration)
    _same(bundle["recording_ids"], validation.ID.tolist(), "upstream bundle IDs")
    with np.load(dev / "validation_predictions.npz", allow_pickle=False) as saved:
        upstream_arrays = {key: saved[key].copy() for key in saved.files}
    if upstream_arrays["fusion"].dtype != np.float32 or upstream_arrays["fusion_per_seed"].dtype != np.float32:
        raise ValueError("Historical upstream ensemble precision changed")
    _same(upstream_arrays["fusion"], np.mean(upstream_arrays["fusion_per_seed"], axis=0), "upstream float32 seed mean")
    _same(upstream_arrays["gbm"], upstream_arrays["gbm_per_seed"][0], "shared GBM")
    candidates = []
    selected_checkpoints = []
    for seed, epoch in zip(SEEDS, EPOCHS):
        fit = study / "fits/mean_beat_embeddings" / f"seed{seed}"
        fm = read_sealed(fit / "manifest.json")
        inventory(fit, fm["files"])
        reference = next(v for v in sm["fits"] if v["variant"] == "mean_beat_embeddings" and v["seed"] == seed)
        bind(fit / "manifest.json", reference["manifest_sha256"])
        if (fm["status"], fm["variant"], fm["seed"], fm["epochs"], fm["best_epoch"], fm["completed_steps"]) != (
                "complete", "mean_beat_embeddings", seed, 32, epoch, 1472):
            raise ValueError("Candidate checkpoint differs from the frozen selection")
        if fm["qa_training_only"] or fm["identity"]["context"] != sm["identity"]["context"]:
            raise ValueError("Candidate context/partition provenance mismatch")
        for name, expected in fm["source_hashes"].items():
            bind(ROOT / "src/bp_monitor_att_fusion" / name, expected)
        for partition, rows in (("train", train), ("validation", validation)):
            _same(fm["partitions"][partition]["ids"], rows.ID.tolist(), "fit " + partition + " IDs")
            _same(fm["partitions"][partition]["subjects"], rows.pid.tolist(), "fit " + partition + " subjects")
        with np.load(fit / "predictions.npz", allow_pickle=False) as saved:
            epochs = saved["validation"].copy()
        if epochs.shape != (32, 724, 2) or epochs.dtype != np.float32 or not np.isfinite(epochs).all():
            raise ValueError("Malformed candidate predictions")
        report_epochs = np.load(report / f"predictions/mean_beat_embeddings/seed{seed}/validation.npy", allow_pickle=False)
        _same(epochs.astype(np.float64), report_epochs, "BS4 report predictions")
        candidates.append(epochs[epoch - 1].astype(np.float64))
        selected_checkpoints.append({"seed": seed, "epoch": epoch,
                                     "path": str(fit / "best.pt"), "sha256": fm["files"]["best.pt"],
                                     "manifest_sha256": reference["manifest_sha256"]})
    candidate_per_seed = np.stack(candidates)
    candidate = candidate_per_seed.mean(axis=0, dtype=np.float64)
    _same(candidate, np.load(report / "ensembles/mean_beat_embeddings/best_validation.npy", allow_pickle=False),
          "accepted BS4 float64 ensemble")
    report_metrics = read_json(report / "metrics.json")["variants"]["mean_beat_embeddings"]["ensemble"]["best_validation_selected"]
    _same([report_metrics["epochs_by_seed"][str(s)] for s in SEEDS], EPOCHS, "BS4 report epochs")
    inputs = {}
    for name, rows in (("train", train), ("validation", validation)):
        inputs.update({name + "_ids": rows.ID.to_numpy(dtype=str),
                       name + "_subjects": rows.pid.to_numpy(dtype=str),
                       name + "_rounds": rows["round"].to_numpy(dtype=np.int64),
                       name + "_targets": rows[["sbp", "dbp"]].to_numpy(dtype=np.float64)})
    inputs.update(gbm=upstream_arrays["gbm"], original_nn=upstream_arrays["fusion"],
                  original_per_seed=upstream_arrays["fusion_per_seed"],
                  candidate_nn=candidate, candidate_per_seed=candidate_per_seed)
    return {"arrays": inputs, "calibration": calibration,
            "original_selection": read_json(dev / "selection.json"),
            "original_metrics": read_json(dev / "validation_metrics.json"),
            "original_stages": {stage: upstream_arrays["stage_" + stage] for stage in STAGES},
            "config": cfg, "config_path": str(config_path),
            "provenance": {"references": list(references.values()), "paths": {k: str(v) for k, v in replacements.items()},
                           "config": {"path": str(config_path), "sha256": CONFIG_SHA256},
                           "protocol": {"path": str(resolve(cfg["protocol"])), "sha256": cfg["protocol_sha256"]},
                           "selected_checkpoints": selected_checkpoints, "environment": env,
                           "source_hashes": sources(), "upstream_cache_fingerprint": bundle["cache_fingerprint"],
                           "original_neural_ensemble_arithmetic": "saved numpy float32 mean",
                           "candidate_neural_ensemble_arithmetic": "numpy float64 mean of saved float32 predictions"}}


def bootstrap_differences(differences, subjects, *, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Paired recording-weighted draws of whole subjects, fixed predictions."""
    subjects = np.asarray(subjects)
    unique, inverse = np.unique(subjects, return_inverse=True)
    if len(unique) < 2 or not len(subjects):
        raise ValueError("Bootstrap needs at least two nonempty subjects")
    counts = np.bincount(inverse, minlength=len(unique)).astype(np.float64)
    samples = np.random.default_rng(seed).integers(0, len(unique), size=(draws, len(unique)))
    denominator = counts[samples].sum(axis=1)
    result = {}
    for stage, values in differences.items():
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (len(subjects), 2) or not np.isfinite(values).all():
            raise ValueError("Bootstrap difference must be finite (recordings, 2)")
        sums = np.stack([np.bincount(inverse, weights=values[:, j], minlength=len(unique)) for j in range(2)], axis=1)
        mae = sums[samples].sum(axis=1) / denominator[:, None]
        result[stage] = np.column_stack((mae, .6 * mae[:, 0] + .4 * mae[:, 1]))
    return result


def analyze(inputs):
    """Pure saved-array arithmetic. Returns metrics, 8-stage arrays and bootstraps."""
    a = inputs["arrays"]
    n = len(a["validation_ids"])
    validation = pd.DataFrame({"ID": a["validation_ids"], "pid": a["validation_subjects"],
                               "round": a["validation_rounds"], "sbp": a["validation_targets"][:, 0],
                               "dbp": a["validation_targets"][:, 1]})
    blending._frame(validation, rounds=True)
    for key in ("gbm", "original_nn", "candidate_nn"):
        blending._prediction(a[key], n, key)
    for arm in ARMS:
        if a[arm + "_per_seed"].shape != (3, n, 2) or not np.isfinite(a[arm + "_per_seed"]).all():
            raise ValueError("Every neural arm requires three finite seed predictions")
    _same(a["original_nn"], a["original_per_seed"].mean(axis=0), "original seed aggregation")
    _same(a["candidate_nn"], a["candidate_per_seed"].mean(axis=0, dtype=np.float64), "candidate seed aggregation")
    result = {"schema_version": 1, "method": METHOD, "evaluation_scope": "development-selection",
              "counts": {"validation_recordings": n, "validation_subjects": len(set(a["validation_subjects"]))},
              "cohorts": {"train_recordings": len(a["train_ids"]), "train_subjects": len(set(a["train_subjects"])),
                          "validation_recordings": n, "validation_subjects": len(set(a["validation_subjects"]))},
              "primary_stage": "blend_round_corrected", "primary_metric": "weighted_MAE", "arms": {},
              "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "metric_order": list(METRICS),
                            "subject_order": sorted(set(a["validation_subjects"])),
                            "unit": "whole_subject_with_recording_multiplicity", "percentiles": [2.5, 97.5],
                            "interval": "pointwise_linear_percentile_conditional_on_fixed_models_and_selected_weights"},
              "new_model_fits": 0, "model_forward_passes": 0, "optimizer_updates": 0,
              "test_predictions": False, "final_refit": False, "automatic_promotion": False}
    predictions = {}
    for arm in ARMS:
        nn = a[arm + "_nn"]
        selection = blending.select_blend(validation, a["gbm"], nn)
        stages = blending.apply_pipeline(validation, a["gbm"], nn, selection["weight"], inputs["calibration"])
        scores = {stage: blending.metrics(validation, values) for stage, values in stages.items()}
        if arm == "original":
            _close(selection, inputs["original_selection"], "historical eleven-candidate selection")
            _close(scores, inputs["original_metrics"], "historical eight-stage metrics")
            for stage in STAGES:
                _same(stages[stage], inputs["original_stages"][stage], "historical " + stage)
        result["arms"][arm] = {"selection": selection, "ensemble": scores, "per_seed": {}}
        predictions.update({arm + "__" + stage: value for stage, value in stages.items()})
        for seed in SEEDS:
            seed_stages = blending.apply_pipeline(validation, a["gbm"], a[arm + "_per_seed"][seed],
                                                  selection["weight"], inputs["calibration"])
            result["arms"][arm]["per_seed"][str(seed)] = {stage: blending.metrics(validation, value)
                                                          for stage, value in seed_stages.items()}
            predictions.update({f"{arm}__seed{seed}__{stage}": value for stage, value in seed_stages.items()})
    differences = {stage: np.abs(predictions["candidate__" + stage] - a["validation_targets"])
                         - np.abs(predictions["original__" + stage] - a["validation_targets"])
                   for stage in CONTRAST_STAGES}
    bootstraps = bootstrap_differences(differences, a["validation_subjects"])
    result["contrasts"] = {}
    for stage in CONTRAST_STAGES:
        interval = np.percentile(bootstraps[stage], [2.5, 97.5], axis=0, method="linear")
        result["contrasts"][stage] = {
            "difference": {m: result["arms"]["candidate"]["ensemble"][stage][m] - result["arms"]["original"]["ensemble"][stage][m] for m in METRICS},
            "interval95": {m: interval[:, j].tolist() for j, m in enumerate(METRICS)},
            "bootstrap_array": stage,
            "per_seed": {str(seed): {m: result["arms"]["candidate"]["per_seed"][str(seed)][stage][m]
                                        - result["arms"]["original"]["per_seed"][str(seed)][stage][m]
                                     for m in METRICS} for seed in SEEDS}}
    return result, predictions, bootstraps


def verify_output(output):
    output = Path(output).resolve()
    manifest = read_sealed(output / "manifest.json")
    if manifest.get("status") != "complete" or manifest.get("method") != METHOD:
        raise ValueError("Not a completed M6 analysis")
    if manifest.get("config_sha256") != CONFIG_SHA256 or manifest.get("source_hashes") != sources():
        raise ValueError("Completed M6 source/configuration identity differs")
    actual = {str(p.relative_to(output)) for p in output.rglob("*") if p.is_file()}
    if actual != set(manifest["files"]) | {"manifest.json"}:
        raise ValueError("Completed M6 output inventory differs")
    for name, expected in manifest["files"].items():
        raw = output / name
        path = raw.resolve()
        if raw.is_symlink() or not path.is_relative_to(output) or hash_file(path) != expected:
            raise ValueError(f"Completed M6 output checksum mismatch: {name}")
    verify_references(read_json(output / "provenance.json"))
    return manifest


def verify_references(provenance):
    for reference in provenance["references"]:
        path = Path(reference["path"])
        if (path.is_symlink() or not path.is_file() or path.stat().st_size != reference["bytes"]
                or hash_file(path) != reference["sha256"]):
            raise ValueError(f"Referenced input changed: {path}")
    if provenance["source_hashes"] != sources():
        raise ValueError("Analysis source changed during execution")


def run(config=DEFAULT_CONFIG, output=None, **overrides):
    if output is None:
        raise ValueError("An explicit fresh output directory is required")
    output = Path(output).resolve()
    with output_lock(output):
        if output.exists():
            raise ValueError("M6 output already exists; completed outputs cannot be overwritten")
        output.mkdir(parents=True)
        try:
            inputs = load_inputs(config, **overrides)
            result, predictions, bootstraps = analyze(inputs)
            np.savez(output / "inputs.npz", **inputs["arrays"])
            np.savez(output / "predictions.npz", **predictions)
            np.savez(output / "bootstrap.npz", **bootstraps)
            atomic_json(output / "metrics.json", result)
            atomic_json(output / "calibration.json", inputs["calibration"])
            atomic_json(output / "provenance.json", inputs["provenance"])
            atomic_json(output / "selection.json", {arm: result["arms"][arm]["selection"] for arm in ARMS})
            atomic_json(output / "resolved_configuration.json", inputs["config"])
            shutil.copyfile(inputs["config_path"], output / "configuration.yaml")
            a = inputs["arrays"]
            frame = pd.DataFrame({"ID": a["validation_ids"], "pid": a["validation_subjects"],
                                  "round": a["validation_rounds"], "sbp": a["validation_targets"][:, 0],
                                  "dbp": a["validation_targets"][:, 1]})
            for arm in ARMS:
                for label in ("ensemble", "seed0", "seed1", "seed2"):
                    table = frame.copy()
                    prefix = arm + "__" + ("" if label == "ensemble" else label + "__")
                    for stage in STAGES:
                        for j, target in enumerate(("SBP", "DBP")):
                            table[stage + "_" + target] = predictions[prefix + stage][:, j]
                    table.to_csv(output / f"validation_{arm}_{label}.csv", index=False, float_format="%.17g")
            verify_references(inputs["provenance"])
            manifest = seal({"schema_version": 1, "method": METHOD, "status": "complete",
                             "created_utc": datetime.now(timezone.utc).isoformat(),
                             "config_sha256": CONFIG_SHA256, "source_hashes": sources(),
                             "environment": inputs["provenance"]["environment"],
                             "new_model_fits": 0, "model_forward_passes": 0, "optimizer_updates": 0,
                             "files": {str(p.relative_to(output)): hash_file(p) for p in sorted(output.rglob("*")) if p.is_file()}})
            atomic_json(output / "manifest.json", manifest)
            verify_output(output)
            return result
        except Exception as exc:
            atomic_json(output / "failure.json", seal({"schema_version": 1, "status": "failed",
                        "created_utc": datetime.now(timezone.utc).isoformat(), "error": repr(exc),
                        "traceback": traceback.format_exc(), "source_hashes": sources(),
                        "config": str(Path(config).resolve()), "new_model_fits": 0,
                        "model_forward_passes": 0, "optimizer_updates": 0}))
            raise
