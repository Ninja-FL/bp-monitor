"""Frozen full-data Mean Beats refit and local test submissions."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import shutil
import traceback

import numpy as np
import pandas as pd
import yaml

from .runtime import ROOT, atomic_json, hash_file, hash_json, output_lock, read_json
from . import engine, beat_engine
from . import mean_beat_final_data as data
from . import mean_beat_final_engine as training
from bp_monitor_hybrid import blending
from bp_monitor_hybrid.experiment import write_submissions

METHOD = "m6_mean_beat_final_v1"
CONFIG = ROOT / "configs/methods/att_fusion/mean_beat_final_v1.yaml"
CONFIG_SHA256 = "0c30691bd328ba16fcb812a35d06c64f01cdb2abf5db86569850e5053f161d4a"
SEEDS = (1000, 1001, 1002, 1003, 1004)


def seal(value):
    return {**value, "sha256": hash_json(value)}


def sealed(path):
    value = read_json(path)
    if value.get("sha256") != hash_json({k: v for k, v in value.items() if k != "sha256"}):
        raise ValueError(f"Invalid sealed JSON: {path}")
    return value


def inventory(root, *, exclude=()):
    root = Path(root)
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("Symbolic artifacts are not allowed")
    return {str(p.relative_to(root)): hash_file(p) for p in sorted(root.rglob("*"))
            if p.is_file() and not p.name.endswith(".lock") and str(p.relative_to(root)) not in exclude}


def sources():
    names = ["mean_beat_final.py", "mean_beat_final_data.py", "mean_beat_final_engine.py",
             "beat_engine.py", "beat_models.py", "beat_data.py", "beat_cache.py", "beat_guard.py",
             "beat_extraction.py", "beat_runtime.py", "beat_preparation.py", "data.py", "sampling.py",
             "models.py", "engine.py", "runtime.py"]
    paths = ["src/bp_monitor_att_fusion/" + name for name in names]
    paths += ["scripts/run_track1_att_fusion_mean_beat_final.py", "src/bp_monitor_hybrid/blending.py",
              "src/bp_monitor_hybrid/experiment.py", "src/bp_monitor_hybrid/models.py",
              "src/bp_monitor_hybrid/extraction.py", "src/bp_monitor_hybrid/runtime.py"]
    return {p: hash_file(ROOT / p) for p in paths}


def configuration(path=CONFIG):
    if hash_file(path) != CONFIG_SHA256:
        raise ValueError("Full-data configuration differs from the frozen user-selected recipe")
    value = yaml.safe_load(Path(path).read_text())
    for name, digest in value["expected_hashes"].items():
        if hash_file(ROOT / name) != digest:
            raise ValueError(f"Frozen input changed: {name}")
    return value


def final_identity(config):
    return {"method": METHOD, "configuration_sha256": CONFIG_SHA256,
            "protocol_sha256": config["protocol_sha256"], "settings": config["settings"]}


def _same(actual, expected, name):
    if not np.array_equal(np.asarray(actual), np.asarray(expected)):
        raise ValueError(f"Exact identity or prediction mismatch: {name}")


def replay_gbm(config, prepared):
    """Reuse ten saved full-data trees after exact prediction replay."""
    import lightgbm as lgb
    upstream = ROOT / config["paths"]["upstream_run"] / "final"
    manifest = read_json(upstream / "models/manifest.json")
    if (not manifest["complete"] or manifest["stage"] != "final"
            or manifest["training_rows"] != 3620 or manifest["training_subjects"] != 900
            or manifest["seeds"]["gbm"] != list(range(5))):
        raise ValueError("Shared upstream LightGBM full-data identity differs")
    bundle = read_json(upstream / "bundle.json")
    if bundle["metadata_sha256"] != hash_json({k: v for k, v in bundle.items() if k != "metadata_sha256"}):
        raise ValueError("Original final bundle seal differs")
    for name, digest in bundle["files"].items():
        if hash_file(upstream / name) != digest:
            raise ValueError(f"Original final artifact changed: {name}")
    for name, digest in manifest["files"].items():
        if hash_file(upstream / "models" / name) != digest:
            raise ValueError(f"Original model artifact changed: {name}")
    test = prepared["test_frame"]
    saved = pd.read_csv(upstream / "test_predictions.csv", dtype={"ID": str, "pid": str}, float_precision="round_trip")
    for column in ("ID", "pid", "round"):
        _same(test[column], saved[column], "original test " + column)
    official = pd.read_csv(ROOT / config["paths"]["data_root"] / "Sample_Submission.csv", dtype={"ID": str})
    _same(test.ID, official.ID, "official test order")
    _same(bundle["recording_ids"], test.ID, "original bundle test order")
    gbm = []
    model_files = {}
    for seed in range(5):
        predictions = []
        for target in ("sbp", "dbp"):
            path = upstream / "models" / f"gbm_seed{seed}_{target}.txt"
            model_files[str(path.relative_to(ROOT))] = hash_file(path)
            model = lgb.Booster(model_file=str(path))
            predictions.append(model.predict(test[manifest["columns"]["gbm"]], num_threads=4))
        gbm.append(np.column_stack(predictions))
    values = np.stack(gbm)
    with np.load(upstream / "test_predictions.npz", allow_pickle=False) as saved_values:
        _same(values, saved_values["gbm_per_seed"], "five reused LightGBM pairs")
        _same(values.mean(axis=0), saved_values["gbm"], "LightGBM ensemble")
    calibration = blending.fit_calibration(prepared["train_frame"])
    if calibration != read_json(upstream / "calibration.json"):
        raise ValueError("Full-data calibration differs from the original training population")
    return values, calibration, {"model_files": model_files, "saved_model_count": 10,
        "saved_predictions_exact": True, "fitted_again": False}


def replay_neural(run, prepared, backend, canonical):
    predictions, views, receipts = [], [], []
    for seed in SEEDS:
        fit = Path(run) / "fits" / f"seed{seed}"
        manifest = training.verify_run(fit)
        model = training.load_checkpoint(fit / "final.pt", device=backend["device"])
        with np.load(fit / "predictions.npz", allow_pickle=False) as saved:
            for part in ("train", "test"):
                actual, standardized = training.predict(model, prepared[part], prepared["preprocessing"],
                    expected_hashes=canonical[part], device=backend["device"], return_views=True)
                _same(actual, saved[part], f"seed{seed} {part} model reload")
                _same(standardized, saved[part + "_views"], f"seed{seed} {part} five views")
                if part == "test":
                    predictions.append(actual)
                    views.append(standardized)
        receipts.append({"seed": seed, "manifest_sha256": hash_file(fit / "manifest.json"),
            "model_sha256": hash_file(fit / "final.pt"), "state_sha256": manifest["final_state_sha256"],
            "train_exact": True, "test_exact": True, "five_view_arithmetic_exact": True})
        del model
    return np.stack(predictions), np.stack(views), receipts


def _write_final(output, config, prepared, neural, views, gbm, calibration, replay, run):
    output = Path(output)
    if output.exists():
        raise ValueError("Submission output already exists; choose a fresh directory")
    output.mkdir(parents=True)
    weight = config["settings"]["blend_weight"]
    ensemble = neural.astype(np.float64).mean(axis=0)
    stages = blending.apply_pipeline(prepared["test_frame"], gbm.mean(axis=0), ensemble, weight, calibration)
    rows = prepared["test_frame"][["ID", "pid", "round"]].copy()
    arrays = {"neural_per_seed": neural, "neural_views": views, "neural": ensemble,
              "gbm_per_seed": gbm, "gbm": gbm.mean(axis=0),
              "test_ids": rows.ID.to_numpy(dtype=str), "test_subjects": rows.pid.to_numpy(dtype=str),
              "test_rounds": rows["round"].to_numpy(dtype=np.int64)}
    arrays.update({"stage_" + name: values for name, values in stages.items()})
    np.savez_compressed(output / "test_predictions.npz", **arrays)
    for stage, values in stages.items():
        for index, target in enumerate(("SBP", "DBP")):
            rows[stage + "_" + target] = values[:, index]
    rows.to_csv(output / "test_predictions.csv", index=False, float_format="%.17g")
    atomic_json(output / "preprocessing.json", prepared["preprocessing"])
    atomic_json(output / "calibration.json", calibration)
    atomic_json(output / "replay.json", seal(replay))
    write_submissions(output, prepared["test_frame"], stages, ROOT / config["paths"]["data_root"])
    for name in ("sub_blend.csv", "sub_blend_aami.csv"):
        table = pd.read_csv(output / name, dtype={"ID": str})
        if (len(table) != 401 or not table.ID.is_unique or not np.isfinite(table.iloc[:, 1:].to_numpy()).all()
                or not (table.Predicted_SBP > table.Predicted_DBP).all()):
            raise ValueError("Invalid rounded submission")
        _same(table.ID, arrays["test_ids"], "submission IDs")
    bundle = seal({"schema_version": 1, "method": METHOD, "status": "complete", "run": str(Path(run).resolve()),
        "configuration_sha256": CONFIG_SHA256, "weight": weight, "seeds": list(SEEDS), "epochs": 11,
        "schedule_epochs": 32, "training_rows": 3620, "training_subjects": 900, "test_rows": 401,
        "test_subjects": 100, "target_order": ["SBP", "DBP"], "test_targets_used": False,
        "prepared_manifest_sha256": hash_file(Path(run) / "prepared/manifest.json"),
        "source_hashes": sources(), "files": inventory(output)})
    atomic_json(output / "bundle.json", bundle)
    return bundle


def verify_completed(run):
    run = Path(run)
    complete = sealed(run / "complete.json")
    if (complete["status"] != "complete" or complete["method"] != METHOD
            or complete["source_hashes"] != sources()
            or complete["files"] != inventory(run, exclude=("complete.json",))):
        raise ValueError("Completed final run provenance/inventory differs")
    configuration()
    return complete


def study(run, *, config_path=CONFIG, resume=False, workers=4, incident_review=None):
    run = Path(run).resolve()
    config = configuration(config_path)
    identity = final_identity(config)
    backend = engine.configure_backend("cuda")
    full_identity = {**identity, "source_hashes": sources(), "backend": backend}
    with output_lock(run):
        if (run / "complete.json").exists():
            raise ValueError("Completed run cannot be overwritten; use predict or verify")
        if run.exists():
            if not resume:
                raise ValueError("Existing run needs explicit verified resume")
            previous = sealed(run / "run.json")
            if previous["identity"] != full_identity:
                raise ValueError("Cannot resume with changed source/configuration/backend")
            if (run / "failure.json").exists() and incident_review is None:
                raise ValueError("Retained failure requires a checksum-bound technical review before resume")
            if incident_review is not None:
                review = sealed(incident_review)
                if review.get("failure_sha256") != hash_file(run / "failure.json") or review.get("action") != "resume_verified_epoch_or_shards":
                    raise ValueError("Technical resume review does not bind this failure")
        else:
            run.mkdir(parents=True)
            atomic_json(run / "run.json", seal({"schema_version": 1, "method": METHOD,
                "created_utc": datetime.now(timezone.utc).isoformat(), "identity": full_identity}))
            shutil.copyfile(config_path, run / "configuration.yaml")
        try:
            paths = {k: ROOT / v for k, v in config["paths"].items()}
            if not (run / "prepared/manifest.json").exists():
                data.prepare(run / "prepared", labelled_cache=paths["labelled_cache"], final_identity=identity,
                    config_path=paths["bs1_config"], data_root=paths["data_root"], parent_cache=paths["parent_cache"],
                    split_path=paths["split_manifest"], workers=workers, resume=resume, incident_review=incident_review)
            prepared = data.load_prepared(run / "prepared", final_identity=identity)
            if prepared["test"].name != "test" or "y" in prepared["test"].context.arrays:
                raise ValueError("Public test role must remain target-free")
            gbm, calibration, gbm_receipt = replay_gbm(config, prepared)
            atomic_json(run / "gbm_replay.json", seal(gbm_receipt))
            canonical = {part: training.canonical_inference_hashes(prepared[part]) for part in ("train", "test")}
            if canonical != {part: training.canonical_inference_hashes(prepared[part]) for part in ("train", "test")}:
                raise ValueError("Canonical inference preparation is not exactly repeatable")
            atomic_json(run / "canonical_inference.json", seal(canonical))
            fit_identity = {**full_identity, "prepared_manifest_sha256": hash_file(run / "prepared/manifest.json"),
                            "canonical_inference_sha256": hash_file(run / "canonical_inference.json")}
            for seed in SEEDS:
                fit = run / "fits" / f"seed{seed}"
                hashes = beat_engine.canonical_batch_hashes(prepared["train"], seed=seed, epochs=11)
                repeated = beat_engine.canonical_batch_hashes(prepared["train"], seed=seed, epochs=11)
                if hashes != repeated:
                    raise ValueError(f"Canonical training inputs differ for seed {seed}")
                training.fit_run(fit, train=prepared["train"], test=prepared["test"],
                    targets=prepared["train_frame"][["sbp", "dbp"]].to_numpy(dtype=np.float64),
                    target_state=prepared["preprocessing"], seed=seed, epochs=11, schedule_epochs=32,
                    backend=backend, identity=fit_identity, expected_batch_hashes=hashes,
                    expected_inference_hashes=canonical, resume=resume)
            neural, views, receipts = replay_neural(run, prepared, backend, canonical)
            replay = {"status": "passed", "neural": receipts, "gbm": gbm_receipt,
                      "new_training_updates": 3135, "verification_optimizer_updates": 0}
            _write_final(run / "final", config, prepared, neural, views, gbm, calibration, replay, run)
            configuration(config_path)
            if full_identity["source_hashes"] != sources():
                raise ValueError("Sources changed during fitting")
            complete = seal({"schema_version": 1, "method": METHOD, "status": "complete",
                "created_utc": datetime.now(timezone.utc).isoformat(), "source_hashes": sources(),
                "configuration_sha256": CONFIG_SHA256, "new_model_fits": 5, "completed_steps": 3135,
                "test_rows": 401, "test_targets_used": False, "files": inventory(run)})
            atomic_json(run / "complete.json", complete)
            return verify_completed(run)
        except Exception as error:
            # Keep the first observation immutable if a reviewed continuation also fails.
            failure = run / "failure.json"
            if failure.exists():
                failure = run / f"failure_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}.json"
            atomic_json(failure, seal({"status": "failed", "error": repr(error), "traceback": traceback.format_exc(),
                "source_hashes": sources(), "configuration_sha256": CONFIG_SHA256}))
            raise


def predict(run, output, *, device="cuda"):
    """Replay the completed test pipeline with saved preprocessing; no fitting."""
    run, output = Path(run).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("Prediction output exists; use a fresh directory")
    verify_completed(run)
    config = configuration()
    backend = engine.configure_backend(device)
    prepared = data.load_prepared(run / "prepared", final_identity=final_identity(config))
    canonical = {part: training.canonical_inference_hashes(prepared[part]) for part in ("train", "test")}
    expected = sealed(run / "canonical_inference.json")
    if canonical != {k: v for k, v in expected.items() if k != "sha256"}:
        raise ValueError("Saved inference inputs differ")
    gbm, calibration, gbm_receipt = replay_gbm(config, prepared)
    neural, views, receipts = replay_neural(run, prepared, backend, canonical)
    result = _write_final(output, config, prepared, neural, views, gbm, calibration,
        {"status": "passed", "neural": receipts, "gbm": gbm_receipt, "new_training_updates": 0,
         "verification_optimizer_updates": 0}, run)
    for name in ("sub_blend.csv", "sub_blend_aami.csv"):
        if hash_file(output / name) != hash_file(run / "final" / name):
            raise ValueError("Saved-pipeline replay changed submission bytes")
    return result
