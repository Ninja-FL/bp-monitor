"""Versioned ordinary training, final inference, and optional diagnostics."""
from datetime import datetime, timezone
from pathlib import Path
import shutil
import traceback

import numpy as np
import pandas as pd
import yaml

from . import engine, mean_beat_final as legacy
from . import mean_beat_final_v2_data as data
from . import mean_beat_final_v2_engine as training
from .beat_cache import _atomic_npz
from .runtime import ROOT, atomic_json, hash_file, output_lock
from bp_monitor_hybrid import blending
from bp_monitor_hybrid.experiment import write_submissions

METHOD = "m6_mean_beat_final_v2"
CONFIG = ROOT / "configs/methods/att_fusion/mean_beat_final_v2.yaml"
CONFIG_SHA256 = "78915cdfe5296eef97281c60d5c0524ad6d7ef114ac79e17dd259efdec27344e"
SEEDS = (1000, 1001, 1002, 1003, 1004)
seal, sealed, inventory = legacy.seal, legacy.sealed, legacy.inventory


def sources():
    result = legacy.sources()
    for path in ("src/bp_monitor_att_fusion/mean_beat_final_v2.py",
                 "src/bp_monitor_att_fusion/mean_beat_final_v2_data.py",
                 "src/bp_monitor_att_fusion/mean_beat_final_v2_engine.py",
                 "scripts/run_track1_att_fusion_mean_beat_final_v2.py"):
        result[path] = hash_file(ROOT / path)
    return result


def configuration(path=CONFIG):
    if hash_file(path) != CONFIG_SHA256:
        raise ValueError("Frozen v2 configuration changed")
    value = yaml.safe_load(Path(path).read_text())
    for name, digest in value["expected_hashes"].items():
        if hash_file(ROOT / name) != digest:
            raise ValueError(f"Bound input changed: {name}")
    if value["settings"] != legacy.configuration()["settings"]:
        raise ValueError("Scientific recipe differs from v1")
    return value


def _identity(config, backend):
    return {"method": METHOD, "configuration_sha256": CONFIG_SHA256,
            "protocol_sha256": config["protocol_sha256"], "settings": config["settings"],
            "execution": config["execution"], "source_hashes": sources(), "backend": backend}


def _open_run(run, config, *, resume, device):
    run = Path(run).resolve()
    backend = engine.configure_backend(device)
    identity = _identity(config, backend)
    if (run / "complete.json").exists():
        raise FileExistsError("Completed output cannot be overwritten")
    if (run / "run.json").exists():
        if not resume or sealed(run / "run.json")["identity"] != identity:
            raise ValueError("Explicit resume with matching v2 provenance is required")
    else:
        if run.exists() and any(run.iterdir()):
            raise ValueError("Unrecognized nonempty run directory")
        run.mkdir(parents=True, exist_ok=True)
        atomic_json(run / "run.json", seal({"schema_version": 2, "method": METHOD,
            "created_utc": datetime.now(timezone.utc).isoformat(), "identity": identity}))
        shutil.copyfile(CONFIG, run / "configuration.yaml")
    return backend, identity


def _prepared(run, config):
    path = ROOT / config["paths"]["prepared_bundle"]
    prepared = data.load_prepared(path)
    receipt = {"schema_version": 2, "status": "complete", "path": str(path.resolve()),
               "manifest_sha256": hash_file(path / "manifest.json"),
               "new_extractions": 0, "new_fitted_preprocessing": False,
               "train_rows": len(prepared["train"].ids), "test_rows": len(prepared["test"].ids),
               "verification_policy": "artifact_identity_schema_finite_v2"}
    target = Path(run) / "prepared.json"
    if target.exists():
        if sealed(target) != seal(receipt):
            raise ValueError("Imported preparation identity differs")
    else:
        atomic_json(target, seal(receipt))
    return prepared


def prepare(run, *, resume=False, device="cuda"):
    config = configuration()
    with output_lock(run):
        _open_run(run, config, resume=resume, device=device)
        _prepared(run, config)
    return sealed(Path(run) / "prepared.json")


def train(run, *, resume=False, device="cuda"):
    run, config = Path(run).resolve(), configuration()
    with output_lock(run):
        backend, identity = _open_run(run, config, resume=resume, device=device)
        prepared = _prepared(run, config)
        fit_identity = {**identity, "prepared_manifest_sha256": sealed(run / "prepared.json")["manifest_sha256"]}
        for seed in SEEDS:
            training.fit_run(run / "fits" / f"seed{seed}", train=prepared["train"], test=prepared["test"],
                targets=prepared["train_frame"][["sbp", "dbp"]].to_numpy(np.float64),
                target_state=prepared["preprocessing"], seed=seed, epochs=11, schedule_epochs=32,
                backend=backend, identity=fit_identity, resume=resume)
        receipt = seal({"schema_version": 2, "status": "complete", "method": METHOD,
            "seeds": list(SEEDS), "fresh_fits": 5, "completed_updates": 3135,
            "source_hashes": sources(), "files": inventory(run / "fits")})
        atomic_json(run / "training_complete.json", receipt)
        return receipt


def _verify_training(run):
    receipt = sealed(Path(run) / "training_complete.json")
    if (receipt["source_hashes"] != sources() or receipt["files"] != inventory(Path(run) / "fits")
            or receipt["completed_updates"] != 3135 or receipt["seeds"] != list(SEEDS)):
        raise ValueError("Completed training inventory differs")
    for seed in SEEDS:
        training.verify_run(Path(run) / "fits" / f"seed{seed}")
    return receipt


def _predict_models(run, destination, prepared, *, device, resume=False):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    neural, views, models = [], [], []
    for seed in SEEDS:
        name = f"seed{seed}"
        output, marker = destination / f"{name}.npz", destination / f"{name}.json"
        model_path = Path(run) / "fits" / name / "final.pt"
        model_hash = hash_file(model_path)
        fitted = training.verify_run(model_path.parent)
        models.append({"seed": seed, "manifest_sha256": hash_file(model_path.parent / "manifest.json"),
                       "model_sha256": model_hash, "state_sha256": fitted["final_state_sha256"]})
        if output.exists() or marker.exists():
            if not resume or not output.exists() or not marker.exists():
                raise ValueError("Prediction output exists or incomplete stage requires investigation")
            receipt = sealed(marker)
            if receipt["model_sha256"] != model_hash or receipt["file_sha256"] != hash_file(output):
                raise ValueError("Saved prediction provenance differs")
        else:
            model = training.load_checkpoint(model_path, device=device)
            values = {}
            for role in ("train", "test"):
                values[role], values[role + "_views"] = training.predict(model, prepared[role],
                    prepared["preprocessing"], device=device, return_views=True)
            _atomic_npz(output, values)
            atomic_json(marker, seal({"seed": seed, "status": "complete", "model_sha256": model_hash,
                "file_sha256": hash_file(output), "fitting_updates": 0, "source_hashes": sources()}))
            del model
        with np.load(output, allow_pickle=False) as values:
            neural.append(values["test"])
            views.append(values["test_views"])
        print(f"prediction seed={seed} complete", flush=True)
    atomic_json(destination / "manifest.json", seal({"schema_version": 2, "status": "complete",
        "seeds": list(SEEDS), "fitting_updates": 0, "verification_optimizer_updates": 0,
        "models": models, "device": str(device),
        "train_ids": list(prepared["train"].ids), "test_ids": list(prepared["test"].ids),
        "files": inventory(destination, exclude=("manifest.json",))}))
    return np.stack(neural), np.stack(views)


def _write_final(output, config, prepared, neural, views, gbm, calibration, replay, run):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Final output exists")
    output.mkdir(parents=True)
    weight = config["settings"]["blend_weight"]
    ensemble = neural.astype(np.float64).mean(axis=0)
    stages = blending.apply_pipeline(prepared["test_frame"], gbm.mean(axis=0), ensemble, weight, calibration)
    rows = prepared["test_frame"][["ID", "pid", "round"]].copy()
    arrays = {"neural_per_seed": neural, "neural_views": views, "neural": ensemble,
        "gbm_per_seed": gbm, "gbm": gbm.mean(axis=0), "test_ids": rows.ID.to_numpy(dtype=str),
        "test_subjects": rows.pid.to_numpy(dtype=str), "test_rounds": rows["round"].to_numpy(np.int64)}
    arrays.update({"stage_" + k: v for k, v in stages.items()})
    _atomic_npz(output / "test_predictions.npz", arrays)
    for stage, values in stages.items():
        for index, target in enumerate(("SBP", "DBP")):
            rows[stage + "_" + target] = values[:, index]
    rows.to_csv(output / "test_predictions.csv", index=False, float_format="%.17g")
    atomic_json(output / "preprocessing.json", prepared["preprocessing"])
    atomic_json(output / "calibration.json", calibration)
    atomic_json(output / "replay.json", seal(replay))
    write_submissions(output, prepared["test_frame"], stages, ROOT / config["paths"]["data_root"])
    for name in ("sub_blend.csv", "sub_blend_aami.csv"):
        frame = pd.read_csv(output / name, dtype={"ID": str})
        if (len(frame) != 401 or not frame.ID.is_unique or not np.isfinite(frame.iloc[:, 1:]).all().all()
                or not (frame.Predicted_SBP > frame.Predicted_DBP).all()
                or not np.array_equal(frame.ID, arrays["test_ids"])):
            raise ValueError("Invalid submission")
    bundle = seal({"schema_version": 2, "method": METHOD, "status": "complete", "run": str(Path(run).resolve()),
        "configuration_sha256": CONFIG_SHA256, "weight": weight, "seeds": list(SEEDS), "epochs": 11,
        "schedule_epochs": 32, "training_rows": 3620, "training_subjects": 900, "test_rows": 401,
        "test_subjects": 100, "target_order": ["SBP", "DBP"], "test_targets_used": False,
        "prepared_manifest_sha256": hash_file(ROOT / config["paths"]["prepared_bundle"] / "manifest.json"),
        "source_hashes": sources(), "files": inventory(output)})
    atomic_json(output / "bundle.json", bundle)
    return bundle


def finalize(run, *, resume=False, device="cuda"):
    run, config = Path(run).resolve(), configuration()
    with output_lock(run):
        backend, _ = _open_run(run, config, resume=resume, device=device)
        _verify_training(run)
        prepared = _prepared(run, config)
        gbm, calibration, gbm_receipt = legacy.replay_gbm(config, prepared)
        atomic_json(run / "gbm_replay.json", seal(gbm_receipt))
        neural, views = _predict_models(run, run / "predictions", prepared, device=backend["device"], resume=resume)
        _write_final(run / "final", config, prepared, neural, views, gbm, calibration,
            {"status": "prediction_complete_independent_replay_pending", "gbm": gbm_receipt,
             "new_training_updates": 3135, "verification_optimizer_updates": 0}, run)
        receipt = seal({"schema_version": 2, "method": METHOD, "status": "complete",
            "created_utc": datetime.now(timezone.utc).isoformat(), "source_hashes": sources(),
            "configuration_sha256": CONFIG_SHA256, "new_model_fits": 5, "completed_steps": 3135,
            "test_rows": 401, "test_targets_used": False, "diagnostics_required_for_training": False,
            "files": inventory(run)})
        atomic_json(run / "complete.json", receipt)
        return receipt


def verify_completed(run):
    configuration()
    run = Path(run)
    receipt = sealed(run / "complete.json")
    if (receipt["source_hashes"] != sources() or receipt["method"] != METHOD
            or receipt["files"] != inventory(run, exclude=("complete.json",))):
        raise ValueError("Completed run source/artifact identity differs")
    return receipt


def numerical_match(actual, reference, config):
    actual, reference = np.asarray(actual), np.asarray(reference)
    if (actual.shape != reference.shape or not np.isfinite(actual).all() or not np.isfinite(reference).all()
            or not np.allclose(actual, reference, rtol=config["verification"]["prediction_rtol"],
                               atol=config["verification"]["prediction_atol_mmHg"])):
        raise ValueError("Saved prediction replay exceeds declared tolerance")
    return {"numerical_match": True, "max_absolute_difference_mmHg": float(np.max(np.abs(actual - reference))),
            "exact": bool(np.array_equal(actual, reference))}


def predict(run, output, *, device="cuda"):
    run, output, config = Path(run).resolve(), Path(output).resolve(), configuration()
    verify_completed(run)
    if output.exists():
        raise FileExistsError("Replay output must be fresh")
    output.mkdir(parents=True)
    backend = engine.configure_backend(device)
    prepared = _prepared(output, config)
    neural, views = _predict_models(run, output / "predictions", prepared, device=backend["device"])
    gbm, calibration, gbm_receipt = legacy.replay_gbm(config, prepared)
    comparisons = {}
    for seed in SEEDS:
        with np.load(run / "predictions" / f"seed{seed}.npz") as reference, np.load(output / "predictions" / f"seed{seed}.npz") as actual:
            for role in ("train", "test"):
                comparisons[f"{seed}_{role}"] = numerical_match(actual[role], reference[role], config)
                center = np.asarray(prepared["preprocessing"]["bp_center"], np.float32)
                comparisons[f"{seed}_{role}_views"] = numerical_match(actual[role + "_views"] * np.float32(12) + center,
                    reference[role + "_views"] * np.float32(12) + center, config)
    _write_final(output / "final", config, prepared, neural, views, gbm, calibration,
        {"status": "passed", "neural": comparisons, "gbm": gbm_receipt,
         "new_training_updates": 0, "verification_optimizer_updates": 0}, run)
    csv_equal = {name: hash_file(output / "final" / name) == hash_file(run / "final" / name)
                 for name in ("sub_blend.csv", "sub_blend_aami.csv")}
    receipt = seal({"schema_version": 2, "method": METHOD, "status": "passed", "run": str(run),
        "source_run_sha256": hash_file(run / "complete.json"), "source_hashes": sources(),
        "new_training_updates": 0, "comparisons": comparisons, "submission_bytes_equal": csv_equal,
        "files": inventory(output)})
    atomic_json(output / "replay.json", receipt)
    return receipt


def diagnose(run, output):
    """Optional exact reconstruction check; never writes within a training run."""
    run, output, config = Path(run).resolve(), Path(output).resolve(), configuration()
    if output.exists() or output == run or output.is_relative_to(run) or run.is_relative_to(output):
        raise ValueError("Diagnostics require fresh separate output")
    output.mkdir(parents=True)
    result = {"schema_version": 2, "method": METHOD, "new_training_updates": 0,
              "training_status_modified": False, "source_hashes": sources(),
              "configuration_sha256": CONFIG_SHA256,
              "prepared_manifest_sha256": hash_file(ROOT / config["paths"]["prepared_bundle"] / "manifest.json"),
              "run": str(run), "run_identity_sha256": hash_file(run / "run.json") if (run / "run.json").exists() else None,
              "output": str(output)}
    try:
        from .beat_data import sample_beat_batch
        prepared = legacy.data.load_prepared(ROOT / config["paths"]["prepared_bundle"], verify_inputs=False)
        part = prepared["train"]
        left = sample_beat_batch(part, range(min(128, len(part.ids))), training=False, view=0)
        right = sample_beat_batch(part, range(min(128, len(part.ids))), training=False, view=0)
        differences = {}
        for name in left:
            if hasattr(left[name], "numpy"):
                a, b = left[name].numpy(), right[name].numpy()
                if not np.array_equal(a, b):
                    delta = np.abs(a.astype(float) - b.astype(float))
                    differences[name] = {"different_values": int(np.count_nonzero(a != b)),
                        "max_absolute_difference": float(delta.max()), "shape": list(a.shape)}
        result.update(status="mismatch" if differences else "passed", differences=differences,
                      exact_saved_preparation_replay=True)
    except Exception as error:
        result.update(status="failed", error=repr(error), traceback=traceback.format_exc())
    atomic_json(output / "diagnostic.json", seal(result))
    return seal(result)


def study(run, *, resume=False, device="cuda"):
    train(run, resume=resume, device=device)
    return finalize(run, resume=True, device=device)
