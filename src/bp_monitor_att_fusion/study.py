"""Frozen M4 six-fit CUDA comparison with immutable attempts and saved replay.

This runner adds orchestration only. M2 inputs and M3 scientific code remain
unchanged. Validation scores are computed only after all six final fits exist.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import io
import os
from pathlib import Path
import resource
import subprocess
import tempfile
import time

import numpy as np
import pandas as pd
import torch

from . import comparison, engine, model_runs
from .models import VARIANTS
from .runtime import (ROOT, DEFAULT_CONFIG, atomic_json, hash_file, hash_json,
                      installed_packages, output_lock, read_json, verify_artifact_files)


KIND = "att_fusion_m4_study"
SEEDS = (0, 1, 2)
DEFAULT_ACCEPTANCE = ROOT / "docs/methods/att_fusion/m4_cuda_acceptance.json"
HISTORICAL_FILES = {
    "development/bundle.json": "369494637b8bd7a80fcaee6aae6ac7be7d0d99232374e89f3e89398ec108403a",
    "development/validation_predictions.csv": "249a251a09db01b121e007876f170c0f16068dd8a11840f495fbe05bc9670e34",
    "development/validation_predictions.npz": "6b24b654379a43690067717ad903b969657aac7dc6912fad09e07ac5475d8d80",
}


def study_sources():
    paths = [Path(__file__), Path(__file__).with_name("comparison.py"),
             ROOT / "scripts/run_track1_att_fusion_study.py"]
    return {str(path.relative_to(ROOT)): hash_file(path) for path in paths}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _gpu_inventory():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total",
         "--format=csv,noheader,nounits"], check=True, capture_output=True,
        text=True, timeout=20,
    )
    records = []
    for row in csv.reader(result.stdout.splitlines()):
        if len(row) != 5:
            raise ValueError("Unexpected nvidia-smi GPU inventory format")
        index, name, uuid, driver, memory = (value.strip() for value in row)
        records.append({"index": int(index), "name": name, "uuid": uuid,
                        "driver_version": driver, "memory_total_mib": int(memory)})
    if not records:
        raise ValueError("CUDA comparison requires a recorded NVIDIA GPU inventory")
    return records


def _sealed(payload):
    return {**payload, "sha256": hash_json(payload)}


def _check_sealed(value):
    if value.get("sha256") != hash_json({key: item for key, item in value.items() if key != "sha256"}):
        raise ValueError("Stage checksum mismatch")


def _files(directory):
    directory = Path(directory).resolve()
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink() or not path.resolve().is_relative_to(directory):
            raise ValueError("Study artifacts cannot contain symbolic links")
        if path.is_file():
            files[str(path.relative_to(directory))] = hash_file(path)
    return files


def _relative(root, relative):
    if not isinstance(relative, str):
        raise ValueError("Artifact reference must be a relative path")
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError("Artifact reference escapes the study")
    return path


def _target_inventory(context):
    validation = context["partitions"]["validation"]
    frame = pd.read_csv(context["paths"]["parent_cache"] / "features.csv",
                        dtype={"ID": str, "pid": str}, float_precision="round_trip")
    if not frame["ID"].is_unique:
        raise ValueError("Verified cache contains duplicate recording IDs")
    selected = frame.set_index("ID").loc[list(validation.ids)]
    subjects = tuple(selected["pid"])
    targets = selected[["sbp", "dbp"]].to_numpy(dtype=np.float64)
    if (len(validation.ids) != 724 or len(set(subjects)) != 180
            or subjects != validation.subjects or not np.isfinite(targets).all()):
        raise ValueError("Frozen validation recording/subject/target inventory differs")
    state = context["preprocessing"]
    standardized = ((targets - np.asarray(state["bp_center"], dtype=np.float32)) / 12).astype(np.float32)
    if not np.array_equal(standardized, validation.arrays["y"].numpy()):
        raise ValueError("Original validation targets disagree with verified M2 targets")
    return tuple(validation.ids), subjects, targets


def _historical(context, ids, subjects, targets):
    directory = ROOT / context["config"]["historical_run"]
    for relative, expected in HISTORICAL_FILES.items():
        if hash_file(directory / relative) != expected:
            raise ValueError("Historical raw neural anchor checksum differs")
    frame = pd.read_csv(directory / "development/validation_predictions.csv",
                        dtype={"ID": str, "pid": str}, float_precision="round_trip")
    if (not frame["ID"].is_unique or set(frame["ID"]) != set(ids) or len(frame) != len(ids)):
        raise ValueError("Historical anchor does not contain exactly the frozen validation IDs")
    with np.load(directory / "development/validation_predictions.npz", allow_pickle=False) as saved:
        fusion = saved["fusion"].copy()
    if fusion.dtype != np.float32 or fusion.shape != (len(ids), 2) or not np.isfinite(fusion).all():
        raise ValueError("Historical raw fusion predictions differ")
    csv_predictions = frame[["fusion_raw_SBP", "fusion_raw_DBP"]].to_numpy(dtype=np.float64)
    if not np.array_equal(fusion.astype(np.float64), csv_predictions):
        raise ValueError("Historical CSV and unrounded predictions differ")
    lookup = {recording: index for index, recording in enumerate(frame["ID"])}
    order = [lookup[recording] for recording in ids]
    selected = frame.iloc[order]
    if (tuple(selected["pid"]) != subjects
            or not np.array_equal(selected[["sbp", "dbp"]].to_numpy(dtype=np.float64), targets)):
        raise ValueError("Historical anchor target/subject alignment differs")
    return fusion[order], {"files": HISTORICAL_FILES, "role": "historical_context_only",
                           "prediction": "raw_fusion_ensemble", "retrained": False}


def _context(prepared, *, device="cuda:0", cuda_acceptance=DEFAULT_ACCEPTANCE, **options):
    if not isinstance(device, str) or not (device == "cuda" or device.startswith("cuda:")):
        raise ValueError("M4 requires an explicit CUDA device for the entire comparison")
    context = model_runs._context(prepared, device=device, **options)
    if context["backend"].get("device_type") != "cuda":
        raise ValueError("M4 comparison cannot mix CPU and CUDA fits")
    acceptance = read_json(cuda_acceptance)
    if (acceptance.get("status") != "passed" or acceptance.get("backend") != context["backend"]
            or not acceptance.get("smoke", {}).get("exact_restart_training")
            or not acceptance.get("saved_replay", {}).get("prediction_replay_exact")
            or acceptance.get("provenance", {}).get("model_sources") != model_runs.model_sources()
            or acceptance.get("provenance", {}).get("m2_manifest_sha256") != hash_file(Path(prepared) / "manifest.json")
            or acceptance.get("provenance", {}).get("preprocessing_state_sha256") != context["preprocessing"]["state_sha256"]):
        raise ValueError("Successful CUDA correctness acceptance for this source/input/backend is required")
    ids, subjects, targets = _target_inventory(context)
    historical, historical_identity = _historical(context, ids, subjects, targets)
    context.update(ids=ids, subjects=subjects, targets=targets, historical=historical)
    context["study_identity"] = {
        "kind": KIND, "schema_version": 1,
        "prepared_manifest_sha256": hash_file(Path(prepared) / "manifest.json"),
        "prepared_identity": context["prepared_manifest"]["identity"],
        "preprocessing_state_sha256": context["preprocessing"]["state_sha256"],
        "config_sha256": hash_json(context["config"]), "model_sources": model_runs.model_sources(),
        "study_sources": study_sources(), "installed_distributions": installed_packages(),
        "backend": context["backend"], "gpu_inventory": _gpu_inventory(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_acceptance_sha256": hash_file(cuda_acceptance),
        "historical": historical_identity, "validation_ids_sha256": hash_json(list(ids)),
        "validation_subjects_sha256": hash_json(list(subjects)),
        "validation_targets_sha256": engine.tensor_sha256(torch.from_numpy(targets)),
        "variants": list(VARIANTS), "seeds": list(SEEDS), "updates_per_fit": 368,
        "fits": 6, "validation_role": "development_comparison", "test_use": "inventory_integrity_only",
    }
    return context


def _options(context, prepared, options):
    return {"prepared": prepared, "device": context["backend"]["device"], **options}


def _save_array(path, array):
    if path.exists():
        stored = np.load(path, allow_pickle=False)
        if stored.dtype != array.dtype or not np.array_equal(stored, array):
            raise ValueError("Existing analysis array differs; corrupt resume refused")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    _save_bytes(path, stream.getvalue())


def _save_bytes(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError("Existing analysis content differs; corrupt resume refused")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".study_write_", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()


def _save_json(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError("Existing study metadata differs; corrupt resume refused")
        return
    atomic_json(path, value)


def _save_predictions(path, ids, values):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["ID", "SBP", "DBP"])
    writer.writerows((recording, float(row[0]), float(row[1])) for recording, row in zip(ids, values))
    _save_bytes(path, stream.getvalue().encode())


def _failure(root, *, kind, path, variant, seed, error):
    directory = root / "failures"
    directory.mkdir(exist_ok=True)
    number = len(list(directory.glob("failure_*.json"))) + 1
    destination = directory / f"failure_{number:04d}.json"
    if destination.exists():
        raise ValueError("Failure record already exists")
    atomic_json(destination, _sealed({"created_utc": _now(), "kind": kind,
        "variant": variant, "seed": seed, "path": str(path.relative_to(root)),
        "error_type": type(error).__name__, "message": str(error),
        "retained_files": _files(path) if path.exists() else {},
        "action": "stopped; resume uses original seed and a fresh attempt"}))


def _attempts(parent):
    if not parent.exists():
        return []
    paths = sorted(path for path in parent.iterdir() if not path.name.startswith("."))
    for index, path in enumerate(paths, 1):
        if not path.is_dir() or path.name != f"attempt_{index:04d}":
            raise ValueError("Unexpected attempt inventory")
    return paths


def _next(parent):
    attempts = _attempts(parent)
    path = parent / f"attempt_{len(attempts) + 1:04d}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def _prediction(directory, ids, model_manifest_sha256):
    receipt = read_json(directory / "prediction.json")
    if (receipt.get("status") != "complete" or receipt.get("partition") != "validation"
            or receipt.get("ids_sha256") != hash_json(list(ids)) or receipt.get("rows") != len(ids)
            or receipt.get("model_manifest_sha256") != model_manifest_sha256
            or set(receipt.get("files", {})) != {"predictions.npy", "predictions.csv"}
            or set(_files(directory)) != {"prediction.json", "predictions.npy", "predictions.csv"}):
        raise ValueError("Invalid completed validation prediction stage")
    for name, expected in receipt["files"].items():
        if hash_file(directory / name) != expected:
            raise ValueError("Validation prediction checksum mismatch")
    predictions = np.load(directory / "predictions.npy", allow_pickle=False)
    model_runs._check_predictions(predictions, len(ids))
    csv_frame = pd.read_csv(directory / "predictions.csv", dtype={"ID": str}, float_precision="round_trip")
    if (list(csv_frame.columns) != ["ID", "SBP", "DBP"] or tuple(csv_frame["ID"]) != ids
            or not np.array_equal(csv_frame[["SBP", "DBP"]].to_numpy(dtype=np.float64), predictions.astype(np.float64))):
        raise ValueError("Validation CSV order or values differ from unrounded predictions")
    return predictions


def _stage_path(root, variant, seed):
    return root / "stages" / f"{variant}_seed{seed}.json"


def _read_stage(root, stage, context, options, *, replay):
    _check_sealed(stage)
    variant, seed = stage["variant"], stage["seed"]
    if variant not in VARIANTS or seed not in SEEDS:
        raise ValueError("Unexpected stage variant or seed")
    model_path = _relative(root, stage["model_path"])
    prediction_path = _relative(root, stage["prediction_path"])
    if (hash_file(model_path / "manifest.json") != stage["model_manifest_sha256"]
            or hash_file(prediction_path / "prediction.json") != stage["prediction_receipt_sha256"]):
        raise ValueError("Completed stage checksum mismatch")
    model, manifest, loaded = model_runs.load_run(model_path, **options)
    if (manifest["identity"]["variant"] != variant or manifest["identity"]["seed"] != seed
            or manifest["identity"]["run_kind"] != "development"
            or manifest["identity"]["backend"] != context["backend"]
            or manifest["completed_updates"] != 368 or not manifest["final_epoch_checkpoint"]):
        raise ValueError("A study seed is not the expected full final-epoch CUDA fit")
    predictions = _prediction(prediction_path, context["ids"], stage["model_manifest_sha256"])
    if replay:
        replayed = engine.predict(model, loaded["partitions"]["validation"], loaded["preprocessing"],
                                  device=context["backend"]["device"])
        if not np.array_equal(predictions, replayed):
            raise ValueError("Saved model validation prediction replay differs")
    return predictions, read_json(model_path / "history.json")


def _ensure_stage(root, variant, seed, context, options):
    receipt_path = _stage_path(root, variant, seed)
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        _read_stage(root, receipt, context, options, replay=True)
        print(f"Verified completed seed: {variant}/seed{seed}", flush=True)
        return receipt
    model_parent = root / "models" / variant / f"seed{seed}"
    attempts = _attempts(model_parent)
    completed = [path for path in attempts if (path / "manifest.json").exists()]
    if len(completed) > 1 or (completed and completed[0] != attempts[-1]):
        raise ValueError("Multiple fits after a completed seed are prohibited")
    started = time.perf_counter()
    if completed:
        model_path = completed[0]
        _, manifest, _ = model_runs.load_run(model_path, **options)
        print(f"Reusing verified final fit: {variant}/seed{seed}", flush=True)
    else:
        if attempts:
            _failure(root, kind="interrupted_model_restart", path=attempts[-1], variant=variant, seed=seed,
                     error=RuntimeError("Incomplete model stage retained; restarting original seed"))
        model_path = _next(model_parent)
        print(f"Full development fit: {variant}/seed{seed} (8 epochs, 368 updates)", flush=True)
        try:
            manifest = model_runs.fit_run(model_path, variant=variant, seed=seed, mode="development", **options)
        except BaseException as error:
            _failure(root, kind="model_fit_failure", path=model_path, variant=variant, seed=seed, error=error)
            raise
    if (manifest["identity"]["variant"] != variant or manifest["identity"]["seed"] != seed
            or manifest["identity"]["run_kind"] != "development"
            or manifest["identity"]["backend"] != context["backend"]
            or manifest["completed_updates"] != 368 or not manifest["final_epoch_checkpoint"]):
        raise ValueError("Completed model does not match the frozen study seed")
    prediction_parent = root / "validation" / variant / f"seed{seed}"
    attempts = _attempts(prediction_parent)
    completed_predictions = [path for path in attempts if (path / "prediction.json").exists()]
    if len(completed_predictions) > 1 or (completed_predictions and completed_predictions[0] != attempts[-1]):
        raise ValueError("Unexpected completed prediction attempts")
    if completed_predictions:
        prediction_path = completed_predictions[0]
        _prediction(prediction_path, context["ids"], hash_file(model_path / "manifest.json"))
    else:
        if attempts:
            _failure(root, kind="interrupted_prediction_restart", path=attempts[-1], variant=variant, seed=seed,
                     error=RuntimeError("Incomplete prediction stage retained; restarting inference only"))
        prediction_path = _next(prediction_parent)
        print(f"Saving unrounded validation predictions: {variant}/seed{seed}", flush=True)
        try:
            model_runs.predict_run(model_path, prediction_path, partition="validation", **options)
        except BaseException as error:
            _failure(root, kind="prediction_failure", path=prediction_path, variant=variant, seed=seed, error=error)
            raise
        _prediction(prediction_path, context["ids"], hash_file(model_path / "manifest.json"))
    history = read_json(model_path / "history.json")
    receipt = _sealed({"variant": variant, "seed": seed, "status": "complete",
        "model_path": str(model_path.relative_to(root)), "model_manifest_sha256": hash_file(model_path / "manifest.json"),
        "prediction_path": str(prediction_path.relative_to(root)),
        "prediction_receipt_sha256": hash_file(prediction_path / "prediction.json"),
        "resources": {"training_elapsed_seconds": history["elapsed_seconds"],
            "peak_cuda_allocated_bytes_during_training": history["peak_cuda_allocated_bytes"],
            "stage_wall_seconds_this_invocation": time.perf_counter() - started,
            "process_cumulative_peak_cpu_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "cpu_rss_scope": "process cumulative high-water mark, not per-fit allocation",
            "checkpoint_bytes": (model_path / "model.pt").stat().st_size,
            "trainable_parameters": 417218}})
    receipt_path.parent.mkdir(exist_ok=True)
    atomic_json(receipt_path, receipt)
    return receipt


def _all_predictions(root, stages, context, options, *, replay):
    predictions = {variant: {} for variant in VARIANTS}
    histories = {variant: {} for variant in VARIANTS}
    if set(stages) != {f"{variant}/seed{seed}" for variant in VARIANTS for seed in SEEDS}:
        raise ValueError("Comparison requires exactly six completed seed stages")
    for variant in VARIANTS:
        for seed in SEEDS:
            stage = stages[f"{variant}/seed{seed}"]
            if stage["variant"] != variant or stage["seed"] != seed:
                raise ValueError("Stage assignment differs")
            predictions[variant][seed], histories[variant][seed] = _read_stage(root, stage, context, options, replay=replay)
    for seed in SEEDS:
        left, right = [histories[variant][seed] for variant in VARIANTS]
        for key in ("initial_state_sha256", "sampled_data_sha256", "final_data_generator_sha256"):
            if left[key] != right[key]:
                raise ValueError("Matched variants have different initialization or sampled training data")
    return predictions, histories


def _ensembles(predictions):
    return {variant: np.stack([predictions[variant][seed].astype(np.float64) for seed in SEEDS]).mean(axis=0, dtype=np.float64)
            for variant in VARIANTS}


def _final_manifest(root, identity, stages):
    if (root / "manifest.json").exists():
        raise ValueError("Completed study manifest cannot be overwritten")
    manifest = {"schema_version": 1, "kind": KIND, "status": "complete", "created_utc": _now(),
                "identity": identity, "stages": stages, "files": _files(root)}
    manifest["manifest_sha256"] = hash_json(manifest)
    atomic_json(root / "manifest.json", manifest)
    return manifest


def _read_manifest(root, identity):
    manifest = read_json(root / "manifest.json")
    if (set(manifest) != {"schema_version", "kind", "status", "created_utc", "identity", "stages", "files", "manifest_sha256"}
            or manifest["manifest_sha256"] != hash_json({key: value for key, value in manifest.items() if key != "manifest_sha256"})
            or manifest["schema_version"] != 1 or manifest["kind"] != KIND
            or manifest["status"] != "complete" or manifest["identity"] != identity):
        raise ValueError("Study identity, completion or checksum differs")
    verify_artifact_files(root, manifest["files"])
    required = {"started.json", "config.json", "environment.json", "locations.json", "validation_rows.csv",
                "targets.npy", "historical_fusion.npy", "metrics.json", "bootstrap_delta.npy", "resources.json"}
    required.update(f"ensembles/{variant}.{suffix}" for variant in VARIANTS for suffix in ("npy", "csv"))
    required.update(f"stages/{variant}_seed{seed}.json" for variant in VARIANTS for seed in SEEDS)
    if not required.issubset(manifest["files"]):
        raise ValueError("Completed study is missing required artifacts")
    if _files(root) != {**manifest["files"], "manifest.json": hash_file(root / "manifest.json")}:
        raise ValueError("Unexpected study file inventory")
    return manifest


def _check_results(root, predictions, context):
    summary, bootstrap = comparison.analyze(predictions, context["targets"], context["subjects"], historical=context["historical"])
    if (read_json(root / "metrics.json") != summary
            or not np.array_equal(np.load(root / "bootstrap_delta.npy", allow_pickle=False), bootstrap)
            or not np.array_equal(np.load(root / "targets.npy", allow_pickle=False), context["targets"])
            or not np.array_equal(np.load(root / "historical_fusion.npy", allow_pickle=False), context["historical"])):
        raise ValueError("Saved metrics/bootstrap/targets differ from independent saved-array recomputation")
    for variant, values in _ensembles(predictions).items():
        if not np.array_equal(np.load(root / "ensembles" / f"{variant}.npy", allow_pickle=False), values):
            raise ValueError("Saved ensemble differs from mean predictions")
    return summary


def run_study(output, *, prepared, device="cuda:0", cuda_acceptance=DEFAULT_ACCEPTANCE, resume=False, **options):
    root = Path(output).resolve()
    if not resume:
        model_runs._fresh(root)
    context = _context(prepared, device=device, cuda_acceptance=cuda_acceptance, **options)
    model_runs._guard_output(root, context, Path(cuda_acceptance))
    identity = context["study_identity"]
    run_options = _options(context, prepared, options)
    with output_lock(root):
        if (root / "manifest.json").exists():
            if not resume:
                raise ValueError("Completed study cannot be overwritten")
            manifest = _read_manifest(root, identity)
            predictions, _ = _all_predictions(root, manifest["stages"], context, run_options, replay=True)
            _check_results(root, predictions, context)
            return manifest
        if root.exists() and any(root.iterdir()):
            if not resume or not (root / "started.json").exists():
                raise ValueError("Existing study requires compatible provenance and explicit resume")
            started = read_json(root / "started.json")
            _check_sealed(started)
            if started["identity"] != identity:
                raise ValueError("Cannot resume a study with changed source/input/environment/backend identity")
        else:
            root.mkdir(parents=True, exist_ok=True)
            atomic_json(root / "started.json", _sealed({"created_utc": _now(), "identity": identity}))
        _save_json(root / "config.json", context["config"])
        _save_json(root / "environment.json", {"backend": context["backend"],
            "gpu_inventory": identity["gpu_inventory"], "installed_distributions": identity["installed_distributions"]})
        # Original physical locations are descriptive; compatible relocation
        # changes neither scientific identity nor this historical record.
        if not (root / "locations.json").exists():
            atomic_json(root / "locations.json", {"prepared": str(Path(prepared).resolve()),
                "cuda_acceptance": str(Path(cuda_acceptance).resolve()),
                **{key: str(value) for key, value in context["paths"].items()}})
        for failure_path in sorted((root / "failures").glob("failure_*.json")):
            failure = read_json(failure_path)
            _check_sealed(failure)
            retained = _relative(root, failure["path"])
            if (failure["retained_files"] and _files(retained) != failure["retained_files"]):
                raise ValueError("Retained interrupted attempt has changed")
        stages = {}
        for variant in VARIANTS:
            for seed in SEEDS:
                stages[f"{variant}/seed{seed}"] = _ensure_stage(root, variant, seed, context, run_options)
        print("All six final fits complete; verifying paired histories and computing frozen comparison.", flush=True)
        predictions, _ = _all_predictions(root, stages, context, run_options, replay=True)
        summary, bootstrap = comparison.analyze(predictions, context["targets"], context["subjects"], historical=context["historical"])
        # Each derived file is atomic; a compatible partial analysis is verified
        # against deterministic recomputation and only missing files are written.
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(["ID", "pid", "SBP", "DBP"])
        writer.writerows((recording, subject, float(target[0]), float(target[1]))
                         for recording, subject, target in zip(context["ids"], context["subjects"], context["targets"]))
        _save_bytes(root / "validation_rows.csv", stream.getvalue().encode())
        _save_array(root / "targets.npy", context["targets"])
        _save_array(root / "historical_fusion.npy", context["historical"])
        for variant, values in _ensembles(predictions).items():
            _save_array(root / "ensembles" / f"{variant}.npy", values)
            _save_predictions(root / "ensembles" / f"{variant}.csv", context["ids"], values)
        _save_array(root / "bootstrap_delta.npy", bootstrap)
        _save_json(root / "metrics.json", summary)
        _save_json(root / "resources.json", {"backend": context["backend"], "gpu_inventory": identity["gpu_inventory"],
            "per_seed": {key: value["resources"] for key, value in stages.items()},
            "scope": "Training time and training CUDA allocation from M3 histories; CPU RSS is process cumulative."})
        return _final_manifest(root, identity, stages)


def verify_study(bundle, output, *, prepared, device="cuda:0", cuda_acceptance=DEFAULT_ACCEPTANCE, **options):
    root, output = Path(bundle).resolve(), Path(output).resolve()
    model_runs._fresh(output)
    context = _context(prepared, device=device, cuda_acceptance=cuda_acceptance, **options)
    model_runs._guard_output(output, context, root, Path(cuda_acceptance))
    manifest = _read_manifest(root, context["study_identity"])
    predictions, _ = _all_predictions(root, manifest["stages"], context, _options(context, prepared, options), replay=True)
    summary = _check_results(root, predictions, context)
    with output_lock(output):
        model_runs._fresh(output)
        output.mkdir(parents=True, exist_ok=True)
        receipt = {"status": "passed", "study_manifest_sha256": hash_file(root / "manifest.json"),
            "identity": context["study_identity"], "training_performed": False,
            "preprocessing_fitted": False, "model_validation_replay_exact": True,
            "models_verified": 6, "metrics_bootstrap_recomputed": True, "metrics": summary}
        atomic_json(output / "verification.json", receipt)
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "verify"):
        child = sub.add_parser(command)
        child.add_argument("--prepared", type=Path, required=True)
        child.add_argument("--output", type=Path, required=True)
        child.add_argument("--device", default="cuda:0")
        child.add_argument("--cuda-acceptance", type=Path, default=DEFAULT_ACCEPTANCE)
        child.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        child.add_argument("--data-root", type=Path)
        child.add_argument("--cache", type=Path)
        child.add_argument("--split", type=Path)
        if command == "run":
            child.add_argument("--resume", action="store_true")
        else:
            child.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    options = {"prepared": args.prepared, "device": args.device, "cuda_acceptance": args.cuda_acceptance,
               "config_path": args.config, "data_root": args.data_root, "cache_dir": args.cache, "split_path": args.split}
    if args.command == "run":
        result = run_study(args.output, resume=args.resume, **options)
    else:
        result = verify_study(args.bundle, args.output, **options)
    import json
    print(json.dumps({"status": result["status"], "command": args.command,
                      "output": str(args.output.resolve())}, indent=2))


if __name__ == "__main__":
    main()
