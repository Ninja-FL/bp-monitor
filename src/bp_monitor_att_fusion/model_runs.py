"""M3 model stages, provenance and replay; the accepted M2 boundary stays intact.

Smoke stages are explicitly separate from eight-epoch development fits. Only
completed compatible stages can be resumed; interrupted fits restart from
their original seed in a fresh directory, never from partial optimizer state.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from . import engine, preparation
from .data import PreparedPartition
from .models import AttFusionNet, VARIANTS
from .runtime import (ROOT, DEFAULT_CONFIG, atomic_json, configuration, hash_file,
                      hash_json, installed_packages, output_lock, read_json,
                      verify_artifact_files)


KIND = "att_fusion_m3_model_run"
SMOKE_STEPS = 4
SMOKE_REPLAY_ROWS = 64
RUN_FILES = {"started.json", "config.json", "preprocessing.json", "environment.json",
             "locations.json", "history.json", "model.pt", "replay.json", "train_replay.npy"}


def model_sources():
    """M3-only sources; model additions cannot invalidate accepted M2 data."""
    names = ["models.py", "engine.py", "model_runs.py"]
    paths = [Path(__file__).parent / name for name in names]
    paths.append(ROOT / "scripts/run_track1_att_fusion_models.py")
    return {str(path.relative_to(ROOT)): hash_file(path) for path in paths}


def _context(prepared, *, device="auto", config_path=DEFAULT_CONFIG,
             data_root=None, cache_dir=None, split_path=None):
    backend = engine.configure_backend(device)
    config, paths = configuration(config_path, data_root=data_root,
                                  cache_dir=cache_dir, split_path=split_path)
    manifest, state, partitions, _ = preparation.load_prepared(
        prepared, config_path=config_path, data_root=data_root,
        cache_dir=cache_dir, split_path=split_path)
    return {"config": config, "paths": paths, "backend": backend,
            "prepared_manifest": manifest, "preprocessing": state,
            "partitions": partitions, "prepared": Path(prepared).resolve()}


def _identity(context, variant, seed, mode):
    if variant not in VARIANTS or type(seed) is not int or seed not in (0, 1, 2):
        raise ValueError("Variant/seed differs from the frozen comparison")
    if mode not in ("smoke", "development"):
        raise ValueError("Run kind must be smoke or development")
    return {"kind": KIND, "schema_version": 1, "variant": variant, "seed": seed,
            "run_kind": mode, "smoke_steps": SMOKE_STEPS if mode == "smoke" else None,
            "prepared_manifest_sha256": hash_file(context["prepared"] / "manifest.json"),
            "prepared_identity": context["prepared_manifest"]["identity"],
            "preprocessing_state_sha256": context["preprocessing"]["state_sha256"],
            "config_sha256": hash_json(context["config"]),
            "model_sources": model_sources(), "backend": context["backend"]}


def _guard_output(output, context, *other_inputs):
    output = Path(output).resolve()
    protected = [*context["paths"].values(), context["prepared"], *other_inputs,
                 ROOT / "src", ROOT / "configs", ROOT / "reproducibility",
                 ROOT / "dev_plans", ROOT / "docs",
                 ROOT / "results/track1/hybrid_upstream",
                 ROOT / "reports/track1/hybrid_upstream"]
    for supplied in protected:
        path = Path(supplied).resolve()
        if output == path or path.is_relative_to(output) or (path.is_dir() and output.is_relative_to(path)):
            raise ValueError("Output overlaps immutable input/source/artifact paths")
    for parent in output.parents:
        if (parent / "manifest.json").is_file():
            raise ValueError("Output cannot be nested inside an existing artifact bundle")


def _fresh(output):
    path = Path(output)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError("Completed or interrupted output exists; choose a fresh output")


def _atomic_weights(path, state):
    fd, temporary = tempfile.mkstemp(prefix="weights_", suffix=".pt", dir=path.parent)
    os.close(fd)
    try:
        torch.save({key: value.detach().cpu() for key, value in state.items()}, temporary)
        os.replace(temporary, path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()


def _subset(partition, indices):
    index = torch.as_tensor(indices, dtype=torch.long)
    return PreparedPartition(partition.name, tuple(partition.ids[i] for i in index.tolist()),
                             tuple(partition.subjects[i] for i in index.tolist()),
                             {key: value[index] for key, value in partition.arrays.items()})


def _replay_partition(context, metadata):
    train = context["partitions"]["train"]
    ids = metadata.get("ids")
    expected_count = SMOKE_REPLAY_ROWS if metadata.get("run_kind") == "smoke" else len(train.ids)
    if (metadata.get("partition") != "train" or not isinstance(ids, list)
            or ids != list(train.ids[:expected_count])
            or metadata.get("ids_sha256") != hash_json(ids)):
        raise ValueError("Replay identity must use the declared frozen training rows")
    return _subset(train, range(len(ids)))


def _check_predictions(value, count):
    if value.dtype != np.float32 or value.shape != (count, 2) or not np.isfinite(value).all():
        raise ValueError("Prediction shape, dtype or finite values differ")


def _check_history(history, identity, model):
    full = identity["run_kind"] == "development"
    updates = 368 if full else SMOKE_STEPS
    if (history.get("completed_steps") != updates or history.get("scheduled_steps") != 368
            or history.get("smoke") is not (not full)
            or history.get("full_training_complete") is not full
            or history.get("checkpoint") != ("final_epoch" if full else "smoke_incomplete")
            or history.get("partition") != "train" or history.get("validation_used") is not False
            or history.get("variant") != identity["variant"] or history.get("seed") != identity["seed"]
            or len(history.get("steps", [])) != updates
            or history.get("final_state_sha256") != engine.state_dict_sha256(model.state_dict())):
        raise ValueError("Training history does not establish the requested checkpoint completion")
    if full and (len(history.get("epochs", [])) != 8
                 or not all(epoch.get("complete_epoch") is True for epoch in history["epochs"])):
        raise ValueError("A development checkpoint must complete all eight training epochs")


def _read_run(bundle, context):
    bundle = Path(bundle).resolve()
    if not (bundle / "manifest.json").is_file():
        raise ValueError("Interrupted/incomplete fit; restart the original seed in a fresh output")
    manifest = read_json(bundle / "manifest.json")
    expected_fields = {"schema_version", "kind", "status", "identity", "created_utc",
                       "final_epoch_checkpoint", "completed_updates", "files", "manifest_sha256"}
    if set(manifest) != expected_fields:
        raise ValueError("Invalid model manifest fields")
    if manifest["manifest_sha256"] != hash_json({key: value for key, value in manifest.items()
                                                 if key != "manifest_sha256"}):
        raise ValueError("Model manifest checksum mismatch")
    supplied = manifest["identity"]
    expected = _identity(context, supplied["variant"], supplied["seed"], supplied["run_kind"])
    full = supplied["run_kind"] == "development"
    if (manifest["schema_version"] != 1 or manifest["kind"] != KIND
            or manifest["status"] != "complete" or supplied != expected
            or manifest["final_epoch_checkpoint"] is not full
            or manifest["completed_updates"] != (368 if full else SMOKE_STEPS)
            or set(manifest["files"]) != RUN_FILES):
        raise ValueError("Incompatible or incomplete model provenance")
    verify_artifact_files(bundle, manifest["files"])
    if read_json(bundle / "preprocessing.json") != context["preprocessing"]:
        raise ValueError("Saved fitted preprocessing differs")
    if read_json(bundle / "config.json") != context["config"]:
        raise ValueError("Saved configuration differs")
    engine.seed_everything(supplied["seed"])
    model = AttFusionNet(supplied["variant"]).to(context["backend"]["device"])
    weights = torch.load(bundle / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    model.eval()
    _check_history(read_json(bundle / "history.json"), expected, model)
    metadata = read_json(bundle / "replay.json")
    if metadata.get("run_kind") != supplied["run_kind"]:
        raise ValueError("Smoke and development replay identities differ")
    replay = _replay_partition(context, metadata)
    stored = np.load(bundle / "train_replay.npy", allow_pickle=False)
    _check_predictions(stored, len(replay.ids))
    actual = engine.predict(model, replay, context["preprocessing"], device=context["backend"]["device"])
    _check_predictions(actual, len(replay.ids))
    if not np.array_equal(stored, actual):
        raise ValueError("Saved model prediction replay differs on the recorded backend")
    return model, manifest


def fit_run(output, *, prepared, variant, seed, mode="smoke", device="auto",
            resume=False, config_path=DEFAULT_CONFIG, data_root=None, cache_dir=None,
            split_path=None):
    output = Path(output).resolve()
    if output.exists() and not output.is_dir():
        raise ValueError("Output exists and is not a run directory")
    if not resume:
        _fresh(output)
    context = _context(prepared, device=device, config_path=config_path, data_root=data_root,
                       cache_dir=cache_dir, split_path=split_path)
    _guard_output(output, context)
    identity = _identity(context, variant, seed, mode)
    with output_lock(output):
        if output.exists() and any(output.iterdir()):
            if not resume:
                _fresh(output)
            _, manifest = _read_run(output, context)
            if manifest["identity"] != identity:
                raise ValueError("Resume variant, seed or run kind differs")
            return manifest
        output.mkdir(parents=True, exist_ok=True)
        started = {"identity": identity, "created_utc": datetime.now(timezone.utc).isoformat()}
        atomic_json(output / "started.json", started)
        model, history = engine.fit_model(context["partitions"]["train"], variant, seed,
                    context["config"], context["backend"],
                    max_steps=SMOKE_STEPS if mode == "smoke" else None)
        _check_history(history, identity, model)
        replay = _subset(context["partitions"]["train"],
                         range(min(SMOKE_REPLAY_ROWS, len(context["partitions"]["train"].ids)))
                         if mode == "smoke" else range(len(context["partitions"]["train"].ids)))
        predictions = engine.predict(model, replay, context["preprocessing"], device=context["backend"]["device"])
        _check_predictions(predictions, len(replay.ids))
        _atomic_weights(output / "model.pt", model.state_dict())
        # Prove the saved tensor state is sufficient, before committing completion.
        restored = AttFusionNet(variant).to(context["backend"]["device"])
        restored.load_state_dict(torch.load(output / "model.pt", map_location="cpu", weights_only=True), strict=True)
        replayed = engine.predict(restored, replay, context["preprocessing"], device=context["backend"]["device"])
        if not np.array_equal(predictions, replayed):
            raise ValueError("Checkpoint round-trip predictions differ")
        atomic_json(output / "config.json", context["config"])
        atomic_json(output / "preprocessing.json", context["preprocessing"])
        atomic_json(output / "history.json", history)
        atomic_json(output / "environment.json", {"backend": context["backend"],
                                                 "installed_distributions": installed_packages()})
        atomic_json(output / "locations.json", {"prepared": str(context["prepared"]),
                          **{key: str(value) for key, value in context["paths"].items()}})
        atomic_json(output / "replay.json", {"partition": "train", "run_kind": mode,
                    "ids": list(replay.ids), "ids_sha256": hash_json(list(replay.ids)),
                    "target_order": ["sbp", "dbp"], "units": "mmHg", "views": 5})
        with (output / "train_replay.npy").open("xb") as handle:
            np.save(handle, predictions, allow_pickle=False)
        manifest = {"schema_version": 1, "kind": KIND, "status": "complete",
                    "identity": identity, "created_utc": started["created_utc"],
                    "final_epoch_checkpoint": mode == "development",
                    "completed_updates": 368 if mode == "development" else SMOKE_STEPS,
                    "files": {name: hash_file(output / name) for name in sorted(RUN_FILES)}}
        manifest["manifest_sha256"] = hash_json(manifest)
        atomic_json(output / "manifest.json", manifest)
        return manifest


def load_run(bundle, *, prepared, device="auto", config_path=DEFAULT_CONFIG,
             data_root=None, cache_dir=None, split_path=None):
    context = _context(prepared, device=device, config_path=config_path, data_root=data_root,
                       cache_dir=cache_dir, split_path=split_path)
    model, manifest = _read_run(bundle, context)
    return model, manifest, context


def verify_run(bundle, output, *, prepared, **options):
    output = Path(output).resolve()
    _fresh(output)
    _, manifest, context = load_run(bundle, prepared=prepared, **options)
    _guard_output(output, context, bundle)
    with output_lock(output):
        _fresh(output)
        output.mkdir(parents=True, exist_ok=True)
        receipt = {"status": "passed", "model_manifest_sha256": hash_file(Path(bundle) / "manifest.json"),
                   "identity": manifest["identity"], "training_performed": False,
                   "preprocessing_fitted": False, "prediction_replay_exact": True,
                   "replay_partition": "train"}
        atomic_json(output / "verification.json", receipt)
        return receipt


def predict_run(bundle, output, *, prepared, partition="train", **options):
    if partition not in ("train", "validation"):
        raise ValueError("Only frozen development partitions are supported")
    output = Path(output).resolve()
    _fresh(output)
    model, manifest, context = load_run(bundle, prepared=prepared, **options)
    _guard_output(output, context, bundle)
    if manifest["identity"]["run_kind"] == "smoke" and partition != "train":
        raise ValueError("Smoke checkpoints cannot predict or select on validation")
    data = context["partitions"][partition]
    values = engine.predict(model, data, context["preprocessing"], device=context["backend"]["device"])
    _check_predictions(values, len(data.ids))
    with output_lock(output):
        _fresh(output)
        output.mkdir(parents=True, exist_ok=True)
        with (output / "predictions.npy").open("xb") as handle:
            np.save(handle, values, allow_pickle=False)
        with (output / "predictions.csv").open("x", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["ID", "SBP", "DBP"])
            writer.writerows((rid, float(row[0]), float(row[1])) for rid, row in zip(data.ids, values))
        receipt = {"status": "complete", "partition": partition, "ids_sha256": hash_json(list(data.ids)),
                   "rows": len(data.ids), "training_performed": False,
                   "model_manifest_sha256": hash_file(Path(bundle) / "manifest.json"),
                   "files": {name: hash_file(output / name) for name in ("predictions.npy", "predictions.csv")}}
        atomic_json(output / "prediction.json", receipt)
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("smoke", "fit", "predict", "verify"):
        child = sub.add_parser(command)
        child.add_argument("--prepared", type=Path, required=True)
        child.add_argument("--output", type=Path, required=True)
        child.add_argument("--device", default="auto")
        child.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        child.add_argument("--data-root", type=Path)
        child.add_argument("--cache", type=Path)
        child.add_argument("--split", type=Path)
        if command in ("smoke", "fit"):
            child.add_argument("--variant", choices=VARIANTS, required=True)
            child.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
            child.add_argument("--resume", action="store_true")
        else:
            child.add_argument("--bundle", type=Path, required=True)
        if command == "predict":
            child.add_argument("--partition", choices=("train", "validation"), default="train")
    args = parser.parse_args()
    options = dict(prepared=args.prepared, device=args.device, config_path=args.config,
                   data_root=args.data_root, cache_dir=args.cache, split_path=args.split)
    if args.command in ("smoke", "fit"):
        result = fit_run(args.output, variant=args.variant, seed=args.seed,
                         mode="smoke" if args.command == "smoke" else "development",
                         resume=args.resume, **options)
    elif args.command == "verify":
        result = verify_run(args.bundle, args.output, **options)
    else:
        result = predict_run(args.bundle, args.output, partition=args.partition, **options)
    import json
    print(json.dumps({"command": args.command, "status": result["status"],
                      "output": str(args.output.resolve())}, indent=2))


if __name__ == "__main__":
    main()
