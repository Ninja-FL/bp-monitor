"""BS3 provenance, command interface and saved-model replay.

The frozen BS2 cache/preparation boundary and all historical model modules stay
unchanged. QA uses training rows only; development fits require both BS3 CPU
and CUDA acceptance and are launched explicitly, never by a QA command.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import beat_preparation, beat_runtime, engine
from .beat_data import PreparedBeatPartition
from .data import PreparedPartition
from .runtime import ROOT, atomic_json, hash_file, hash_json, read_json, output_lock

DEFAULT_CONFIG = beat_runtime.DEFAULT_CONFIG
STUDY_ROOT = ROOT / "results/track1/att_fusion/beat_sequence_v1"
DEFAULT_PREPARED = STUDY_ROOT / "bs2_prepared_v1"
DEFAULT_ACCEPTANCE = ROOT / "docs/methods/att_fusion/bs3_model_acceptance.json"
INPUT_ACCEPTANCE = ROOT / "docs/methods/att_fusion/bs2_input_acceptance.json"
INPUT_ACCEPTANCE_SHA256 = "143f8a60f77b90e531ad352e6e3ecccf5f9f44f80320e13614e6503a4a0e5a7b"


def sources():
    """Separate model identity, without invalidating accepted BS2 artifacts."""
    names = ("beat_models.py", "beat_engine.py", "beat_model_runs.py",
             "models.py", "engine.py", "readout_engine.py")
    paths = [Path(__file__).with_name(name) for name in names]
    paths.append(ROOT / "scripts/run_track1_att_fusion_beat_models.py")
    return {str(path.relative_to(ROOT)): hash_file(path) for path in paths}


def load_context(prepared=DEFAULT_PREPARED, *, config_path=DEFAULT_CONFIG,
                 device="cpu", beat_cache=None, data_root=None,
                 parent_cache=None, split_path=None):
    prepared = Path(prepared).resolve()
    if hash_file(INPUT_ACCEPTANCE) != INPUT_ACCEPTANCE_SHA256:
        raise ValueError("Accepted BS2 independent verification identity changed")
    acceptance = read_json(INPUT_ACCEPTANCE)
    if (acceptance.get("status") != "passed" or not acceptance.get("production_accepted")
            or not acceptance.get("milestone_complete")
            or hash_file(prepared / "manifest.json") != acceptance["provenance"]["bundle_manifest_sha256"]):
        raise ValueError("BS3 requires the complete independently accepted BS2 bundle")
    config, _ = beat_runtime.configuration(config_path, data_root=data_root,
                 parent_cache=parent_cache, split_path=split_path)
    locations = read_json(prepared / "locations.json")
    for name, value in (("beat_cache", beat_cache), ("data_root", data_root),
                        ("parent_cache", parent_cache), ("split_manifest", split_path)):
        if value is not None:
            locations[name] = str(Path(value).resolve())
    manifest, state, partitions, replay = beat_preparation.load_prepared(
        prepared, config_path=config_path, beat_cache=locations["beat_cache"],
        data_root=locations["data_root"], parent_cache=locations["parent_cache"],
        split_path=locations["split_manifest"])
    if (manifest["identity"]["beat_cache_manifest_sha256"]
            != acceptance["provenance"]["cache_manifest_sha256"]):
        raise ValueError("Beat cache differs from the independently accepted data")
    # Read original mmHg targets, rather than inverting standardized float32 y.
    feature_path = Path(locations["parent_cache"]) / "features.csv"
    feature_hash = hash_file(feature_path)
    frame = pd.read_csv(feature_path, dtype={"ID": str, "pid": str},
                        float_precision="round_trip").set_index("ID")
    if not frame.index.is_unique:
        raise ValueError("Duplicate recording IDs in the accepted parent cache")
    targets = {}
    frozen = read_json(locations["split_manifest"])
    for name, rows, subjects in (("train", 2896, 720), ("validation", 724, 180)):
        part = partitions[name]
        selected = frame.loc[list(part.ids)]
        values = selected[["sbp", "dbp"]].to_numpy(dtype=np.float64)
        if (len(part.ids) != rows or len(set(part.subjects)) != subjects
                or set(part.ids) != set(frozen[name + "_ids"])
                or set(part.subjects) != set(frozen[name + "_subjects"])
                or tuple(selected["pid"]) != part.subjects or not np.isfinite(values).all()):
            raise ValueError("Frozen subject, recording or target assignment differs")
        standardized = ((values - np.asarray(state["bp_center"], dtype=np.float32)) / 12).astype(np.float32)
        if not np.array_equal(standardized, part.context.arrays["y"].numpy()):
            raise ValueError("Original targets disagree with accepted preprocessing")
        targets[name] = values
    if hash_file(feature_path) != feature_hash:
        raise ValueError("Parent features changed during target loading")
    backend = engine.configure_backend(device)
    identity = {"schema_version": 1, "kind": "att_fusion_bs3_model_context",
        "sources": sources(), "configuration_sha256": hash_file(Path(config_path)),
        "prepared_manifest_sha256": hash_file(prepared / "manifest.json"),
        "prepared_identity": manifest["identity"],
        "preprocessing_state_sha256": state["state_sha256"],
        "bs2_acceptance_sha256": INPUT_ACCEPTANCE_SHA256,
        "parent_features_sha256": feature_hash,
        "targets_sha256": {name: engine.tensor_sha256(torch.from_numpy(value))
                            for name, value in targets.items()},
        "backend": backend}
    return {"config": config, "prepared": prepared,
        "config_path": Path(config_path).resolve(), "locations": locations,
        "paths": {key: Path(value) for key, value in locations.items()},
        "prepared_manifest": manifest, "preprocessing": state,
        "partitions": partitions, "targets_by_partition": targets,
        "backend": backend, "identity": identity, "input_replay": replay}


def subset(partition, indices):
    indices = tuple(indices)
    if any(isinstance(i, bool) or not isinstance(i, Integral) for i in indices):
        raise ValueError("Subset indices must be integers")
    indices = tuple(int(i) for i in indices)
    if not indices or len(set(indices)) != len(indices):
        raise ValueError("Subset requires unique nonempty recording indices")
    if min(indices) < 0 or max(indices) >= len(partition.ids):
        raise ValueError("Subset index outside partition")
    index = torch.tensor(indices, dtype=torch.long)
    context = PreparedPartition(partition.name,
        tuple(partition.ids[i] for i in indices), tuple(partition.subjects[i] for i in indices),
        {key: value[index] for key, value in partition.context.arrays.items()})
    return PreparedBeatPartition(context,
        **{key: tuple(getattr(partition, key)[i] for i in indices)
           for key in ("waveforms", "centers", "timestamps", "cache_indices",
                       "normalization", "metadata")},
        availability=partition.availability[index])


def _coverage_indices(partition, count):
    lengths = np.asarray([len(value) for value in partition.waveforms])
    categories = (lengths >= 32, (lengths > 0) & (lengths < 32), lengths == 0)
    if any(not category.any() for category in categories):
        raise ValueError("QA requires full, short and unavailable sequence examples")
    selected = {int(np.flatnonzero(category)[0]) for category in categories}
    for i in range(len(partition.ids)):
        if len(selected) == count:
            break
        selected.add(i)
    if len(selected) != count:
        raise ValueError("Insufficient training recordings for QA")
    return sorted(selected)


def qa_partitions(context):
    """Fixed input-coverage selection, without consulting target values."""
    full = context["partitions"]["train"]
    train_indices = _coverage_indices(full, 128)
    train = subset(full, train_indices)
    monitor_indices = _coverage_indices(train, 32)
    monitor = subset(train, monitor_indices)
    original = context["targets_by_partition"]["train"]
    targets = {"train": original[train_indices],
               "validation": original[np.asarray(train_indices)[monitor_indices]]}
    return train, monitor, targets, {"train_indices": train_indices,
        "monitor_indices_within_train": monitor_indices,
        "train_ids": list(train.ids), "monitor_ids": list(monitor.ids),
        "selection": "first_full_partial_unavailable_then_frozen_training_order",
        "validation_labels_used": False}


def guard_output(output, context, *other_inputs):
    output = Path(output).resolve()
    protected = [context["prepared"], context["config_path"],
        *context["paths"].values(), *other_inputs,
        *[ROOT / name for name in ("src", "scripts", "configs", "docs", "dev_plans",
                                   "reproducibility", "tests")]]
    beat_runtime.separate_output(output, protected)
    for parent in output.parents:
        if (parent / "manifest.json").is_file():
            raise ValueError("Output cannot be nested inside an existing artifact")


def fresh(output):
    output = Path(output)
    if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise ValueError("Output exists; use a fresh destination")


def check_development_acceptance(path, context):
    """Both QA backends must pass before an explicitly requested BS4 fit."""
    path = Path(path).resolve()
    receipt = read_json(path)
    if (receipt.get("status") != "passed" or receipt.get("milestone") != "BS3"
            or receipt.get("sources") != sources()
            or receipt.get("prepared_manifest_sha256") != context["identity"]["prepared_manifest_sha256"]
            or receipt.get("cuda_backend") != context["backend"]
            or receipt.get("total_optimizer_updates") != 80):
        raise ValueError("Full development fits require matching BS3 CPU and CUDA acceptance")
    for name, expected_updates in (("cpu", 32), ("cuda", 48)):
        reference = receipt[name]
        source = Path(reference["path"])
        source = source if source.is_absolute() else ROOT / source
        if hash_file(source) != reference["sha256"]:
            raise ValueError("BS3 correctness acceptance checksum differs")
        checked = read_json(source)
        without_backend = lambda value: {key: item for key, item in value.items() if key != "backend"}
        if (checked.get("status") != "passed" or checked.get("sources") != sources()
                or checked.get("total_optimizer_updates") != expected_updates
                or checked.get("training_only") is not True
                or checked.get("validation_or_test_rows_used") is not False
                or checked.get("prepared_manifest_sha256") != context["identity"]["prepared_manifest_sha256"]
                or without_backend(checked.get("identity", {})) != without_backend(context["identity"])
                or checked.get("backend", {}).get("device_type") != name
                or (name == "cuda" and checked.get("backend") != context["backend"])
                or checked.get("script_sha256") != hash_file(ROOT / "scripts/verify_track1_att_fusion_bs3.py")):
            raise ValueError("BS3 correctness evidence differs")
        for relative, digest in checked.get("files", {}).items():
            file = (source.parent / relative).resolve()
            if not file.is_relative_to(source.parent) or hash_file(file) != digest:
                raise ValueError("BS3 correctness artifact checksum differs")
    return receipt


def _fit_identity(context, variant, seed, mode, train, validation, canonical):
    return {"context": context["identity"], "variant": variant, "seed": seed,
        "mode": mode, "train_ids": list(train.ids), "validation_ids": list(validation.ids),
        "canonical_batch_hashes_sha256": hash_json(canonical)}


def fit_run(output, *, prepared=DEFAULT_PREPARED, variant, seed, mode="smoke",
            resume=False, acceptance=DEFAULT_ACCEPTANCE, **options):
    from . import beat_engine
    from .beat_models import VARIANTS
    if variant not in VARIANTS or type(seed) is not int or seed not in (0, 1, 2):
        raise ValueError("Variant and seed must follow the frozen BS1 comparison")
    if mode not in ("smoke", "development"):
        raise ValueError("Unknown fit mode")
    output = Path(output).resolve()
    if not resume:
        fresh(output)
    context = load_context(prepared, **options)
    guard_output(output, context)
    if mode == "smoke":
        train, validation, targets, _ = qa_partitions(context)
        epochs = 2
    else:
        check_development_acceptance(acceptance, context)
        train, validation = (context["partitions"][name] for name in ("train", "validation"))
        targets, epochs = context["targets_by_partition"], 32
    canonical = beat_engine.canonical_batch_hashes(train, seed=seed, epochs=epochs)
    return beat_engine.fit_run(output, train=train, validation=validation, targets=targets,
        target_state=context["preprocessing"], variant=variant, seed=seed, max_lr=.002,
        backend=context["backend"],
        identity=_fit_identity(context, variant, seed, mode, train, validation, canonical),
        expected_batch_hashes=canonical, resume=resume, qa=mode == "smoke", epochs=epochs)


def _load_fit(bundle, context, checkpoint="final"):
    from . import beat_engine
    if checkpoint not in ("final", "best"):
        raise ValueError("Checkpoint must be final or best")
    bundle = Path(bundle).resolve()
    manifest = beat_engine.verify_run(bundle)
    identity = manifest["identity"]
    if identity.get("context") != context["identity"]:
        raise ValueError("Model source, input or backend provenance differs")
    if manifest["target_state"] != context["preprocessing"]:
        raise ValueError("Checkpoint preprocessing differs")
    model = beat_engine.load_checkpoint(bundle / f"{checkpoint}.pt", device=context["backend"]["device"])
    return model, manifest


def replay_run(bundle, output, *, prepared=DEFAULT_PREPARED, checkpoint="final",
               partition="train", verify=False, **options):
    from . import beat_engine
    output, bundle = Path(output).resolve(), Path(bundle).resolve()
    fresh(output)
    context = load_context(prepared, **options)
    guard_output(output, context, bundle)
    model, manifest = _load_fit(bundle, context, checkpoint)
    if partition not in ("train", "validation"):
        raise ValueError("Only train/validation prediction is in this development protocol")
    if manifest["qa_training_only"]:
        if partition != "train":
            raise ValueError("QA models cannot predict or select on held-out validation")
        desired = manifest["identity"]["train_ids"]
        full = context["partitions"]["train"]
        lookup = {rid: i for i, rid in enumerate(full.ids)}
        part = subset(full, [lookup[rid] for rid in desired])
    else:
        part = context["partitions"][partition]
    actual = beat_engine.predict(model, part, context["preprocessing"], device=context["backend"]["device"])
    epoch = manifest["epochs"] if checkpoint == "final" else manifest["best_epoch"]
    with np.load(bundle / "predictions.npz", allow_pickle=False) as saved:
        expected = saved[partition][epoch - 1]
    if not np.array_equal(actual, expected):
        raise ValueError("Saved-model predictions differ from the recorded epoch")
    with output_lock(output):
        fresh(output)
        output.mkdir(parents=True)
        with (output / "predictions.npy").open("xb") as handle:
            np.save(handle, actual, allow_pickle=False)
        with (output / "predictions.csv").open("x", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["ID", "SBP", "DBP"])
            writer.writerows((rid, float(row[0]), float(row[1])) for rid, row in zip(part.ids, actual))
        receipt = {"status": "passed" if verify else "complete", "kind": "att_fusion_bs3_prediction_replay",
            "created_utc": datetime.now(timezone.utc).isoformat(), "checkpoint": checkpoint,
            "epoch": epoch, "partition": partition, "rows": len(part.ids),
            "ids_sha256": hash_json(list(part.ids)), "prediction_replay_exact": True,
            "training_performed": False, "preprocessing_fitted": False,
            "model_manifest_sha256": hash_file(bundle / "manifest.json"),
            "identity": context["identity"],
            "files": {name: hash_file(output / name) for name in ("predictions.npy", "predictions.csv")}}
        atomic_json(output / "verification.json", receipt)
    return receipt


def main():
    from .beat_models import VARIANTS
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("smoke", "fit", "predict", "verify"):
        child = commands.add_parser(name)
        child.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED)
        child.add_argument("--output", type=Path, required=True)
        child.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        child.add_argument("--device", default="auto")
        for flag in ("beat-cache", "data-root", "parent-cache", "split-path"):
            child.add_argument("--" + flag, type=Path)
        if name in ("smoke", "fit"):
            child.add_argument("--variant", choices=VARIANTS, required=True)
            child.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
            child.add_argument("--resume", action="store_true")
            child.add_argument("--acceptance", type=Path, default=DEFAULT_ACCEPTANCE)
        else:
            child.add_argument("--bundle", type=Path, required=True)
            child.add_argument("--checkpoint", choices=("final", "best"), default="final")
            child.add_argument("--partition", choices=("train", "validation"), default="train")
    args = parser.parse_args()
    options = {key: getattr(args, key) for key in ("prepared", "device", "beat_cache", "data_root", "parent_cache", "split_path")}
    options["config_path"] = args.config
    if args.command in ("smoke", "fit"):
        result = fit_run(args.output, variant=args.variant, seed=args.seed,
            mode="smoke" if args.command == "smoke" else "development", resume=args.resume,
            acceptance=args.acceptance, **options)
    else:
        result = replay_run(args.bundle, args.output, checkpoint=args.checkpoint,
            partition=args.partition, verify=args.command == "verify", **options)
    print(f"BS3 {args.command} {result['status']}: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
