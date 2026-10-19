"""Prepare and verify the M2 data bundle without implementing or fitting models."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from bp_monitor_hybrid.runtime import source_manifest as parent_sources
from .data import fit_preprocessing, load_verified_inputs, transform_partition
from .sampling import epoch_batches, make_data_generator, sample_batch
from .runtime import (DEFAULT_CONFIG, CONFIG_SHA256, PROTOCOL_SHA256, adapter_sources,
                      atomic_json, checked_environment, configuration, hash_file,
                      hash_json, installed_packages, output_lock, read_json,
                      verify_artifact_files)


BUNDLE_KIND = "att_fusion_m2_prepared_inputs"
BUNDLE_FILES = {"config.json", "locations.json", "preprocessing.json", "split.json",
                "verification.json", "environment.json"}


def _tensor_hash(value):
    value = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(json.dumps([list(value.shape), str(value.dtype)]).encode())
    digest.update(memoryview(value.numpy()).cast("B"))
    return digest.hexdigest()


def _identity(inputs, env):
    return {"kind": BUNDLE_KIND, "schema_version": 1, "inputs": inputs.identity,
            "config_sha256": CONFIG_SHA256, "protocol_sha256": PROTOCOL_SHA256,
            "adapter_sources": adapter_sources(), "parent_sources": parent_sources(),
            "numerical_environment": {key: env[key] for key in ("python", "packages")}}


def _context(config_path, *, data_root=None, cache_dir=None, split_path=None):
    config, paths = configuration(config_path, data_root=data_root, cache_dir=cache_dir, split_path=split_path)
    env = checked_environment()
    inputs = load_verified_inputs(config, data_root=paths["data_root"],
                                  cache_dir=paths["parent_cache"], split_path=paths["split_manifest"])
    return config, paths, env, inputs, _identity(inputs, env)


def _array_record(partition):
    return {"rows": len(partition.ids), "subjects": len(set(partition.subjects)),
            "ids_sha256": hash_json(list(partition.ids)),
            "arrays": {key: {"shape": list(value.shape), "dtype": str(value.dtype),
                              "sha256": _tensor_hash(value)} for key, value in partition.arrays.items()}}


def _check_inference_views(partition):
    """Check every labelled row and all views without scores or quality selection."""
    for view in range(5):
        for start in range(0, len(partition.ids), 512):
            indices = torch.arange(start, min(start + 512, len(partition.ids)))
            batch = sample_batch(partition, indices, training=False, view=view)
            pair = torch.cat([batch["ecg_r"], batch["ppg_r"]], dim=1)
            if not torch.equal(pair, partition.arrays["ecg"][indices, view]):
                raise ValueError("Inference pairing, time or view identity differs")
            if not torch.equal(batch["ppg_morph"], partition.arrays["ppg"][indices, view]):
                raise ValueError("PPG inference view differs")
            if not torch.equal(batch["acc"], partition.arrays["acc"][indices, view]):
                raise ValueError("ACC inference view differs")
            if not torch.equal(batch["present"], batch["availability"]) or not batch["dropout_keep"].all():
                raise ValueError("Inference introduced modality dropout")
            if tuple(batch["ids"]) != tuple(partition.ids[i] for i in indices.tolist()):
                raise ValueError("Batch recording identity differs")
    return {"fixed_views_checked": 5, "rows_per_view": len(partition.ids), "exact_pair_reassembly": True}


def _sampling_record(training, seed):
    generator = make_data_generator(seed)
    digest = hashlib.sha256()
    rows, batches, last_batch = [], 0, 0
    for batch in epoch_batches(training, generator=generator):
        rows.extend(batch["ids"])
        batches += 1
        last_batch = len(batch["ids"])
        if not torch.equal(batch["present"][:, 2], batch["present"][:, 3]):
            raise ValueError("Paired stream availability differs")
        digest.update(hash_json(list(batch["ids"])).encode())
        for key in ("tab", "ppg_morph", "ecg_r", "ppg_r", "acc", "acc_sc", "y",
                    "view_indices", "availability", "dropout_keep", "present"):
            digest.update(key.encode())
            digest.update(_tensor_hash(batch[key]).encode())
    if len(rows) != len(training.ids) or set(rows) != set(training.ids):
        raise ValueError("Epoch omitted or duplicated training rows")
    return {"seed": seed, "rows": len(rows), "batches": batches, "last_batch": last_batch,
            "augmented_epoch_sha256": digest.hexdigest(), "generator_state_sha256": _tensor_hash(generator.get_state())}


def _verification(inputs, state, *, sampling):
    partitions = {name: transform_partition(inputs, name, state) for name in ("train", "validation")}
    train = partitions["train"]
    usable = train.arrays["ecg_ok"][:, 0].bool()
    zero_pair = (train.arrays["ecg"] == 0).flatten(1).all(1)
    if not torch.equal(zero_pair, ~usable):
        raise ValueError("Actual unavailable-pair zero templates differ from M1 contract")
    zero_acc = (train.arrays["acc"] == 0).flatten(1).all(1)
    record = {"status": "passed", "training_performed": False, "test_prepared": False,
              "partitions": {name: _array_record(part) for name, part in partitions.items()},
              "inference_views": {name: _check_inference_views(part) for name, part in partitions.items()},
              "training_input_availability": {"unavailable_pair": int((~usable).sum()),
                  "zero_acc_with_usable_r": int((zero_acc & usable).sum())}}
    if sampling:
        # Independent replay checks the exact batches future matched models will receive.
        records = [_sampling_record(train, seed) for seed in (0, 1, 2)]
        replay = [_sampling_record(train, seed) for seed in (0, 1, 2)]
        if records != replay:
            raise ValueError("Seeded augmentation replay differs")
        record["training_epoch_dry_runs"] = records
        record["identical_sampling_replay"] = True
    return record, partitions


def _read_bundle(directory, expected_identity):
    directory = Path(directory).resolve()
    if not (directory / "manifest.json").is_file():
        raise ValueError("Incomplete preparation stage; use a fresh output directory")
    manifest = read_json(directory / "manifest.json")
    if set(manifest) != {"schema_version", "kind", "status", "identity", "created_utc", "files", "manifest_sha256"}:
        raise ValueError("Invalid prepared-bundle manifest")
    payload = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if manifest["manifest_sha256"] != hash_json(payload):
        raise ValueError("Prepared-bundle manifest checksum mismatch")
    if (manifest["schema_version"] != 1 or manifest["kind"] != BUNDLE_KIND or manifest["status"] != "complete"
            or manifest["identity"] != expected_identity or set(manifest["files"]) != BUNDLE_FILES):
        raise ValueError("Incomplete or incompatible prepared-bundle provenance")
    verify_artifact_files(directory, manifest["files"])
    return manifest, read_json(directory / "preprocessing.json")


def _check_output_location(output, paths):
    for supplied in paths.values():
        path = Path(supplied).resolve()
        if (output == path or path.is_relative_to(output)
                or (path.is_dir() and output.is_relative_to(path))):
            raise ValueError("Output must be separate from immutable input directories and files")


def prepare(output, *, config_path=DEFAULT_CONFIG, data_root=None, cache_dir=None,
            split_path=None, resume=False):
    """Save a small preprocessing/provenance bundle; do not duplicate waveform cache."""
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()) and not resume:
        raise ValueError("Preparation output exists; choose a fresh directory or verify/resume")
    config, paths, env, inputs, identity = _context(config_path, data_root=data_root,
                                                  cache_dir=cache_dir, split_path=split_path)
    _check_output_location(output, paths)
    with output_lock(output):
        if output.exists() and any(output.iterdir()):
            if not resume:
                raise ValueError("Preparation output exists")
            manifest, state = _read_bundle(output, identity)
            record, _ = _verification(inputs, state, sampling=True)
            if record != read_json(output / "verification.json"):
                raise ValueError("Prepared inputs differ on completed-stage replay")
            return manifest
        output.mkdir(parents=True, exist_ok=True)
        state = fit_preprocessing(inputs)
        atomic_json(output / "preprocessing.json", state)
        # Reload persisted numbers before verifying, including all-null feature statistics.
        reloaded = read_json(output / "preprocessing.json")
        record, _ = _verification(inputs, reloaded, sampling=True)
        frozen = read_json(paths["split_manifest"])
        atomic_json(output / "split.json", {"parent_split_sha256": identity["inputs"]["split_manifest_sha256"],
                    "parent_cache_fingerprint": identity["inputs"]["parent_cache_fingerprint"],
                    "assignments": {key: frozen[key] for key in
                        ("train_ids", "train_subjects", "validation_ids", "validation_subjects")}})
        atomic_json(output / "config.json", config)
        atomic_json(output / "locations.json", {key: str(value) for key, value in paths.items()})
        atomic_json(output / "environment.json", {**env, "installed_distributions": installed_packages()})
        atomic_json(output / "verification.json", record)
        manifest = {"schema_version": 1, "kind": BUNDLE_KIND, "status": "complete", "identity": identity,
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "files": {name: hash_file(output / name) for name in sorted(BUNDLE_FILES)}}
        manifest["manifest_sha256"] = hash_json(manifest)
        atomic_json(output / "manifest.json", manifest)
        return manifest


def load_prepared(bundle, *, config_path=DEFAULT_CONFIG, data_root=None, cache_dir=None,
                  split_path=None):
    """Read and verify saved state; no preprocessing or model fitting occurs."""
    _, _, _, inputs, identity = _context(config_path, data_root=data_root,
                                        cache_dir=cache_dir, split_path=split_path)
    manifest, state = _read_bundle(bundle, identity)
    record, partitions = _verification(inputs, state, sampling=True)
    if record != read_json(Path(bundle) / "verification.json"):
        raise ValueError("Saved preprocessing replay differs")
    return manifest, state, partitions, record


def verify(bundle, output, **options):
    """Write a replay receipt in a fresh directory, leaving the bundle intact."""
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Verification output already exists")
    bundle = Path(bundle).resolve()
    if output == bundle or output.is_relative_to(bundle):
        raise ValueError("Verification output must be separate from the saved bundle")
    _, paths = configuration(options.get("config_path", DEFAULT_CONFIG),
                             data_root=options.get("data_root"), cache_dir=options.get("cache_dir"),
                             split_path=options.get("split_path"))
    _check_output_location(output, paths)
    manifest, state, _, record = load_prepared(bundle, **options)
    with output_lock(output):
        if output.exists() and any(output.iterdir()):
            raise ValueError("Verification output already exists")
        output.mkdir(parents=True, exist_ok=True)
        receipt = {"status": "passed", "bundle_manifest_sha256": hash_file(bundle / "manifest.json"),
                   "identity": manifest["identity"], "preprocessing_state_sha256": state["state_sha256"],
                   "replay_exact": True, "training_performed": False, "verification": record}
        atomic_json(output / "verification.json", receipt)
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "verify"):
        p = sub.add_parser(command)
        p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        p.add_argument("--data-root", type=Path)
        p.add_argument("--cache", type=Path)
        p.add_argument("--split", type=Path)
        p.add_argument("--output", type=Path, required=True)
        if command == "prepare":
            p.add_argument("--resume", action="store_true", help="Verify a completed matching stage without refitting")
        else:
            p.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    options = {"config_path": args.config, "data_root": args.data_root,
               "cache_dir": args.cache, "split_path": args.split}
    if args.command == "prepare":
        result = prepare(args.output, resume=args.resume, **options)
    else:
        result = verify(args.bundle, args.output, **options)
    print(json.dumps({"command": args.command, "status": result["status"],
                      "output": str(args.output.resolve()), "neural_training": False}, indent=2))


if __name__ == "__main__":
    main()
