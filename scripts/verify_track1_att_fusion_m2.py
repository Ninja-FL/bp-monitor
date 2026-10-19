#!/usr/bin/env python3
"""Run full M2 acceptance without fitting models or changing parent artifacts.

The default outputs are new, independent preparation/verification stages. A
successful rerun requires fresh output paths. Relocation uses disposable hard
links on the same filesystem; neither those links nor their source data are
modified. No participant identities, target values, or waveforms are included
in the portable aggregate.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import gc
import importlib.metadata
import os
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_att_fusion import data, preparation
from bp_monitor_att_fusion.runtime import (
    DEFAULT_CONFIG, adapter_sources, atomic_json, configuration,
    hash_file, installed_packages, read_json,
)
from bp_monitor_hybrid import models as historical_models
from bp_monitor_hybrid.runtime import load_upstream


STUDY = ROOT / "results/track1/att_fusion/temporal_patch_v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _fresh(path):
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"Refusing to overwrite acceptance output: {path}")


def _preservation(before_path):
    before = read_json(before_path)
    changed = []
    for relative, digest in before["files"].items():
        path = Path(relative)
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file() or hash_file(path) != digest:
            changed.append(relative)
    require(not changed, f"Protected files differ: {changed[:5]}")
    # The before snapshot was made before adding repo/src to sys.path. Adding
    # it exposes the existing source-tree bp_monitor.egg-info without installing
    # anything. Compare the actual environment with the same search-path scope.
    environment_paths = [entry for entry in sys.path if Path(entry).resolve() != ROOT / "src"]
    current = {distribution.metadata["Name"]: distribution.version
               for distribution in importlib.metadata.distributions(path=environment_paths)}
    require(current == before["packages"], "Installed package inventory changed")
    return {
        "protected_file_count": len(before["files"]),
        "installed_distribution_count": len(before["packages"]),
        "all_file_hashes_unchanged": True,
        "all_installed_versions_unchanged": True,
        "before_manifest_sha256": hash_file(before_path),
        "source_tree_metadata_excluded_from_installed_comparison": sorted(set(installed_packages()) - set(current)),
    }


def _m1_stats(state, path):
    accepted = read_json(ROOT / "docs/methods/att_fusion/m1_input_audit_accepted.json")
    require(hash_file(path) == accepted["preprocessing_checks"]["fitted_stats_sha256"],
            "M1 preprocessing statistics evidence changed")
    previous = read_json(path)
    for key in ("tab", "acc"):
        current = state["stats"][key]
        require(current["columns"] == previous[key]["columns"], "M1 statistic column order differs")
        require(current["mean"] == previous[key]["mean"], "M1 training means differ")
        require(current["std_plus_epsilon"] == previous[key]["std"], "M1 training standard deviations differ")
    return {"exact": True, "m1_statistics_sha256": hash_file(path)}


def _upstream_parity(inputs, state, partitions):
    upstream = load_upstream(inputs.data_root)
    training, training_templates = inputs.partition("train")
    schemas = historical_models._schemas(upstream)
    historical_state = historical_models._fit_preprocessing(training, schemas)
    require(state["stats"] == historical_state["stats"], "Historical training statistics differ")
    require(state["bp_center"] == historical_state["bp_center"], "Training target means differ")
    require(state["bp_scale"] == historical_state["bp_scale"] == 12.0, "Target scale differs")
    del training_templates
    result = {}
    for name in ("train", "validation"):
        frame, templates = inputs.partition(name)
        expected = historical_models._prepare_arrays(upstream, frame, templates, historical_state)
        current = partitions[name]
        require(current.ids == tuple(frame["ID"]), f"{name} parity ID order differs")
        require(set(expected) == set(current.arrays), f"{name} prepared fields differ")
        for key in expected:
            require(torch.equal(expected[key], current.arrays[key]), f"{name}/{key} upstream parity differs")
        result[name] = {"rows": len(frame), "array_fields": sorted(expected),
                        "all_arrays_exact": True, "max_absolute_difference": 0.0}
        del frame, templates, expected
        gc.collect()
    return {"training_statistics_exact": True, "training_target_transform_exact": True,
            "partitions": result, "reference": "unchanged bp_monitor_hybrid.models preprocessing"}


def _hardlink_file(source, destination):
    require(Path(source).is_file(), f"Relocation source is not a file: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.link(source, destination)


def _relocate(paths, config_path, destination):
    parent = read_json(paths["parent_cache"] / "manifest.json")
    raw = destination / "raw"
    cache = destination / "cache" / paths["parent_cache"].name
    files = set(parent["identity"]["external_files"])
    files.update(entry["path"] for entry in parent["identity"]["inputs"])
    for relative in sorted(files):
        require(not Path(relative).is_absolute() and ".." not in Path(relative).parts,
                "Unsafe raw relocation path")
        _hardlink_file(paths["data_root"] / relative, raw / relative)
    cache_files = [path for path in paths["parent_cache"].rglob("*") if path.is_file()]
    for path in cache_files:
        _hardlink_file(path, cache / path.relative_to(paths["parent_cache"]))
    copied_config = destination / "config.yaml"
    copied_split = destination / "split.json"
    shutil.copyfile(config_path, copied_config)
    shutil.copyfile(paths["split_manifest"], copied_split)
    return {"config_path": copied_config, "data_root": raw, "cache_dir": cache, "split_path": copied_split}, {
        "raw_files_linked": len(files), "cache_files_linked": len(cache_files),
        "config_and_split_copied": True,
    }


def _no_fit():
    stack = ExitStack()
    for module in (data, preparation):
        stack.enter_context(patch.object(module, "fit_preprocessing",
                                         side_effect=AssertionError("Replay must not fit preprocessing")))
    return stack


def run(args):
    if args.resume_prepared:
        require((args.bundle / "manifest.json").is_file(), "Resume requires a completed prepared bundle")
    else:
        _fresh(args.bundle)
    for path in (args.verification, args.output):
        _fresh(path)
    require(not args.aggregate.exists(), "Portable acceptance aggregate already exists")
    require(len({path.resolve() for path in (args.bundle, args.verification, args.output)}) == 3,
            "Acceptance output directories must differ")
    config, paths = configuration(args.config)
    torch.set_num_threads(4)
    print("Verifying preserved sources, artifacts and environment...", flush=True)
    _preservation(args.preservation_before)
    args.output.mkdir(parents=True, exist_ok=True)
    print("Preparing full frozen training/validation inputs without neural fitting...", flush=True)
    if args.resume_prepared:
        with _no_fit():
            prepared_manifest = preparation.prepare(args.bundle, config_path=args.config, resume=True)
    else:
        prepared_manifest = preparation.prepare(args.bundle, config_path=args.config)
    print("Replaying saved preprocessing and public verification without refitting...", flush=True)
    with _no_fit():
        manifest, state, partitions, record = preparation.load_prepared(args.bundle, config_path=args.config)
        receipt = preparation.verify(args.bundle, args.verification, config_path=args.config)
        resumed = preparation.prepare(args.bundle, config_path=args.config, resume=True)
    require(manifest == prepared_manifest == resumed, "Completed-stage resume changed the prepared manifest")
    require(receipt["verification"] == record, "Independent replay receipt differs")
    print("Comparing every labelled array with unchanged upstream preprocessing...", flush=True)
    inputs = data.load_verified_inputs(config, data_root=paths["data_root"],
                                      cache_dir=paths["parent_cache"], split_path=paths["split_manifest"])
    parity = _upstream_parity(inputs, state, partitions)
    prior_stats = _m1_stats(state, args.m1_statistics)
    counts = inputs.counts
    del inputs, partitions
    gc.collect()
    print("Verifying complete raw/cache/config/split relocation with saved preprocessing...", flush=True)
    with tempfile.TemporaryDirectory(prefix=".m2_relocation_", dir=STUDY) as temporary:
        options, relocated_files = _relocate(paths, args.config, Path(temporary))
        with _no_fit():
            relocated_manifest, relocated_state, relocated_partitions, relocated_record = preparation.load_prepared(
                args.bundle, **options)
        require(relocated_manifest == manifest and relocated_state == state and relocated_record == record,
                "Relocated saved-model inputs differ")
        del relocated_partitions
        gc.collect()
    refused = {}
    for name, action in (
        ("prepare", lambda: preparation.prepare(args.bundle, config_path=args.config)),
        ("verify", lambda: preparation.verify(args.bundle, args.verification, config_path=args.config)),
    ):
        try:
            action()
        except ValueError:
            refused[name] = True
        else:
            raise ValueError(f"Completed {name} output was not protected")
    print("Checking final source, artifact and environment preservation...", flush=True)
    preservation = _preservation(args.preservation_before)
    summary = {
        "schema_version": 1, "milestone": "M2", "status": "passed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_performed": False, "model_selection_performed": False,
        "competition_test_prepared": False, "competition_test_use": "inventory_integrity_only",
        "counts": counts,
        "upstream_preprocessing_parity": parity,
        "m1_training_statistics_parity": prior_stats,
        "saved_preprocessing_replay": {"exact": True, "refitting_blocked_by_test": True,
                                        "completed_stage_resume_exact": True,
                                        "existing_prepared_bundle_reused": args.resume_prepared},
        "paired_inference_views": record["inference_views"],
        "training_input_availability": record["training_input_availability"],
        "training_epoch_dry_runs": record["training_epoch_dry_runs"],
        "identical_sampling_replay": record["identical_sampling_replay"],
        "relocation": {**relocated_files, "full_input_validation": True,
                       "prepared_arrays_and_provenance_exact": True, "temporary_links_removed": True},
        "completed_output_overwrite_refused": refused,
        "preservation": preservation,
        "provenance": {"acceptance_script_sha256": hash_file(Path(__file__)),
                       "adapter_sources": adapter_sources(),
                       "bundle_manifest_sha256": hash_file(args.bundle / "manifest.json"),
                       "verification_receipt_sha256": hash_file(args.verification / "verification.json"),
                       "preprocessing_state_sha256": state["state_sha256"],
                       "inputs": manifest["identity"]["inputs"],
                       "numerical_environment": manifest["identity"]["numerical_environment"]},
        "local_artifacts": {
            key: str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
            for key, path in {"prepared": args.bundle.resolve(), "verification": args.verification.resolve(),
                              "acceptance": args.output.resolve()}.items()},
        "limitations": ["No encoders, attention module or regression model were implemented or trained.",
                        "Validation arrays were checked for correctness; no prediction scores were calculated.",
                        "Signal availability follows upstream ecg_ok; zero acceleration is not a missingness classifier."]
    }
    atomic_json(args.output / "acceptance.json", summary)
    atomic_json(args.aggregate, summary)
    print(f"M2 acceptance passed: {args.output / 'acceptance.json'}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--bundle", type=Path, default=STUDY / "m2_20261015_prepared")
    parser.add_argument("--resume-prepared", action="store_true",
                        help="Verify and reuse an existing completed bundle; never refit or overwrite it")
    parser.add_argument("--verification", type=Path, default=STUDY / "m2_20261015_verify")
    parser.add_argument("--output", type=Path, default=STUDY / "m2_20261015_accepted")
    parser.add_argument("--aggregate", type=Path,
                        default=ROOT / "docs/methods/att_fusion/m2_data_adapter_acceptance.json")
    parser.add_argument("--preservation-before", type=Path,
                        default=STUDY / "m2_preservation_before_20261015.json")
    parser.add_argument("--m1-statistics", type=Path,
                        default=STUDY / "m1_20261012_accepted/training_preprocessing_stats.json")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
