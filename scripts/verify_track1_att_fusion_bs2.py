#!/usr/bin/env python3
"""Independently verify the frozen BS2 inputs without fitting a model.

This reads completed cache/preparation stages, checks every frozen labelled
recording, and writes fresh evidence. Numerical reference calculations below
are deliberately independent of the production beat adapter's helpers.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_att_fusion import data, sampling
from bp_monitor_att_fusion.runtime import atomic_json, hash_file, hash_json, read_json


STUDY = ROOT / "results/track1/att_fusion/beat_sequence_v1"
CONFIG = ROOT / "configs/methods/att_fusion/beat_sequence_v1.yaml"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def array_hash(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(json.dumps([list(value.shape), value.dtype.str]).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def extraction_array_hash(value):
    """Independently reconstruct the extractor's declared array-byte digest."""
    value = np.asarray(value)
    digest = hashlib.sha256()
    digest.update(f"{value.dtype.str}:{value.shape}:".encode())
    digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def check_guard_proof(proof, stored_arrays, metadata=None):
    require(proof.get("status") == "passed"
            and proof.get("policy") == "two_independent_official_loads_exact_replay_v1"
            and proof.get("pass_count") == proof.get("call_count") == 2,
            "Every production row requires exactly two guarded extractions")
    before = proof["raw_before_hashes"]
    require(set(before) == {"a", "b"} and bool(before["a"]) and before["a"] == before["b"],
            "Independently loaded raw signal hashes differ")
    require(proof["raw_digests"] == {name: hash_json(value) for name, value in before.items()},
            "Raw input aggregate digest differs")
    require(set(proof["raw_after_each_call_hashes"]) == {"a", "b"},
            "Raw signatures after both guarded calls are required")
    for after in (proof["raw_after_each_call_hashes"]["a"],
                  proof["raw_after_each_call_hashes"]["b"], proof["raw_after_hashes"]):
        require(after == before, "Raw inputs changed during a guarded extraction")
    for key in ("output_hashes", "evidence_hashes"):
        require(set(proof[key]) == {"a", "b"}
                and proof[key]["a"] == proof[key]["b"],
                "The two guarded output signatures differ")
    require(bool(proof["output_hashes"]["a"]), "Guarded output signatures are empty")
    if not proof["evidence_hashes"]["a"]:
        require(isinstance(proof["missing_reason"], str)
                and proof["missing_reason"].startswith("extraction_failure:"),
                "Only a retained extraction failure may lack unquantized evidence")
    for key, value in proof["evidence_hashes"]["a"].items():
        require(proof["output_hashes"]["a"].get("evidence__" + key) == value,
                "Unquantized evidence signature differs from guarded outputs")
    require(set(proof["stored_array_hashes"]) == set(stored_arrays),
            "Stored beat array proof inventory differs")
    for key, value in stored_arrays.items():
        digest = extraction_array_hash(value)
        require(digest == proof["stored_array_hashes"][key]
                and digest == proof["output_hashes"]["a"][key]
                and digest == proof["output_hashes"]["b"][key],
                "Stored beat arrays differ from both independently extracted outputs")
    require(proof["raw_arrays_exact_before"] is True and proof["raw_arrays_unchanged"] is True,
            "Raw guard assertions missing")
    require(proof["underlying_runtime_cause_resolved"] is False,
            "Operational guard must not claim an unestablished root-cause fix")
    if metadata is not None:
        require(metadata["evidence_hashes"] == proof["evidence_hashes"]["a"]
                and metadata["parent_scalar_differences"] == proof["parent_scalar_differences"]
                and metadata["failure_reason"] == proof["missing_reason"],
                "Cached metadata differs from guarded evidence")
        values = {"reference": np.asarray(metadata["reference_mode"]),
                  "failure_reason": np.asarray(metadata["failure_reason"] or ""),
                  "quality_fallback": np.asarray(metadata["fallback"])}
        for key, value in values.items():
            require(extraction_array_hash(value) == proof["output_hashes"]["a"].get(key),
                    "Cached reference/failure/fallback metadata differs from both guarded outputs")


def incident_review_checks(cache, fingerprint, expected_ids):
    """Verify retained rejected events and every explicit technical recovery."""
    cache = Path(cache)
    incident_dir, review_dir = cache / "incidents", cache / "incident_reviews"
    actual = {str(path.relative_to(cache)): hash_file(path)
              for path in sorted(incident_dir.glob("*")) if path.is_file()}
    require(all(path.is_file() and not path.is_symlink() for path in incident_dir.glob("*")),
            "Unexpected incident inventory")
    covered, review_count, event_ids = {}, 0, []
    for path in sorted(review_dir.glob("*")):
        require(path.is_file() and not path.is_symlink() and path.suffix == ".json",
                "Unexpected technical review artifact")
        receipt = read_json(path)
        require(receipt.get("status") == "reviewed_for_guarded_reexecution"
                and receipt.get("fingerprint") == fingerprint
                and receipt.get("underlying_cause_resolved") is False
                and bool(receipt.get("reason")) and bool(receipt.get("files")),
                "Invalid technical recovery receipt")
        for name, digest in receipt["files"].items():
            require(actual.get(name) == digest, "Technical recovery receipt checksum differs")
            covered[name] = digest
        review_count += 1
    require(covered == actual, "Some rejected extraction evidence lacks an explicit bound review")
    claimed, stage_counts = set(), {}
    preflight_rejections, post_extraction_rejections = 0, 0
    for path in sorted(incident_dir.glob("*.json")):
        receipt = read_json(path)
        evidence = path.with_suffix(".npz")
        require(receipt.get("accepted") is False and receipt.get("fingerprint") == fingerprint
                and receipt.get("record_id") in expected_ids,
                "Rejected incident identity or status differs")
        require(evidence.is_file() and hash_file(evidence) == receipt["original_call_evidence_sha256"],
                "Rejected incident array checksum differs")
        require(receipt["details"]["policy"] == "two_independent_official_loads_exact_replay_v1",
                "Rejected event does not belong to the guarded path")
        stage = receipt.get("stage", "guarded_extraction")
        require(stage in ("guarded_extraction", "post_serialization_proof_check"),
                "Unknown rejected extraction stage")
        if stage == "post_serialization_proof_check":
            require(receipt.get("evidence_kind") == "uncommitted_serialized_subject_shard"
                    and receipt.get("raw_call_traces_available") is False,
                    "Uncommitted shard must identify its incomplete original-call traces")
            with np.load(evidence, allow_pickle=False) as arrays:
                require("rows" in arrays.files, "Retained uncommitted shard lacks recording metadata")
                rows = [json.loads(str(value)) for value in arrays["rows"]]
            ids = [row["ID"] for row in rows]
            require(receipt["record_id"] in ids and len(ids) == len(set(ids))
                    and set(ids) <= set(expected_ids)
                    and all(row["subject_id"] == receipt.get("subject_id") for row in rows),
                    "Retained uncommitted shard recording or subject identity differs")
        else:
            calls = receipt["details"].get("call_count")
            require(type(calls) is int and calls in (0, 2),
                    "Rejected guarded event must report zero preflight or two extraction calls")
            preflight_rejections += int(calls == 0)
            post_extraction_rejections += int(calls == 2)
        stage_counts[stage] = stage_counts.get(stage, 0) + 1
        event_ids.append(receipt["record_id"])
        claimed.update((str(path.relative_to(cache)), str(evidence.relative_to(cache))))
    require(claimed == set(actual), "Rejected incident arrays and receipts are incomplete")
    return {"rejected_recording_events": len(event_ids),
            "distinct_recordings_with_rejected_events": len(set(event_ids)),
            "technical_review_receipts": review_count, "retained_incident_files": len(actual),
            "rejected_event_stages": stage_counts,
            "raw_preflight_rejections_zero_calls": preflight_rejections,
            "post_extraction_rejections_two_calls": post_extraction_rejections,
            "post_serialization_events_without_raw_call_traces": stage_counts.get(
                "post_serialization_proof_check", 0),
            "all_rejected_evidence_checksum_reviewed": True,
            "accepted_rows_still_require_two_fresh_matching_outputs": True}


def guarded_cache_checks(cache, expected_ids):
    """Read NPZ arrays directly; do not rely on production loader proof checks."""
    rows = []
    record_hashes = {}
    for shard in sorted((Path(cache) / "parts").glob("*.npz")):
        with np.load(shard, allow_pickle=False) as arrays:
            metadata = [json.loads(str(value)) for value in arrays["rows"]]
            offsets, candidate_offsets = arrays["offsets"], arrays["candidate_offsets"]
            for i, row in enumerate(metadata):
                region = slice(int(offsets[i]), int(offsets[i + 1]))
                candidate_region = slice(int(candidate_offsets[i]), int(candidate_offsets[i + 1]))
                stored = {key: arrays[key][region] for key in
                    ("windows", "centers", "source_order", "quality_scores", "quality_pass",
                     "effective_mask", "timestamps")}
                stored["candidate_centers"] = arrays["candidate_centers"][candidate_region]
                check_guard_proof(row["guard_proof"], stored, row)
                rows.append(row["ID"])
                record_hashes[row["ID"]] = hash_json(row["guard_proof"])
    require(len(rows) == len(set(rows)) == len(expected_ids) and set(rows) == set(expected_ids),
            "Guard proofs do not cover the full frozen recording inventory exactly once")
    incidents = incident_review_checks(cache, read_json(Path(cache) / "manifest.json")["fingerprint"], set(expected_ids))
    return {"status": "passed", "records": len(rows), "independent_extractions_per_record": 2,
            "raw_pre_and_post_signatures_exact": True,
            "unquantized_outputs_and_scalar_signatures_exact": True,
            "cached_arrays_match_both_passes": True,
            "proofs_sha256": hash_json(record_hashes), "incident_recovery": incidents,
            "underlying_runtime_cause_resolved": False}


def reference_pool(record):
    """Recompute BS1's mask and full-pool transform without adapter helpers."""
    wave = np.asarray(record.windows)
    centers = np.asarray(record.centers)
    scores = np.asarray(record.quality_scores)
    require(wave.dtype == np.float16 and wave.shape == (len(centers), 5, 120),
            "Beat storage shape or float16 dtype differs")
    require(centers.dtype == np.int64 and centers.ndim == 1,
            "Original centers must be int64")
    require(len(centers) == 0 or np.all(np.diff(centers) > 0),
            "Original centers must be strictly increasing")
    require(scores.dtype == np.float64 and scores.shape == centers.shape,
            "Quality scores must be float64 per beat")
    require(np.isfinite(wave).all(), "Stored beat windows must be finite")
    passed = np.isfinite(scores) & (scores > 0.7)
    fallback = bool(len(centers) and np.count_nonzero(passed) < 3)
    effective = np.ones(len(centers), dtype=bool) if fallback else passed
    require(np.array_equal(passed, record.quality_pass), "Quality threshold changed")
    require(np.array_equal(effective, record.effective_mask), "Quality fallback mask changed")
    require(fallback == record.fallback, "Quality fallback flag changed")
    require(bool(record.available) == bool(effective.any()), "Availability and effective pool differ")
    selected = wave[effective].astype(np.float32).astype(np.float64)
    if len(selected):
        transformed = selected.copy()
        transformed[:, 0] /= np.max(np.abs(selected[:, 0])) + 1e-6
        for channel in range(1, 5):
            values = selected[:, channel]
            transformed[:, channel] = (values - values.mean()) / (values.std(ddof=0) + 1e-6)
        transformed = transformed.astype(np.float32)
    else:
        transformed = np.empty((0, 5, 120), np.float32)
    return transformed, centers[effective], np.flatnonzero(effective)


def reference_indices(count, uniforms=None, maximum=32):
    if count <= maximum:
        return np.arange(count, dtype=np.int64)
    boundaries = np.arange(maximum + 1, dtype=np.int64) * count // maximum
    if uniforms is None:
        return (boundaries[:-1] + boundaries[1:] - 1) // 2
    uniforms = np.asarray(uniforms)
    require(uniforms.shape == (maximum,) and np.all((uniforms >= 0) & (uniforms < 1)),
            "Sampling requires exactly K uniforms in [0,1)")
    return boundaries[:-1] + np.floor(uniforms * np.diff(boundaries)).astype(np.int64)


def check_batch(partition, records, indices, batch, *, uniforms=None):
    """Check source IDs, all numerical samples, masks and physical times."""
    indices = list(map(int, indices))
    require(tuple(batch["ids"]) == tuple(partition.ids[i] for i in indices), "Batch IDs differ")
    require(tuple(batch["subjects"]) == tuple(partition.subjects[i] for i in indices),
            "Batch subject IDs differ")
    checked, missing, partial = 0, 0, 0
    for row, index in enumerate(indices):
        record = records[partition.ids[index]]
        normalized, centers, original_indices = reference_pool(record)
        selected = reference_indices(len(centers), None if uniforms is None else uniforms[row])
        size = len(selected)
        mask = np.arange(32) < size
        wanted = np.zeros((32, 5, 120), dtype=np.float32)
        wanted[:size] = normalized[selected]
        wanted_centers = np.full(32, -1, dtype=np.int64)
        wanted_centers[:size] = centers[selected]
        wanted_times = np.zeros(32, dtype=np.float64)
        wanted_times[:size] = centers[selected].astype(np.float64) / 500.0
        wanted_indices = np.full(32, -1, dtype=np.int64)
        wanted_indices[:size] = selected
        wanted_cache_indices = np.full(32, -1, dtype=np.int64)
        wanted_cache_indices[:size] = original_indices[selected]
        expected = {"beat_waveforms": wanted, "beat_centers": wanted_centers,
                    "beat_timestamps": wanted_times, "beat_valid_mask": mask,
                    "beat_pool_indices": wanted_indices, "beat_cache_indices": wanted_cache_indices}
        for key, value in expected.items():
            actual = batch[key][row].detach().cpu().numpy()
            require(actual.dtype == value.dtype and np.array_equal(actual, value),
                    f"Independent {key} replay differs")
        available = bool(len(centers))
        require(bool(batch["beat_availability"][row]) == available, "Beat availability differs")
        require(bool(batch["beat_dropout_keep"][row]) == bool(batch["dropout_keep"][row, 2]),
                "Beat branch must share paired context dropout")
        require(bool(batch["beat_present"][row]) == (available and bool(batch["dropout_keep"][row, 2])),
                "Effective beat presence differs")
        checked += 1
        missing += not available
        partial += 0 < size < 32
    return {"rows": checked, "unavailable": missing, "partial": partial,
            "full": checked - missing - partial}


def check_context_batch(actual, expected):
    for key, value in expected.items():
        require(key in actual, f"Existing context field missing: {key}")
        if isinstance(value, torch.Tensor):
            require(torch.equal(actual[key], value), f"Existing context changed: {key}")
        else:
            require(actual[key] == value, f"Existing context identity changed: {key}")


def _fresh(path):
    path = Path(path)
    require(not path.exists() or (path.is_dir() and not any(path.iterdir())),
            f"Refusing to overwrite verification output: {path}")


def preservation(before_path):
    before = read_json(before_path)
    changed = [relative for relative, digest in before["files"].items()
               if not (ROOT / relative).is_file() or hash_file(ROOT / relative) != digest]
    require(not changed, f"Protected files changed: {changed[:5]}")
    paths = [entry for entry in sys.path if Path(entry).resolve() != ROOT / "src"]
    current = {distribution.metadata["Name"]: distribution.version
               for distribution in importlib.metadata.distributions(path=paths)}
    require(current == before["packages"], "Installed package inventory changed")
    return {"protected_file_count": len(before["files"]),
            "installed_distribution_count": len(current),
            "all_file_hashes_unchanged": True, "all_installed_versions_unchanged": True,
            "before_manifest_sha256": hash_file(before_path)}


def no_fit():
    from bp_monitor_att_fusion import beat_preparation
    stack = ExitStack()
    for module in (data, beat_preparation):
        if hasattr(module, "fit_preprocessing"):
            stack.enter_context(patch.object(module, "fit_preprocessing",
                side_effect=AssertionError("Saved BS2 input replay must not fit preprocessing")))
    return stack


def partition_checks(partition, records):
    from bp_monitor_att_fusion import beat_data
    result = {"recordings": len(partition.ids), "subjects": len(set(partition.subjects)),
              "ids_sha256": hash_json(list(partition.ids)), "inference_views": 5}
    pool_digest = hashlib.sha256()
    for index, rid in enumerate(partition.ids):
        normalized, centers, cache_indices = reference_pool(records[rid])
        expected = {"waveforms": normalized, "centers": centers,
                    "timestamps": centers.astype(np.float64) / 500., "cache_indices": cache_indices}
        for field, value in expected.items():
            require(np.array_equal(getattr(partition, field)[index], value),
                    f"Full prepared pool differs from independent {field} calculation")
            pool_digest.update(field.encode())
            pool_digest.update(array_hash(value).encode())
    result["all_full_pools_sha256"] = pool_digest.hexdigest()
    digest = hashlib.sha256()
    availability = None
    for view in range(5):
        counts = {"rows": 0, "unavailable": 0, "partial": 0, "full": 0}
        for start in range(0, len(partition.ids), 128):
            indices = list(range(start, min(start + 128, len(partition.ids))))
            batch = beat_data.sample_beat_batch(partition, indices, training=False, view=view)
            checked = check_batch(partition, records, indices, batch)
            expected = sampling.sample_batch(partition.context, indices, training=False, view=view)
            check_context_batch(batch, expected)
            for key in counts:
                counts[key] += checked[key]
            for key in sorted(batch):
                if isinstance(batch[key], torch.Tensor):
                    digest.update(key.encode())
                    digest.update(array_hash(batch[key]).encode())
        if availability is None:
            availability = counts
        require(counts == availability, "Beat selection differs between context views")
    result["coverage"] = availability
    result["all_five_view_batches_sha256"] = digest.hexdigest()
    result["independent_normalization_selection_timestamp_mask_checks"] = True
    result["unchanged_M2_context_batches"] = True
    return result


def training_checks(partition, records):
    from bp_monitor_att_fusion import beat_data
    results = []
    for seed in (0, 1, 2):
        generator = sampling.make_data_generator(seed)
        beat_generator = beat_data.make_beat_generator(seed)
        reference_context = sampling.make_data_generator(seed)
        reference_beats = torch.Generator().manual_seed(40000 + seed)
        order = torch.randperm(len(partition.ids), generator=reference_context)
        rows, batches, last = [], 0, 0
        digest = hashlib.sha256()
        for batch in beat_data.epoch_beat_batches(partition, context_generator=generator,
                                                  beat_generator=beat_generator):
            indices = order[batches * 64:(batches + 1) * 64]
            expected = sampling.sample_batch(partition.context, indices, training=True,
                                             generator=reference_context)
            check_context_batch(batch, expected)
            uniforms = torch.rand((len(indices), 32), dtype=torch.float64, generator=reference_beats).numpy()
            check_batch(partition, records, indices.tolist(), batch, uniforms=uniforms)
            rows.extend(batch["ids"])
            for key in sorted(batch):
                if isinstance(batch[key], torch.Tensor):
                    digest.update(key.encode())
                    digest.update(array_hash(batch[key]).encode())
            batches += 1
            last = len(batch["ids"])
        require(len(rows) == len(partition.ids) and len(set(rows)) == len(rows)
                and set(rows) == set(partition.ids), "Training epoch omitted or duplicated recordings")
        require(torch.equal(generator.get_state(), reference_context.get_state()),
                "Beat sampling changed existing context RNG consumption")
        require(torch.equal(beat_generator.get_state(), reference_beats.get_state()),
                "Beat RNG did not consume exactly K float64 draws per recording")
        results.append({"seed": seed, "rows": len(rows), "batches": batches, "last_batch": last,
                        "augmented_epoch_sha256": digest.hexdigest(),
                        "context_rng_sha256": array_hash(generator.get_state()),
                        "beat_rng_sha256": array_hash(beat_generator.get_state())})
    return results


def _link_tree(source, destination):
    source, destination = Path(source), Path(destination)
    for file in source.rglob("*"):
        if file.is_file():
            target = destination / file.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(file, target)


def _assert_rejected(action, message):
    try:
        action()
    except (ValueError, AssertionError):
        return True
    raise ValueError(message)


def run(args):
    from bp_monitor_att_fusion import beat_cache, beat_preparation, beat_runtime
    _fresh(args.output)
    if args.aggregate is not None:
        require(not args.aggregate.exists(), "Portable BS2 acceptance already exists")
    require(args.output.resolve() not in (args.cache.resolve(), args.bundle.resolve()),
            "Verification must use a separate output directory")
    config, paths = beat_runtime.configuration(args.config, data_root=args.data_root,
        parent_cache=args.parent_cache, split_path=args.split)
    beat_runtime.separate_output(args.output, [args.cache, args.bundle, args.config, *paths.values()])
    if args.aggregate is not None:
        beat_runtime.separate_output(args.aggregate, [args.cache, args.bundle, args.config, *paths.values()])
    diagnostic_only = bool(getattr(args, "diagnostic_only", False))
    gate = beat_runtime.extraction_acceptance(require_pass=not diagnostic_only)
    before = preservation(args.preservation_before)
    options = {"config_path": args.config, "data_root": args.data_root,
               "parent_cache": args.parent_cache, "split_path": args.split,
               "diagnostic_only": diagnostic_only}
    torch.set_num_threads(4)
    print("Verifying completed beat cache and replaying saved preprocessing...", flush=True)
    cache_manifest, records = beat_cache.load_beat_cache(args.cache, **options)
    with no_fit():
        manifest, state, partitions, record = beat_preparation.load_prepared(
            args.bundle, beat_cache=args.cache, **options)
    frozen = read_json(paths["split_manifest"])
    expected_ids = frozen["train_ids"] + frozen["validation_ids"]
    require(set(records) == set(expected_ids) and len(records) == len(expected_ids),
            "Cache must cover exactly all frozen labelled recordings, without test rows")
    guard_checks = (None if diagnostic_only else guarded_cache_checks(args.cache, expected_ids))
    for name, part in partitions.items():
        require(name in ("train", "validation") and tuple(frozen[name + "_ids"]) == part.ids,
                "Prepared partition recording membership or order changed")
        require(set(frozen[name + "_subjects"]) == set(part.subjects),
                "Prepared partition subject membership changed")
    require(set(partitions) == {"train", "validation"}, "Unexpected prepared partitions")
    require(not set(partitions["train"].subjects) & set(partitions["validation"].subjects),
            "Subjects overlap between partitions")
    print("Independently checking every record and all five context views...", flush=True)
    partition_records = {name: partition_checks(part, records) for name, part in partitions.items()}
    print("Checking all three training data streams against independently drawn uniforms...", flush=True)
    training_records = training_checks(partitions["train"], records)
    require(all(item["rows"] == 2896 and item["batches"] == 46 and item["last_batch"] == 16
                for item in training_records), "Full frozen training epoch size changed")
    # The context state is fitted by the historical code, exclusively on frozen
    # training IDs. Recompute its arithmetic here, without invoking fitting.
    parent_config, _ = __import__("bp_monitor_att_fusion.runtime", fromlist=["configuration"]).configuration(
        ROOT / config["parent_config"], data_root=paths["data_root"],
        cache_dir=paths["parent_cache"], split_path=paths["split_manifest"])
    inputs = data.load_verified_inputs(parent_config, data_root=paths["data_root"],
        cache_dir=paths["parent_cache"], split_path=paths["split_manifest"])
    context_state = state.get("context", state)
    training_frame, _ = inputs.partition("train")
    for key in ("tab", "acc"):
        columns = context_state["stats"][key]["columns"]
        values = training_frame[columns].astype(float)
        expected_mean = [None if np.isnan(x) else float(x) for x in values.mean()]
        expected_std = [None if np.isnan(x) else float(x) for x in values.std() + 1e-6]
        require(expected_mean == context_state["stats"][key]["mean"] and
                expected_std == context_state["stats"][key]["std_plus_epsilon"],
                "Context statistics were not fitted on frozen training rows only")
    center = training_frame[["sbp", "dbp"]].mean().to_numpy(dtype=np.float32).astype(float).tolist()
    require(center == context_state["bp_center"] and context_state["bp_scale"] == 12.0,
            "Training-only target center or common scale changed")
    for name, part in partitions.items():
        expected = data.transform_partition(inputs, name, context_state)
        require(expected.ids == part.ids and expected.subjects == part.subjects,
                "Original M2 context identity differs")
        for key in expected.arrays:
            require(torch.equal(expected.arrays[key], part.context.arrays[key]),
                    f"Original M2 prepared arrays changed: {name}/{key}")
    del inputs, training_frame, expected, partitions, records
    import gc
    gc.collect()
    print("Verifying resume, relocation and corrupt/incompatible input rejection...", flush=True)
    with no_fit():
        resumed = beat_preparation.prepare(args.bundle, beat_cache=args.cache, resume=True, **options)
    require(manifest == resumed, "Completed preparation resume changed its manifest")
    refused = {"completed_preparation": _assert_rejected(
        lambda: beat_preparation.prepare(args.bundle, beat_cache=args.cache, **options),
        "Completed preparation could be overwritten"),
        "completed_cache": _assert_rejected(lambda: beat_cache.extract_cache(args.cache, **options),
        "Completed cache could be overwritten")}
    if diagnostic_only:
        production_options = {key: value for key, value in options.items() if key != "diagnostic_only"}
        with no_fit():
            refused["diagnostic_bundle_rejected_by_default"] = _assert_rejected(
                lambda: beat_preparation.load_prepared(args.bundle, beat_cache=args.cache,
                                                        **production_options),
                "Diagnostic bundle was accepted without explicit diagnostic mode")
            refused["diagnostic_cache_rejected_by_default"] = _assert_rejected(
                lambda: beat_cache.load_beat_cache(args.cache, **production_options),
                "Diagnostic cache was accepted without explicit diagnostic mode")
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".bs2_verification_", dir=args.output) as temporary:
        temporary = Path(temporary)
        relocated_raw = temporary / "raw"
        parent = read_json(paths["parent_cache"] / "manifest.json")
        raw_files = set(parent["identity"]["external_files"])
        raw_files.update(item["path"] for item in parent["identity"]["inputs"])
        for relative in sorted(raw_files):
            require(not Path(relative).is_absolute() and ".." not in Path(relative).parts,
                    "Unsafe raw source path")
            target = relocated_raw / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(paths["data_root"] / relative, target)
        relocated_parent = temporary / "parent" / paths["parent_cache"].name
        relocated_cache = temporary / "beats"
        _link_tree(paths["parent_cache"], relocated_parent)
        _link_tree(args.cache, relocated_cache)
        copied_config, copied_split = temporary / "config.yaml", temporary / "split.json"
        shutil.copyfile(args.config, copied_config)
        shutil.copyfile(paths["split_manifest"], copied_split)
        moved_options = {"config_path": copied_config, "data_root": relocated_raw,
                         "parent_cache": relocated_parent, "split_path": copied_split,
                         "diagnostic_only": diagnostic_only}
        with no_fit():
            moved_manifest, moved_state, moved_parts, moved_record = beat_preparation.load_prepared(
                args.bundle, beat_cache=relocated_cache, **moved_options)
        require(moved_manifest == manifest and moved_state == state and moved_record == record,
                "Relocation changed saved preprocessing or replay identity")
        del moved_parts
        gc.collect()
        corrupt = temporary / "bad_bundle"
        shutil.copytree(args.bundle, corrupt)
        artifact = corrupt / "preprocessing.json"
        artifact.write_bytes(artifact.read_bytes() + b"\n")
        with no_fit():
            refused["corrupt_preprocessing"] = _assert_rejected(
                lambda: beat_preparation.load_prepared(corrupt, beat_cache=args.cache, **options),
                "Corrupt saved preprocessing was accepted")
        copied_config.write_text(copied_config.read_text() + "\n# incompatible bytes\n")
        with no_fit():
            refused["incompatible_config"] = _assert_rejected(
                lambda: beat_preparation.load_prepared(args.bundle, beat_cache=relocated_cache, **moved_options),
                "Incompatible config was accepted")
    after = preservation(args.preservation_before)
    require(before == after, "Preservation verification changed during acceptance")
    production_accepted = not diagnostic_only and gate["record"]["status"] == "passed"
    summary = {"schema_version": 1, "milestone": "BS2",
        "status": "passed" if production_accepted else "input_checks_passed_acceptance_open",
        "diagnostic_only": diagnostic_only, "production_accepted": production_accepted,
        "milestone_complete": production_accepted,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_performed": False, "selection_performed": False, "test_prepared": False,
        "partition_checks": partition_records, "training_epoch_dry_runs": training_records,
        "source_IDs_subjects_and_partitions_exact": True,
        "context_and_target_statistics_training_only": True,
        "context_arrays_match_unchanged_M2": True,
        "saved_preprocessing_replay_without_refitting": True,
        "completed_stage_resume_exact": True,
        "independent_guard_proof_checks": guard_checks,
        "relocation": {"raw_files_linked": len(raw_files), "full_input_identity_verified": True,
                       "saved_state_and_replay_exact": True, "temporary_links_removed": True},
        "rejection_checks": refused, "preservation": after,
        "extraction_acceptance": gate,
        "provenance": {"verification_script_sha256": hash_file(Path(__file__)),
                       "cache_manifest_sha256": hash_file(args.cache / "manifest.json"),
                       "bundle_manifest_sha256": hash_file(args.bundle / "manifest.json"),
                       "configuration_sha256": hash_file(args.config),
                       "split_manifest_sha256": hash_file(paths["split_manifest"]),
                       "bs2_sources": beat_runtime.sources()},
        "limitations": ["No model implementation, training, validation score or test prediction is included.",
                        "Validation waveform checks enforce the already frozen BS1 rules, not design choices.",
                        "Accepted data satisfy the two-pass extraction guard; the unguarded extractor's intermittent numerical cause remains unresolved."]}
    atomic_json(args.output / "acceptance.json", summary)
    if args.aggregate is not None:
        atomic_json(args.aggregate, summary)
    print(f"BS2 independent verification {summary['status']}: {args.output / 'acceptance.json'}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aggregate", type=Path)
    parser.add_argument("--preservation-before", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--parent-cache", type=Path)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--diagnostic-only", action="store_true",
                        help="Verify a quarantined diagnostic bundle; never grant production acceptance")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
