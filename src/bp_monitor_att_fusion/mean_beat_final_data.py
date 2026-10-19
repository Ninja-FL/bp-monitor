"""Isolated all-labelled refit inputs and guarded competition-test beat cache.

Historical BS1--BS4 modules remain immutable. Test inputs have no target tensor;
the old preparation function uses ``validation`` only as an internal alias.
The persisted role, public partition name and public mapping key are ``test``.
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
from datetime import datetime, timezone
import json
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from bp_monitor_hybrid.extraction import _check_input, _validate_rows
from bp_monitor_hybrid.runtime import load_upstream, plain
from .beat_cache import (_atomic_npz, _context, _review_incidents, load_beat_cache)
from .beat_data import BeatRecord, PreparedBeatPartition, prepare_beat_partition, validate_record
from .beat_preparation import _partition_record
from .beat_runtime import (DEFAULT_CONFIG, atomic_json, hash_file, hash_json, identity_base,
                           output_lock, read_json, seal_manifest, separate_output, verified_manifest)
from .data import (PreparedPartition, TARGETS, _check_frame_and_templates, _schemas,
                   _transform_arrays, _validate_state, fit_preprocessing)
from .runtime import ROOT

KIND = "att_fusion_mean_beat_final_prepared_v1"
TEST_KIND = "att_fusion_mean_beat_guarded_test_cache_v1"
LABELLED_MANIFEST_SHA256 = "ca2193d535eb053581ba75eb15b97da2da7f0ed0f1c75b48a16fe38794aa2bd1"
EXPECTED_COUNTS = {"train": (3620, 900), "test": (401, 100)}
STORED = {"windows": "waveforms", "centers": "r_samples", "source_order": "source_order",
          "candidate_centers": "candidate_r_samples", "quality_scores": "quality_scores",
          "quality_pass": "quality_mask", "effective_mask": "effective_mask", "timestamps": "timestamps"}


def _sources():
    base = identity_base()
    base["final_data_sources"] = {str(Path(__file__).relative_to(ROOT)): hash_file(__file__)}
    return base


def _strict_manifest(directory, kind):
    directory = Path(directory)
    if directory.is_symlink() or any(path.is_symlink() for path in directory.rglob("*")):
        raise ValueError("Linked prepared artifacts are not accepted")
    return verified_manifest(directory, kind=kind)


def _part_name(entry):
    return f"test_{entry['subject_id']}.npz"


def _marker(entry, fingerprint, path):
    return {"fingerprint": fingerprint, "input_sha256": entry["sha256"],
            "record_ids": entry["record_ids"], "sha256": hash_file(path)}


def _read_test_part(path, entry):
    """Validate test schema and every two-load proof without inventing targets."""
    from .beat_extraction import array_digest
    from .beat_guard import validate_guard_proof
    records, rows = {}, []
    with np.load(path, allow_pickle=False) as values:
        required = {"rows", "offsets", "candidate_offsets", *STORED}
        if set(values.files) != required:
            raise ValueError("Unexpected test beat shard fields")
        rows = [json.loads(str(value)) for value in values["rows"]]
        if [row["ID"] for row in rows] != entry["record_ids"]:
            raise ValueError("Test shard recording identities/order differ")
        offsets, candidates = values["offsets"], values["candidate_offsets"]
        for offsets_value, size in ((offsets, len(values["windows"])), (candidates, len(values["candidate_centers"]))):
            if (offsets_value.dtype != np.int64 or offsets_value.shape != (len(rows) + 1,)
                    or offsets_value[0] != 0 or offsets_value[-1] != size or (np.diff(offsets_value) < 0).any()):
                raise ValueError("Invalid test ragged offsets")
        n = int(offsets[-1])
        dtypes = {"centers": np.int64, "source_order": np.int64, "quality_scores": np.float64,
                  "quality_pass": np.bool_, "effective_mask": np.bool_, "timestamps": np.float64}
        if any(values[key].shape != (n,) or values[key].dtype != dtype for key, dtype in dtypes.items()):
            raise ValueError("Invalid test beat metadata shape/dtype")
        if values["candidate_centers"].dtype != np.int64 or values["candidate_centers"].ndim != 1:
            raise ValueError("Invalid candidate centers")
        if not np.array_equal(values["timestamps"], values["centers"].astype(np.float64) / 500.):
            raise ValueError("Test timestamps lost original source resolution")
        for index, row in enumerate(rows):
            if (row["subject_id"] != entry["subject_id"] or row["partition"] != "test"
                    or any(key in row for key in ("sbp", "dbp", "y", "targets"))):
                raise ValueError("Test shard has invalid identity or targets")
            sl = slice(int(offsets[index]), int(offsets[index + 1]))
            candidate = values["candidate_centers"][candidates[index]:candidates[index + 1]]
            order = values["source_order"][sl]
            if ((np.diff(candidate) <= 0).any() or (order < 0).any() or (order >= len(candidate)).any()
                    or not np.array_equal(candidate[order], values["centers"][sl])):
                raise ValueError("Test R-center ordering differs")
            record = BeatRecord(row["ID"], row["subject_id"], values["windows"][sl].copy(),
                values["centers"][sl].copy(), values["quality_scores"][sl].copy(), values["quality_pass"][sl].copy(),
                values["effective_mask"][sl].copy(), row["available"], row["reference_mode"], row["fallback"], row["failure_reason"])
            validate_record(record)
            stored = {key: values[key][sl] for key in STORED if key != "candidate_centers"}
            stored["candidate_centers"] = candidate
            proof = row["guard_proof"]
            validate_guard_proof(proof, stored, evidence=row["evidence_hashes"])
            if (proof["missing_reason"] != record.failure_reason
                    or proof["parent_scalar_differences"] != row["parent_scalar_differences"]
                    or proof["output_hashes"]["a"]["reference"] != array_digest(np.asarray(record.reference_mode))
                    or proof["output_hashes"]["a"]["failure_reason"] != array_digest(np.asarray(record.failure_reason or ""))
                    or proof["output_hashes"]["a"]["quality_fallback"] != array_digest(np.asarray(record.fallback))):
                raise ValueError("Test metadata differs from guarded evidence")
            records[record.recording_id] = record
    return records, rows


def _resume_test_part(parts, entry, fingerprint):
    path = parts / _part_name(entry)
    marker = path.with_suffix(".json")
    if path.is_symlink() or marker.is_symlink():
        raise ValueError("Linked test shards are forbidden")
    if not path.exists() and not marker.exists():
        return None
    if not path.is_file() or not marker.is_file():
        raise ValueError("Uncommitted test shard cannot be resumed")
    expected = _marker(entry, fingerprint, path)
    if read_json(marker) != expected:
        raise ValueError("Corrupt or incompatible test extraction shard")
    _read_test_part(path, entry)
    return expected


def _extract_test_subject(job):
    """Exactly two independent official raw loads; no retries or target reads."""
    from threadpoolctl import threadpool_limits
    from .beat_extraction import evidence_hashes
    from .beat_guard import guarded_extract, GuardedExtractionError
    entry, data_root, parent_cache, parent_digest, parts, fingerprint = job
    data_root, parent_cache, parts = map(Path, (data_root, parent_cache, parts))
    with threadpool_limits(limits=1):
        source = _check_input(entry, data_root)
        parent_path = parent_cache / "parts" / _part_name(entry)
        if hash_file(parent_path) != parent_digest:
            raise ValueError("Parent test shard checksum differs")
        upstream = load_upstream(data_root)
        loads = [upstream.loader.load_subject_segments(str(source), channels=upstream.extract.CHANNELS,
                  with_target=False) for _ in range(2)]
        _check_input(entry, data_root)
        for segments in loads:
            if [segment["file_id"] for segment in segments] != entry["record_ids"]:
                raise ValueError("Official test IDs/order changed")
            if any(not np.isnan([segment.get("sbp", np.nan), segment.get("dbp", np.nan)]).all()
                   for segment in segments):
                raise ValueError("Official target-free test loader returned nonmissing targets")
        rows, results, offsets, candidate_offsets = [], [], [0], [0]
        with np.load(parent_path, allow_pickle=False) as parent:
            parent_rows = [json.loads(str(value)) for value in parent["rows"]]
            _validate_rows(parent_rows, entry, data_root, check_targets=False)
            for index, (segment, alternate) in enumerate(zip(*loads)):
                rid = segment["file_id"]
                try:
                    result, proof = guarded_extract(upstream.extract, segment["signal_map"], alternate["signal_map"],
                        parent_rows[index], {key: parent[key][index] for key in ("ppg", "ecg", "acc")})
                except GuardedExtractionError as error:
                    incidents = parts.parent / "incidents"
                    incidents.mkdir(exist_ok=True)
                    number = 1
                    while (incidents / f"{rid}_{number}.npz").exists():
                        number += 1
                    evidence = incidents / f"{rid}_{number}.npz"
                    _atomic_npz(evidence, error.evidence)
                    atomic_json(evidence.with_suffix(".json"), {"record_id": rid, "subject_id": entry["subject_id"],
                        "input_sha256": entry["sha256"], "fingerprint": fingerprint, "reason": str(error),
                        "details": error.details, "original_call_evidence_sha256": hash_file(evidence), "accepted": False})
                    raise
                rows.append({"ID": rid, "subject_id": entry["subject_id"], "partition": "test",
                    "available": bool(len(result.r_samples)), "reference_mode": result.reference,
                    "fallback": result.quality_fallback, "failure_reason": result.failure_reason,
                    "parent_scalar_differences": proof["parent_scalar_differences"],
                    "evidence_hashes": evidence_hashes(result), "guard_proof": proof})
                results.append(result)
                offsets.append(offsets[-1] + len(result.r_samples))
                candidate_offsets.append(candidate_offsets[-1] + len(result.candidate_r_samples))
        arrays = {key: np.concatenate([getattr(result, attribute) for result in results], axis=0)
                  for key, attribute in STORED.items()}
        arrays.update(rows=np.asarray([json.dumps(plain(row), sort_keys=True, allow_nan=False) for row in rows]),
                      offsets=np.asarray(offsets, np.int64), candidate_offsets=np.asarray(candidate_offsets, np.int64))
        _check_input(entry, data_root)
        path = parts / _part_name(entry)
        if path.exists() or path.with_suffix(".json").exists():
            raise ValueError("Refusing to overwrite a test extraction shard")
        _atomic_npz(path, arrays)
        _read_test_part(path, entry)
        marker = _marker(entry, fingerprint, path)
        atomic_json(path.with_suffix(".json"), marker)
        return path.name, marker


def _test_identity(parent):
    return {**_sources(), "kind": TEST_KIND, "parent_fingerprint": parent["fingerprint"],
            "raw_inputs": [entry for entry in parent["identity"]["inputs"] if entry["split"] == "test"],
            "population": "competition_test_only", "target_access": False}


def _extract_test_cache(output, paths, parent, *, resume, workers, incident_review):
    identity = _test_identity(parent)
    fingerprint = hash_json(identity)
    if (output / "manifest.json").exists():
        if not resume:
            raise ValueError("Completed test cache requires explicit verified reuse")
        return _load_test_cache(output, identity, paths["data_root"])
    output.mkdir(parents=True, exist_ok=True)
    allowed = {"provenance.json", "parts", "incidents", "incident_reviews"}
    if any(path.name not in allowed or path.is_symlink() for path in output.iterdir()):
        raise ValueError("Unrecognized unfinished test cache content")
    provenance = {"identity": identity, "fingerprint": fingerprint}
    if (output / "provenance.json").exists():
        if not resume or read_json(output / "provenance.json") != provenance:
            raise ValueError("Incompatible test extraction resume provenance")
    else:
        if any(output.iterdir()):
            raise ValueError("Unidentified test extraction output")
        atomic_json(output / "provenance.json", provenance)
    _review_incidents(output, fingerprint, incident_review, resume=resume)
    parts = output / "parts"
    parts.mkdir(exist_ok=True)
    entries = identity["raw_inputs"]
    allowed_names = {_part_name(entry) for entry in entries} | {Path(_part_name(entry)).with_suffix(".json").name for entry in entries}
    if any(path.name not in allowed_names or path.is_symlink() for path in parts.iterdir()):
        raise ValueError("Unexpected test extraction shard")
    jobs, shards = [], {}
    for entry in entries:
        _check_input(entry, paths["data_root"])
        marker = _resume_test_part(parts, entry, fingerprint)
        if marker is not None:
            shards[_part_name(entry)] = marker
        else:
            jobs.append((entry, str(paths["data_root"]), str(paths["parent_cache"]),
                         parent["shards"][_part_name(entry)]["sha256"], str(parts), fingerprint))
    print(json.dumps({"stage": "test_beat_extraction", "subjects": len(entries), "resumed": len(shards)}), flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        # Keep only `workers` jobs in flight. A failed guard stops scheduling
        # immediately; eager map() could otherwise process the entire cohort.
        iterator = iter(jobs)
        pending = {pool.submit(_extract_test_subject, job) for job in [next(iterator, None) for _ in range(workers)]
                   if job is not None}
        try:
            while pending:
                completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                results = [future.result() for future in completed]
                for name, marker in results:
                    shards[name] = marker
                    print(json.dumps({"completed_test_subjects": len(shards), "total_test_subjects": len(entries)}), flush=True)
                for _ in results:
                    job = next(iterator, None)
                    if job is not None:
                        pending.add(pool.submit(_extract_test_subject, job))
        except BaseException as error:
            for future in pending:
                future.cancel()
            incidents = output / "incidents"
            incidents.mkdir(exist_ok=True)
            number = 1
            while (incidents / f"supervisor_failure_{number}.json").exists():
                number += 1
            atomic_json(incidents / f"supervisor_failure_{number}.json", {
                "fingerprint": fingerprint, "created_utc": datetime.now(timezone.utc).isoformat(),
                "error_type": type(error).__name__, "reason": str(error), "accepted": False,
                "completed_subjects": sorted(shards), "automatic_retry": False,
                "review_required_before_resume": True,
                "scope": "worker/supervisor failure; per-record original traces retained when available"})
            raise
    records, rows = {}, []
    for entry in entries:
        part, part_rows = _read_test_part(parts / _part_name(entry), entry)
        records.update(part)
        rows.extend(part_rows)
    atomic_json(output / "inventory.json", {"record_ids": list(records), "rows": rows})
    files = [str(path.relative_to(output)) for path in output.rglob("*") if path.is_file()]
    seal_manifest(output, {"schema_version": 1, "kind": TEST_KIND, "status": "complete", "identity": identity,
        "fingerprint": fingerprint, "shards": shards, "subjects": len(entries), "recordings": len(records),
        "training_performed": False, "target_access": False}, files)
    return _load_test_cache(output, identity, paths["data_root"])


def _load_test_cache(output, identity, data_root):
    manifest = _strict_manifest(output, TEST_KIND)
    if manifest["identity"] != identity or manifest["fingerprint"] != hash_json(identity):
        raise ValueError("Test cache provenance differs")
    if read_json(output / "provenance.json") != {"identity": identity, "fingerprint": manifest["fingerprint"]}:
        raise ValueError("Test provenance receipt differs")
    records, rows = {}, []
    for entry in identity["raw_inputs"]:
        _check_input(entry, data_root)
        marker = _resume_test_part(output / "parts", entry, manifest["fingerprint"])
        if marker != manifest["shards"][_part_name(entry)]:
            raise ValueError("Test shard index differs")
        part, part_rows = _read_test_part(output / "parts" / _part_name(entry), entry)
        records.update(part)
        rows.extend(part_rows)
    if read_json(output / "inventory.json") != {"record_ids": list(records), "rows": rows}:
        raise ValueError("Test inventory differs")
    return manifest, records


def _full_inputs(inputs):
    frame = inputs._frame
    train = np.flatnonzero((frame["split"] == "train").to_numpy())
    test = np.flatnonzero((frame["split"] == "test").to_numpy())
    for name, indices in (("train", train), ("test", test)):
        selected = frame.iloc[indices]
        if (len(selected), selected["pid"].nunique()) != EXPECTED_COUNTS[name]:
            raise ValueError("Final refit population counts differ")
    if not frame.iloc[test][list(TARGETS)].isna().all().all():
        raise ValueError("Competition test must have no targets")
    identity = {**inputs.identity, "scope": "all_900_labelled_subjects_final_refit",
                "training_ids_sha256": hash_json(frame.iloc[train]["ID"].tolist()),
                "test_ids_sha256": hash_json(frame.iloc[test]["ID"].tolist()),
                "test_use": "target_free_final_prediction"}
    return replace(inputs, identity=identity, _indices={"train": train, "validation": test})


def _prepared_partitions(inputs, records, state):
    upstream = load_upstream(inputs.data_root)
    columns = _schemas(upstream)
    _validate_state(inputs, state, columns)
    partitions, frames = {}, {}
    for role, alias in (("train", "train"), ("test", "validation")):
        index = inputs._indices[alias]
        frame = inputs._frame.iloc[index].copy().reset_index(drop=True)
        templates = {key: value[index].copy() for key, value in inputs._templates.items()}
        if role == "test":
            frame = frame.drop(columns=list(TARGETS))
        _check_frame_and_templates(frame, templates, columns, labelled=role == "train")
        arrays = _transform_arrays(upstream, frame, templates, state)
        if ("y" in arrays) != (role == "train"):
            raise ValueError("Target availability differs from final partition role")
        context = PreparedPartition(alias, tuple(frame["ID"]), tuple(frame["pid"]), arrays)
        prepared = prepare_beat_partition(context, records)
        partitions[role] = replace(prepared, context=replace(prepared.context, name=role))
        frames[role] = frame
    return partitions, frames


def _save_partition(directory, role, partition):
    offsets = np.concatenate(([0], np.cumsum([len(wave) for wave in partition.waveforms]))).astype(np.int64)
    arrays = {"context__" + key: value.numpy() for key, value in partition.context.arrays.items()}
    arrays.update(ids=np.asarray(partition.ids), subjects=np.asarray(partition.subjects), offsets=offsets,
                  availability=partition.availability.numpy())
    for name in ("waveforms", "centers", "timestamps", "cache_indices"):
        arrays[name] = np.concatenate(getattr(partition, name), axis=0)
    _atomic_npz(directory / f"{role}.npz", arrays)
    atomic_json(directory / f"{role}_metadata.json", {"role": role, "partition_name": partition.name,
                "sampler_alias": "train" if role == "train" else "validation",
                "normalization": partition.normalization, "metadata": partition.metadata,
                "record": _partition_record(partition)})


def _load_partition(directory, role):
    metadata = read_json(directory / f"{role}_metadata.json")
    alias = "train" if role == "train" else "validation"
    if metadata["role"] != role or metadata["partition_name"] != role or metadata["sampler_alias"] != alias:
        raise ValueError("Prepared role/compatibility alias differs")
    with np.load(directory / f"{role}.npz", allow_pickle=False) as arrays:
        keys = {"ids", "subjects", "offsets", "availability", "waveforms", "centers", "timestamps", "cache_indices"}
        context_keys = {"ppg", "ecg", "acc", "tab", "acc_sc", "ecg_ok"} | ({"y"} if role == "train" else set())
        if set(arrays.files) != keys | {"context__" + key for key in context_keys}:
            raise ValueError("Unexpected prepared fields or forbidden test targets")
        ids, subjects = tuple(arrays["ids"].tolist()), tuple(arrays["subjects"].tolist())
        offsets = arrays["offsets"]
        # NPZ members are decompressed on every lookup. Load the packed beat
        # array once, then slice it in memory for all recording pools.
        waveforms = arrays["waveforms"]
        if (offsets.dtype != np.int64 or offsets.shape != (len(ids) + 1,) or offsets[0] != 0
                or offsets[-1] != len(waveforms) or (np.diff(offsets) < 0).any()):
            raise ValueError("Invalid prepared ragged offsets")
        context = PreparedPartition(role, ids, subjects,
                    {key: torch.from_numpy(arrays["context__" + key].copy()) for key in context_keys})
        pools = []
        for key in ("waveforms", "centers", "timestamps", "cache_indices"):
            packed = waveforms if key == "waveforms" else arrays[key]
            values = tuple(packed[offsets[i]:offsets[i + 1]].copy() for i in range(len(ids)))
            for value in values:
                value.setflags(write=False)
            pools.append(values)
        result = PreparedBeatPartition(context, *pools, tuple(metadata["normalization"]),
                    torch.from_numpy(arrays["availability"].copy()), tuple(metadata["metadata"]))
    if _partition_record(result) != metadata["record"]:
        raise ValueError("Prepared tensor/pool replay differs")
    return result


def prepare(output, *, labelled_cache, final_identity, config_path=DEFAULT_CONFIG, data_root=None,
            parent_cache=None, split_path=None, resume=False, workers=1, incident_review=None):
    """Prepare all 900 labelled subjects and independently guarded 401 test rows."""
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("workers must be from 1 to 16")
    if not isinstance(final_identity, dict) or not final_identity:
        raise ValueError("Final protocol/configuration identity is required")
    hash_json(final_identity)
    output, labelled_cache = Path(output).resolve(), Path(labelled_cache).resolve()
    if (output / "manifest.json").exists():
        raise ValueError("Refusing to overwrite completed preparation; use load_prepared")
    if output.exists() and any(output.iterdir()) and not resume:
        raise ValueError("Existing preparation requires explicit resume")
    checked = _context(config_path, data_root=data_root, parent_cache=parent_cache, split_path=split_path)
    config, paths, inputs, parent = checked
    separate_output(output, [labelled_cache, *paths.values()])
    if hash_file(labelled_cache / "manifest.json") != LABELLED_MANIFEST_SHA256:
        raise ValueError("Labelled cache differs from accepted BS4 inputs")
    labelled_manifest, records = load_beat_cache(labelled_cache, config_path=config_path, _checked_context=checked)
    full = _full_inputs(inputs)
    if set(records) != set(full._frame.iloc[full._indices["train"]]["ID"]):
        raise ValueError("Labelled beat cache does not exactly cover final training rows")
    identity = {**_sources(), "kind": KIND, "inputs": full.identity, "final_identity": final_identity,
                "labelled_beat_manifest_sha256": hash_file(labelled_cache / "manifest.json"),
                "labelled_beat_fingerprint": labelled_manifest["fingerprint"],
                "test_identity": _test_identity(parent)}
    with output_lock(output):
        output.mkdir(parents=True, exist_ok=True)
        allowed = {"provenance.json", "test_cache", ".test_cache.lock"}
        if any(path.name not in allowed or path.is_symlink() for path in output.iterdir()):
            raise ValueError("Unfinished preparation contains uncommitted outputs; preserve and use a fresh directory")
        if (output / "provenance.json").exists():
            if read_json(output / "provenance.json") != identity:
                raise ValueError("Incompatible final preparation resume provenance")
        else:
            atomic_json(output / "provenance.json", identity)
        test_manifest, test_records = _extract_test_cache(output / "test_cache", paths, parent,
            resume=resume, workers=workers, incident_review=incident_review)
        if set(test_records) != set(full._frame.iloc[full._indices["validation"]]["ID"]):
            raise ValueError("Test beat cache does not exactly cover official test rows")
        records.update(test_records)
        state = fit_preprocessing(full)
        partitions, frames = _prepared_partitions(full, records, state)
        atomic_json(output / "preprocessing.json", state)
        for role, partition in partitions.items():
            _save_partition(output, role, partition)
            frames[role].to_csv(output / f"{role}_frame.csv", index=False, float_format="%.17g")
            if _partition_record(_load_partition(output, role)) != _partition_record(partition):
                raise ValueError("Serialized preparation failed exact round trip")
        locations = {**{key: str(value) for key, value in paths.items()}, "labelled_cache": str(labelled_cache),
                     "config_path": str(Path(config_path).resolve())}
        atomic_json(output / "locations.json", locations)
        atomic_json(output / "configuration.json", config)
        files = [str(path.relative_to(output)) for path in output.rglob("*") if path.is_file()]
        return seal_manifest(output, {"schema_version": 1, "kind": KIND, "status": "complete",
            "created_utc": datetime.now(timezone.utc).isoformat(), "identity": identity,
            "test_cache_manifest_sha256": hash_file(output / "test_cache/manifest.json"),
            "partitions": {role: _partition_record(part) for role, part in partitions.items()},
            "preprocessing_state_sha256": state["state_sha256"], "training_performed": False,
            "test_targets_present": False, "test_sampler_alias": "validation_evaluation_only"}, files)


def load_prepared(output, *, verify_inputs=True, data_root=None, labelled_cache=None,
                  parent_cache=None, split_path=None, final_identity=None):
    """Load persisted tensors with checksums and source/environment verification.

    ``verify_inputs=False`` still verifies every bundle artifact and current
    numerical/source identity; it only avoids rereading immutable raw/cache files.
    """
    output = Path(output).resolve()
    manifest = _strict_manifest(output, KIND)
    identity = manifest["identity"]
    if final_identity is not None and identity["final_identity"] != final_identity:
        raise ValueError("Final protocol/configuration identity differs")
    if any(identity.get(key) != value for key, value in _sources().items()):
        raise ValueError("Prepared source or numerical environment differs")
    if read_json(output / "provenance.json") != identity:
        raise ValueError("Final preparation provenance differs")
    locations = read_json(output / "locations.json")
    if verify_inputs:
        checked = _context(locations["config_path"], data_root=data_root or locations["data_root"],
            parent_cache=parent_cache or locations["parent_cache"], split_path=split_path or locations["split_manifest"])
        _, paths, inputs, parent = checked
        full = _full_inputs(inputs)
        if full.identity != identity["inputs"]:
            raise ValueError("Current full-data input identity differs")
        cache = Path(labelled_cache or locations["labelled_cache"])
        if hash_file(cache / "manifest.json") != identity["labelled_beat_manifest_sha256"]:
            raise ValueError("Labelled cache identity differs")
        load_beat_cache(cache, config_path=locations["config_path"], _checked_context=checked)
        _load_test_cache(output / "test_cache", _test_identity(parent), paths["data_root"])
    state = read_json(output / "preprocessing.json")
    if state["state_sha256"] != hash_json({key: value for key, value in state.items() if key != "state_sha256"}):
        raise ValueError("Preprocessing state checksum differs")
    if (state["state_sha256"] != manifest["preprocessing_state_sha256"] or state["identity"] != identity["inputs"]
            or (state["training_rows"], state["training_subjects"]) != EXPECTED_COUNTS["train"]):
        raise ValueError("Preprocessing full training population differs")
    partitions = {role: _load_partition(output, role) for role in EXPECTED_COUNTS}
    frames = {role: pd.read_csv(output / f"{role}_frame.csv", dtype={"ID": str, "pid": str}, float_precision="round_trip")
              for role in EXPECTED_COUNTS}
    for role, partition in partitions.items():
        if (_partition_record(partition) != manifest["partitions"][role]
                or (len(partition.ids), len(set(partition.subjects))) != EXPECTED_COUNTS[role]
                or tuple(frames[role]["ID"]) != partition.ids or tuple(frames[role]["pid"]) != partition.subjects):
            raise ValueError("Saved final population differs")
    if set(partitions["train"].subjects) & set(partitions["test"].subjects) or any(key in frames["test"] for key in TARGETS):
        raise ValueError("Test targets or cross-population subject overlap")
    return {"train": partitions["train"], "test": partitions["test"], "preprocessing": state,
            "train_frame": frames["train"], "test_frame": frames["test"], "manifest": manifest}
