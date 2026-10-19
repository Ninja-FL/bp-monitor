"""Checksummed individual-beat cache, separate from every historical cache."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import multiprocessing
import os
from pathlib import Path
import tempfile

import numpy as np

from bp_monitor_hybrid.extraction import _check_input, _validate_rows
from bp_monitor_hybrid.runtime import load_upstream, plain
from .data import load_verified_inputs
from .beat_runtime import (DEFAULT_CONFIG, atomic_json, configuration, extraction_acceptance,
                           hash_file, hash_json, identity_base, output_lock, read_json,
                           seal_manifest, separate_output, verified_manifest)

KIND = "att_fusion_bs2_individual_beat_cache"
_UPSTREAM = None


def _context(config_path=DEFAULT_CONFIG, *, data_root=None, parent_cache=None, split_path=None):
    config, paths = configuration(config_path, data_root=data_root, parent_cache=parent_cache,
                                  split_path=split_path)
    inputs = load_verified_inputs(config, data_root=paths["data_root"],
                                  cache_dir=paths["parent_cache"], split_path=paths["split_manifest"])
    parent = read_json(paths["parent_cache"] / "manifest.json")
    return config, paths, inputs, parent


def _identity(inputs, parent, frozen, pilot_subjects, diagnostic_only=False):
    if isinstance(pilot_subjects, bool) or not isinstance(pilot_subjects, int) or not 0 <= pilot_subjects <= 720:
        raise ValueError("pilot_subjects must be an integer from 0 through 720")
    chosen = set(frozen["train_subjects"][:pilot_subjects]) if pilot_subjects else None
    entries = [entry for entry in parent["identity"]["inputs"] if entry["split"] == "train"
               and (chosen is None or entry["subject_id"] in chosen)]
    entries.sort(key=lambda item: item["subject_id"])
    return {**identity_base(), "kind": KIND, "inputs": inputs.identity, "raw_inputs": entries,
            "pilot_subjects": pilot_subjects, "population": "training_pilot" if pilot_subjects else "development_train_and_validation",
            "diagnostic_only": diagnostic_only, "gate": extraction_acceptance(require_pass=not diagnostic_only)}


def _part_name(entry):
    return f"subject_{entry['subject_id']}.npz"


def _atomic_npz(path, arrays):
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _init_worker(data_root):
    global _UPSTREAM
    from threadpoolctl import threadpool_limits
    # Same single-thread numerical regime as extraction certification.
    threadpool_limits(1)
    _UPSTREAM = load_upstream(data_root)


def _parent_parity(result, stored, templates):
    from .beat_extraction import validate_parent
    if result.failure_reason and result.failure_reason.startswith("extraction_failure:"):
        if stored.get("failed") != 1:
            raise ValueError("New extraction failure differs from the verified parent")
        return []
    return validate_parent(result,stored,templates)


def _extract_subject(job):
    from .beat_extraction import evidence_hashes
    from .beat_guard import guarded_extract, GuardedExtractionError
    entry, data_root, parent_cache, parent_digest, parts, fingerprint, membership = job
    data_root, parent_cache, parts = map(Path, (data_root, parent_cache, parts))
    source = _check_input(entry, data_root)
    parent_path = parent_cache / "parts" / f"train_{entry['subject_id']}.npz"
    if hash_file(parent_path) != parent_digest:
        raise ValueError("Parent extraction shard checksum differs")
    upstream = _UPSTREAM or load_upstream(data_root)
    segments = upstream.loader.load_subject_segments(str(source), channels=upstream.extract.CHANNELS, with_target=True)
    if [segment["file_id"] for segment in segments] != entry["record_ids"]:
        raise ValueError("Official recording IDs/order changed")
    segments_b = upstream.loader.load_subject_segments(str(source), channels=upstream.extract.CHANNELS, with_target=True)
    _check_input(entry, data_root)
    if [segment["file_id"] for segment in segments_b] != entry["record_ids"]:
        raise ValueError("Second official recording inventory changed")
    rows, extracted, offsets, candidate_offsets = [], [], [0], [0]
    with np.load(parent_path, allow_pickle=False) as parent:
        parent_rows = [json.loads(str(value)) for value in parent["rows"]]
        _validate_rows(parent_rows, entry, data_root, check_targets=True)
        for index, segment in enumerate(segments):
            expected = parent_rows[index]
            if [segment["sbp"], segment["dbp"]] != [expected["sbp"], expected["dbp"]]:
                raise ValueError("Official target alignment differs")
            alternate = segments_b[index]
            if [alternate["sbp"], alternate["dbp"]] != [expected["sbp"], expected["dbp"]]:
                raise ValueError("Second official target alignment differs")
            rid = segment["file_id"]
            try:
                result, proof = guarded_extract(upstream.extract, segment["signal_map"],
                    alternate["signal_map"], expected, {key: parent[key][index] for key in ("ppg", "ecg", "acc")})
            except GuardedExtractionError as error:
                # Preserve both original traces; no internal retry is allowed.
                incident = parts.parent / "incidents"
                incident.mkdir(exist_ok=True)
                number = 1
                while (incident / f"{rid}_{number}.npz").exists():
                    number += 1
                evidence_path = incident / f"{rid}_{number}.npz"
                _atomic_npz(evidence_path, error.evidence)
                atomic_json(evidence_path.with_suffix(".json"), {
                    "record_id": rid, "subject_id": entry["subject_id"], "input_sha256": entry["sha256"],
                    "fingerprint": fingerprint, "reason": str(error), "details": error.details,
                    "original_call_evidence_sha256": hash_file(evidence_path), "accepted": False})
                raise
            differences = proof["parent_scalar_differences"]
            rows.append({"ID": rid, "subject_id": entry["subject_id"], "partition": membership[rid],
                         "sbp": segment["sbp"], "dbp": segment["dbp"],
                         "available": bool(len(result.r_samples)), "reference_mode": result.reference,
                         "fallback": result.quality_fallback, "failure_reason": result.failure_reason,
                         "parent_scalar_differences": differences, "evidence_hashes": evidence_hashes(result),
                         "guard_proof": proof})
            extracted.append(result)
            offsets.append(offsets[-1] + len(result.r_samples))
            candidate_offsets.append(candidate_offsets[-1] + len(result.candidate_r_samples))
    arrays = {"rows": np.asarray([json.dumps(plain(row), sort_keys=True, allow_nan=False) for row in rows]),
              "offsets": np.asarray(offsets, np.int64), "candidate_offsets": np.asarray(candidate_offsets, np.int64)}
    for name, attribute in (("windows", "waveforms"), ("centers", "r_samples"),
                            ("source_order", "source_order"), ("candidate_centers", "candidate_r_samples"),
                            ("quality_scores", "quality_scores"), ("quality_pass", "quality_mask"),
                            ("effective_mask", "effective_mask"), ("timestamps", "timestamps")):
        arrays[name] = np.concatenate([getattr(result, attribute) for result in extracted], axis=0)
    _check_input(entry, data_root)
    path = parts / _part_name(entry)
    if path.exists() or path.with_suffix(".json").exists():
        raise ValueError("Refusing to overwrite an extraction shard")
    _atomic_npz(path, arrays)
    _read_part(path, entry, membership)
    marker = {"fingerprint": fingerprint, "input_sha256": entry["sha256"],
              "record_ids": entry["record_ids"], "sha256": hash_file(path)}
    atomic_json(path.with_suffix(".json"), marker)
    return path.name, marker


def _read_part(path, entry, membership):
    from .beat_data import BeatRecord, validate_record
    required = {"rows", "offsets", "candidate_offsets", "windows", "centers", "source_order",
                "candidate_centers", "quality_scores", "quality_pass", "effective_mask", "timestamps"}
    with np.load(path, allow_pickle=False) as part:
        if set(part.files) != required:
            raise ValueError("Unexpected beat shard fields")
        rows = [json.loads(str(value)) for value in part["rows"]]
        if [row["ID"] for row in rows] != entry["record_ids"]:
            raise ValueError("Beat shard recording identities differ")
        offsets, candidate_offsets = part["offsets"], part["candidate_offsets"]
        for value, total in ((offsets, len(part["windows"])), (candidate_offsets, len(part["candidate_centers"]))):
            if value.dtype != np.int64 or value.shape != (len(rows)+1,) or value[0] != 0 or value[-1] != total or np.any(np.diff(value)<0):
                raise ValueError("Invalid ragged beat offsets")
        n = int(offsets[-1])
        types = {"centers":np.int64,"source_order":np.int64,"quality_scores":np.float64,
                 "quality_pass":np.bool_,"effective_mask":np.bool_,"timestamps":np.float64}
        if any(part[key].shape != (n,) or part[key].dtype != dtype for key,dtype in types.items()):
            raise ValueError("Invalid beat metadata shape/dtype")
        if part["candidate_centers"].dtype != np.int64 or part["candidate_centers"].ndim != 1:
            raise ValueError("Invalid candidate center metadata")
        if not np.array_equal(part["timestamps"],part["centers"].astype(np.float64)/500.):
            raise ValueError("Original timestamp resolution changed")
        records = {}
        for i,row in enumerate(rows):
            rid = row["ID"]
            if row["subject_id"] != entry["subject_id"] or row["partition"] != membership[rid]:
                raise ValueError("Beat shard subject/partition differs")
            if not np.isfinite([row["sbp"],row["dbp"]]).all():
                raise ValueError("Nonfinite target in beat shard")
            sl = slice(int(offsets[i]),int(offsets[i+1]))
            candidates = part["candidate_centers"][candidate_offsets[i]:candidate_offsets[i+1]]
            source_order = part["source_order"][sl]
            if (np.any(np.diff(candidates)<=0) or np.any(source_order<0) or np.any(source_order>=len(candidates))
                    or not np.array_equal(candidates[source_order],part["centers"][sl])):
                raise ValueError("Original source order or R reference changed")
            record = BeatRecord(rid,row["subject_id"],part["windows"][sl].copy(),part["centers"][sl].copy(),
                                part["quality_scores"][sl].copy(),part["quality_pass"][sl].copy(),
                                part["effective_mask"][sl].copy(),row["available"],row["reference_mode"],
                                row["fallback"],row["failure_reason"])
            validate_record(record)
            from .beat_guard import validate_guard_proof
            stored = {key: part[key][sl] for key in ("windows", "centers", "source_order", "quality_scores",
                                                       "quality_pass", "effective_mask", "timestamps")}
            stored["candidate_centers"] = candidates
            validate_guard_proof(row.get("guard_proof"), stored, evidence=row["evidence_hashes"])
            from .beat_extraction import array_digest
            proof = row["guard_proof"]
            if (proof["missing_reason"] != row["failure_reason"]
                    or proof["parent_scalar_differences"] != row["parent_scalar_differences"]
                    or proof["output_hashes"]["a"]["reference"] != array_digest(np.asarray(row["reference_mode"]))
                    or proof["output_hashes"]["a"]["failure_reason"] != array_digest(np.asarray(row["failure_reason"] or ""))
                    or proof["output_hashes"]["a"]["quality_fallback"] != array_digest(np.asarray(row["fallback"]))):
                raise ValueError("Beat row metadata differs from guarded extraction proof")
            records[rid] = record
    return records, rows


def _membership(frozen):
    return {rid:name for name in ("train","validation") for rid in frozen[f"{name}_ids"]}


def _resume_part(parts, entry, fingerprint, membership):
    path = parts / _part_name(entry)
    marker = path.with_suffix(".json")
    if parts.is_symlink() or path.is_symlink() or marker.is_symlink():
        raise ValueError("Symlink extraction shards cannot be resumed")
    if not path.exists() and not marker.exists():
        return None
    if not path.is_file() or not marker.is_file():
        raise ValueError("Uncommitted beat shard; incomplete writes cannot be resumed")
    expected = {"fingerprint":fingerprint,"input_sha256":entry["sha256"],
                "record_ids":entry["record_ids"],"sha256":hash_file(path)}
    if read_json(marker) != expected:
        raise ValueError("Corrupt or incompatible beat extraction shard")
    _read_part(path, entry, membership)
    return expected


def _review_incidents(output, fingerprint, review_path=None, *, resume=False):
    """Require a checksum-bound technical review before re-executing failed subjects.

    The receipt acknowledges an unresolved rejected execution. It does not
    accept its values, waive any guard, or change the scientific protocol.
    """
    output = Path(output)
    incident_dir, reviews = output / "incidents", output / "incident_reviews"
    actual = {str(p.relative_to(output)): hash_file(p) for p in sorted(incident_dir.glob("*")) if p.is_file()}
    if any(p.is_symlink() or not p.is_file() for p in incident_dir.glob("*")):
        raise ValueError("Invalid extraction incident inventory")
    if any(p.is_symlink() or not p.is_file() or p.suffix != ".json" for p in reviews.glob("*")):
        raise ValueError("Invalid technical review inventory")
    receipts = [read_json(p) for p in sorted(reviews.glob("*.json"))]
    supplied = read_json(review_path) if review_path is not None else None
    if supplied is not None:
        if not resume or not actual:
            raise ValueError("Incident review requires a failed extraction and explicit resume")
        receipts.append(supplied)
    covered = {}
    for receipt in receipts:
        if (receipt.get("status") != "reviewed_for_guarded_reexecution"
                or receipt.get("fingerprint") != fingerprint or not receipt.get("reason")
                or receipt.get("underlying_cause_resolved") is not False
                or not isinstance(receipt.get("files"), dict) or not receipt["files"]):
            raise ValueError("Invalid technical incident review")
        for name, digest in receipt["files"].items():
            if actual.get(name) != digest:
                raise ValueError("Incident review checksum differs")
            covered[name] = digest
    if covered != actual:
        raise ValueError("Unreviewed extraction incident; preserve and inspect before explicit guarded resume")
    if supplied is not None:
        reviews.mkdir(exist_ok=True)
        destination = reviews / (hash_json(supplied) + ".json")
        if not destination.exists():
            atomic_json(destination, supplied)


def extract_cache(output, *, config_path=DEFAULT_CONFIG, data_root=None, parent_cache=None,
                  split_path=None, resume=False, pilot_subjects=0, workers=1, diagnostic_only=False, incident_review=None):
    """Build all labelled rows, or a separately identified training-only pilot."""
    if isinstance(workers,bool) or not isinstance(workers,int) or not 1 <= workers <= 16:
        raise ValueError("workers must be an integer from 1 through 16")
    output = Path(output).resolve()
    if (output / "manifest.json").exists():
        raise ValueError("Refusing to overwrite a completed beat cache; use verify")
    if output.exists() and any(output.iterdir()) and not resume:
        raise ValueError("Nonempty beat output requires explicit resume")
    config,paths,inputs,parent = _context(config_path,data_root=data_root,parent_cache=parent_cache,split_path=split_path)
    separate_output(output,paths.values())
    frozen = read_json(paths["split_manifest"])
    if type(diagnostic_only) is not bool:
        raise ValueError("diagnostic_only must be boolean")
    identity = _identity(inputs,parent,frozen,pilot_subjects,diagnostic_only)
    fingerprint = hash_json(identity)
    entries = identity["raw_inputs"]
    membership = _membership(frozen)
    with output_lock(output):
        if (output / "manifest.json").exists():
            raise ValueError("Refusing completed output")
        output.mkdir(parents=True,exist_ok=True)
        if any(p.name not in {"provenance.json", "parts", "incidents", "incident_reviews"} or p.is_symlink() for p in output.iterdir()):
            raise ValueError("Unknown or linked content in unfinished beat extraction")
        stage = {"identity":identity,"fingerprint":fingerprint}
        provenance = output / "provenance.json"
        if provenance.exists():
            if not resume or read_json(provenance) != stage:
                raise ValueError("Incompatible extraction resume provenance")
        else:
            if any(output.iterdir()):
                raise ValueError("Cannot resume unidentified extraction output")
            atomic_json(provenance,stage)
        _review_incidents(output, fingerprint, incident_review, resume=resume)
        parts = output / "parts"
        parts.mkdir(exist_ok=True)
        expected_names = {f"subject_{entry['subject_id']}{suffix}" for entry in entries for suffix in (".npz",".json")}
        if any(p.name not in expected_names for p in parts.iterdir()):
            raise ValueError("Unexpected extraction shard")
        jobs,shards = [],{}
        for entry in entries:
            _check_input(entry,paths["data_root"])
            saved = _resume_part(parts,entry,fingerprint,membership)
            if saved is not None:
                shards[_part_name(entry)] = saved
            else:
                jobs.append((entry,str(paths["data_root"]),str(paths["parent_cache"]),
                             parent["shards"][f"train_{entry['subject_id']}.npz"]["sha256"],str(parts),fingerprint,membership))
        print(json.dumps({"stage":"extract","subjects":len(entries),"resumed":len(shards),"workers":workers}),flush=True)
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init_worker,initargs=(str(paths["data_root"]),)) as pool:
            for name,marker in pool.map(_extract_subject,jobs,chunksize=1):
                shards[name] = marker
                if len(shards)%50 == 0 or len(shards)==len(entries):
                    print(json.dumps({"completed_subjects":len(shards),"total_subjects":len(entries)}),flush=True)
        rows = []
        for entry in entries:
            _,part_rows = _read_part(parts/_part_name(entry),entry,membership)
            rows.extend(part_rows)
        inventory = {"record_ids":[row["ID"] for row in rows],"rows":rows,
                     "partitions":{name:[rid for rid in frozen[f"{name}_ids"] if rid in {r['ID'] for r in rows}]
                                   for name in ("train","validation")}}
        atomic_json(output/"inventory.json",inventory)
        atomic_json(output/"config.json",config)
        files = [str(p.relative_to(output)) for p in output.rglob("*") if p.is_file()]
        return seal_manifest(output,{"schema_version":1,"kind":KIND,"status":"complete",
             "created_utc":datetime.now(timezone.utc).isoformat(),"identity":identity,"fingerprint":fingerprint,
             "pilot_subjects":pilot_subjects,"subjects":len(entries),"recordings":len(rows),
             "shards":shards,"training_performed":False,"diagnostic_only":diagnostic_only,
             "production_accepted":not diagnostic_only},files)


def load_beat_cache(cache, *, config_path=DEFAULT_CONFIG, data_root=None, parent_cache=None,
                    split_path=None, _checked_context=None, diagnostic_only=False):
    cache = Path(cache).resolve()
    manifest = verified_manifest(cache,kind=KIND)
    if manifest.get("diagnostic_only") != diagnostic_only or manifest.get("production_accepted") != (not diagnostic_only):
        raise ValueError("Diagnostic cache cannot enter the production input path")
    context = _checked_context or _context(config_path,data_root=data_root,parent_cache=parent_cache,split_path=split_path)
    _,paths,inputs,parent = context
    frozen = read_json(paths["split_manifest"])
    expected = _identity(inputs,parent,frozen,manifest["pilot_subjects"],diagnostic_only)
    if manifest["identity"] != expected or manifest["fingerprint"] != hash_json(expected):
        raise ValueError("Beat cache provenance differs from current inputs/source/environment")
    if read_json(cache/"provenance.json") != {"identity":expected,"fingerprint":manifest["fingerprint"]}:
        raise ValueError("Beat cache extraction identity differs")
    membership = _membership(frozen)
    records,rows = {},[]
    for entry in expected["raw_inputs"]:
        marker = _resume_part(cache/"parts",entry,manifest["fingerprint"],membership)
        if marker != manifest["shards"].get(_part_name(entry)):
            raise ValueError("Beat cache shard inventory differs")
        part,part_rows = _read_part(cache/"parts"/_part_name(entry),entry,membership)
        records.update(part)
        rows.extend(part_rows)
    inventory = read_json(cache/"inventory.json")
    if (rows != inventory["rows"] or list(records) != inventory["record_ids"]
            or len(rows) != manifest["recordings"] or len(expected["raw_inputs"]) != manifest["subjects"]):
        raise ValueError("Beat cache inventory differs")
    frame = inputs._frame.set_index("ID")
    for row in rows:
        if [row['sbp'],row['dbp']] != frame.loc[row['ID'],['sbp','dbp']].tolist():
            raise ValueError("Saved beat targets differ from frozen parent")
    for name in ("train","validation"):
        expected_ids = [rid for rid in frozen[f"{name}_ids"] if rid in records]
        if inventory['partitions'][name] != expected_ids:
            raise ValueError("Frozen beat partition ordering differs")
    return manifest,records
