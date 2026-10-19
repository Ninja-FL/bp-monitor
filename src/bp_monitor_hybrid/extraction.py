"""Checksummed caches around the pinned, unchanged upstream extractor.

The upstream CSV/NPZ formats and float16 merge are retained. This module adds
identity, validation and resume metadata; it does not redefine signal features.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import fcntl
import importlib.util
import json
import multiprocessing
from pathlib import Path

import numpy as np

from .runtime import ROOT, atomic_json, environment, hash_file, hash_json, load_upstream, read_json, source_manifest


SCHEMA_VERSION = 1
CHANNEL_COUNTS = {"ppg": 16, "ecg": 5, "acc": 3}
_WORKER = None


def _verify_inputs(data_root, manifest_dir):
    path = ROOT / "scripts/verify_track1_inputs.py"
    spec = importlib.util.spec_from_file_location("_hybrid_input_verifier", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.verify_inputs(data_root, manifest_dir)


def _numerical_environment():
    env = environment()
    packages = env.get("packages", {})
    return {"python": env.get("python"),
            "packages": {key: packages[key] for key in ("numpy", "pandas", "scipy") if key in packages}}


def _sources():
    sources = source_manifest().copy()
    for relative in ("src/bp_monitor/data/track1.py", "scripts/verify_track1_inputs.py"):
        sources[relative] = hash_file(ROOT / relative)
    return sources


def _selected_inputs(inventory, pilot):
    selected = []
    for split in ("train", "test"):
        entries = sorted((entry for entry in inventory if entry["split"] == split),
                         key=lambda item: item["subject_id"])
        selected.extend(entries[:pilot] if pilot else entries)
    # This is the original merge() order, NOT the extraction-job order.
    return sorted(selected, key=lambda item: f"{item['split']}_{item['subject_id']}.npz")


def _part_name(entry):
    return f"{entry['split']}_{entry['subject_id']}.npz"


def _check_input(entry, data_root):
    relative = Path(entry["path"])
    if relative != Path(entry["split"]) / f"{entry['subject_id']}.mat" or ".." in relative.parts:
        raise ValueError("Invalid input path in extraction manifest")
    path = data_root / relative
    if not path.is_file() or path.stat().st_size != entry["size_bytes"] or hash_file(path) != entry["sha256"]:
        raise ValueError(f"Extraction input content mismatch: {relative}")
    return path


def _validate_rows(rows, entry, data_root, *, check_targets):
    if [row.get("ID") for row in rows] != entry["record_ids"]:
        raise ValueError(f"Recording IDs/order differ from frozen inventory: {entry['path']}")
    for index, row in enumerate(rows, 1):
        if (str(row.get("pid")) != entry["subject_id"] or row.get("split") != entry["split"]
                or row.get("round") != index or row.get("n_rounds") != len(rows)):
            raise ValueError(f"Invalid subject/round identity: {entry['path']}")
    target = np.asarray([[row.get("sbp"), row.get("dbp")] for row in rows], dtype=float)
    if entry["split"] == "test":
        if not np.isnan(target).all():
            raise ValueError("Official test rows must not contain BP targets")
    elif not np.isfinite(target).all():
        raise ValueError("Training target is missing or nonfinite")
    elif check_targets:
        # This independent reader loads only sbpdbp. It is NEVER called for test.
        from bp_monitor.data.track1 import load_targets
        truth = load_targets(data_root / entry["path"], len(rows))
        expected = np.asarray([[row["SBP"], row["DBP"]] for row in truth])
        if not np.array_equal(target, expected):
            raise ValueError(f"Upstream target differs from independently averaged cuffs: {entry['path']}")


def _validate_part(path, entry, data_root, *, check_targets=False):
    with np.load(path, allow_pickle=False) as shard:
        if set(shard.files) != {"rows", *CHANNEL_COUNTS}:
            raise ValueError(f"Invalid extraction shard arrays: {path.name}")
        rows = [json.loads(str(value)) for value in shard["rows"]]
        _validate_rows(rows, entry, data_root, check_targets=check_targets)
        for modality, channels in CHANNEL_COUNTS.items():
            array = shard[modality]
            if array.shape != (len(rows), 5, channels, 120) or array.dtype != np.float32:
                raise ValueError(f"Invalid {modality} shard shape/dtype: {path.name}")
            if not np.isfinite(array).all():
                raise ValueError(f"Nonfinite {modality} template in {path.name}")
    return rows


def _validate_committed_part(parts, entry, fingerprint, data_root):
    path = parts / _part_name(entry)
    marker = path.with_suffix(".json")
    if not path.exists() and not marker.exists():
        return None
    if not path.is_file() or not marker.is_file():
        raise ValueError(f"Uncommitted extraction shard (missing array or checksum): {path.name}")
    metadata = read_json(marker)
    if metadata != {"fingerprint": fingerprint, "input_sha256": entry["sha256"],
                    "record_ids": entry["record_ids"], "sha256": hash_file(path)}:
        raise ValueError(f"Incompatible or corrupted extraction shard: {path.name}")
    _validate_part(path, entry, data_root)
    return metadata


def _init_worker(data_root, cache_dir):
    global _WORKER
    cache_dir = Path(cache_dir)
    _WORKER = load_upstream(Path(data_root))
    _WORKER.extract.CACHE = cache_dir
    _WORKER.extract.PARTS = cache_dir / "parts"


def _extract_one(job):
    entry, data_root, cache_dir, fingerprint = job
    data_root, cache_dir = Path(data_root), Path(cache_dir)
    path = _check_input(entry, data_root)
    # The caller has already checked any existing committed shards. Never let
    # upstream's existence-only shortcut adopt an unverified file.
    destination = cache_dir / "parts" / _part_name(entry)
    if destination.exists():
        raise ValueError(f"Unexpected existing extraction shard: {destination.name}")
    produced = Path(_WORKER.extract.process_subject((str(path), entry["split"], str(cache_dir / "parts"))))
    if produced != destination:
        raise ValueError("Upstream extractor returned an unexpected destination")
    _validate_part(produced, entry, data_root, check_targets=True)
    metadata = {"fingerprint": fingerprint, "input_sha256": entry["sha256"],
                "record_ids": entry["record_ids"], "sha256": hash_file(produced)}
    atomic_json(produced.with_suffix(".json"), metadata)
    return produced.name, metadata


@contextmanager
def _cache_lock(cache_root, fingerprint):
    lock_dir = cache_root / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / f"{fingerprint}.lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another process is using this extraction cache") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _load_arrays(cache_dir, data_root, inputs):
    upstream = load_upstream(data_root)
    upstream.common.CACHE = cache_dir
    df, templates = upstream.common.load_data(templates=True)
    expected_ids = [rid for entry in inputs for rid in entry["record_ids"]]
    if df["ID"].tolist() != expected_ids or not df["ID"].is_unique:
        raise ValueError("Merged cache recording order differs from frozen inventory")
    start = 0
    for entry in inputs:
        stop = start + len(entry["record_ids"])
        _validate_rows(df.iloc[start:stop].to_dict("records"), entry, data_root, check_targets=False)
        start = stop
    features = upstream.common.DEMO + upstream.common.SIGNAL
    if len(features) != 161 or len(set(features)) != 161 or not set(features).issubset(df.columns):
        raise ValueError("Upstream predictor schema must contain exactly 161 unique columns")
    if np.isinf(df[features].to_numpy(dtype=float)).any():
        raise ValueError("Infinite engineered features in upstream cache")
    with np.load(cache_dir / "templates.npz", allow_pickle=False) as stored:
        if set(stored.files) != set(CHANNEL_COUNTS):
            raise ValueError("Invalid merged template array names")
        for modality, channels in CHANNEL_COUNTS.items():
            expected = (len(df), 5, channels, 120)
            if stored[modality].shape != expected or stored[modality].dtype != np.float16:
                raise ValueError(f"Invalid merged {modality} template shape/dtype")
            if templates[modality].shape != expected or templates[modality].dtype != np.float32:
                raise ValueError(f"Invalid loaded {modality} template shape/dtype")
            if not np.isfinite(templates[modality]).all():
                raise ValueError(f"Nonfinite merged {modality} templates")
    groups = {name.lower(): list(getattr(upstream.common, name)) for name in ("DEMO", "PPG", "ECG", "ACC")}
    schema = {"feature_names": features, "feature_groups": groups,
              "feature_counts": {key: len(value) for key, value in groups.items()},
              "feature_count": len(features), "target_columns": ["sbp", "dbp"], "target_units": "mmHg",
              "template_shapes": {key: list(value.shape) for key, value in templates.items()},
              "stored_template_dtype": "float16", "loaded_template_dtype": "float32"}
    return df, templates, schema


def _validate_manifest(cache_dir):
    manifest = read_json(cache_dir / "manifest.json")
    if (manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("status") != "complete"
            or hash_json(manifest["identity"]) != manifest["fingerprint"]
            or cache_dir.name != manifest["fingerprint"]
            or manifest.get("pilot") != manifest["identity"]["pilot"]):
        raise ValueError("Invalid extraction cache identity/completion manifest")
    if manifest["identity"]["sources"] != _sources():
        raise ValueError("Extraction cache source identity differs from current implementation")
    if manifest["identity"]["numerical_environment"] != _numerical_environment():
        raise ValueError("Extraction cache numerical environment differs")
    expected = {"features.csv", "templates.npz", "feature_schema.json", "provenance.json", "input_verification.json"}
    if set(manifest["files"]) != expected:
        raise ValueError("Incomplete extraction artifact checksum inventory")
    for name, expected_hash in manifest["files"].items():
        path = cache_dir / name
        if not path.is_file() or hash_file(path) != expected_hash:
            raise ValueError(f"Corrupted extraction artifact: {name}")
    provenance = read_json(cache_dir / "provenance.json")
    if provenance != {"fingerprint": manifest["fingerprint"], "identity": manifest["identity"]}:
        raise ValueError("Extraction cache provenance differs from completion manifest")
    return manifest


def load_cache(cache_dir, *, data_root):
    """Load verified original-format cache plus upstream-derived metadata columns."""
    cache_dir, data_root = Path(cache_dir).resolve(), Path(data_root).resolve()
    manifest = _validate_manifest(cache_dir)
    for name, expected in manifest["identity"]["external_files"].items():
        if hash_file(data_root / name) != expected["sha256"]:
            raise ValueError(f"Supplied input differs from extraction cache: {name}")
    entries = manifest["identity"]["inputs"]
    expected_parts = {_part_name(entry) for entry in entries}
    if ({path.name for path in (cache_dir / "parts").glob("*.npz")} != expected_parts
            or set(manifest["shards"]) != expected_parts):
        raise ValueError("Extraction shard inventory differs from manifest")
    for entry in entries:
        _check_input(entry, data_root)
        metadata = _validate_committed_part(cache_dir / "parts", entry, manifest["fingerprint"], data_root)
        if metadata != manifest["shards"].get(_part_name(entry)):
            raise ValueError("Extraction shard checksums differ from completion manifest")
    df, templates, schema = _load_arrays(cache_dir, data_root, entries)
    if schema != read_json(cache_dir / "feature_schema.json"):
        raise ValueError("Loaded feature/template schema differs from extraction cache")
    counts = {split: int((df["split"] == split).sum()) for split in ("train", "test")}
    subjects = {split: sum(entry["split"] == split for entry in entries) for split in ("train", "test")}
    if (manifest["record_counts"] != counts or manifest["subject_counts"] != subjects
            or manifest["feature_count"] != schema["feature_count"]
            or manifest["feature_names"] != schema["feature_names"]
            or manifest["template_shapes"] != schema["template_shapes"]
            or manifest["failed_recordings"] != int(df["failed"].sum())):
        raise ValueError("Extraction manifest counts/schema differ from loaded artifacts")
    return df, templates, manifest


def extract_cache(config, *, data_root, cache_root, workers=4, pilot=0, resume=False):
    """Extract upstream inputs; ``pilot`` selects the first N subjects per split.

    All official inputs are verified even for a pilot. Execution-only worker and
    resume settings do not affect the scientific cache fingerprint.
    """
    if isinstance(pilot, bool) or not isinstance(pilot, int) or pilot < 0:
        raise ValueError("pilot must be a nonnegative subject count")
    if workers < 1:
        raise ValueError("workers must be positive")
    data_root, cache_root = Path(data_root).resolve(), Path(cache_root).resolve()
    manifest_dir = Path(config.get("manifest_dir", ROOT / "reproducibility/track1")).resolve()
    verification = _verify_inputs(data_root, manifest_dir)
    inventory = read_json(manifest_dir / "input_manifest.json")
    entries = _selected_inputs(inventory, pilot)
    if not entries:
        raise ValueError("No extraction inputs")
    identity = {"schema_version": SCHEMA_VERSION, "extraction": config.get("extraction", {}),
                "sources": _sources(), "inputs": entries,
                "external_files": read_json(manifest_dir / "external_files.json"),
                "numerical_environment": _numerical_environment(), "pilot": pilot,
                "input_provenance_sha256": verification["provenance_sha256"]}
    fingerprint = hash_json(identity)
    cache_dir = cache_root / fingerprint
    with _cache_lock(cache_root, fingerprint):
        if cache_dir.exists():
            if not resume:
                raise ValueError("Extraction cache already exists; use --resume to verify/reuse it")
            if read_json(cache_dir / "provenance.json") != {"fingerprint": fingerprint, "identity": identity}:
                raise ValueError("Incompatible extraction cache provenance")
            if (cache_dir / "manifest.json").exists():
                load_cache(cache_dir, data_root=data_root)
                return cache_dir
        else:
            cache_dir.mkdir(parents=True)
            atomic_json(cache_dir / "provenance.json", {"fingerprint": fingerprint, "identity": identity})
            atomic_json(cache_dir / "input_verification.json", verification)
        parts = cache_dir / "parts"
        parts.mkdir(exist_ok=True)
        expected_parts = {_part_name(entry) for entry in entries}
        if {path.name for path in parts.glob("*.npz")} - expected_parts:
            raise ValueError("Unexpected extraction shard files")
        shards, jobs = {}, []
        for entry in entries:
            metadata = _validate_committed_part(parts, entry, fingerprint, data_root)
            if metadata is None:
                jobs.append((entry, str(data_root), str(cache_dir), fingerprint))
            else:
                shards[_part_name(entry)] = metadata
        if workers == 1:
            _init_worker(data_root, cache_dir)
            shards.update(_extract_one(job) for job in jobs)
        elif jobs:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=_init_worker, initargs=(str(data_root), str(cache_dir))) as pool:
                shards.update(pool.map(_extract_one, jobs))
        upstream = load_upstream(data_root)
        upstream.extract.CACHE, upstream.extract.PARTS = cache_dir, parts
        upstream.extract.merge()  # Includes lexicographic order and original float16 cast.
        df, templates, schema = _load_arrays(cache_dir, data_root, entries)
        atomic_json(cache_dir / "feature_schema.json", schema)
        if identity["sources"] != _sources():
            raise ValueError("Extraction source changed while the cache was being built")
        record_counts = {split: int((df["split"] == split).sum()) for split in ("train", "test")}
        manifest = {"schema_version": SCHEMA_VERSION, "status": "complete", "fingerprint": fingerprint,
                    "identity": identity, "pilot": pilot, "record_counts": record_counts,
                    "subject_counts": {split: sum(entry["split"] == split for entry in entries) for split in ("train", "test")},
                    "feature_count": schema["feature_count"], "feature_names": schema["feature_names"],
                    "template_shapes": schema["template_shapes"], "shards": shards,
                    "failed_recordings": int(df["failed"].sum()),
                    "files": {name: hash_file(cache_dir / name) for name in
                              ("features.csv", "templates.npz", "feature_schema.json", "provenance.json", "input_verification.json")}}
        atomic_json(cache_dir / "manifest.json", manifest)
        return cache_dir
