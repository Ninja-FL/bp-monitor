"""Load immutable extraction artifacts and persist a shared subject holdout.

The cached schema is authoritative. This module never imports the current
extractor or compares historical extraction sources against current code.
Feature arrays retain missing values; model preprocessing happens downstream.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
from typing import Mapping

import numpy as np

from bp_monitor.experiments.provenance import canonical, digest, file_hash, open_text

DEFAULT_INVENTORY = {"train_subjects": 900, "train_records": 3620, "test_subjects": 100, "test_records": 401}
DEFAULT_FEATURE_COUNTS = {"ppg": 1424, "ecg": 9, "pat": 128, "demo": 5, "motion": 10}
FEATURE_SET_GROUPS = {
    "ppg": ("ppg",),
    "ppg_ecg": ("ppg", "ecg"),
    "ppg_ecg_pat": ("ppg", "ecg", "pat"),
    "ppg_ecg_pat_demo": ("ppg", "ecg", "pat", "demo"),
    "all": ("ppg", "ecg", "pat", "demo", "motion"),
    "demo": ("demo",),
    "ppg_demo": ("ppg", "demo"),
}
INDEX_COLUMNS = ["ID", "subject_id", "round_index"]
TARGET_COLUMNS = ("SBP", "DBP")
REQUIRED_ARTIFACTS = {
    "feature_schema.json", "features_train.csv.gz", "features_test.csv.gz",
    "targets_train.csv", "input_manifest.json", "provenance.json",
    "scientific_config.json", "quality_diagnostics.jsonl.gz",
}


@dataclass(frozen=True)
class FeatureCache:
    cache_path: Path
    fingerprint: str
    schema: dict
    feature_names: tuple[str, ...]
    train_ids: np.ndarray
    test_ids: np.ndarray
    train_subjects: np.ndarray
    test_subjects: np.ndarray
    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    groups: dict[str, tuple[str, ...]]
    completion: dict


@dataclass(frozen=True)
class SubjectSplit:
    train_indices: np.ndarray
    validation_indices: np.ndarray
    manifest: dict
    manifest_sha256: str


def _read_json(path):
    try:
        with Path(path).open() as stream:
            return json.load(stream)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read artifact metadata {path}: {exc}") from exc


def verify_feature_artifact(cache_path: str | Path) -> dict:
    """Verify all saved completion checksums without consulting live sources."""
    cache_path = Path(cache_path).resolve()
    completion = _read_json(cache_path / "completion.json")
    identity = completion.get("fingerprint", "")
    if not isinstance(identity, str) or len(identity) != 64 or any(c not in "0123456789abcdef" for c in identity):
        raise ValueError("Feature artifact has an invalid fingerprint")
    checksums = completion.get("file_sha256", {})
    if not isinstance(checksums, dict) or not REQUIRED_ARTIFACTS.issubset(checksums):
        raise ValueError("Completion metadata does not cover all required feature artifacts")
    for filename, checksum in checksums.items():
        path = cache_path / filename
        if Path(filename).is_absolute() or ".." in Path(filename).parts or not path.is_file():
            raise ValueError(f"Missing or invalid completed artifact: {filename}")
        if file_hash(path) != checksum:
            raise ValueError(f"Completed artifact checksum mismatch: {filename}")
    provenance = _read_json(cache_path / "provenance.json")
    if provenance.get("fingerprint") != identity:
        raise ValueError("Cached provenance fingerprint differs from completion metadata")
    return completion


def partition_feature_groups(schema: dict, expected_counts: Mapping[str, int] | None = DEFAULT_FEATURE_COUNTS) -> dict[str, tuple[str, ...]]:
    """Partition registered model columns; ECG-derived PAT never enters PPG."""
    if schema.get("index_columns") != INDEX_COLUMNS:
        raise ValueError("Unsupported cached index columns")
    if schema.get("target_columns") != list(TARGET_COLUMNS) or schema.get("target_units") != "mmHg":
        raise ValueError("Cached targets must be named [SBP, DBP] in mmHg")
    entries = schema.get("features", [])
    names = [entry.get("name") for entry in entries]
    if not names or any(not isinstance(name, str) or not name for name in names) or len(names) != len(set(names)):
        raise ValueError("Cached feature registry is empty or contains invalid/duplicate names")
    if schema.get("feature_count") != len(names):
        raise ValueError("Cached feature count differs from its registry")
    groups = {name: [] for name in DEFAULT_FEATURE_COUNTS}
    for entry in entries:
        name = entry["name"]
        if entry.get("role") != "feature" or name in INDEX_COLUMNS or name in TARGET_COLUMNS:
            raise ValueError(f"Non-feature column in cached model registry: {name}")
        if name.startswith("ppg_"):
            # PAT is physically paired with a PPG channel but depends on ECG.
            group = "pat" if "__pat_" in name else "ppg"
        elif name.startswith("ecg_"):
            group = "ecg"
        elif name.startswith("demo_"):
            group = "demo"
        elif name.startswith("motion_"):
            group = "motion"
        else:
            raise ValueError(f"Unrecognized cached feature group: {name}")
        groups[group].append(name)
    if expected_counts is not None:
        actual = {key: len(values) for key, values in groups.items()}
        if actual != dict(expected_counts):
            raise ValueError(f"Cached feature-group counts differ: {actual}; expected {dict(expected_counts)}")
    return {key: tuple(values) for key, values in groups.items()}


def _feature_table(path, names):
    ids, subjects, rows = [], [], []
    expected_header = INDEX_COLUMNS + list(names)
    with open_text(path) as stream:
        reader = csv.reader(stream)
        if next(reader, None) != expected_header:
            raise ValueError(f"Feature table header differs from cached schema: {path}")
        for line_number, row in enumerate(reader, start=2):
            if len(row) != len(expected_header):
                raise ValueError(f"Malformed feature row {path}:{line_number}")
            identity, subject, round_text = row[:3]
            try:
                ordinal = int(round_text)
            except ValueError as exc:
                raise ValueError(f"Invalid round index in {path}:{line_number}") from exc
            if not subject or subject.strip() != subject or ordinal < 1 or identity != f"subject_{subject}_{ordinal}":
                raise ValueError(f"Invalid recording identity in {path}:{line_number}")
            values = []
            for name, cell in zip(names, row[3:]):
                if cell == "":
                    values.append(float("nan"))
                    continue
                try:
                    number = float(cell)
                except ValueError as exc:
                    raise ValueError(f"Invalid numeric feature {name} in {identity}") from exc
                if not np.isfinite(number):
                    raise ValueError(f"Nonfinite feature {name} in {identity}; missing values must be empty fields")
                values.append(number)
            ids.append(identity)
            subjects.append(subject)
            rows.append(values)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f"Empty feature table or duplicate recording IDs: {path}")
    return np.asarray(ids, dtype=str), np.asarray(subjects, dtype=str), np.asarray(rows, dtype=np.float64)


def _targets(path, train_ids):
    targets = {}
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["ID", *TARGET_COLUMNS]:
            raise ValueError("Training targets must have columns ID, SBP, DBP")
        for row in reader:
            identity = row.get("ID")
            if not identity or identity in targets or None in row:
                raise ValueError("Duplicate, empty, or malformed target ID")
            try:
                values = [float(row[name]) for name in TARGET_COLUMNS]
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Missing or invalid training target for {identity}") from exc
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite training target for {identity}")
            targets[identity] = values
    if set(targets) != set(train_ids):
        raise ValueError("Training target IDs do not match feature IDs one-to-one")
    return np.asarray([targets[identity] for identity in train_ids], dtype=np.float64)


def _verify_input_inventory(path, tables):
    inputs = _read_json(path)
    if not isinstance(inputs, list):
        raise ValueError("Input manifest must be a subject inventory")
    manifest_ids = {"train": [], "test": []}
    manifest_subjects = {"train": [], "test": []}
    for item in inputs:
        split = item.get("split")
        subject = item.get("subject_id")
        records = item.get("record_ids", [])
        if split not in manifest_ids or not isinstance(subject, str) or not subject or not records:
            raise ValueError("Invalid subject entry in cached input manifest")
        if subject in manifest_subjects[split]:
            raise ValueError("Duplicate subject entry in cached input manifest")
        if records != [f"subject_{subject}_{i}" for i in range(1, len(records) + 1)]:
            raise ValueError("Cached input manifest contains inconsistent recording identities")
        manifest_subjects[split].append(subject)
        manifest_ids[split].extend(records)
    for split, (ids, subjects, _) in tables.items():
        if manifest_ids[split] != ids.tolist() or set(manifest_subjects[split]) != set(subjects):
            raise ValueError(f"Cached input manifest does not match {split} feature rows/order")


def load_feature_cache(cache_path: str | Path, expected_inventory: Mapping[str, int] | None = DEFAULT_INVENTORY,
                       expected_feature_counts: Mapping[str, int] | None = DEFAULT_FEATURE_COUNTS) -> FeatureCache:
    """Load the explicitly selected, checksummed cache with exact-ID label join.

    ``y_train`` columns are always [SBP, DBP]. Empty feature fields become NaN;
    infinities and literal nonfinite strings are rejected. Set expected counts
    to ``None`` only for a deliberately nonstandard fixture/artifact.
    """
    cache_path = Path(cache_path).resolve()
    completion = verify_feature_artifact(cache_path)
    schema = _read_json(cache_path / "feature_schema.json")
    groups = partition_feature_groups(schema, expected_feature_counts)
    names = tuple(entry["name"] for entry in schema["features"])
    if completion.get("feature_count") != len(names):
        raise ValueError("Completion feature count differs from cached schema")
    tables = {split: _feature_table(cache_path / f"features_{split}.csv.gz", names) for split in ("train", "test")}
    _verify_input_inventory(cache_path / "input_manifest.json", tables)
    train_ids, train_subjects, x_train = tables["train"]
    test_ids, test_subjects, x_test = tables["test"]
    if set(train_subjects) & set(test_subjects) or set(train_ids) & set(test_ids):
        raise ValueError("Training and official test subjects/recordings overlap")
    counts = {"train_subjects": len(set(train_subjects)), "train_records": len(train_ids),
              "test_subjects": len(set(test_subjects)), "test_records": len(test_ids)}
    if completion.get("record_counts") != {"train": len(train_ids), "test": len(test_ids)}:
        raise ValueError("Completion record counts differ from feature tables")
    if expected_inventory is not None and counts != dict(expected_inventory):
        raise ValueError(f"Feature inventory differs: {counts}; expected {dict(expected_inventory)}")
    y_train = _targets(cache_path / "targets_train.csv", train_ids)
    for array in (train_ids, train_subjects, x_train, test_ids, test_subjects, x_test, y_train):
        array.flags.writeable = False
    return FeatureCache(cache_path, completion["fingerprint"], schema, names,
                        train_ids, test_ids, train_subjects, test_subjects,
                        x_train, x_test, y_train, groups, completion)


def feature_set_columns(cache: FeatureCache, feature_set: str) -> tuple[str, ...]:
    """Select a union of disjoint groups while preserving cached schema order."""
    if feature_set not in FEATURE_SET_GROUPS:
        raise ValueError(f"Unknown feature set {feature_set!r}; choose from {list(FEATURE_SET_GROUPS)}")
    selected = {name for group in FEATURE_SET_GROUPS[feature_set] for name in cache.groups[group]}
    return tuple(name for name in cache.feature_names if name in selected)


def feature_set_indices(cache: FeatureCache, feature_set: str) -> np.ndarray:
    selected = set(feature_set_columns(cache, feature_set))
    return np.asarray([index for index, name in enumerate(cache.feature_names) if name in selected], dtype=np.int64)


def _create_immutable_json(path: Path, manifest: dict):
    """Publish a fully written manifest exclusively; never replace an old split."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(canonical(manifest) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
    finally:
        os.unlink(temporary)


def load_or_create_split(cache: FeatureCache, path: str | Path, seed: int = 42,
                         validation_subjects: int = 180) -> SubjectSplit:
    """Persist the exact seeded subject partition, refusing every incompatibility."""
    subjects = sorted(set(cache.train_subjects.tolist()))
    if not isinstance(validation_subjects, int) or not 0 < validation_subjects < len(subjects):
        raise ValueError("Validation subject count must be between zero and the full training count")
    shuffled = np.random.default_rng(seed).permutation(subjects)
    validation = sorted(shuffled[:validation_subjects].tolist())
    train = sorted(shuffled[validation_subjects:].tolist())
    val_mask = np.isin(cache.train_subjects, validation)
    validation_indices = np.flatnonzero(val_mask)
    train_indices = np.flatnonzero(~val_mask)
    manifest = {
        "schema_version": 1,
        "strategy": "default_rng_permutation_of_sorted_subject_ids",
        "seed": int(seed),
        "validation_subject_count": validation_subjects,
        "cache_fingerprint": cache.fingerprint,
        "train_inventory_sha256": digest({"ids": cache.train_ids.tolist(), "subjects": cache.train_subjects.tolist()}),
        "train_subjects": train,
        "validation_subjects": validation,
        "train_ids": cache.train_ids[train_indices].tolist(),
        "validation_ids": cache.train_ids[validation_indices].tolist(),
    }
    path = Path(path)
    if not path.exists():
        _create_immutable_json(path, manifest)
    existing = _read_json(path)
    if existing != manifest:
        raise ValueError(f"Existing subject split is immutable and incompatible: {path}")
    train_indices.flags.writeable = False
    validation_indices.flags.writeable = False
    return SubjectSplit(train_indices, validation_indices, manifest, digest(manifest))
