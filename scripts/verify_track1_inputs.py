#!/usr/bin/env python3
"""Verify downloaded Track 1 files against the published experiment inventory.

Uses only the Python standard library; reads no participant values into reports.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def relative_path(value):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Manifest path must be relative and contained: {value!r}")
    return path


def verify_inputs(data_root, manifest_dir):
    data_root, manifest_dir = Path(data_root).resolve(), Path(manifest_dir).resolve()
    lock = read_json(manifest_dir / "provenance.json")
    if lock.get("schema_version") != 1:
        raise ValueError("Unsupported input-provenance schema")
    required = {"input_manifest.json", "external_files.json", "feature_artifact.json",
                "subject_holdout_80_20_seed42.json"}
    if set(lock["file_sha256"]) != required:
        raise ValueError("Incomplete provenance file inventory")
    for name, expected in lock["file_sha256"].items():
        if file_hash(manifest_dir / name) != expected:
            raise ValueError(f"Versioned manifest checksum mismatch: {name}")
    inventory = read_json(manifest_dir / "input_manifest.json")
    external = read_json(manifest_dir / "external_files.json")
    split = read_json(manifest_dir / "subject_holdout_80_20_seed42.json")
    canonical = json.dumps(split, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if hashlib.sha256(canonical).hexdigest() != lock["split_canonical_sha256"]:
        raise ValueError("Frozen split identity mismatch")
    if split["cache_fingerprint"] != lock["feature_fingerprint"]:
        raise ValueError("Frozen split feature identity mismatch")
    groups = {name: {} for name in ("train", "test")}
    expected_files, record_ids = set(), set()
    failures = []
    for entry in inventory:
        path = relative_path(entry["path"])
        group, subject = entry["split"], entry["subject_id"]
        if group not in groups or path != Path(group) / f"{subject}.mat":
            raise ValueError(f"Inconsistent subject/file identity: {path}")
        if path in expected_files or subject in groups[group]:
            raise ValueError(f"Duplicate input file or subject: {path}")
        ids = entry["record_ids"]
        if not ids or len(set(ids)) != len(ids) or record_ids.intersection(ids):
            raise ValueError(f"Empty or duplicate recording inventory: {path}")
        if ids != [f"subject_{subject}_{i}" for i in range(1, len(ids) + 1)]:
            raise ValueError(f"Recording IDs do not follow the supplied loader: {path}")
        expected_files.add(path)
        record_ids.update(ids)
        groups[group][subject] = ids
        local = data_root / path
        if not local.is_file():
            failures.append(f"missing {path}")
        elif local.stat().st_size != entry["size_bytes"] or file_hash(local) != entry["sha256"]:
            failures.append(f"content mismatch {path}")
    actual_files = {p.relative_to(data_root) for group in groups for p in (data_root / group).glob("*.mat")}
    if actual_files - expected_files:
        failures.append(f"unexpected MAT files: {sorted(str(p) for p in actual_files - expected_files)}")
    if set(groups["train"]) & set(groups["test"]):
        raise ValueError("Training and test subjects overlap")
    if set(external) != {"Baseline.py", "Data_Loader.py", "Sample_Submission.csv"}:
        raise ValueError("Incomplete supplied-code/sample-submission inventory")
    for name, expected in external.items():
        local = data_root / relative_path(name)
        if not local.is_file():
            failures.append(f"missing {name}")
        elif local.stat().st_size != expected["size_bytes"] or file_hash(local) != expected["sha256"]:
            failures.append(f"content mismatch {name}")
    if failures:
        raise ValueError("Input verification failed:\n" + "\n".join(failures))
    training = set(split["train_subjects"])
    validation = set(split["validation_subjects"])
    if (len(training) != len(split["train_subjects"]) or len(validation) != len(split["validation_subjects"])
            or training & validation or training | validation != set(groups["train"])):
        raise ValueError("Development subject split is not a disjoint training partition")
    for subjects, key in ((training, "train_ids"), (validation, "validation_ids")):
        expected = [rid for subject in sorted(subjects) for rid in groups["train"][subject]]
        if split[key] != expected:
            raise ValueError(f"Frozen recording split differs from input inventory: {key}")
    with (data_root / "Sample_Submission.csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["ID", "Predicted_SBP", "Predicted_DBP"]:
            raise ValueError("Unexpected sample-submission columns")
        sample_ids = [row["ID"] for row in reader]
    test_ids = [rid for subject in sorted(groups["test"]) for rid in groups["test"][subject]]
    if sample_ids != test_ids:
        raise ValueError("Sample-submission recording IDs/order differ from frozen inventory")
    counts = {"train_subjects": len(groups["train"]), "test_subjects": len(groups["test"]),
              "train_records": sum(map(len, groups["train"].values())), "test_records": len(test_ids),
              "development_train_subjects": len(training), "development_validation_subjects": len(validation),
              "development_train_records": len(split["train_ids"]),
              "development_validation_records": len(split["validation_ids"])}
    if counts != lock["expected_inventory"]:
        raise ValueError(f"Unexpected inventory counts: {counts}")
    return {"status": "passed", "inventory": counts, "verified_mat_files": len(inventory),
            "verified_external_files": sorted(external), "feature_fingerprint": lock["feature_fingerprint"],
            "split_canonical_sha256": lock["split_canonical_sha256"],
            "provenance_sha256": file_hash(manifest_dir / "provenance.json")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/bhi-2026-data-challenge-competition-track1")
    parser.add_argument("--manifest-dir", type=Path, default=ROOT / "reproducibility/track1")
    parser.add_argument("--output", type=Path, help="Optional new JSON verification report; existing files are refused")
    args = parser.parse_args(argv)
    try:
        result = verify_inputs(args.data_root, args.manifest_dir)
        text = json.dumps(result, indent=2) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x") as handle:
                handle.write(text)
        print(text, end="")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
