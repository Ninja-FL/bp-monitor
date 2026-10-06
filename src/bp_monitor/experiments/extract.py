"""Resumable subject-parallel extraction with complete provenance and audits."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
import logging
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from tqdm import tqdm
import yaml

from bp_monitor.data.track1 import load_subject, load_targets
from bp_monitor.features.pipeline import extract_record, feature_schema
from bp_monitor.experiments.provenance import (
    atomic_json, deterministic_gzip_text, environment, file_hash, fingerprint,
    open_text, read_shard, write_shard,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def source_manifest(root=PROJECT_ROOT):
    files = sorted((root / "src/bp_monitor").rglob("*.py"))
    files += [root / "scripts/extract_track1_features.py"]
    for name in ("THIRD_PARTY_NOTICES.md", "licenses/bp-benchmark-MIT.txt"):
        if (root / name).exists():
            files.append(root / name)
    return {str(path.relative_to(root)): file_hash(path) for path in files}


def resolve_config(args):
    config_path = Path(args.config).resolve()
    with config_path.open() as stream:
        cfg = yaml.safe_load(stream)
    required = {"feature_set", "schema_version", "data_root", "sampling_rates", "processing", "execution", "expected_inventory"}
    if set(cfg) != required:
        raise ValueError(f"Configuration keys must be {sorted(required)}")
    if cfg["schema_version"] != 1 or not cfg["feature_set"].replace("_", "").isalnum():
        raise ValueError("Invalid feature-set name or unsupported schema version")
    if set(cfg["sampling_rates"]) != {"ppg_ecg_hz", "accel_hz"}:
        raise ValueError("Both native sampling rates must be specified")
    if cfg["sampling_rates"] != {"ppg_ecg_hz": 500, "accel_hz": 100}:
        raise ValueError("The Track 1 reader uses native 500 Hz PPG/ECG and 100 Hz acceleration")
    validate_processing(cfg["processing"])
    data_root = Path(args.data_root or cfg["data_root"])
    cfg["data_root"] = str((PROJECT_ROOT / data_root).resolve() if not data_root.is_absolute() else data_root.resolve())
    execution = cfg["execution"]
    execution["workers"] = args.workers if args.workers is not None else min(execution.get("workers", 4), os.cpu_count() or 1)
    if args.no_progress:
        execution["progress"] = False
    if args.train_only:
        execution["train_only"] = True
    if args.limit_train_subjects is not None:
        execution["limit_train_subjects"] = args.limit_train_subjects
    execution["resume"] = args.resume
    if execution["workers"] < 1 or (execution["limit_train_subjects"] is not None and execution["limit_train_subjects"] < 1):
        raise ValueError("Worker count and subject limit must be positive")
    return cfg


def validate_processing(config):
    required = {
        "filter_order", "ppg_filter_hz", "ecg_detection_filter_hz", "ecg_refinement_filter_hz",
        "edge_seconds", "derivative_window_seconds", "derivative_polyorder", "peak_distance_seconds",
        "peak_prominence_fraction", "pulse_duration_seconds", "min_aggregate_values", "denominator_epsilon",
        "notch_delay_seconds", "notch_max_phase", "notch_prominence", "notch_depth",
        "spectrum_window_seconds", "spectrum_overlap", "template_points", "qrs_average_seconds",
        "qrs_threshold_iqr", "ecg_refine_seconds", "rr_duration_seconds", "pat_range_seconds",
    }
    if set(config) != required:
        raise ValueError(f"Processing config keys differ: missing={required-set(config)}, unknown={set(config)-required}")
    for name in ("ppg_filter_hz", "ecg_detection_filter_hz", "ecg_refinement_filter_hz", "pulse_duration_seconds", "rr_duration_seconds", "pat_range_seconds"):
        value = config[name]
        if not isinstance(value, list) or len(value) != 2 or not np.isfinite(value).all() or not 0 < value[0] < value[1]:
            raise ValueError(f"Invalid increasing positive range: {name}")
        if name.endswith("filter_hz") and value[1] >= 250:
            raise ValueError(f"Filter cutoff exceeds Nyquist frequency: {name}")
    for name in required - {"ppg_filter_hz", "ecg_detection_filter_hz", "ecg_refinement_filter_hz", "pulse_duration_seconds", "rr_duration_seconds", "pat_range_seconds"}:
        if not isinstance(config[name], (int, float)) or not np.isfinite(config[name]) or config[name] < 0:
            raise ValueError(f"Invalid numeric processing parameter: {name}")
    for name in ("filter_order", "min_aggregate_values", "template_points", "derivative_polyorder"):
        if int(config[name]) != config[name] or config[name] < (3 if name == "template_points" else 1):
            raise ValueError(f"Invalid positive integer parameter: {name}")
    for name in ("derivative_window_seconds", "peak_distance_seconds", "denominator_epsilon", "spectrum_window_seconds", "qrs_average_seconds"):
        if config[name] <= 0:
            raise ValueError(f"Parameter must be positive: {name}")
    if not 0 <= config["spectrum_overlap"] < 1 or not 0 < config["notch_max_phase"] < 1:
        raise ValueError("Spectrum overlap/notch phase outside valid range")


def collect_inputs(cfg):
    root = Path(cfg["data_root"])
    train = sorted((root / "train").glob("*.mat"))
    test = sorted((root / "test").glob("*.mat"))
    if not train or (not cfg["execution"]["train_only"] and not test):
        raise ValueError("Missing or empty train/test directory")
    if {path.stem for path in train} & {path.stem for path in test}:
        raise ValueError("Training and test subjects overlap")
    limit = cfg["execution"]["limit_train_subjects"]
    if limit is not None:
        if limit > len(train):
            raise ValueError("Subject limit exceeds available training subjects")
        selected = np.random.default_rng(cfg["execution"]["seed"]).choice(len(train), limit, replace=False)
        train = [train[index] for index in sorted(selected)]
    expected = cfg["expected_inventory"]
    if limit is None and len(train) != expected["train_subjects"]:
        raise ValueError("Training subject inventory differs from configuration")
    if not cfg["execution"]["train_only"] and len(test) != expected["test_subjects"]:
        raise ValueError("Test subject inventory differs from configuration")
    paths = [("train", path) for path in train]
    if not cfg["execution"]["train_only"]:
        paths += [("test", path) for path in test]
    inputs = []
    for split, path in tqdm(paths, desc="Hashing input files", unit="subject", disable=not cfg["execution"]["progress"]):
        inputs.append({"split": split, "subject_id": path.stem, "path": str(path.relative_to(root)),
                       "size_bytes": path.stat().st_size, "sha256": file_hash(path)})
    return inputs


def process_subject(path, item, scientific):
    started = time.perf_counter()
    if file_hash(path) != item["sha256"]:
        raise ValueError(f"Input changed during extraction: {path}")
    records = load_subject(path)
    if not records:
        raise ValueError(f"No recording rounds in {path}")
    rows, diagnostics = [], []
    for record in records:
        row, quality, _ = extract_record(record, scientific)
        rows.append(row)
        diagnostics.append(quality)
    targets = load_targets(path, len(records)) if item["split"] == "train" else []
    if file_hash(path) != item["sha256"]:
        raise ValueError(f"Input changed while processing subject: {path}")
    return {"input_sha256": item["sha256"], "split": item["split"],
            "subject_id": item["subject_id"], "rows": rows, "diagnostics": diagnostics,
            "targets": targets, "elapsed_seconds": time.perf_counter() - started}


def shard_path(cache, item):
    return cache / "shards" / item["split"] / (item["subject_id"] + ".json")


def validate_payload(payload, item, schema):
    rows = payload["rows"]
    expected_ids = [f"subject_{item['subject_id']}_{index}" for index in range(1, len(rows) + 1)]
    if not rows or [row["ID"] for row in rows] != expected_ids:
        raise ValueError(f"Invalid recording inventory in checkpoint: {item['path']}")
    if payload["split"] != item["split"] or payload["subject_id"] != item["subject_id"]:
        raise ValueError("Checkpoint subject identity mismatch")
    columns = set(schema["index_columns"]) | {field["name"] for field in schema["features"]}
    if any(set(row) != columns or row["subject_id"] != item["subject_id"] for row in rows):
        raise ValueError("Checkpoint schema or subject mismatch")
    if [diag["ID"] for diag in payload["diagnostics"]] != expected_ids:
        raise ValueError("Checkpoint diagnostic inventory mismatch")
    if item["split"] == "train" and [target["id"] for target in payload["targets"]] != expected_ids:
        raise ValueError("Checkpoint target inventory mismatch")


def publish_tables(cache, inputs, identity, schema, cfg):
    """Validate all shards before atomically publishing any final tables."""
    counts, ids = {"train": 0, "test": 0}, {"train": [], "test": []}
    for item in inputs:
        payload = read_shard(shard_path(cache, item), identity, item["sha256"])
        validate_payload(payload, item, schema)
        ids[item["split"]].extend(row["ID"] for row in payload["rows"])
        item["record_ids"] = [row["ID"] for row in payload["rows"]]
    for split in counts:
        counts[split] = len(ids[split])
        if len(set(ids[split])) != counts[split]:
            raise ValueError(f"Duplicate {split} recording IDs")
    expected = cfg["expected_inventory"]
    if cfg["execution"]["limit_train_subjects"] is None and counts["train"] != expected["train_records"]:
        raise ValueError("Training recording inventory differs from configuration")
    if not cfg["execution"]["train_only"]:
        with (Path(cfg["data_root"]) / "Sample_Submission.csv").open(newline="") as stream:
            sample_ids = [row["ID"] for row in csv.DictReader(stream)]
        if ids["test"] != sample_ids or counts["test"] != expected["test_records"]:
            raise ValueError("Test recording IDs/order differ from the sample submission")
    columns = schema["index_columns"] + [entry["name"] for entry in schema["features"]]
    for split in ("train", "test"):
        path = cache / f"features_{split}.csv.gz"
        temp = path.with_suffix(".tmp")
        with deterministic_gzip_text(temp) as stream:
            writer = csv.DictWriter(stream, columns)
            writer.writeheader()
            for item in inputs:
                if item["split"] == split:
                    payload = read_shard(shard_path(cache, item), identity, item["sha256"])
                    writer.writerows(payload["rows"])
        os.replace(temp, path)
    targets = cache / "targets_train.csv"
    with targets.with_suffix(".tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ["ID", "SBP", "DBP"])
        writer.writeheader()
        for item in inputs:
            if item["split"] == "train":
                payload = read_shard(shard_path(cache, item), identity, item["sha256"])
                writer.writerows({"ID": target["id"], "SBP": target["SBP"], "DBP": target["DBP"]}
                                 for target in payload["targets"])
    os.replace(targets.with_suffix(".tmp"), targets)
    diag_path = cache / "quality_diagnostics.jsonl.gz"
    with deterministic_gzip_text(diag_path.with_suffix(".tmp")) as stream:
        for item in inputs:
            payload = read_shard(shard_path(cache, item), identity, item["sha256"])
            for diag in payload["diagnostics"]:
                stream.write(json.dumps({"split": item["split"], **diag}, allow_nan=False) + "\n")
    os.replace(diag_path.with_suffix(".tmp"), diag_path)
    atomic_json(cache / "input_manifest.json", inputs)
    return counts


def verify_completed(cache, identity):
    completion = json.loads((cache / "completion.json").read_text())
    if completion["fingerprint"] != identity:
        raise ValueError("Completed artifact fingerprint mismatch")
    for name, checksum in completion["file_sha256"].items():
        if file_hash(cache / name) != checksum:
            raise ValueError(f"Completed artifact checksum mismatch: {name}")
    return completion


def verify_completed_inventory(cache, cfg):
    """Recheck current inventory and submission constraints when reusing tables.

    These validation constraints do not define feature values and therefore are
    not part of the feature fingerprint. They must still hold for every new run.
    """
    ids, subjects = {}, {}
    for split in ("train", "test"):
        with open_text(cache / f"features_{split}.csv.gz") as stream:
            rows = list(csv.DictReader(stream))
        ids[split] = [row["ID"] for row in rows]
        subjects[split] = {row["subject_id"] for row in rows}
        if len(set(ids[split])) != len(ids[split]):
            raise ValueError(f"Duplicate {split} recording IDs in completed artifact")
    if subjects["train"] & subjects["test"]:
        raise ValueError("Training and test subjects overlap in completed artifact")
    counts = {split: len(values) for split, values in ids.items()}
    expected = cfg["expected_inventory"]
    limit = cfg["execution"]["limit_train_subjects"]
    train_subject_count = expected["train_subjects"] if limit is None else limit
    if len(subjects["train"]) != train_subject_count or not counts["train"]:
        raise ValueError("Completed artifact training subject inventory differs from configuration")
    if limit is None and counts["train"] != expected["train_records"]:
        raise ValueError("Completed artifact training recording inventory differs from configuration")
    if cfg["execution"]["train_only"]:
        if counts["test"]:
            raise ValueError("Training-only extraction cannot reuse an artifact containing test records")
    else:
        if len(subjects["test"]) != expected["test_subjects"] or counts["test"] != expected["test_records"]:
            raise ValueError("Completed artifact test inventory differs from configuration")
        with (Path(cfg["data_root"]) / "Sample_Submission.csv").open(newline="") as stream:
            sample_ids = [row["ID"] for row in csv.DictReader(stream)]
        if ids["test"] != sample_ids:
            raise ValueError("Completed artifact test IDs/order differ from the current sample submission")
    return counts


def acquire_lock(cache, run_id, resume):
    path = cache / "active.lock"
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        lock = json.loads(path.read_text())
        try:
            os.kill(int(lock["pid"]), 0)
        except ProcessLookupError:
            if not resume:
                raise ValueError("Interrupted extraction found; use --resume") from None
            path.unlink()
            return acquire_lock(cache, run_id, False)
        raise ValueError(f"Another extraction owns this artifact: {lock}") from None
    with os.fdopen(descriptor, "w") as stream:
        json.dump({"pid": os.getpid(), "run_id": run_id}, stream)
    return path


def run(cfg):
    started = time.perf_counter()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    result_dir = PROJECT_ROOT / "results/track1/feature_extraction" / run_id
    report_dir = PROJECT_ROOT / "reports/track1/feature_extraction" / run_id
    result_dir.mkdir(parents=True, exist_ok=False)
    logger = logging.getLogger("bp_monitor.extract." + run_id)
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(result_dir / "execution.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    lock = None
    try:
        atomic_json(result_dir / "status.json", {"status": "running", "run_id": run_id})
        (result_dir / "resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        env, sources, schema = environment(), source_manifest(), feature_schema()
        atomic_json(result_dir / "environment.json", env)
        atomic_json(result_dir / "source_manifest.json", sources)
        for name in sources:
            destination = result_dir / "source" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(PROJECT_ROOT / name, destination)
        logger.info("Hashing selected inputs")
        inputs = collect_inputs(cfg)
        scientific = {key: cfg[key] for key in ("feature_set", "schema_version", "sampling_rates", "processing")}
        identity = fingerprint(scientific, schema, sources, inputs, env)
        cache = PROJECT_ROOT / "data/processed/track1/features" / cfg["feature_set"] / identity
        existed = cache.exists()
        cache.mkdir(parents=True, exist_ok=True)
        atomic_json(result_dir / "artifact_reference.json", {"fingerprint": identity, "path": str(cache), "report_path": str(report_dir)})
        print(f"Run: {result_dir}\nFeature artifact: {cache}", flush=True)
        if existed and not cfg["execution"]["resume"]:
            raise ValueError("Artifact already exists. Use --resume to verify/reuse it.")
        lock = acquire_lock(cache, run_id, cfg["execution"]["resume"])
        if (cache / "completion.json").exists():
            completion = verify_completed(cache, identity)
            counts = verify_completed_inventory(cache, cfg)
            if counts != completion["record_counts"]:
                raise ValueError("Completed artifact record counts differ from its completion manifest")
            logger.info("Verified and reused completed feature artifact")
        else:
            atomic_json(cache / "scientific_config.json", scientific)
            atomic_json(cache / "feature_schema.json", schema)
            atomic_json(cache / "provenance.json", {"fingerprint": identity, "sources": sources,
                                                     "environment": env, "inputs": inputs})
            pending, resumed = [], 0
            for item in inputs:
                path = shard_path(cache, item)
                if path.exists():
                    payload = read_shard(path, identity, item["sha256"])
                    validate_payload(payload, item, schema)
                    resumed += 1
                else:
                    pending.append(item)
            logger.info("Subjects: %d resumed, %d pending", resumed, len(pending))
            progress = tqdm(total=len(inputs), initial=resumed, desc="Extracting features", unit="subject", disable=not cfg["execution"]["progress"])

            def save(item, payload):
                validate_payload(payload, item, schema)
                write_shard(shard_path(cache, item), payload, identity)
                logger.info("Completed %s/%s: %d records in %.2fs", item["split"], item["subject_id"], len(payload["rows"]), payload["elapsed_seconds"])
                progress.update()

            try:
                if cfg["execution"]["workers"] == 1:
                    for item in pending:
                        save(item, process_subject(str(Path(cfg["data_root"]) / item["path"]), item, scientific))
                else:
                    with ProcessPoolExecutor(max_workers=cfg["execution"]["workers"], mp_context=multiprocessing.get_context("spawn")) as pool:
                        jobs = {pool.submit(process_subject, str(Path(cfg["data_root"]) / item["path"]), item, scientific): item for item in pending}
                        for future in as_completed(jobs):
                            save(jobs[future], future.result())
            finally:
                progress.close()
            if source_manifest() != sources:
                raise ValueError("Extractor source changed during this run; rerun with a new fingerprint")
            counts = publish_tables(cache, inputs, identity, schema, cfg)
            names = ["features_train.csv.gz", "features_test.csv.gz", "targets_train.csv", "quality_diagnostics.jsonl.gz",
                     "feature_schema.json", "scientific_config.json", "provenance.json", "input_manifest.json"]
            completion = {"fingerprint": identity, "record_counts": counts, "feature_count": schema["feature_count"],
                          "file_sha256": {name: file_hash(cache / name) for name in names},
                          "created_by_run": run_id}
            atomic_json(cache / "completion.json", completion)
        logger.info("Generating aggregate report and annotated training examples")
        from bp_monitor.experiments.reporting import build_report
        summary = build_report(cache, report_dir, cfg, scientific, time.perf_counter() - started)
        status = {"status": "complete", "run_id": run_id, "fingerprint": identity,
                  "cache_path": str(cache), "report_path": str(report_dir / "report.md"),
                  "record_counts": counts, "feature_count": schema["feature_count"],
                  "elapsed_seconds": time.perf_counter() - started}
        atomic_json(result_dir / "status.json", status)
        atomic_json(result_dir / "metrics.json", summary)
        logger.info("Complete: %s", status)
        print(json.dumps(status, indent=2), flush=True)
        return status
    except BaseException as error:
        logger.exception("Extraction failed")
        atomic_json(result_dir / "status.json", {"status": "failed", "run_id": run_id,
                    "error": str(error), "elapsed_seconds": time.perf_counter() - started})
        raise
    finally:
        if lock is not None:
            lock.unlink(missing_ok=True)
        handler.close()
        logger.removeHandler(handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs/features/track1_core_v1.yaml"))
    parser.add_argument("--data-root")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--resume", action="store_true", help="Verify and reuse compatible subject checkpoints or completed artifacts")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--limit-train-subjects", type=int, help="Select a reproducible seeded training subset")
    parser.add_argument("--train-only", action="store_true", help="Use training data only, for pilot review")
    args = parser.parse_args(argv)
    run(resolve_config(args))
    return 0
