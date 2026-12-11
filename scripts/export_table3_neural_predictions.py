#!/usr/bin/env python3
"""Export the frozen report N08 ensemble on target-free competition test rows.

Reuses development best checkpoints and their 720-subject preprocessing. Only
per-record normalized beat pools are reused from the earlier full-data test
bundle; its fitted context and target transforms are never used for prediction.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch

from bp_monitor_att_fusion import beat_engine, engine
from bp_monitor_att_fusion.beat_data import BeatRecord, prepare_beat_partition
from bp_monitor_att_fusion.data import PreparedPartition, _transform_arrays
from bp_monitor_att_fusion.mean_beat_final_data import _load_partition
from bp_monitor_hybrid.runtime import load_upstream
from bp_monitor_report.classical_data import add_metadata_features

PARENT = ROOT / "data/processed/track1/hybrid_upstream/f746ab28e8401e7d538bb82906e7c9b96823f74d1fba91f52c5233b0379d5d72"
BEATS = ROOT / "data/processed/track1/att_fusion/beat_sequence_v1/bs2_guarded_full_v3"
STUDY = ROOT / "results/track1/att_fusion/beat_sequence_v1/bs4_20261016_gpu_v1"
STATE = ROOT / "results/track1/att_fusion/beat_sequence_v1/bs2_prepared_v1/preprocessing.json"
TEST = ROOT / "results/track1/att_fusion/m6_mean_beat_final_v1/20261016_full_refit_v3/prepared"
DATA = ROOT / "data/bhi-2026-data-challenge-competition-track1"
DEFAULT_OUTPUT = ROOT / "results/track1/table3_submissions/20261030"
EPOCHS = {0: 11, 1: 23, 2: 9}


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def reference(path):
    return {"path": str(path), "sha256": digest(path)}


def checked_file(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError("Saved source checksum differs: " + str(path))
    return {"path": str(path), "sha256": actual}


def validation_beats(frame):
    """Read only the labelled shards needed for the requested replay rows."""
    manifest = read_json(BEATS / "manifest.json")
    wanted = set(frame.ID)
    records, sources = {}, []
    for subject in frame.pid.unique():
        name = f"subject_{subject}.npz"
        path = BEATS / "parts" / name
        sources.append(checked_file(path, manifest["shards"][name]["sha256"]))
        with np.load(path, allow_pickle=False) as archive:
            rows = [json.loads(str(value)) for value in archive["rows"]]
            offsets = archive["offsets"]
            packed = {key: archive[key] for key in
                      ("windows", "centers", "quality_scores", "quality_pass", "effective_mask")}
            for index, row in enumerate(rows):
                if row["ID"] not in wanted:
                    continue
                sl = slice(int(offsets[index]), int(offsets[index + 1]))
                records[row["ID"]] = BeatRecord(
                    row["ID"], row["subject_id"],
                    *(packed[key][sl].copy() for key in
                      ("windows", "centers", "quality_scores", "quality_pass", "effective_mask")),
                    row["available"], row["reference_mode"], row["fallback"], row["failure_reason"])
    return records, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--validation-rows", type=int, default=32,
                        help="First saved validation rows to replay, from 1 to 724")
    args = parser.parse_args()
    if not 1 <= args.validation_rows <= 724:
        parser.error("--validation-rows must be from 1 to 724")
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / "neural_raw.npz"
    provenance_path = args.output / "neural_provenance.json"
    if output.exists() or provenance_path.exists():
        raise ValueError("Use a fresh output directory; existing neural exports are retained")

    started = time.monotonic()
    backend = engine.configure_backend(args.device)
    state = read_json(STATE)
    if (state["training_rows"], state["training_subjects"]) != (2896, 720):
        raise ValueError("Expected the frozen development-training preprocessing")
    source_refs = {"preprocessing": reference(STATE), "script": reference(Path(__file__)),
                   "test_pool_manifest": reference(TEST / "manifest.json"),
                   "labelled_beat_manifest": reference(BEATS / "manifest.json")}
    parent_manifest = read_json(PARENT / "manifest.json")
    for name in ("features.csv", "templates.npz"):
        source_refs[name] = checked_file(PARENT / name, parent_manifest["files"][name])
    test_manifest = read_json(TEST / "manifest.json")
    for name in ("test.npz", "test_metadata.json"):
        source_refs[name] = checked_file(TEST / name, test_manifest["files"][name])

    upstream = load_upstream(DATA)
    original = pd.read_csv(PARENT / "features.csv", dtype={"ID": str, "pid": str, "med_type": str})
    frame = add_metadata_features(original)
    for name in upstream.common.SIGNAL:
        if name not in frame:
            frame[name] = np.nan
    sample_ids = pd.read_csv(DATA / "Sample_Submission.csv", dtype={"ID": str}).ID.tolist()
    with np.load(STUDY / "inputs.npz", allow_pickle=False) as saved:
        validation_ids = saved["validation_ids"].tolist()[:args.validation_rows]
        validation_targets = saved["validation_targets"][:args.validation_rows].copy()
    lookup = {rid: index for index, rid in enumerate(frame.ID)}
    if len(lookup) != len(frame) or set(sample_ids) != set(frame.loc[frame.split == "test", "ID"]):
        raise ValueError("Source test identities differ from the official submission")
    test_frame = frame.iloc[[lookup[rid] for rid in sample_ids]].reset_index(drop=True)
    validation_frame = frame.iloc[[lookup[rid] for rid in validation_ids]].reset_index(drop=True)
    if not test_frame[["sbp", "dbp"]].isna().all().all():
        raise ValueError("Competition test features must be target-free")
    if not np.array_equal(validation_frame[["sbp", "dbp"]].to_numpy(), validation_targets):
        raise ValueError("Saved validation row/target alignment differs")
    with np.load(PARENT / "templates.npz", allow_pickle=False) as archive:
        templates = {name: archive[name] for name in ("ppg", "ecg", "acc")}
    def context(rows, labelled):
        indices = [lookup[rid] for rid in rows.ID]
        values = rows if labelled else rows.drop(columns=["sbp", "dbp"])
        arrays = _transform_arrays(upstream, values,
                    {name: values_[indices] for name, values_ in templates.items()}, state)
        return PreparedPartition("validation", tuple(rows.ID), tuple(rows.pid), arrays)

    test_context = context(test_frame, False)
    cached_test = _load_partition(TEST, "test")
    if tuple(sample_ids) != cached_test.ids or tuple(test_frame.pid) != cached_test.subjects:
        raise ValueError("Test beat pools are not in the official recording order")
    if not torch.equal(cached_test.context.arrays["ecg_ok"], test_context.arrays["ecg_ok"]):
        raise ValueError("Cached beat/context availability differs")
    # The original sampler accepts a validation alias, also used by the earlier
    # target-free final inference adapter. No validation labels are supplied.
    test = replace(cached_test, context=test_context)
    records, source_refs["validation_beat_shards"] = validation_beats(validation_frame)
    validation = prepare_beat_partition(context(validation_frame, True), records)
    del templates, records, cached_test
    print(json.dumps({"prepared_test_rows": len(test.ids), "validation_replay_rows": len(validation.ids),
                      "device": backend["device"], "preparation_seconds": time.monotonic() - started}), flush=True)

    test_predictions, validation_predictions, receipts = [], [], []
    for seed, epoch in EPOCHS.items():
        seed_started = time.monotonic()
        fit = STUDY / "fits/mean_beat_embeddings" / f"seed{seed}"
        manifest = read_json(fit / "manifest.json")
        if (manifest["best_epoch"] != epoch or manifest["epochs"] != 32
                or manifest["max_lr"] != .002 or manifest["target_state"] != state):
            raise ValueError("Frozen N08 checkpoint policy or preprocessing differs")
        model = beat_engine.load_checkpoint(fit / "best.pt", device=backend["device"])
        validation_values = beat_engine.predict(model, validation, state, device=backend["device"])
        with np.load(fit / "predictions.npz", allow_pickle=False) as saved:
            expected = saved["validation"][epoch - 1, :args.validation_rows].copy()
        maximum = float(np.max(np.abs(validation_values.astype(np.float64) - expected)))
        # CPU and historical GPU forwards may differ slightly; retain the
        # measured discrepancy without changing any weights or inputs.
        if maximum > .01:
            raise ValueError(f"Material saved-validation replay difference: {maximum} mmHg")
        values = beat_engine.predict(model, test, state, device=backend["device"])
        test_predictions.append(values)
        validation_predictions.append(validation_values)
        receipt = {"seed": seed, "epoch": epoch, "checkpoint": reference(fit / "best.pt"),
                   "fit_manifest": reference(fit / "manifest.json"),
                   "validation_predictions": reference(fit / "predictions.npz"),
                   "validation_replay_rows": args.validation_rows,
                   "validation_max_absolute_difference_mmhg": maximum,
                   "validation_saved_metrics": beat_engine.metrics(expected, validation_targets),
                   "validation_replay_metrics": beat_engine.metrics(validation_values, validation_targets),
                   "elapsed_seconds": time.monotonic() - seed_started}
        receipts.append(receipt)
        print(json.dumps(receipt), flush=True)
        del model

    per_seed = np.stack(test_predictions)
    ensemble = per_seed.mean(axis=0, dtype=np.float64)
    np.savez_compressed(output, ids=np.asarray(sample_ids, str),
        subjects=np.asarray(test_frame.pid, str), rounds=test_frame["round"].to_numpy(np.int64),
        seeds=np.asarray(list(EPOCHS), np.int64), epochs=np.asarray(list(EPOCHS.values()), np.int64),
        per_seed=per_seed, predictions=ensemble, target_order=np.asarray(["SBP", "DBP"]),
        validation_ids=np.asarray(validation_ids, str), validation_targets=validation_targets,
        validation_per_seed=np.stack(validation_predictions))
    provenance = {"method": "N08-01", "architecture": "mean_beat_embeddings", "seeds": list(EPOCHS),
        "checkpoint_policy": "best_validation_selected", "epochs": EPOCHS,
        "training_budget_epochs": 32, "maximum_learning_rate": .002,
        "training_rows": 2896, "training_subjects": 720, "test_rows": len(test.ids),
        "test_subjects": len(set(test.subjects)), "target_order": ["SBP", "DBP"],
        "backend": backend, "source_files": source_refs, "per_seed": receipts,
        "test_beat_reuse": "Per-record normalized pools and their availability only; all context tensors rebuilt with the unchanged development-training preprocessing.",
        "test_sampler_alias": "validation, target-free inference only",
        "aggregation": "Five standardized views averaged in float32; inverse target transform in float32; seeds 0,1,2 averaged in float64.",
        "test_targets_used": False, "training_performed": False, "optimizer_updates": 0,
        "validation_max_absolute_difference_mmhg": max(x["validation_max_absolute_difference_mmhg"] for x in receipts),
        "validation_replay_tolerance_mmhg": .01, "prediction_output": reference(output),
        "elapsed_seconds": time.monotonic() - started}
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"output": str(output), "provenance": str(provenance_path),
                      "elapsed_seconds": provenance["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
