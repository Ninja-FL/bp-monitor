#!/usr/bin/env python3
"""Export three existing full-900 Mean Beats fits as raw per-record predictions.

The seed subset is fixed at 1000, 1001, 1002, the first three registered full-data
seeds. No fitting, checkpoint selection, subject averaging, or round correction
is performed. The historical five-seed run remains unchanged.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1000, 1001, 1002)
SOURCE_RUN = ROOT / "results/track1/att_fusion/m6_mean_beat_final_v2/20261016_full_refit_r2"
DEVELOPMENT = ROOT / "results/track1/att_fusion/beat_sequence_v1/bs4_20261016_gpu_v1/fits/mean_beat_embeddings"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def reference(path, expected=None):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    result = {"path": str(path), "sha256": digest.hexdigest()}
    require(expected is None or result["sha256"] == expected, f"Checksum mismatch: {path}")
    return result


def read_frame(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def alignment(ids, desired):
    require(len(set(ids)) == len(ids) and len(set(desired)) == len(desired), "Duplicate recording IDs")
    require(set(ids) == set(desired), "Recording populations differ")
    lookup = {record_id: i for i, record_id in enumerate(ids)}
    return np.asarray([lookup[record_id] for record_id in desired])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, default=SOURCE_RUN)
    parser.add_argument("--sample-submission", type=Path,
                        default=ROOT / "data/bhi-2026-data-challenge-competition-track1/Sample_Submission.csv")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "results/track1/final900_record_independent_20261031")
    args = parser.parse_args()
    run = args.source_run.resolve()
    output = args.output_dir.resolve()
    destinations = [output / "neural_raw.npz", output / "neural_provenance.json"]
    require(not any(path.exists() for path in destinations), "Neural output already exists; use a fresh output directory")

    complete = read_json(run / "complete.json")
    require(complete["status"] == "complete" and not complete["test_targets_used"], "Incomplete or target-using source")
    require(complete["method"] == "m6_mean_beat_final_v2", "Unexpected source method")
    source_refs = {name: reference(ROOT / name, expected)
                   for name, expected in complete["source_hashes"].items()}

    def run_reference(relative):
        return reference(run / relative, complete["files"][relative])

    prepared_ref = run_reference("prepared.json")
    prepared_receipt = read_json(prepared_ref["path"])
    prepared = Path(prepared_receipt["path"])
    prepared_manifest_ref = reference(prepared / "manifest.json", prepared_receipt["manifest_sha256"])
    prepared_manifest = read_json(prepared_manifest_ref["path"])
    require(prepared_manifest["status"] == "complete" and not prepared_manifest["test_targets_present"],
            "Prepared source is incomplete or contains test targets")
    prepared_refs = {name: reference(prepared / name, prepared_manifest["files"][name])
                     for name in ("preprocessing.json", "train_frame.csv", "test_frame.csv")}
    preprocessing = read_json(prepared / "preprocessing.json")
    require((preprocessing["training_subjects"], preprocessing["training_rows"]) == (900, 3620),
            "Preprocessing was not fitted on all labelled subjects")
    require(preprocessing["bp_scale"] == 12.0, "Unexpected BP scale")
    train_columns, train_rows = read_frame(prepared / "train_frame.csv")
    test_columns, test_rows = read_frame(prepared / "test_frame.csv")
    require(all(key in train_columns for key in ("sbp", "dbp"))
            and not any(key in test_columns for key in ("sbp", "dbp")), "Invalid target availability")
    train_ids = [row["ID"] for row in train_rows]
    train_subjects = [row["pid"] for row in train_rows]
    test_ids = [row["ID"] for row in test_rows]
    test_subjects = [row["pid"] for row in test_rows]
    require((len(train_rows), len(set(train_subjects)), len(test_rows), len(set(test_subjects)))
            == (3620, 900, 401, 100), "Full-data population mismatch")
    require(not set(train_subjects) & set(test_subjects), "Train/test subjects overlap")
    targets = np.asarray([[float(row["sbp"]), float(row["dbp"])] for row in train_rows])
    centre = np.asarray(preprocessing["bp_center"], np.float32)
    require(np.isfinite(targets).all() and np.array_equal(targets.mean(0).astype(np.float32), centre),
            "Target centre differs from full-training statistics")

    columns, sample_rows = read_frame(args.sample_submission)
    require(columns == ["ID", "Predicted_SBP", "Predicted_DBP"], "Official submission columns differ")
    ids = np.asarray([row["ID"] for row in sample_rows], str)
    require(len(ids) == 401, "Official test population differs")
    frame_order = alignment(test_ids, ids)
    subjects = np.asarray(test_subjects, str)[frame_order]
    rounds = np.asarray([int(row["round"]) for row in test_rows], np.int64)[frame_order]

    prediction_manifest_ref = run_reference("predictions/manifest.json")
    prediction_manifest = read_json(prediction_manifest_ref["path"])
    require(prediction_manifest["status"] == "complete"
            and prediction_manifest["seeds"] == [1000, 1001, 1002, 1003, 1004]
            and prediction_manifest["fitting_updates"] == 0, "Unexpected saved prediction provenance")
    require(prediction_manifest["train_ids"] == train_ids
            and prediction_manifest["test_ids"] == test_ids, "Saved prediction identities differ")
    prediction_order = alignment(prediction_manifest["test_ids"], ids)
    per_seed, seed_records = [], []
    for seed in SEEDS:
        fit_relative = f"fits/seed{seed}"
        fit_manifest_ref = run_reference(fit_relative + "/manifest.json")
        fit = read_json(fit_manifest_ref["path"])
        require(fit["status"] == "complete" and fit["variant"] == "mean_beat_embeddings"
                and fit["seed"] == seed and fit["epochs"] == 11 and fit["schedule_epochs"] == 32
                and fit["completed_steps"] == 627 and fit["selection"] == "fixed_epoch_no_validation"
                and not fit["test_labels_used"] and not fit["validation_labels_used"]
                and not fit["qa_synthetic"] and not fit["imported_checkpoint"], "Unexpected neural fit")
        require(fit["partitions"]["train"]["ids"] == train_ids
                and fit["partitions"]["test"]["ids"] == test_ids
                and fit["partitions"]["train"]["subjects"] == train_subjects
                and fit["partitions"]["test"]["subjects"] == test_subjects, "Fit population alignment differs")
        checkpoint_ref = run_reference(fit_relative + "/final.pt")
        require(checkpoint_ref["sha256"] == fit["files"]["final.pt"], "Checkpoint differs from fit manifest")
        saved_ref = run_reference(f"predictions/seed{seed}.npz")
        saved_receipt_ref = run_reference(f"predictions/seed{seed}.json")
        saved_receipt = read_json(saved_receipt_ref["path"])
        require(saved_receipt["file_sha256"] == saved_ref["sha256"]
                and saved_receipt["model_sha256"] == checkpoint_ref["sha256"]
                and saved_receipt["seed"] == seed, "Saved predictions do not bind to the expected checkpoint")
        with np.load(saved_ref["path"], allow_pickle=False) as archive:
            raw, views = archive["test"], archive["test_views"]
            require(raw.shape == (401, 2) and raw.dtype == np.float32
                    and views.shape == (5, 401, 2) and views.dtype == np.float32
                    and np.isfinite(raw).all() and np.isfinite(views).all(), "Invalid saved test prediction arrays")
            view_replay = views.mean(axis=0) * np.float32(12.0) + centre
            require(np.array_equal(raw, view_replay), "Saved view mean/target inversion does not reproduce raw predictions")
            per_seed.append(raw[prediction_order].astype(np.float64))
        seed_records.append({"seed": seed, "epoch": 11, "schedule_epochs": 32,
                             "training_optimizer_updates": 627, "checkpoint": checkpoint_ref,
                             "fit_manifest": fit_manifest_ref, "saved_predictions": saved_ref,
                             "prediction_receipt": saved_receipt_ref,
                             "view_arithmetic_replay_max_absolute_difference_mmHg": 0.0})

    development = []
    for seed in (0, 1, 2):
        path = DEVELOPMENT / f"seed{seed}/manifest.json"
        manifest = read_json(path)
        development.append({"seed": seed, "best_epoch": manifest["best_epoch"], "manifest": reference(path)})
    require([item["best_epoch"] for item in development] == [11, 23, 9], "Development stopping-epoch evidence differs")
    per_seed = np.stack(per_seed)
    predictions = per_seed.mean(axis=0, dtype=np.float64)
    require(np.isfinite(predictions).all() and (predictions[:, 0] > predictions[:, 1]).all(), "Invalid BP predictions")
    # Check row batching and ordering do not enter the seed aggregation.
    singleton_mean = np.stack([per_seed[:, i].mean(axis=0) for i in range(len(ids))])
    require(np.array_equal(predictions, singleton_mean)
            and np.array_equal(predictions, per_seed[:, ::-1].mean(axis=0)[::-1]),
            "Seed aggregation depends on the other recipient records")
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destinations[0], ids=ids, subjects=subjects, rounds=rounds,
                        predictions=predictions, per_seed=per_seed, seeds=np.asarray(SEEDS, np.int64),
                        target_order=np.asarray(["SBP", "DBP"]))
    with np.load(destinations[0], allow_pickle=False) as saved:
        require(np.array_equal(saved["ids"], ids) and np.array_equal(saved["predictions"], predictions),
                "Export changed prediction values or recording order")
    provenance = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(), "status": "complete",
        "method": "full900_mean_beat_embeddings_three_seed_reuse", "architecture": "mean_beat_embeddings",
        "parameter_count": 495554, "training_subjects": 900, "training_records": 3620, "training_rows": 3620,
        "test_subjects": 100, "test_records": 401, "refit_on_all_labelled_subjects": True,
        "new_model_training": False, "optimizer_updates": 0, "new_inference": False,
        "test_labels_used": False, "test_selection": False, "uploaded_to_kaggle": False,
        "seeds": list(SEEDS), "available_source_seeds": prediction_manifest["seeds"],
        "seed_selection": "Fixed first three registered full-data seeds in ascending order; no prediction-based selection.",
        "checkpoint_policy": "fixed_final_epoch_no_validation", "epochs": {str(seed): 11 for seed in SEEDS},
        "schedule_epochs": 32, "maximum_learning_rate": 0.002, "batch_size": 64,
        "stopping_epoch_rationale": {"rule": "Median of existing development best epochs, fixed before full-data refitting",
                                     "development_best_epochs": [11, 23, 9], "median": 11,
                                     "development_evidence": development,
                                     "protocol": reference(ROOT / "dev_plans/att_fusion/07_mean_beat_final_refit.md")},
        "aggregation": "Five standardized views averaged in float32 and inverse-transformed in float32 in the saved run; seeds 1000,1001,1002 averaged in float64 per record.",
        "target_order": ["SBP", "DBP"], "per_seed": seed_records,
        "postprocessing": {"subject_averaging": False, "round_correction": False, "stretch": False},
        "recording_round_model_feature_retained": "round" in preprocessing["columns"]["tab"],
        "training_only_preprocessing": True, "target_scale": 12.0, "target_center_mmHg": centre.tolist(),
        "source_run": str(run), "source_completion": reference(run / "complete.json"),
        "source_configuration": run_reference("configuration.yaml"),
        "source_prediction_manifest": prediction_manifest_ref,
        "prepared_receipt": prepared_ref, "prepared_manifest": prepared_manifest_ref,
        "prepared_files": prepared_refs, "preprocessing_state_sha256": preprocessing["state_sha256"],
        "source_files": source_refs, "sample_submission": reference(args.sample_submission),
        "historical_independent_verification": reference(run.parent / (run.name + "_verification/verification.json")),
        "verification": {"checkpoint_prediction_preprocessing_source_checksums": "passed",
                         "official_ID_alignment": "passed", "full_training_population": "passed",
                         "saved_view_arithmetic_max_absolute_difference_mmHg": 0.0,
                         "singleton_and_reversed_batch_aggregation": "exact",
                         "new_checkpoint_inference_performed": False},
        "script": reference(__file__), "output": reference(destinations[0]),
    }
    destinations[1].write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"predictions": str(destinations[0]), "provenance": str(destinations[1]),
                      "seeds": list(SEEDS), "rows": len(ids), "new_training_updates": 0}, indent=2))


if __name__ == "__main__":
    main()
