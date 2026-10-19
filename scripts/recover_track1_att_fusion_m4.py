#!/usr/bin/env python3
"""Prepare a fresh M4 root after the isolated seed-0 data-pairing failure.

This incident-specific helper performs no fit, CUDA operation, or scoring.
The unchanged study runner must subsequently resume the prepared root and
pass its original six-model pairing and prediction-replay checks.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_att_fusion import model_runs, study
from bp_monitor_att_fusion.runtime import atomic_json, hash_file, hash_json, output_lock, read_json, verify_artifact_files


EXCLUDED = ("matched_global_v1", 0)
ROOT_METADATA = ("started.json", "config.json", "environment.json", "locations.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _original_unchanged(source, failure):
    require(study._files(source) == failure["files"], "Original failed study file inventory/checksums changed")


def _model_records(source, identity):
    prepared = Path(read_json(source / "locations.json")["prepared"])
    require(hash_file(prepared / "manifest.json") == identity["prepared_manifest_sha256"], "Original M2 prepared manifest differs")
    ids = tuple(read_json(prepared / "split.json")["assignments"]["validation_ids"])
    stages, histories = {}, {}
    for variant in study.VARIANTS:
        for seed in study.SEEDS:
            key = f"{variant}/seed{seed}"
            stage_path = study._stage_path(source, variant, seed)
            stage = read_json(stage_path)
            study._check_sealed(stage)
            require(stage["variant"] == variant and stage["seed"] == seed and stage["status"] == "complete", "Stage identity differs")
            model_path = study._relative(source, stage["model_path"])
            prediction_path = study._relative(source, stage["prediction_path"])
            require(model_path.parent == source / "models" / variant / f"seed{seed}", "Unexpected model recovery path")
            require(prediction_path.parent == source / "validation" / variant / f"seed{seed}", "Unexpected prediction recovery path")
            require(hash_file(model_path / "manifest.json") == stage["model_manifest_sha256"], "Model manifest checksum differs")
            require(hash_file(prediction_path / "prediction.json") == stage["prediction_receipt_sha256"], "Prediction receipt checksum differs")
            manifest = read_json(model_path / "manifest.json")
            require(manifest.get("manifest_sha256") == hash_json({name: value for name, value in manifest.items() if name != "manifest_sha256"}), "Model manifest self-checksum differs")
            model_identity = manifest["identity"]
            require(manifest.get("kind") == model_runs.KIND and manifest.get("status") == "complete"
                    and manifest.get("final_epoch_checkpoint") is True and manifest.get("completed_updates") == 368
                    and set(manifest.get("files", {})) == model_runs.RUN_FILES,
                    "Recovery requires complete eight-epoch model stages")
            require(model_identity["variant"] == variant and model_identity["seed"] == seed
                    and model_identity["run_kind"] == "development"
                    and model_identity["backend"] == identity["backend"]
                    and model_identity["model_sources"] == identity["model_sources"]
                    and model_identity["prepared_manifest_sha256"] == identity["prepared_manifest_sha256"]
                    and model_identity["preprocessing_state_sha256"] == identity["preprocessing_state_sha256"]
                    and model_identity["config_sha256"] == identity["config_sha256"],
                    "Model stage provenance differs from the original study")
            verify_artifact_files(model_path, manifest["files"])
            weights = torch.load(model_path / "model.pt", map_location="cpu", weights_only=True)
            history = read_json(model_path / "history.json")
            model_runs._check_history(history, model_identity, SimpleNamespace(state_dict=lambda: weights))
            require(history["backend"] == identity["backend"], "Training backend differs")
            study._prediction(prediction_path, ids, stage["model_manifest_sha256"])
            stages[key], histories[key] = stage, history
    require(len(list((source / "stages").glob("*.json"))) == 6, "Unexpected seed stages in the failed study")
    return stages, histories


def _diagnosis(failure, replay, identity, histories):
    require(failure.get("kind") == "technical_pairing_guard_failure"
            and failure.get("all_six_final_fits_complete") is True
            and failure.get("validation_scores_computed") is False
            and failure.get("study_manifest_created") is False
            and failure.get("guard_weakened") is False,
            "Recovery requires the documented pre-scoring pairing failure")
    mismatch = failure.get("mismatch", {})
    require(mismatch.get("seed") == 0 and mismatch.get("step") == 291
            and mismatch.get("epoch") == 7 and mismatch.get("batch_in_epoch") == 15,
            "Recovery is restricted to the recorded seed-0 update-291 incident")
    for seed in study.SEEDS:
        left, right = [histories[f"{variant}/seed{seed}"] for variant in study.VARIANTS]
        for field in ("initial_state_sha256", "final_data_generator_sha256"):
            require(left[field] == right[field], "Additional initialization or data-generator mismatch")
        require(len(left["sampled_data_sha256"]) == len(right["sampled_data_sha256"]) == 368, "Incomplete sampled data histories")
        differences = [index + 1 for index, pair in enumerate(zip(left["sampled_data_sha256"], right["sampled_data_sha256"])) if pair[0] != pair[1]]
        require(differences == ([291] if seed == 0 else []), "Failure is not isolated to the declared one batch")
    global_history = histories["matched_global_v1/seed0"]
    temporal_history = histories["temporal_patch_v1/seed0"]
    require(global_history["sampled_data_sha256"][290] == mismatch.get("global_sha256")
            and temporal_history["sampled_data_sha256"][290] == mismatch.get("temporal_sha256"), "Failure record digests differ from saved histories")
    require(replay.get("status") == "completed" and replay.get("training_performed") is False
            and replay.get("validation_metrics_computed") is False
            and replay.get("backend") == identity["backend"]
            and replay.get("source") == identity["model_sources"], "Canonical data replay provenance differs")
    records = replay.get("records", [])
    require(len(records) == 3 and [record.get("repeat") for record in records] == [0, 1, 2], "Three complete canonical data replays are required")
    for record in records:
        require(record.get("hashes") == temporal_history["sampled_data_sha256"]
                and record.get("final_generator_sha256") == temporal_history["final_data_generator_sha256"]
                and record.get("cpu_cuda_transfer_differences") == []
                and record.get("mismatch_steps") == {"matched_global_v1": [291], "temporal_patch_v1": []},
                "Canonical replay must reproduce all 368 temporal batches and isolate only global step291")


def validate_source(source, *, failure, replay):
    source = Path(source).resolve()
    failed, replayed = read_json(failure), read_json(replay)
    require(not (source / "manifest.json").exists() and not (source / "metrics.json").exists()
            and not (source / "bootstrap_delta.npy").exists(), "A scored or completed study cannot use this technical recovery")
    _original_unchanged(source, failed)
    started = read_json(source / "started.json")
    study._check_sealed(started)
    identity = started["identity"]
    require(identity["model_sources"] == model_runs.model_sources()
            and identity["study_sources"] == study.study_sources(), "Frozen scientific or study sources changed")
    require(identity["backend"].get("device_type") == "cuda", "Recovery requires the same CUDA comparison")
    stages, histories = _model_records(source, identity)
    _diagnosis(failed, replayed, identity, histories)
    return failed, replayed, identity, stages


def prepare_recovery(source, output, *, failure, replay):
    source, output = Path(source).resolve(), Path(output).resolve()
    failure, replay = Path(failure).resolve(), Path(replay).resolve()
    model_runs._fresh(output)
    require(output != source and not output.is_relative_to(source) and not source.is_relative_to(output), "Recovery must use a separate fresh root")
    failed, _, identity, stages = validate_source(source, failure=failure, replay=replay)
    failure_hash, replay_hash = hash_file(failure), hash_file(replay)
    with output_lock(output):
        model_runs._fresh(output)
        output.mkdir(parents=True, exist_ok=True)
        for name in ROOT_METADATA:
            shutil.copy2(source / name, output / name)
        retained = {}
        for variant in study.VARIANTS:
            for seed in study.SEEDS:
                if (variant, seed) == EXCLUDED:
                    continue
                key = f"{variant}/seed{seed}"
                stage = stages[key]
                for field in ("model_path", "prediction_path"):
                    parent = Path(stage[field]).parent
                    shutil.copytree(source / parent, output / parent)
                relative_stage = study._stage_path(source, variant, seed).relative_to(source)
                (output / relative_stage).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / relative_stage, output / relative_stage)
                retained[key] = {"stage_path": str(relative_stage), "stage_sha256": hash_file(output / relative_stage),
                    "model_manifest_sha256": stage["model_manifest_sha256"],
                    "prediction_receipt_sha256": stage["prediction_receipt_sha256"]}
        copied = study._files(output)
        require(all(failed["files"].get(name) == digest for name, digest in copied.items()), "Copied retained files differ from originals")
        _original_unchanged(source, failed)
        require(hash_file(failure) == failure_hash and hash_file(replay) == replay_hash, "Incident evidence changed during recovery preparation")
        excluded_path = study._stage_path(source, *EXCLUDED)
        receipt = study._sealed({"schema_version": 1, "kind": "att_fusion_m4_technical_recovery", "status": "prepared",
            "created_utc": datetime.now(timezone.utc).isoformat(), "original_study": str(source),
            "original_files": failed["files"], "original_files_sha256": hash_json(failed["files"]),
            "failure_record": {"path": str(failure), "sha256": failure_hash},
            "canonical_data_replay": {"path": str(replay), "sha256": replay_hash},
            "recovery_script_sha256": hash_file(Path(__file__)), "model_sources": model_runs.model_sources(),
            "study_sources": study.study_sources(), "study_identity_sha256": hash_json(identity),
            "retained_stages": retained,
            "excluded_stage": {"variant": EXCLUDED[0], "seed": EXCLUDED[1],
                "reason": "step291 input digest differs from three canonical replays",
                "original_stage_sha256": hash_file(excluded_path)},
            "planned_restart": {"variant": EXCLUDED[0], "seed": EXCLUDED[1], "additional_full_fits": 1, "settings_changed": False},
            "training_performed": False, "validation_scores_computed": False,
            "root_cause": "unresolved; original anomalous batch tensors unavailable", "copied_files": copied})
        atomic_json(output / "recovery.json", receipt)
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--failure", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    args = parser.parse_args()
    receipt = prepare_recovery(args.source, args.output, failure=args.failure, replay=args.replay)
    import json
    print(json.dumps({"status": receipt["status"], "retained_stages": len(receipt["retained_stages"]),
                      "training_performed": False, "next": "Resume unchanged M4 runner on the fresh root"}, indent=2))


if __name__ == "__main__":
    main()
