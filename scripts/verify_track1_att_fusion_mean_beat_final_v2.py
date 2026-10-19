#!/usr/bin/env python3
"""Independent acceptance of the ordinary-training Mean Beats execution revision.

This is a separate, post-training command. It reuses the independent v1
scientific arithmetic, not that runner's batch-hash or completion policy.
Cached artifacts remain checksum checked; independently computed predictions
are compared numerically in mmHg. No fitting or test-label selection occurs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("_mean_beat_final_scientific_verifier",
    ROOT / "scripts/verify_track1_att_fusion_mean_beat_final.py")
science = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(science)
require, hash_file, hash_json = science.require, science.hash_file, science.hash_json
read_json, sealed, verify_files = science.read_json, science.sealed, science.verify_files
array_equal, load_npz, write_json = science.array_equal, science.load_npz, science.write_json
SEEDS, STAGES = science.SEEDS, science.STAGES
METHOD = "m6_mean_beat_final_v2"
ATOL, RTOL = 1e-5, 1e-6


def numerical_match(actual, expected, name):
    """Compare finite predictions in physical units, not tensor-byte identity."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    require(actual.shape == expected.shape and actual.size > 0,
            "Prediction replay shape differs: " + name)
    require(np.isfinite(actual).all() and np.isfinite(expected).all(),
            "Nonfinite prediction replay: " + name)
    require(np.allclose(actual, expected, atol=ATOL, rtol=RTOL),
            "Prediction replay exceeds numerical tolerance: " + name)
    return {"max_absolute_difference_mmhg": float(np.max(np.abs(
        actual.astype(np.float64) - expected.astype(np.float64)))),
        "atol_mmhg": ATOL, "rtol": RTOL, "passed": True}


def verify_seed_predictions(values, state, train_count, test_count):
    require(set(values) == {"train", "test", "train_views", "test_views"},
            "Saved seed prediction inventory differs")
    for role, count in (("train", train_count), ("test", test_count)):
        views, prediction = values[role + "_views"], values[role]
        require(views.dtype == prediction.dtype == np.float32
                and views.shape == (5, count, 2) and prediction.shape == (count, 2)
                and np.isfinite(views).all() and np.isfinite(prediction).all(),
                "Saved prediction shape, precision or finiteness differs")
        expected = views.mean(axis=0) * np.float32(12.) + np.asarray(state["bp_center"], np.float32)
        array_equal(prediction, expected, "within-artifact float32 five-view arithmetic")


def compare_seed_predictions(actual, expected, state):
    """View outputs are standardized; convert them to mmHg before comparison."""
    require(set(actual) == set(expected), "Replay prediction fields differ")
    centre = np.asarray(state["bp_center"], np.float32)
    comparisons = {}
    for name in ("train", "test", "train_views", "test_views"):
        left, right = actual[name], expected[name]
        if name.endswith("_views"):
            left, right = left * np.float32(12.) + centre, right * np.float32(12.) + centre
        comparisons[name] = numerical_match(left, right, name)
    return comparisons


def check_config(path):
    import yaml
    value = yaml.safe_load(Path(path).read_text())
    previous = science.check_config(ROOT / "configs/methods/att_fusion/mean_beat_final_v1.yaml")
    require(value["schema_version"] == 2 and value["method"] == METHOD,
            "Execution revision configuration differs")
    require(value["settings"] == previous["settings"], "Frozen scientific recipe differs")
    require(hash_file(ROOT / value["protocol"]) == value["protocol_sha256"],
            "Execution policy document checksum differs")
    for name, digest in previous["expected_hashes"].items():
        require(value["expected_hashes"].get(name) == digest, "Historical input binding changed")
    for name, path_value in previous["paths"].items():
        if name != "preservation_before":
            require(value["paths"].get(name) == path_value, "Historical scientific input path changed")
    verify_files(ROOT, value["expected_hashes"])
    policy = value.get("execution", {})
    require(policy.get("fresh_neural_fits") is True and policy.get("import_v1_checkpoints") is False
            and policy.get("canonical_batch_hash_checks") is False
            and policy.get("artifact_checksum_checks") is True
            and policy.get("identity_schema_finite_checks") is True
            and policy.get("commit_epoch_before_monitoring") is True
            and policy.get("diagnostics") == "standalone_separate_output",
            "Ordinary training and diagnostic execution policy differs")
    require(value["verification"]["prediction_rtol"] == RTOL
            and value["verification"]["prediction_atol_mmHg"] == ATOL,
            "Registered prediction replay tolerance differs")
    return value


def prepared_directory(run, config):
    reference = sealed(Path(run) / "prepared.json")
    directory = Path(reference["path"]).resolve()
    configured = (ROOT / config["paths"]["prepared_bundle"]).resolve()
    require(directory == configured and directory.name == "prepared",
            "Prepared bundle reference differs from frozen input")
    require(reference["manifest_sha256"] == hash_file(directory / "manifest.json"),
            "Prepared bundle manifest checksum changed")
    return directory


def completed_run(run, config):
    run = Path(run).resolve()
    receipt = sealed(run / "complete.json")
    require(receipt["status"] == "complete" and receipt["method"] == METHOD
            and receipt["new_model_fits"] == 5 and receipt["completed_steps"] == 3135
            and receipt["test_rows"] == 401 and receipt["test_targets_used"] is False
            and receipt["configuration_sha256"] == hash_file(run / "configuration.yaml"),
            "Completed execution recipe/status differs")
    actual = {str(path.relative_to(run)) for path in run.rglob("*")
              if path.is_file() and not path.name.endswith(".lock") and path.name != "complete.json"}
    require(actual == set(receipt["files"]), "Completed artifact inventory differs")
    verify_files(run, receipt["files"])
    verify_files(ROOT, receipt["source_hashes"])
    started = sealed(run / "run.json")
    require(started["identity"]["source_hashes"] == receipt["source_hashes"]
            and started["identity"]["settings"] == config["settings"]
            and started["identity"]["configuration_sha256"] == receipt["configuration_sha256"],
            "Run source/configuration identity changed")
    return receipt


def check_fit(run, seed, state, train, test):
    directory = Path(run) / "fits" / f"seed{seed}"
    manifest = sealed(directory / "manifest.json")
    verify_files(directory, manifest["files"], exact=True, exclusions=("manifest.json", ".fit.lock"))
    require(manifest["status"] == "complete" and manifest["seed"] == seed
            and manifest["epochs"] == 11 and manifest["schedule_epochs"] == 32
            and manifest["completed_steps"] == 627 and manifest["scheduled_steps"] == 1824
            and manifest["max_lr"] == .002 and manifest["variant"] == "mean_beat_embeddings"
            and manifest["selection"] == "fixed_epoch_no_validation"
            and manifest["validation_labels_used"] is False and manifest["test_labels_used"] is False
            and manifest["qa_synthetic"] is False and manifest["parameter_count"] == 495554,
            "Fit differs from frozen architecture/duration/no-selection recipe")
    require(manifest.get("diagnostics_required_for_training") is False,
            "Fit does not record diagnostics separate from training")
    require(manifest.get("verification_policy") == "ordinary_training_v2"
            and manifest.get("monitoring_rng_restored") is True,
            "Fit execution/monitoring policy differs")
    require(not manifest.get("canonical_sampled_inputs_exact", False)
            and not manifest.get("canonical_inference_inputs_exact", False),
            "Ordinary training must not claim unperformed exact batch diagnostics")
    require(manifest.get("imported_checkpoint") is False
            and manifest.get("origin") == "fresh_seed_initialization",
            "Final ensemble must start each seed afresh")
    for name in ("bp_center", "bp_scale"):
        require(manifest["target_state"][name] == state[name], "Full-training target transform differs")
    for role, frame in (("train", train), ("test", test)):
        array_equal(manifest["partitions"][role]["ids"], frame.ID, f"fit {role} IDs")
        array_equal(manifest["partitions"][role]["subjects"], frame.pid, f"fit {role} subjects")
    for relative, digest in manifest["source_hashes"].items():
        path = ROOT / relative if "/" in relative else ROOT / "src/bp_monitor_att_fusion" / relative
        require(path.is_file() and hash_file(path) == digest, "Fit computational source changed")
    science.verify_history(read_json(directory / "history.json"))
    return manifest


def prediction_set(directory, manifests, state, train_count, test_count):
    directory = Path(directory)
    manifest = sealed(directory / "manifest.json")
    require(manifest["status"] == "complete" and manifest["seeds"] == list(SEEDS),
            "Prediction stage does not cover the frozen ensemble")
    require(manifest["fitting_updates"] == 0, "Prediction stage performed fitting")
    verify_files(directory, manifest["files"], exact=True, exclusions=("manifest.json",))
    results = []
    for seed, fitted in zip(SEEDS, manifests):
        path = directory / f"seed{seed}.npz"
        receipt = sealed(directory / f"seed{seed}.json")
        require(receipt["status"] == "complete" and receipt["seed"] == seed
                and receipt["fitting_updates"] == 0
                and receipt["model_sha256"] == fitted["files"]["final.pt"]
                and receipt["file_sha256"] == hash_file(path),
                "Prediction receipt model/file identity differs")
        verify_files(ROOT, receipt["source_hashes"])
        values = load_npz(path)
        verify_seed_predictions(values, state, train_count, test_count)
        results.append(values)
    return results


def check_prediction_replay(run, config, replay, arrays, manifests, state, predictions, test):
    """Check independently produced output numerically, with exact CSV own-array checks."""
    replay = Path(replay).resolve()
    require(not replay.is_relative_to(Path(run).resolve()), "Saved-pipeline replay must be outside training run")
    receipt = sealed(replay / "replay.json")
    require(receipt["status"] == "passed" and receipt["method"] == METHOD
            and receipt["new_training_updates"] == 0
            and receipt["source_run_sha256"] == hash_file(Path(run) / "complete.json"),
            "Saved-pipeline replay provenance/status differs")
    verify_files(replay, receipt["files"], exact=True, exclusions=("replay.json",))
    verify_files(ROOT, receipt["source_hashes"])
    replay_predictions = prediction_set(replay / "predictions", manifests, state, 3620, 401)
    checks = {str(seed): compare_seed_predictions(actual, expected, state)
              for seed, actual, expected in zip(SEEDS, replay_predictions, predictions)}
    output = replay / "final"
    bundle = sealed(output / "bundle.json")
    verify_files(output, bundle["files"], exact=True, exclusions=("bundle.json",))
    original = sealed(Path(run) / "final/bundle.json")
    require({key: value for key, value in bundle.items() if key not in ("sha256", "files")}
            == {key: value for key, value in original.items() if key not in ("sha256", "files")},
            "Prediction replay bundle recipe differs")
    replay_arrays = load_npz(output / "test_predictions.npz")
    require(set(replay_arrays) == set(arrays), "Replay output array inventory differs")
    for name in ("test_ids", "test_subjects", "test_rounds"):
        array_equal(replay_arrays[name], arrays[name], "replay " + name)
    # Unlike reconstructed predictions, serialized preprocessing/calibration are
    # the same artifacts and must retain exact identity.
    for name in ("preprocessing.json", "calibration.json"):
        require(hash_file(output / name) == hash_file(Path(run) / "final" / name),
                "Saved transformation artifact changed")
    for key in set(arrays) - {"test_ids", "test_subjects", "test_rounds", "neural_views"}:
        numerical_match(replay_arrays[key], arrays[key], key)
    centre = np.asarray(state["bp_center"], np.float32)
    numerical_match(replay_arrays["neural_views"] * np.float32(12.) + centre,
                    arrays["neural_views"] * np.float32(12.) + centre, "neural_views")
    actual_seeds = np.stack([value["test"] for value in replay_predictions])
    actual_views = np.stack([value["test_views"] for value in replay_predictions])
    array_equal(replay_arrays["neural_per_seed"], actual_seeds, "replay saved per-seed output")
    array_equal(replay_arrays["neural_views"], actual_views, "replay saved per-view output")
    neural = science.neural_ensemble(actual_views, actual_seeds, state)
    array_equal(replay_arrays["neural"], neural, "replay float64 ensemble arithmetic")
    calibration = read_json(output / "calibration.json")
    stages = science.pipeline(test.pid, test["round"], test.ID, replay_arrays["gbm"], neural, calibration)
    for name, values in stages.items():
        array_equal(replay_arrays["stage_" + name], values, "replay " + name, atol=1e-12)
    import pandas as pd
    frame = pd.read_csv(output / "test_predictions.csv", dtype={"ID": str, "pid": str},
                        float_precision="round_trip")
    require(list(frame.columns) == ["ID", "pid", "round"]
            + [stage + "_" + target for stage in STAGES for target in ("SBP", "DBP")],
            "Replay unrounded CSV schema differs")
    for name in ("ID", "pid", "round"):
        array_equal(frame[name], test[name], "replay CSV identity")
    for name in STAGES:
        array_equal(frame[[name + "_SBP", name + "_DBP"]], replay_arrays["stage_" + name],
                    "replay unrounded CSV " + name)
    submissions = {name: science.verify_submission(output / name, test.ID, stages[stage])
        for name, stage in (("sub_blend.csv", "blend_round_corrected"), ("sub_blend_aami.csv", "blend_high_bp"))}
    return {"path": str(replay), "per_seed": checks, "atol_mmhg": ATOL, "rtol": RTOL,
            "submissions": submissions, "comparison": "numerical_replay_exact_within_output_arithmetic",
            "submission_bytes_match_training_output": {
                name: hash_file(output / name) == hash_file(Path(run) / "final" / name)
                for name in submissions}, "verification_optimizer_updates": 0}


def verify(run, output, config_path, prediction_replay):
    run, output = Path(run).resolve(), Path(output).resolve()
    require(not output.exists() and not output.is_relative_to(run),
            "Independent verification needs fresh output outside the training run")
    output.mkdir(parents=True)
    try:
        config = check_config(config_path)
        before = science.preservation(ROOT / config["paths"]["preservation_before"])
        completed_run(run, config)
        prepared = prepared_directory(run, config)
        train, test, state, preparation = science.check_prepared(prepared.parent, config)
        extraction = science.check_test_extraction(prepared.parent, config, test)
        manifests = [check_fit(run, seed, state, train, test) for seed in SEEDS]
        predictions = prediction_set(run / "predictions", manifests, state, len(train), len(test))
        per_seed = np.stack([value["test"] for value in predictions])
        views = np.stack([value["test_views"] for value in predictions])
        science.neural_ensemble(np.stack([value["train_views"] for value in predictions]),
                                np.stack([value["train"] for value in predictions]), state)
        arrays, final = science.check_final_arrays(run, config, train, test, state, per_seed, views)
        replay = check_prediction_replay(run, config, prediction_replay, arrays, manifests,
                                          state, predictions, test)
        after = science.preservation(ROOT / config["paths"]["preservation_before"])
        require(before == after, "Historical preservation changed during verification")
        completed_run(run, config)
        result = {"schema_version": 2, "method": METHOD, "status": "passed",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "identity": {"run": str(run), "complete_sha256": hash_file(run / "complete.json"),
                "configuration_sha256": hash_file(config_path), "verifier_sha256": hash_file(__file__),
                "scientific_verifier_sha256": hash_file(science.__file__)},
            "preparation": preparation, "extraction": extraction, "final": final,
            "separate_saved_pipeline_replay": replay,
            "training": {"seeds": list(SEEDS), "fits": 5, "epochs_per_fit": 11,
                "schedule_epochs": 32, "optimizer_updates": 3135,
                "fixed_epoch_no_validation": True, "schedule_prefix_independently_checked": True},
            "preservation": after, "new_verification_fits": 0, "verification_optimizer_updates": 0,
            "test_targets_used": False, "test_selection": False, "submission_upload": False,
            "test_performance_available": False, "canonical_batch_equality_claimed": False,
            "numerical_checks_independent_of_pipeline": True}
        result["sha256"] = hash_json(result)
        write_json(output / "verification.json", result)
        return result
    except Exception as error:
        import traceback
        failure = {"status": "failed", "error": repr(error), "traceback": traceback.format_exc(),
            "verifier_sha256": hash_file(__file__), "verification_optimizer_updates": 0}
        failure["sha256"] = hash_json(failure)
        write_json(output / "failure.json", failure)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prediction-replay", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/methods/att_fusion/mean_beat_final_v2.yaml")
    args = parser.parse_args()
    result = verify(args.run, args.output, args.config, args.prediction_replay)
    print(science.json.dumps({"status": result["status"], "method": result["method"]}), flush=True)
