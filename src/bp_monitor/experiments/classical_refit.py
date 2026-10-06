"""Portable, provenance-checked refits of completed classical comparisons.

Study metadata may contain paths from a different checkout. Only explicitly
supplied paths, sibling comparison directories, and the current repository's
standard data layout are used. Historical study artifacts are never rewritten.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
from threadpoolctl import threadpool_limits

from bp_monitor.data.classical import load_feature_cache, feature_set_columns, feature_set_indices
from bp_monitor.experiments.classical import (
    ROOT, FEATURE_SETS, check_test_order, final_refit, numerical_environment,
    ranking, read_completed, study_lock, training_sources, write_submission,
)
from bp_monitor.experiments.provenance import atomic_json, digest, file_hash
from bp_monitor.methods.classical import load_bundle, predict_bundle

MODELS = ("ridge", "lgbm", "svr")
HELPER_SOURCES = (
    "scripts/refit_track1_classical.py",
    "src/bp_monitor/experiments/classical_refit.py",
)
SELECTION_FIELDS = (
    "trial_id", "model", "feature_group", "params", "feature_count",
    "best_iterations", "validation_metrics", "study_fingerprint", "status",
)


def _json(path):
    try:
        result = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read metadata {path}: {exc}") from exc
    if not isinstance(result, dict):
        raise ValueError(f"Expected an object in {path}")
    return result


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _scientific_selection(row):
    _require(all(key in row for key in SELECTION_FIELDS), "Selected result is missing scientific fields")
    return {key: row[key] for key in SELECTION_FIELDS}


def resolve_inputs(study, parent, root, feature_cache=None, sample_submission=None):
    """Resolve relocated inputs without opening archived absolute paths."""
    if feature_cache is None:
        matches = sorted((root / "data/processed/track1/features").glob(f"*/{parent['cache_fingerprint']}"))
        _require(len(matches) == 1, "Cannot uniquely locate feature cache; supply --feature-cache")
        cache_path = matches[0]
    else:
        cache_path = Path(feature_cache).resolve()
    sample_path = Path(sample_submission).resolve() if sample_submission else (
        root / "data/bhi-2026-data-challenge-competition-track1/Sample_Submission.csv"
    )
    _require(cache_path.is_dir(), f"Feature cache directory does not exist: {cache_path}")
    _require(sample_path.is_file(), "Cannot locate sample submission; supply --sample-submission")
    _require(file_hash(sample_path) == parent["sample_submission_sha256"],
             "Sample-submission checksum differs from the selected study")
    return cache_path.resolve(), sample_path.resolve()


def load_selection(study, model, group, root):
    """Verify the parent identity and all committed candidates in one comparison."""
    parent = _json(study / "provenance.json")
    identity = parent.get("fingerprint")
    _require(identity == digest({key: value for key, value in parent.items() if key != "fingerprint"}),
             "Parent study provenance fingerprint does not match its contents")
    status = _json(study / "status.json")
    _require(status.get("status") == "complete" and status.get("fingerprint") == identity,
             "Parent study is incomplete or has incompatible provenance")
    _require(digest(_json(study / "split_manifest.json")) == parent["split_sha256"],
             "Saved split checksum differs from study provenance")
    scientific = parent["scientific"]
    _require(group in scientific["feature_sets"] and model in parent["candidates"],
             "Requested model or feature set is absent from the selected study")
    _require(not scientific.get("pilot", False), "Refit requires a completed full study, not a pilot")
    current_sources, environment = training_sources(root), numerical_environment()
    _require(parent["sources"] == current_sources, "Current training sources differ from the selected study")
    # OS/kernel differences are recorded, but do not change numerical packages.
    _require(all(parent["environment"][key] == environment[key] for key in ("python", "packages")),
             "Current numerical environment differs from the selected study")
    comparison = study.parent.parent / f"feat2lab_{model}" / study.name / group
    selected = _json(comparison / "best_result.json")
    _require(selected.get("model") == model and selected.get("feature_group") == group,
             "Selected comparison does not match requested model and feature set")
    _require(selected.get("study_fingerprint") == identity and selected.get("status") == "complete",
             "Selected comparison has incompatible provenance or status")
    rows, preserved = [], {}
    for index, params in enumerate(parent["candidates"][model], 1):
        trial_id = f"{model}__{group}__{index:03d}_{digest(params)[:10]}"
        trial_path = comparison / "trials" / trial_id / "result.json"
        row = read_completed(trial_path, identity)
        _require(row is not None, f"Comparison contains an incomplete candidate: {trial_id}")
        _require(row.get("trial_id") == trial_id and row.get("params") == params
                 and row.get("model") == model and row.get("feature_group") == group,
                 f"Candidate differs from the frozen study grid: {trial_id}")
        _require(np.isfinite(row["validation_metrics"]["weighted_mae"]), "Invalid selection score")
        rows.append(row)
        preserved[trial_path] = file_hash(trial_path)
    _require(bool(rows), "Comparison has no candidates")
    _require(_scientific_selection(selected) == _scientific_selection(min(rows, key=ranking)),
             "Saved best result is not the winning committed candidate")
    if model == "lgbm":
        iterations = selected["best_iterations"]
        _require(isinstance(iterations, dict) and set(iterations) == {"SBP", "DBP"}
                 and all(type(value) is int and 1 <= value <= selected["params"]["n_estimators"]
                         for value in iterations.values()),
                 "Selected LightGBM boosting-round counts are invalid")
    pointer = _json(comparison / "best_model.json")
    _require(pointer.get("study_fingerprint") == identity and pointer.get("trial_id") == selected["trial_id"]
             and pointer.get("sha256") == file_hash(comparison / "best_model.joblib"),
             "Saved development model does not match the selected result")
    paths = [study / name for name in ("provenance.json", "status.json", "split_manifest.json")]
    paths += [comparison / name for name in ("best_result.json", "best_model.json", "best_model.joblib")]
    preserved.update({path: file_hash(path) for path in paths})
    return parent, selected, comparison, current_sources, environment, preserved


def _verify_bundle(output, selected, parent, cache, names, expected_ids):
    bundle = load_bundle(output / "model.joblib")
    metadata = bundle["study_metadata"]
    _require(bundle["model_id"] == selected["model"] and bundle["parameters"] == selected["params"],
             "Refit changed selected model parameters")
    _require(bundle["feature_names"] == list(names), "Refit changed selected feature columns")
    _require(bundle["training_records"] == len(cache.train_ids)
             and bundle["preprocessor"].training_records == len(cache.train_ids)
             and bundle["validation_records"] == 0 and all(not value for value in bundle["history"].values()),
             "Final refit must use all training rows and no separate evaluation set")
    _require(metadata.get("fit_partition") == "all_training"
             and metadata.get("study_fingerprint") == parent["fingerprint"]
             and metadata.get("trial_id") == selected["trial_id"]
             and metadata.get("feature_fingerprint") == cache.fingerprint
             and metadata.get("training_subjects") == len(set(cache.train_subjects)),
             "Refit bundle has incompatible provenance")
    if selected["model"] == "lgbm":
        _require(bundle["best_iterations"] == selected["best_iterations"], "Refit changed selected boosting rounds")
        _require(all(bundle["models"][target].get_params()["n_estimators"] == count
                     for target, count in selected["best_iterations"].items()),
                 "Final LightGBM estimator did not receive its selected iteration budget")
    with threadpool_limits(limits=1):
        predictions = predict_bundle(bundle, cache.x_test[:, feature_set_indices(cache, selected["feature_group"])], names)
    _require(np.isfinite(predictions).all(), "Nonfinite test predictions")
    with tempfile.TemporaryDirectory(prefix="roundtrip-", dir=output) as temporary:
        regenerated = Path(temporary) / "submission.csv"
        write_submission(regenerated, cache.test_ids, predictions)
        _require(file_hash(regenerated) == file_hash(output / "final_submission.csv"),
                 "Saved model does not reproduce submission bytes")
    with (output / "final_submission.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        _require(reader.fieldnames == ["ID", "Predicted_SBP", "Predicted_DBP"], "Unexpected submission columns")
        rows = list(reader)
    _require([row["ID"] for row in rows] == expected_ids, "Submission order differs from sample submission")
    return {
        "status": "passed", "training_subjects": len(set(cache.train_subjects)),
        "training_records": len(cache.train_ids), "test_subjects": len(set(cache.test_subjects)),
        "test_records": len(rows), "input_features": len(names), "retained_features": len(bundle["retained_features"]),
        "fixed_iterations": selected["best_iterations"] if selected["model"] == "lgbm" else None,
        "fitted_iterations": bundle["fitted_iterations"], "roundtrip": "byte-identical CSV",
        "sample_submission_id_order": "exact match", "finite_predictions": True,
        "separate_validation_records": 0, "fit_partition": "all_training", "additional_tuning": False,
        "submission_sha256": file_hash(output / "final_submission.csv"),
    }


def run_refit(args, root=ROOT):
    root, study, output = Path(root).resolve(), Path(args.study_dir).resolve(), Path(args.output_dir).resolve()
    _require(args.model in MODELS and args.feature_set in FEATURE_SETS, "Unknown model or feature set")
    _require(study.is_dir(), f"Study directory does not exist: {study}")
    with study_lock(study.parent / ".locks" / f"{study.name}.lock"):
        parent, selected, comparison, sources, env, preserved = load_selection(study, args.model, args.feature_set, root)
        cache_path, sample_path = resolve_inputs(study, parent, root, args.feature_cache, args.sample_submission)
        cache = load_feature_cache(cache_path)
        _require(cache.fingerprint == parent["cache_fingerprint"]
                 and cache.completion["file_sha256"] == parent["cache_files"],
                 "Feature cache differs from the selected study")
        expected_ids = check_test_order(cache, sample_path)
        names = feature_set_columns(cache, args.feature_set)
        _require(len(names) == selected["feature_count"], "Selected feature count differs from cached schema")
        helper_sources = {name: file_hash(root / name) for name in HELPER_SOURCES}
        payload = {
            "schema_version": 1, "operation": "selected_comparison_full_refit",
            "study_fingerprint": parent["fingerprint"], "selection": _scientific_selection(selected),
            "cache_fingerprint": cache.fingerprint, "cache_files": cache.completion["file_sha256"],
            "sample_submission_sha256": file_hash(sample_path), "split_sha256": parent["split_sha256"],
            "training_sources": sources, "refit_sources": helper_sources, "environment": env,
        }
        identity = digest(payload)
        if args.resume:
            saved = _json(output / "provenance.json")
            _require(saved == {"fingerprint": identity, **payload}, "Resume refused: incompatible refit provenance")
        else:
            _require(not output.exists(), "Output directory already exists; choose a new directory or use --resume")
            output.mkdir(parents=True, exist_ok=False)
            atomic_json(output / "provenance.json", {"fingerprint": identity, **payload})
            atomic_json(output / "environment.json", env)
            atomic_json(output / "resolved_config.json", {
                "study_dir": str(study), "comparison_dir": str(comparison), "output_dir": str(output),
                "feature_cache": str(cache_path), "sample_submission": str(sample_path),
                "seed": parent["scientific"]["seed"], "model": args.model, "feature_set": args.feature_set,
                "selected_trial_id": selected["trial_id"], "parameters": selected["params"],
                "fixed_iterations": selected["best_iterations"] if args.model == "lgbm" else None,
                "feature_columns": list(names),
            })
            for name in {**sources, **helper_sources}:
                destination = output / "source" / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / name, destination)
        started = time.perf_counter()
        with (output / "refit.log").open("a", buffering=1) as log:
            log.write(f"{datetime.now(timezone.utc).isoformat()} START {selected['trial_id']} resume={args.resume}\n")
            atomic_json(output / "status.json", {"status": "running", "refit_fingerprint": identity})
            try:
                print(f"Refitting {selected['trial_id']} on {len(cache.train_ids)} labelled recordings", flush=True)
                final_refit(selected, cache, output, parent["fingerprint"], parent["scientific"]["seed"])
                acceptance = _verify_bundle(output, selected, parent, cache, names, expected_ids)
                _require(training_sources(root) == sources
                         and {name: file_hash(root / name) for name in HELPER_SOURCES} == helper_sources,
                         "Source files changed during refit")
                _require(all(file_hash(path) == expected for path, expected in preserved.items()),
                         "Historical study artifacts changed during refit")
                acceptance["historical_artifacts_unchanged"] = True
                atomic_json(output / "acceptance.json", acceptance)
                atomic_json(output / "status.json", {"status": "complete", "refit_fingerprint": identity,
                            "elapsed_seconds": time.perf_counter() - started,
                            "completed_at": datetime.now(timezone.utc).isoformat()})
                log.write(f"COMPLETE {len(expected_ids)} test records; saved-model reproduction byte-identical\n")
            except BaseException as exc:
                atomic_json(output / "status.json", {"status": "incomplete", "refit_fingerprint": identity,
                            "error": f"{type(exc).__name__}: {exc}"})
                log.write(f"INCOMPLETE {type(exc).__name__}: {exc}\n")
                raise
    return output / "final_submission.csv"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", required=True, type=Path, help="Completed feat2lab_study directory")
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--feature-set", required=True, choices=FEATURE_SETS)
    parser.add_argument("--output-dir", required=True, type=Path, help="New output directory; existing historical outputs are protected")
    parser.add_argument("--feature-cache", type=Path, help="Override current-checkout cache discovery by frozen fingerprint")
    parser.add_argument("--sample-submission", type=Path, help="Override current-checkout official sample submission")
    parser.add_argument("--resume", action="store_true", help="Resume/revalidate an output created by this helper with identical provenance")
    args = parser.parse_args(argv)
    try:
        path = run_refit(args)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(f"Verified submission: {path}")
    return 0
