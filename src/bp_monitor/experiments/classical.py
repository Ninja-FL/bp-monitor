"""Reproducible, resumable feature-to-label holdout experiments."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import csv
from datetime import datetime, timezone
import importlib.metadata
import fcntl
import json
import logging
import multiprocessing
import os
from pathlib import Path
import platform
import shutil
import tempfile
import time
import traceback

import numpy as np
import yaml
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from bp_monitor.data.classical import (
    load_feature_cache, load_or_create_split, feature_set_columns, feature_set_indices,
)
from bp_monitor.experiments.provenance import atomic_json, digest, file_hash
from bp_monitor.methods.classical import (
    candidate_parameters, fit_pair, predict_bundle, save_bundle, load_bundle,
)

ROOT = Path(__file__).resolve().parents[3]
LOGGER = logging.getLogger("track1-classical")
CONTEXT = None
TARGETS = ("SBP", "DBP")
FEATURE_SETS = ("ppg", "ppg_ecg", "ppg_ecg_pat", "ppg_ecg_pat_demo", "all", "demo", "ppg_demo")


def metrics(truth, predictions):
    truth, predictions = np.asarray(truth), np.asarray(predictions)
    if truth.shape != predictions.shape or truth.ndim != 2 or truth.shape[1] != 2:
        raise ValueError("Expected matching N x 2 arrays ordered [SBP, DBP]")
    if not len(truth) or not np.isfinite(truth).all() or not np.isfinite(predictions).all():
        raise ValueError("Metrics require nonempty, finite targets and predictions")
    sbp, dbp = np.abs(truth - predictions).mean(axis=0)
    return {"sbp_mae": float(sbp), "dbp_mae": float(dbp), "weighted_mae": float(.6 * sbp + .4 * dbp)}


def atomic_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def prediction_rows(ids, subjects, truth, predictions):
    return [{"ID": str(rid), "subject_id": str(subject), "SBP": float(y[0]), "DBP": float(y[1]),
             "Predicted_SBP": float(p[0]), "Predicted_DBP": float(p[1])}
            for rid, subject, y, p in zip(ids, subjects, truth, predictions, strict=True)]


def ranking(row):
    return (row["validation_metrics"]["weighted_mae"], row["feature_count"], row["model"], row["trial_id"])


def read_completed(path, identity):
    """Only the final result marker commits a trial; check every committed payload."""
    path = Path(path)
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    if value.get("study_fingerprint") != identity:
        raise ValueError(f"Incompatible trial provenance: {path}")
    if value.get("status") != "complete":
        return None
    for name, expected in value["file_sha256"].items():
        if file_hash(path.parent / name) != expected:
            raise ValueError(f"Corrupted completed trial payload: {path.parent / name}")
    return value


def _worker_init(context):
    global CONTEXT
    CONTEXT = context


def _save_best(directory, bundle, row, identity):
    path = directory / "best_model.joblib"
    bundle["study_metadata"] = {"study_fingerprint": identity, "trial_id": row["trial_id"],
                                "feature_fingerprint": CONTEXT["feature_fingerprint"],
                                "feature_group": row["feature_group"], "fit_partition": "development_training"}
    save_bundle(path, bundle)
    atomic_json(directory / "best_model.json", {"study_fingerprint": identity, "trial_id": row["trial_id"],
                                               "sha256": file_hash(path), "model_path": str(path)})


def run_comparison(job, on_trial_end=None):
    """A worker owns one comparison directory, preventing competing best-model writes."""
    ctx = CONTEXT
    directory = Path(job["directory"])
    directory.mkdir(parents=True, exist_ok=True)
    model, group, identity = job["model"], job["feature_group"], ctx["identity"]
    names = ctx["columns"][group]
    indices = ctx["column_indices"][group]
    x = ctx["x"][:, indices]
    xt, xv = x[ctx["train_indices"]], x[ctx["validation_indices"]]
    yt, yv = ctx["y"][ctx["train_indices"]], ctx["y"][ctx["validation_indices"]]
    ids, subjects = ctx["ids"][ctx["validation_indices"]], ctx["subjects"][ctx["validation_indices"]]
    done, failures, best = [], [], None
    with (directory / "training.log").open("a", buffering=1) as log, threadpool_limits(limits=1):
        for candidate in job["candidates"]:
            trial_id = candidate["trial_id"]
            trial_dir = directory / "trials" / trial_id
            trial_dir.mkdir(parents=True, exist_ok=True)
            result_path = trial_dir / "result.json"
            previous = read_completed(result_path, identity)
            if previous:
                done.append(previous)
                if best is None or ranking(previous) < ranking(best):
                    best = previous
                if on_trial_end:
                    on_trial_end()
                continue
            if Path(ctx["stop_file"]).exists():
                break
            atomic_json(directory / "progress.json", {"completed": len(done), "failed": len(failures),
                        "current": trial_id, "status": "running", "best": best and best["validation_metrics"]})
            started = time.perf_counter()
            log.write(f"{datetime.now(timezone.utc).isoformat()} START {trial_id} {json.dumps(candidate['params'])}\n")
            row = {"trial_id": trial_id, "feature_group": group, "model": model,
                   "params": candidate["params"], "feature_count": len(names), "study_fingerprint": identity}
            try:
                bundle = fit_pair(model, candidate["params"], xt, yt, names, X_val=xv, y_val=yv, seed=ctx["seed"])
                pred = predict_bundle(bundle, xv, names)
                row.update(status="complete", train_metrics=metrics(yt, predict_bundle(bundle, xt, names)),
                           validation_metrics=metrics(yv, pred), best_iterations=bundle["best_iterations"],
                           retained_feature_count=len(bundle["retained_features"]),
                           elapsed_seconds=time.perf_counter() - started)
                atomic_csv(trial_dir / "validation_predictions.csv", prediction_rows(ids, subjects, yv, pred),
                           ["ID", "subject_id", "SBP", "DBP", "Predicted_SBP", "Predicted_DBP"])
                atomic_json(trial_dir / "learning_curves.json", bundle["history"])
                atomic_json(trial_dir / "preprocessing.json", bundle["preprocessing_summary"])
                row["file_sha256"] = {name: file_hash(trial_dir / name) for name in
                                      ("validation_predictions.csv", "learning_curves.json", "preprocessing.json")}
                row["prediction_path"] = str(trial_dir / "validation_predictions.csv")
                row["comparison_directory"] = str(directory)
                if best is None or ranking(row) < ranking(best):
                    _save_best(directory, bundle, row, identity)
                    best = row
                atomic_json(result_path, row)
                done.append(row)
                log.write(f"COMPLETE {trial_id} weighted_MAE={row['validation_metrics']['weighted_mae']:.8f} elapsed={row['elapsed_seconds']:.2f}s\n")
            except Exception as exc:
                row.update(status="failed", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=time.perf_counter() - started)
                atomic_json(result_path, row)
                (trial_dir / "failure.txt").write_text(traceback.format_exc())
                failures.append(row)
                log.write(f"FAILED {trial_id}: {row['error']}\n")
            atomic_json(directory / "progress.json", {"completed": len(done), "failed": len(failures),
                        "current": None, "status": "running", "best": best and best["validation_metrics"]})
            if on_trial_end:
                on_trial_end()
        # A crash between replacing a best model and committing its trial can leave
        # the model pointer ahead of committed results. Repair only that bundle.
        if best is not None:
            pointer = directory / "best_model.json"
            saved = json.loads(pointer.read_text()) if pointer.exists() else {}
            path = directory / "best_model.joblib"
            if (saved.get("study_fingerprint") != identity or saved.get("trial_id") != best["trial_id"] or not path.exists()
                    or file_hash(path) != saved.get("sha256")):
                bundle = fit_pair(model, best["params"], xt, yt, names, X_val=xv, y_val=yv, seed=ctx["seed"])
                if not np.isclose(metrics(yv, predict_bundle(bundle, xv, names))["weighted_mae"],
                                  best["validation_metrics"]["weighted_mae"], rtol=0, atol=1e-10):
                    raise ValueError("Reconstructed best model does not reproduce its saved validation result")
                _save_best(directory, bundle, best, identity)
            best = {**best, "model_path": str(directory / "best_model.joblib")}
            atomic_json(directory / "best_result.json", best)
        complete = len(done) == len(job["candidates"]) and not failures
        atomic_json(directory / "progress.json", {"completed": len(done), "failed": len(failures),
                    "status": "complete" if complete else "incomplete", "best": best and best["validation_metrics"]})
    return {"trials": done + failures, "best": best, "complete": complete}


def _path(value, root):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def resolve_config(path, root=ROOT):
    config = yaml.safe_load(Path(path).read_text())
    required = {"study", "feature_cache", "sample_submission", "split_manifest", "seed", "validation_subjects", "feature_sets", "models", "final_refit"}
    if set(config) != required:
        raise ValueError(f"Study configuration fields must be exactly {sorted(required)}")
    if not config["feature_sets"] or len(set(config["feature_sets"])) != len(config["feature_sets"]):
        raise ValueError("Feature sets must be nonempty and unique")
    if any(group not in FEATURE_SETS for group in config["feature_sets"]):
        raise ValueError("Unknown feature set")
    model_configs = {}
    for model, source in config["models"].items():
        if model not in ("ridge", "lgbm", "svr"):
            raise ValueError(f"Unknown model: {model}")
        value = yaml.safe_load(_path(source, root).read_text())
        if value["model"] != model:
            raise ValueError(f"Model identity mismatch: {source}")
        model_configs[model] = value
    if not model_configs:
        raise ValueError("No model configurations")
    for field in ("feature_cache", "sample_submission", "split_manifest"):
        config[field] = str(_path(config[field], root))
    config["model_configs"] = model_configs
    return config


def numerical_environment():
    names = ("numpy", "scipy", "scikit-learn", "lightgbm", "joblib", "threadpoolctl", "PyYAML", "tqdm", "matplotlib")
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: importlib.metadata.version(name) for name in names}}


def training_sources(root=ROOT):
    paths = [root / name for name in ("scripts/run_track1_classical.py", "src/bp_monitor/data/classical.py",
             "src/bp_monitor/experiments/classical.py", "src/bp_monitor/experiments/classical_reporting.py",
             "src/bp_monitor/experiments/provenance.py")]
    paths.extend((root / "src/bp_monitor/methods").rglob("*.py"))
    return {str(path.relative_to(root)): file_hash(path) for path in sorted(set(paths))}


def check_test_order(cache, sample_path):
    with Path(sample_path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["ID", "Predicted_SBP", "Predicted_DBP"]:
            raise ValueError("Unexpected sample-submission schema")
        ids = [row["ID"] for row in reader]
    if ids != list(cache.test_ids) or len(set(ids)) != len(ids):
        raise ValueError("Cached test IDs do not exactly match sample-submission order")
    return ids


def write_submission(path, ids, prediction):
    prediction = np.asarray(prediction)
    if prediction.shape != (len(ids), 2) or not np.isfinite(prediction).all() or len(set(ids)) != len(ids):
        raise ValueError("Submission requires unique IDs and finite N x 2 predictions")
    atomic_csv(path, [{"ID": str(rid), "Predicted_SBP": float(p[0]), "Predicted_DBP": float(p[1])}
                     for rid, p in zip(ids, prediction, strict=True)], ["ID", "Predicted_SBP", "Predicted_DBP"])


def table_rows(trials):
    result = []
    for row in trials:
        flat = {key: row.get(key) for key in ("trial_id", "feature_group", "model", "status", "feature_count", "retained_feature_count", "elapsed_seconds")}
        flat["params"] = json.dumps(row["params"], sort_keys=True)
        for split in ("train", "validation"):
            for metric in ("sbp_mae", "dbp_mae", "weighted_mae"):
                flat[f"{split}_{metric}"] = row.get(f"{split}_metrics", {}).get(metric)
        flat["best_iterations"] = json.dumps(row.get("best_iterations", {}), sort_keys=True)
        flat["error"] = row.get("error", "")
        result.append(flat)
    return result


def final_refit(winner, cache, directory, identity, seed):
    directory.mkdir(parents=True, exist_ok=True)
    completion = directory / "completion.json"
    if completion.exists():
        saved = json.loads(completion.read_text())
        if saved.get("study_fingerprint") != identity or saved.get("trial_id") != winner["trial_id"]:
            raise ValueError("Completed final refit has incompatible provenance")
        if saved.get("status") == "complete":
            for name, expected in saved["file_sha256"].items():
                if file_hash(directory / name) != expected:
                    raise ValueError(f"Corrupted completed final refit: {name}")
            return saved
    group = winner["feature_group"]
    names = feature_set_columns(cache, group)
    x = cache.x_train[:, feature_set_indices(cache, group)]
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        bundle = fit_pair(winner["model"], winner["params"], x, cache.y_train, names,
                          fixed_iterations=winner["best_iterations"] if winner["model"] == "lgbm" else None, seed=seed)
        bundle["study_metadata"] = {"study_fingerprint": identity, "trial_id": winner["trial_id"],
            "feature_fingerprint": cache.fingerprint, "feature_group": group, "fit_partition": "all_training",
            "training_subjects": len(set(cache.train_subjects)), "training_records": len(cache.train_ids)}
        save_bundle(directory / "model.joblib", bundle)
        predictions = predict_bundle(bundle, cache.x_test[:, feature_set_indices(cache, group)], names)
        write_submission(directory / "final_submission.csv", cache.test_ids, predictions)
    info = {"status": "complete", **bundle["study_metadata"], "best_iterations": bundle["best_iterations"],
            "model_path": str(directory / "model.joblib"), "submission_path": str(directory / "final_submission.csv"),
            "records": len(cache.test_ids), "elapsed_seconds": time.perf_counter() - started,
            "preprocessing": bundle["preprocessing_summary"],
            "file_sha256": {name: file_hash(directory / name) for name in ("model.joblib", "final_submission.csv")}}
    atomic_json(directory / "completion.json", info)
    return info


@contextmanager
def study_lock(path):
    """OS-released lock: a killed process cannot leave a stale ownership claim."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another process owns this study: {path.stem}") from exc
        try:
            handle.seek(0)
            handle.truncate()
            handle.write(str(os.getpid()))
            handle.flush()
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def run_study(args, root=ROOT):
    run_id = args.resume or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f") + ("_pilot" if args.pilot else "")
    if Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("--resume requires a study ID, not a path")
    with study_lock(root / "results/track1/feat2lab_study/.locks" / f"{run_id}.lock"):
        return _run_study(args, root, run_id)


def _run_study(args, root, run_id):
    started = time.perf_counter()
    config = resolve_config(args.config, root)
    workers = args.workers if args.workers is not None else min(4, os.cpu_count() or 1)
    if workers < 1:
        raise ValueError("workers must be positive")
    cache = load_feature_cache(config["feature_cache"])
    check_test_order(cache, config["sample_submission"])
    split = load_or_create_split(cache, config["split_manifest"], seed=config["seed"], validation_subjects=config["validation_subjects"])
    groups = ["demo", "ppg"] if args.pilot else config["feature_sets"]
    model_configs = config["model_configs"]
    candidates = {model: candidate_parameters(model, value) for model, value in model_configs.items()}
    if args.pilot:
        candidates = {model: params[:1] for model, params in candidates.items()}
    env, sources = numerical_environment(), training_sources(root)
    scientific = {key: value for key, value in config.items() if key not in ("feature_cache", "sample_submission", "split_manifest", "models")}
    scientific.update(feature_sets=groups, pilot=args.pilot)
    identity_payload = {"scientific": scientific, "cache_fingerprint": cache.fingerprint,
                       "cache_files": cache.completion["file_sha256"], "split_sha256": split.manifest_sha256,
                       "sample_submission_sha256": file_hash(config["sample_submission"]),
                       "sources": sources, "environment": env, "candidates": candidates}
    identity = digest(identity_payload)
    study_dir = root / "results/track1/feat2lab_study" / run_id
    report_dir = root / "reports/track1/feat2lab_study" / run_id
    if args.resume:
        saved = json.loads((study_dir / "provenance.json").read_text())
        if saved["fingerprint"] != identity:
            raise ValueError("Resume refused: configuration, source, environment, split or feature provenance changed")
    else:
        study_dir.mkdir(parents=True, exist_ok=False)
        atomic_json(study_dir / "provenance.json", {"fingerprint": identity, **identity_payload})
        atomic_json(study_dir / "resolved_config.json", config)
        atomic_json(study_dir / "environment.json", env)
        atomic_json(study_dir / "split_manifest.json", split.manifest)
        for source in sources:
            destination = study_dir / "source" / source
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / source, destination)
    atomic_json(study_dir / "execution.json", {"workers": workers, "pilot": args.pilot, "resume": args.resume,
                "no_progress": args.no_progress, "started_at": datetime.now(timezone.utc).isoformat(), "argv": vars(args)})
    stop_file = study_dir / "stop_requested.json"
    if stop_file.exists():
        stop_file.unlink()
    handler = logging.FileHandler(study_dir / "study.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOGGER.addHandler(handler)
    LOGGER.info("Study %s: %d comparisons, workers=%d", run_id, len(groups) * len(candidates), workers)
    columns = {group: feature_set_columns(cache, group) for group in groups}
    atomic_json(study_dir / "feature_columns.json", columns)
    jobs = []
    for model, params_list in candidates.items():
        for group in groups:
            jobs.append({"model": model, "feature_group": group,
                "directory": str(root / f"results/track1/feat2lab_{model}" / run_id / group),
                "candidates": [{"trial_id": f"{model}__{group}__{i:03d}_{digest(params)[:10]}", "params": params}
                               for i, params in enumerate(params_list, 1)]})
    atomic_json(study_dir / "comparisons.json", jobs)
    total = sum(len(job["candidates"]) for job in jobs)
    atomic_json(study_dir / "status.json", {"status": "running", "expected_trials": total, "fingerprint": identity})
    ctx = {"x": cache.x_train, "y": cache.y_train, "ids": cache.train_ids, "subjects": cache.train_subjects,
           "train_indices": split.train_indices, "validation_indices": split.validation_indices,
           "columns": columns, "column_indices": {group: feature_set_indices(cache, group) for group in groups},
           "identity": identity, "feature_fingerprint": cache.fingerprint, "seed": config["seed"], "stop_file": str(stop_file)}
    outputs = []
    executor = None
    try:
        if workers == 1:
            _worker_init(ctx)
            with tqdm(total=total, disable=args.no_progress, desc="Classical trials", unit="pair") as progress:
                for job in jobs:
                    output = run_comparison(job, on_trial_end=lambda: progress.update(1))
                    outputs.append(output)
        else:
            executor = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                           initializer=_worker_init, initargs=(ctx,))
            futures = {executor.submit(run_comparison, job): job for job in jobs}
            last_log = time.monotonic()
            with tqdm(total=total, disable=args.no_progress, desc="Classical trials", unit="pair") as progress:
                while futures:
                    finished, _ = wait(futures, timeout=1, return_when=FIRST_COMPLETED)
                    for future in finished:
                        outputs.append(future.result())
                        del futures[future]
                    count, failed, scores = 0, 0, []
                    for job in jobs:
                        path = Path(job["directory"]) / "progress.json"
                        if path.exists():
                            state = json.loads(path.read_text())
                            count += state["completed"]
                            failed += state["failed"]
                            if state.get("best"):
                                scores.append(state["best"]["weighted_mae"])
                    progress.update(max(0, count + failed - progress.n))
                    progress.set_postfix(best=f"{min(scores):.3f}" if scores else "pending", failed=failed, refresh=False)
                    if time.monotonic() - last_log >= 30:
                        LOGGER.info("Completed %d/%d candidate pairs; failed=%d; best weighted MAE=%s", count, total, failed, min(scores) if scores else None)
                        last_log = time.monotonic()
        trials = sorted([row for output in outputs for row in output["trials"]], key=lambda row: row["trial_id"])
        best = sorted([output["best"] for output in outputs if output["best"]], key=ranking)
        for name, records in (("trials.csv", trials), ("comparisons.csv", best)):
            flat = table_rows(records)
            if flat:
                atomic_csv(study_dir / name, flat, list(flat[0]))
        if len(trials) != total or not all(output["complete"] for output in outputs):
            raise RuntimeError("Study incomplete: inspect per-trial failures and comparison progress")
        if training_sources(root) != sources:
            raise RuntimeError("Training source files changed during the study; provenance no longer matches")
        winner = best[0]
        atomic_json(study_dir / "winner.json", winner)
        reference = np.tile(np.median(cache.y_train[split.train_indices], axis=0), (len(split.validation_indices), 1))
        reference_metrics = metrics(cache.y_train[split.validation_indices], reference)
        atomic_json(study_dir / "median_reference.json", {"predictions": reference[0].tolist(), "validation_metrics": reference_metrics})
        refit = {"status": "not_requested"}
        if config["final_refit"] and not args.pilot:
            LOGGER.info("Refitting winner %s on all %d training records", winner["trial_id"], len(cache.train_ids))
            refit = final_refit(winner, cache, study_dir / "final_fit", identity, config["seed"])
        metadata = {"run_id": run_id, "pilot": args.pilot, "feature_fingerprint": cache.fingerprint,
                    "development_train_subjects": len(split.manifest["train_subjects"]),
                    "development_train_records": len(split.train_indices),
                    "development_validation_subjects": len(split.manifest["validation_subjects"]),
                    "development_validation_records": len(split.validation_indices),
                    "trial_count_expected": total, "feature_groups": groups, "models": list(candidates),
                    "winner_trial_id": winner["trial_id"], "refit": refit, "reference_metrics": reference_metrics,
                    "elapsed_seconds": time.perf_counter() - started}
        with Path(winner["prediction_path"]).open(newline="") as handle:
            winner_predictions = list(csv.DictReader(handle))
        from bp_monitor.experiments.classical_reporting import build_classical_report
        summary = build_classical_report(report_dir, trials, best, winner_predictions, metadata)
        if training_sources(root) != sources:
            raise RuntimeError("Source files changed during final fitting or reporting")
        atomic_json(study_dir / "summary.json", {**metadata, "winner": winner, "report_dir": str(report_dir), "report_summary": summary})
        atomic_json(study_dir / "status.json", {"status": "complete", "completed_trials": len(trials),
                    "completed_comparisons": len(best), "fingerprint": identity, "elapsed_seconds": time.perf_counter() - started})
        LOGGER.info("Complete: %s; winner weighted MAE=%.6f", study_dir, winner["validation_metrics"]["weighted_mae"])
        return study_dir
    except BaseException as exc:
        atomic_json(stop_file, {"reason": str(exc)})
        atomic_json(study_dir / "status.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "incomplete",
                    "error": f"{type(exc).__name__}: {exc}", "fingerprint": identity})
        LOGGER.exception("Study did not complete")
        raise
    finally:
        if executor:
            executor.shutdown(wait=True, cancel_futures=True)
        LOGGER.removeHandler(handler)
        handler.close()


def predict_saved(args):
    cache = load_feature_cache(args.feature_cache)
    bundle = load_bundle(args.model)
    info = bundle["study_metadata"]
    if info["feature_fingerprint"] != cache.fingerprint:
        raise ValueError("Model and feature cache fingerprints differ")
    group = info["feature_group"]
    names = feature_set_columns(cache, group)
    with threadpool_limits(limits=1):
        pred = predict_bundle(bundle, cache.x_test[:, feature_set_indices(cache, group)], names)
    write_submission(args.output, cache.test_ids, pred)
    LOGGER.info("Saved %d predictions to %s", len(pred), args.output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    study = commands.add_parser("study", help="Compare candidates, report, and refit the winner")
    study.add_argument("--config", type=Path, default=ROOT / "configs/methods/feat2lab_study/track1_core_v1.yaml")
    study.add_argument("--workers", type=int)
    study.add_argument("--resume", metavar="STUDY_ID")
    study.add_argument("--pilot", action="store_true")
    study.add_argument("--no-progress", action="store_true")
    predict = commands.add_parser("predict", help="Regenerate test predictions from a saved bundle")
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--feature-cache", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    # Normalize Paths before recording CLI overrides in JSON.
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, str(value.resolve()))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.command == "study":
        run_study(args)
    else:
        predict_saved(args)
    return 0
