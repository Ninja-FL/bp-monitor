"""Frozen-holdout orchestration, validation selection and saved-bundle inference."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import UPSTREAM_COMMIT
from .runtime import ROOT, atomic_json, environment, hash_file, hash_json, read_json, resolve_device, source_manifest
from .extraction import extract_cache, load_cache
from .models import fit_models, predict_models
from .blending import fit_calibration, select_blend, apply_pipeline, metrics

DEFAULT_CONFIG = ROOT / "configs/methods/hybrid_upstream/holdout_v1.yaml"
PATH_KEYS = ("data_root", "manifest_dir", "split_manifest", "cache_root", "result_root", "comparison_study", "comparison_cnn")


def config_from(path, *, data_root=None, device=None, workers=None):
    config = yaml.safe_load(Path(path).read_text())
    expected = {"schema_version", "method", "upstream_commit", *PATH_KEYS, "workers", "device", "extraction"}
    if set(config) != expected or config["schema_version"] != 1 or config["upstream_commit"] != UPSTREAM_COMMIT:
        raise ValueError("Unsupported hybrid configuration or upstream commit")
    if config["method"] != "hybrid_upstream_holdout_v1" or config["extraction"] != {}:
        raise ValueError("This method preserves the fixed upstream extraction and training recipe")
    for key in PATH_KEYS:
        p = Path(config[key])
        config[key] = str(p.resolve() if p.is_absolute() else (ROOT / p).resolve())
    if data_root is not None:
        config["data_root"] = str(Path(data_root).resolve())
    if device is not None:
        config["device"] = device
    if workers is not None:
        config["workers"] = workers
    if not isinstance(config["workers"], int) or config["workers"] < 1:
        raise ValueError("workers must be positive")
    return config


def partition(df, templates, ids):
    if len(ids) != len(set(ids)) or not df["ID"].is_unique:
        raise ValueError("Duplicate recording identity")
    index = pd.Index(df["ID"]).get_indexer(ids)
    if (index < 0).any():
        raise ValueError("Requested recording is absent from the cache")
    return df.iloc[index].reset_index(drop=True), {k: v[index] for k, v in templates.items()}


def frozen_split(df, split, cache_fingerprint):
    training, validation = split["train_ids"], split["validation_ids"]
    ts, vs = set(split["train_subjects"]), set(split["validation_subjects"])
    if ts & vs or set(training) & set(validation):
        raise ValueError("Frozen subject/recording split overlaps")
    if set(training) | set(validation) != set(df.loc[df.split == "train", "ID"]):
        raise ValueError("Frozen split does not cover the complete labelled inventory")
    for ids, subjects in ((training, ts), (validation, vs)):
        rows, _ = partition(df, {}, ids)
        if set(rows.pid) != subjects or not (rows.split == "train").all():
            raise ValueError("Frozen recording assignments disagree with subject assignments")
    if (len(ts), len(vs), len(training), len(validation)) != (720, 180, 2896, 724):
        raise ValueError("Full hybrid study requires the frozen 720/180 subject split")
    return {**split, "cache_fingerprint": cache_fingerprint, "parent_split_sha256": hash_json(split),
            "method": "hybrid_upstream_holdout_v1"}


@contextmanager
def run_lock(directory):
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    lock = directory.parent / ("." + directory.name + ".lock")
    with lock.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another process is using this run") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def file_inventory(directory, exclude=()):
    directory = Path(directory)
    return {str(p.relative_to(directory)): hash_file(p) for p in sorted(directory.rglob("*"))
            if p.is_file() and str(p.relative_to(directory)) not in exclude and not p.name.endswith(".tmp")}


def verify_files(directory, files):
    directory = Path(directory).resolve()
    for name, expected in files.items():
        p = (directory / name).resolve()
        if not p.is_relative_to(directory) or not p.is_file() or hash_file(p) != expected:
            raise ValueError(f"Missing, corrupt or escaping saved artifact: {name}")


def save_predictions(directory, df, predictions, stages, *, prefix):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    frame = df[["ID", "pid", "round", "sbp", "dbp"]].copy()
    for name, values in stages.items():
        frame[name + "_SBP"], frame[name + "_DBP"] = values[:, 0], values[:, 1]
    frame.to_csv(directory / f"{prefix}_predictions.csv", index=False)
    np.savez_compressed(directory / f"{prefix}_predictions.npz", **predictions, **{"stage_" + k: v for k, v in stages.items()})
    if np.isfinite(df[["sbp", "dbp"]].to_numpy()).all():
        result = {k: metrics(df, v) for k, v in stages.items()}
        atomic_json(directory / f"{prefix}_metrics.json", result)
        return result
    return {}


def write_submissions(directory, df, stages, data_root):
    sample = pd.read_csv(Path(data_root) / "Sample_Submission.csv", dtype={"ID": str})
    if not sample.ID.is_unique or not df.ID.is_unique or set(df.ID) != set(sample.ID):
        raise ValueError("Test prediction IDs differ from the official submission")
    for name, key in (("sub_blend.csv", "blend_round_corrected"), ("sub_blend_aami.csv", "blend_high_bp")):
        pred = stages[key]
        if pred.shape != (len(df), 2) or not np.isfinite(pred).all() or not (pred[:, 0] > pred[:, 1]).all():
            raise ValueError("Invalid submission target order or values")
        values = pd.DataFrame({"ID": df.ID, "Predicted_SBP": pred[:, 0], "Predicted_DBP": pred[:, 1]})
        out = sample[["ID"]].merge(values, on="ID", how="left", validate="one_to_one")
        out.round(2).to_csv(Path(directory) / name, index=False)


def existing_comparisons(config, validation):
    """Recompute historical scores after an exact ID/target join; never refit."""
    sources = []
    study = Path(config["comparison_study"])
    if (study / "comparisons.csv").exists():
        table = pd.read_csv(study / "comparisons.csv")
        for model, group in table.groupby("model"):
            best = group.sort_values("validation_weighted_mae").iloc[0]
            folder = study.parent.parent / ("feat2lab_" + model) / study.name / best.feature_group
            sources.append((f"Existing {model} ({best.feature_group})", folder / "trials" / best.trial_id / "validation_predictions.csv"))
    cnn = Path(config["comparison_cnn"]) / "best_val_predictions.csv"
    if cnn.exists():
        sources.append(("Existing CNN–BiLSTM", cnn))
    results = []
    for label, path in sources:
        old = pd.read_csv(path)
        if not old.ID.is_unique or set(old.ID) != set(validation.ID):
            raise ValueError(f"Historical comparison ID mismatch: {label}")
        old = old.set_index("ID").loc[validation.ID]
        true_cols = ["SBP", "DBP"] if "SBP" in old else ["True_SBP", "True_DBP"]
        if not np.allclose(old[true_cols].to_numpy(), validation[["sbp", "dbp"]].to_numpy(), atol=1e-5, rtol=0):
            raise ValueError(f"Historical comparison target mismatch: {label}")
        pred = old[["Predicted_SBP", "Predicted_DBP"]].to_numpy()
        results.append({"model": label, **metrics(validation, pred), "source_sha256": hash_file(path), "source": str(path)})
    return results


def markdown_report(run_dir, summary):
    lines = ["# Upstream hybrid reproduction on the frozen development split", "",
             "Development-selection results on 180 held-out subjects / 724 recordings. Only the blend weight was selected; no internal cross-validation or model search was performed.", "",
             f"Upstream commit: `{UPSTREAM_COMMIT}`. Device: `{summary['device']}`. Selected neural weight: **{summary['weight']:.1f}**.", "",
             "## Recording-level comparison", "", "| Method | SBP MAE | DBP MAE | Weighted MAE |", "|---|---:|---:|---:|"]
    rows = [{"model": k, **summary["validation_metrics"][k]} for k in ("gbm_raw", "fusion_raw", "blend_raw")]
    rows += summary["existing_comparisons"]
    for row in rows:
        lines.append(f"| {row['model']} | {row['SBP_MAE']:.4f} | {row['DBP_MAE']:.4f} | {row['weighted_MAE']:.4f} |")
    lines += ["", "## Predictions using repeated recordings", "", "| Stage | SBP MAE | DBP MAE | Weighted MAE |", "|---|---:|---:|---:|"]
    for name, row in summary["validation_metrics"].items():
        if not name.endswith("_raw"):
            lines.append(f"| {name} | {row['SBP_MAE']:.4f} | {row['DBP_MAE']:.4f} | {row['weighted_MAE']:.4f} |")
    lines += ["", "The input features differ from the existing methods and include medication and recording round. Postprocessed predictions use multiple recordings per subject. These rows do not isolate architectural improvements.", "",
              "The blend weight was chosen after subject averaging and before round correction. All normalization, target centering, round correction and high-BP thresholds were fitted on development-training subjects. Final refits used all 900 labelled subjects with the weight fixed.", "",
              "The high-BP alternative is a predefined factor-1.3 transformation, not a measured distribution-shift or competition-test result. Both submission files were generated locally; neither was uploaded.", ""]
    (Path(run_dir) / "report.md").write_text("\n".join(lines))


def make_bundle(directory, stage, cache, cache_fingerprint, weight, calibration, recording_ids):
    atomic_json(directory / "calibration.json", calibration)
    bundle = {"schema_version": 1, "stage": stage, "models_dir": "models", "cache_dir": str(cache),
              "cache_fingerprint": cache_fingerprint, "weight": weight, "calibration_file": "calibration.json",
              "recording_ids": list(recording_ids),
              "files": file_inventory(directory, exclude=("bundle.json",))}
    bundle["metadata_sha256"] = hash_json(bundle)
    atomic_json(directory / "bundle.json", bundle)
    return bundle


def study(config, run_dir, *, resume=False):
    run_dir = Path(run_dir).resolve()
    with run_lock(run_dir):
        if run_dir.exists() and any(run_dir.iterdir()) and not resume:
            raise ValueError("Run already exists; choose a new directory or use --resume")
        cache = extract_cache(config, data_root=config["data_root"], cache_root=config["cache_root"], workers=config["workers"], resume=True)
        df, templates, cache_manifest = load_cache(cache, data_root=config["data_root"])
        if cache_manifest["pilot"]:
            raise ValueError("A pilot cache cannot be used for the full study")
        split = frozen_split(df, read_json(config["split_manifest"]), cache_manifest["fingerprint"])
        training, train_t = partition(df, templates, split["train_ids"])
        validation, val_t = partition(df, templates, split["validation_ids"])
        comparisons = existing_comparisons(config, validation)
        device = resolve_device(config["device"])
        identity = {"sources": source_manifest(), "environment": environment(), "device": device,
                    "cache_fingerprint": cache_manifest["fingerprint"], "split": split,
                    "protocol": "fixed-holdout-blend-only-v1", "upstream_commit": UPSTREAM_COMMIT,
                    "comparison_sources": [{"model": row["model"], "sha256": row["source_sha256"]} for row in comparisons]}
        if (run_dir / "run.json").exists():
            if read_json(run_dir / "run.json")["identity"] != identity:
                raise ValueError("Incompatible run identity; refuse resume")
            if (run_dir / "complete.json").exists():
                verify_files(run_dir, read_json(run_dir / "complete.json")["files"])
                return read_json(run_dir / "summary.json")
        elif run_dir.exists() and any(run_dir.iterdir()):
            raise ValueError("Existing run lacks verifiable provenance")
        run_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(run_dir / "run.json", {"identity": identity, "config": config, "cache_dir": str(cache)})
        atomic_json(run_dir / "split.json", split)
        dev = run_dir / "development"
        print("Training development models: 720 subjects", flush=True)
        fit_models(training, train_t, dev / "models", data_root=config["data_root"], stage="development", device=device, resume=resume, identity=identity)
        predictions = predict_models(dev / "models", validation, val_t, data_root=config["data_root"], device=device)
        selection = select_blend(validation, predictions["gbm"], predictions["fusion"])
        atomic_json(dev / "selection.json", selection)
        calibration = fit_calibration(training)
        stages = apply_pipeline(validation, predictions["gbm"], predictions["fusion"], selection["weight"], calibration)
        scores = save_predictions(dev, validation, predictions, stages, prefix="validation")
        make_bundle(dev, "development", cache, cache_manifest["fingerprint"], selection["weight"], calibration, validation.ID)
        print(f"Selected neural weight {selection['weight']:.1f}; validation weighted MAE {scores['blend_round_corrected']['weighted_MAE']:.4f}", flush=True)
        all_ids = df.loc[df.split == "train", "ID"].tolist()
        test_ids = pd.read_csv(Path(config["data_root"]) / "Sample_Submission.csv").ID.tolist()
        all_training, all_t = partition(df, templates, all_ids)
        test, test_t = partition(df, templates, test_ids)
        final = run_dir / "final"
        print("Refitting final models: all 900 labelled subjects", flush=True)
        fit_models(all_training, all_t, final / "models", data_root=config["data_root"], stage="final", device=device, resume=resume, identity=identity)
        test_predictions = predict_models(final / "models", test, test_t, data_root=config["data_root"], device=device)
        final_calibration = fit_calibration(all_training)
        test_stages = apply_pipeline(test, test_predictions["gbm"], test_predictions["fusion"], selection["weight"], final_calibration)
        save_predictions(final, test, test_predictions, test_stages, prefix="test")
        write_submissions(final, test, test_stages, config["data_root"])
        make_bundle(final, "final", cache, cache_manifest["fingerprint"], selection["weight"], final_calibration, test.ID)
        summary = {"status": "complete", "method": config["method"], "upstream_commit": UPSTREAM_COMMIT, "device": device,
                   "weight": selection["weight"], "validation_metrics": scores, "existing_comparisons": comparisons,
                   "evaluation_scope": "development-selection", "train_subjects": 720, "validation_subjects": 180,
                   "train_records": len(training), "validation_records": len(validation), "final_train_records": len(all_training),
                   "test_records": len(test), "cache_fingerprint": cache_manifest["fingerprint"], "failed_extraction_records": cache_manifest["failed_recordings"]}
        atomic_json(run_dir / "summary.json", summary)
        markdown_report(run_dir, summary)
        atomic_json(run_dir / "complete.json", {"identity_sha256": hash_json(identity), "files": file_inventory(run_dir, exclude=("complete.json",))})
        return summary


def predict_bundle(bundle_path, config, output_dir, *, cache_dir=None, device="auto", verify_saved=False):
    bundle_path = Path(bundle_path).resolve()
    directory = bundle_path.parent
    bundle = read_json(bundle_path)
    if bundle.get("metadata_sha256") != hash_json({k: v for k, v in bundle.items() if k != "metadata_sha256"}):
        raise ValueError("Saved bundle metadata checksum mismatch")
    verify_files(directory, bundle["files"])
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise ValueError("Prediction/verification output must be a new directory")
    if output_dir.is_relative_to(directory) or directory.is_relative_to(output_dir):
        raise ValueError("Verification output must be separate from the saved bundle")
    cache = Path(cache_dir or bundle["cache_dir"])
    df, templates, manifest = load_cache(cache, data_root=config["data_root"])
    if manifest["fingerprint"] != bundle["cache_fingerprint"]:
        raise ValueError("Bundle and feature cache identities differ")
    if bundle["stage"] == "development":
        ids = bundle["recording_ids"]
        prefix = "validation"
    elif bundle["stage"] == "final":
        ids = pd.read_csv(Path(config["data_root"]) / "Sample_Submission.csv").ID.tolist()
        if ids != bundle["recording_ids"]:
            raise ValueError("Final bundle recording order differs from official test IDs")
        prefix = "test"
    else:
        raise ValueError("Unsupported bundle stage")
    rows, tensors = partition(df, templates, ids)
    predictions = predict_models(directory / bundle["models_dir"], rows, tensors, data_root=config["data_root"], device=resolve_device(device))
    stages = apply_pipeline(rows, predictions["gbm"], predictions["fusion"], bundle["weight"], read_json(directory / bundle["calibration_file"]))
    differences = {}
    if verify_saved:
        with np.load(directory / f"{prefix}_predictions.npz", allow_pickle=False) as saved:
            for name, values in {**predictions, **{"stage_"+k:v for k,v in stages.items()}}.items():
                delta = float(np.max(np.abs(saved[name] - values)))
                differences[name] = delta
                if not np.allclose(saved[name], values, atol=1e-5, rtol=0):
                    raise ValueError(f"Reloaded predictions differ: {name} ({delta})")
    output_dir.mkdir(parents=True)
    result = save_predictions(output_dir, rows, predictions, stages, prefix=prefix)
    if prefix == "test":
        write_submissions(output_dir, rows, stages, config["data_root"])
        if verify_saved:
            for name in ("sub_blend.csv", "sub_blend_aami.csv"):
                if hash_file(output_dir / name) != hash_file(directory / name):
                    raise ValueError("Reloaded submission bytes differ")
    verification = {"status": "passed", "bundle_sha256": hash_file(bundle_path), "records": len(rows),
                    "prediction_max_absolute_difference": differences, "metrics": result}
    atomic_json(output_dir / "verification.json", verification)
    return verification


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("extract", "study", "predict", "evaluate"):
        p = sub.add_parser(command)
        p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        p.add_argument("--data-root", type=Path)
        p.add_argument("--device", choices=("auto", "cpu", "cuda"))
        if command in ("extract", "study"):
            p.add_argument("--workers", type=int)
            p.add_argument("--resume", action="store_true")
        if command == "extract":
            p.add_argument("--pilot", type=int, default=0)
        elif command == "study":
            p.add_argument("--run-dir", type=Path)
        else:
            p.add_argument("--output-dir", type=Path, required=True)
            p.add_argument("--cache-dir", type=Path)
            if command == "predict":
                p.add_argument("--bundle", type=Path, required=True)
            else:
                p.add_argument("--run-dir", type=Path, required=True)
                p.add_argument("--stage", choices=("development", "final"), default="development")
    args = parser.parse_args(argv)
    try:
        config = config_from(args.config, data_root=args.data_root, device=args.device, workers=getattr(args, "workers", None))
        if args.command == "extract":
            result = {"cache_dir": str(extract_cache(config, data_root=config["data_root"], cache_root=config["cache_root"], workers=config["workers"], pilot=args.pilot, resume=args.resume))}
        elif args.command == "study":
            run_dir = args.run_dir or Path(config["result_root"]) / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            result = study(config, run_dir, resume=args.resume)
            result = {"run_dir": str(run_dir), "weight": result["weight"], "status": result["status"]}
        else:
            bundle = args.bundle if args.command == "predict" else args.run_dir / args.stage / "bundle.json"
            result = predict_bundle(bundle, config, args.output_dir, cache_dir=args.cache_dir, device=config["device"], verify_saved=args.command == "evaluate")
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0
