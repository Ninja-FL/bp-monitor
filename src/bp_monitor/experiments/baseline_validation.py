"""Independent validation of saved CNN runs, using their verified source snapshots.

The historical run and feature cache are read-only inputs. Targets are recomputed
from raw cuff measurements; a feature cache is optional extra corroboration.
Saved float32 predictions may differ across CPU/CUDA kernels: the absolute
prediction tolerance is 0.002 mmHg and metric tolerance is 0.0002 mmHg. Original
CSV-vs-history metrics retain a much tighter 1e-6 mmHg check.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
from scipy.io import loadmat

from bp_monitor.experiments.provenance import atomic_json, digest, file_hash

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PREDICTION_ATOL = 0.002
INFERENCE_METRIC_ATOL = 0.0002
HISTORY_METRIC_ATOL = 1e-6
METRICS = ("sbp_mae", "dbp_mae", "weighted_mae")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def check_close(left, right, tolerance, label):
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    require(left.shape == right.shape and left.size > 0, f"{label}: shape mismatch or empty values")
    require(np.isfinite(left).all() and np.isfinite(right).all(), f"{label}: nonfinite values")
    difference = float(np.max(np.abs(left - right)))
    require(difference <= tolerance, f"{label}: difference {difference} exceeds {tolerance}")
    return difference


def score(truth, prediction):
    """Record-weighted MAEs for finite [SBP, DBP] arrays, in mmHg."""
    truth, prediction = np.asarray(truth, dtype=float), np.asarray(prediction, dtype=float)
    require(truth.ndim == 2 and truth.shape[1] == 2 and len(truth) > 0,
            "Targets must be a nonempty [SBP, DBP] array")
    require(truth.shape == prediction.shape, "Prediction/target shape mismatch")
    require(np.isfinite(truth).all() and np.isfinite(prediction).all(), "Nonfinite scores")
    sbp, dbp = np.abs(truth - prediction).mean(axis=0).tolist()
    return {"records": len(truth), "sbp_mae": sbp, "dbp_mae": dbp,
            "weighted_mae": 0.6 * sbp + 0.4 * dbp}


def subject_of(record_id):
    parts = record_id.split("_")
    require(len(parts) == 3 and parts[0] == "subject" and parts[2].isdigit()
            and int(parts[2]) > 0, f"Invalid recording ID: {record_id}")
    return parts[1]


def verify_split(manifest, splits, config):
    """Validate the frozen partition and reproduce the original seeded split."""
    train, validation = manifest["train_subjects"], manifest["validation_subjects"]
    for label, values in (("Training", train), ("Validation", validation)):
        require(values and values == sorted(set(values)), f"{label} subjects are empty/duplicated/unsorted")
    require(not set(train) & set(validation), "Subject leakage")
    require(not (set(train) | set(validation)) & set(splits.get("test", [])), "Test subject leakage")
    require(splits["train"] == train and splits["val"] == validation, "Subject split mismatch")
    require(config["seed"] == splits["seed"] == manifest["seed"], "Split seed mismatch")
    subjects = sorted(train + validation)
    count = max(1, math.ceil(len(subjects) * config["val_fraction"]))
    require(count == len(validation) == manifest["validation_subject_count"], "Validation subject count mismatch")
    order = np.random.default_rng(config["seed"]).permutation(len(subjects))
    require(sorted(subjects[i] for i in order[:count]) == validation, "Seeded subject split differs")
    require(config["train_subjects"] == len(train) and config["val_subjects"] == len(validation),
            "Configured subject count mismatch")
    for key, expected_subjects, count_key in (("train_ids", train, "train_records"),
                                             ("validation_ids", validation, "val_records")):
        ids = manifest[key]
        require(ids and len(ids) == len(set(ids)) == config[count_key], f"{key}: duplicate or wrong recording count")
        require({subject_of(rid) for rid in ids} == set(expected_subjects), f"{key}: recording subject mismatch")
    require(not set(manifest["train_ids"]) & set(manifest["validation_ids"]), "Recording leakage")


def resolve_data_root(config, override=None, project_root=PROJECT_ROOT):
    """Explicit relocation wins; then the current checkout, then the historical path."""
    choices = ([Path(override)] if override else
               [Path(project_root) / "data/bhi-2026-data-challenge-competition-track1", Path(config["data_root"])])
    for path in choices:
        if (path / "train").is_dir():
            return path.resolve()
    raise FileNotFoundError("Training MAT directory unavailable; supply --data-root")


def load_raw_targets(data_root, manifest):
    """Cuff average for each adjacent pair, independent of loader and cache."""
    expected_subjects = sorted(manifest["train_subjects"] + manifest["validation_subjects"])
    paths = sorted((Path(data_root) / "train").glob("*.mat"))
    require([path.stem for path in paths] == expected_subjects, "Raw training subject inventory mismatch")
    targets = {}
    hashes = {}
    for path in paths:
        hashes[f"train/{path.name}"] = file_hash(path)
        cuff = np.asarray(loadmat(path, variable_names=["sbpdbp"])["sbpdbp"], dtype=float)
        require((cuff.ndim == 1 and cuff.size % 2 == 0) or (cuff.ndim == 2 and cuff.shape[1] == 2),
                f"Invalid cuff shape: {path.name}")
        cuff = cuff.reshape(-1, 2)
        require(len(cuff) >= 2 and np.isfinite(cuff).all(), f"Invalid cuff values: {path.name}")
        targets.update({f"subject_{path.stem}_{index}": values
                        for index, values in enumerate((cuff[:-1] + cuff[1:]) / 2, 1)})
    require(set(targets) == set(manifest["train_ids"] + manifest["validation_ids"]),
            "Raw target recording inventory mismatch")
    if "train_inventory_sha256" in manifest:
        require(digest({"ids": list(targets), "subjects": [subject_of(rid) for rid in targets]})
                == manifest["train_inventory_sha256"], "Raw recording inventory fingerprint mismatch")
    return targets, hashes


def training_scales(targets, manifest):
    values = np.asarray([targets[rid] for rid in manifest["train_ids"]], dtype=float)[:, ::-1]
    deviation = values.std(axis=0)
    return values.mean(axis=0), np.where(deviation > 0, deviation, 1.0)


def verify_history(rows, config, summary):
    require(summary["status"] == "completed", "Training did not complete")
    require(summary["epochs_completed"] == config["epochs"], "Epoch completion count differs")
    require(summary["train_records"] == config["train_records"] and summary["val_records"] == config["val_records"],
            "Summary recording counts differ")
    require([int(row["epoch"]) for row in rows] == list(range(1, config["epochs"] + 1)), "Epoch history incomplete")
    for row in rows:
        for phase, count in (("train", config["train_records"]), ("val", config["val_records"])):
            require(int(row[f"{phase}_records"]) == count, "An epoch lost recordings")
            values = [float(row[f"{phase}_{key}"]) for key in ("loss", *METRICS)]
            require(np.isfinite(values).all() and min(values) >= 0, "Invalid epoch metric")
            check_close(values[-1], 0.6 * values[1] + 0.4 * values[2], 1e-9, "Epoch weighted MAE")
    best = min(rows, key=lambda row: (float(row["val_weighted_mae"]), int(row["epoch"])))
    require(summary["best_epoch"] == int(best["epoch"]), "Summary best epoch mismatch")
    check_close(summary["best_val_weighted_mae"], float(best["val_weighted_mae"]),
                HISTORY_METRIC_ATOL, "Summary best metric")
    if "last_epoch" in summary:
        for key, value in rows[-1].items():
            if value != "":
                check_close(summary["last_epoch"][key], float(value), 1e-9, f"Summary last epoch {key}")
    return best, rows[-1]


def verify_saved_predictions(rows, manifest, targets, best):
    ids = [row["ID"] for row in rows]
    require(ids == manifest["validation_ids"] and len(set(ids)) == len(ids), "Saved validation prediction order/coverage mismatch")
    truth = np.asarray([[float(row["True_SBP"]), float(row["True_DBP"])] for row in rows])
    expected = np.asarray([targets[rid] for rid in ids], dtype=np.float32).astype(float)
    check_close(truth, expected, 0, "Saved labels differ from raw cuff targets")
    prediction = np.asarray([[float(row["Predicted_SBP"]), float(row["Predicted_DBP"])] for row in rows])
    metrics = score(truth, prediction)
    for key in METRICS:
        check_close(metrics[key], float(best[f"val_{key}"]), HISTORY_METRIC_ATOL, f"Saved CSV {key}")
    return ids, truth, prediction, metrics


@contextmanager
def source_modules(source_dir):
    """Load verified snapshots without writing __pycache__ into the original run."""
    names = ("Data_Loader", "Baseline")
    previous = {name: sys.modules.get(name) for name in names}
    bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        modules = {}
        for name in names:
            spec = importlib.util.spec_from_file_location(name, Path(source_dir) / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            modules[name] = module
        yield modules["Baseline"], modules["Data_Loader"]
    finally:
        sys.dont_write_bytecode = bytecode
        for name, old in previous.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


def evaluate(run_dir, output_dir, split_manifest, data_root=None, feature_cache=None, device="auto"):
    import torch
    from torch.utils.data import DataLoader, Subset
    from tqdm import tqdm

    started = time.perf_counter()
    run_dir, output_dir, split_manifest = map(lambda p: Path(p).resolve(), (run_dir, output_dir, split_manifest))
    require(output_dir != run_dir and run_dir not in output_dir.parents,
            "Choose an output directory outside the historical run")
    output_dir.mkdir(parents=True, exist_ok=False)
    atomic_json(output_dir / "status.json", {"status": "running"})
    try:
        artifacts = ("config.json", "summary.json", "splits.json", "epochs.csv", "best.pt", "last.pt", "best_val_predictions.csv")
        original_hashes = {name: file_hash(run_dir / name) for name in artifacts}
        config, summary = read_json(run_dir / "config.json"), read_json(run_dir / "summary.json")
        manifest, splits = read_json(split_manifest), read_json(run_dir / "splits.json")
        verify_split(manifest, splits, config)
        for name in ("split_manifest.json",):
            if (run_dir / name).exists():
                require(read_json(run_dir / name) == manifest, "Run and supplied split manifests differ")
        if (run_dir / "preflight.json").exists():
            preflight = read_json(run_dir / "preflight.json")
            require(preflight["status"] == "passed", "Preflight did not pass")
            require(file_hash(run_dir / "split_manifest.json") == preflight["split_sha256"], "Preflight split hash mismatch")
        source_hashes = config["source_sha256"]
        require({"Baseline.py", "Data_Loader.py", "run_track1_baseline.py"} <= source_hashes.keys(), "Missing source hashes")
        for name, expected in source_hashes.items():
            require(Path(name).name == name, "Invalid source snapshot filename")
            require(file_hash(run_dir / "source" / name) == expected, f"Source snapshot hash mismatch: {name}")
        raw_root = resolve_data_root(config, data_root)
        targets, raw_hashes = load_raw_targets(raw_root, manifest)
        cache_checks = {}
        if feature_cache:
            cache = Path(feature_cache)
            complete = read_json(cache / "completion.json")
            require(complete["fingerprint"] == manifest["cache_fingerprint"], "Feature cache identity mismatch")
            for name in ("targets_train.csv", "input_manifest.json"):
                cache_checks[name] = file_hash(cache / name)
                require(cache_checks[name] == complete["file_sha256"][name], f"Cache hash mismatch: {name}")
            cached_rows = read_csv(cache / "targets_train.csv")
            cached = {row["ID"]: [float(row["SBP"]), float(row["DBP"])] for row in cached_rows}
            require(len(cached) == len(cached_rows) and set(cached) == set(targets), "Cached target ID mismatch")
            check_close([cached[rid] for rid in targets], list(targets.values()), 0, "Cached cuff targets")
        else:
            cache = split_manifest.parent
        input_path = cache / "input_manifest.json"
        input_hash = None
        if input_path.exists():
            input_hash = file_hash(input_path)
            if (run_dir / "preflight.json").exists():
                require(input_hash == preflight["input_manifest_sha256"], "Raw input manifest hash mismatch")
            expected_raw = {row["path"]: row["sha256"] for row in read_json(input_path) if row["split"] == "train"}
            require(raw_hashes == expected_raw, "Raw input checksum mismatch")
        mean, deviation = training_scales(targets, manifest)
        require(config["normalization"] == "training-subject targets only", "Expected training-only output scales")
        require(config["target_order"] == ["DBP", "SBP"], "Configured target order mismatch")
        check_close(config["bp_mean"], mean, 1e-12, "Training-only BP mean")
        check_close(config["bp_std"], deviation, 1e-12, "Training-only BP standard deviation")
        history = read_csv(run_dir / "epochs.csv")
        best, last = verify_history(history, config, summary)
        checkpoints = {}
        for name, row in (("best.pt", best), ("last.pt", last)):
            checkpoint = torch.load(run_dir / name, map_location="cpu", weights_only=True)
            require(checkpoint["epoch"] == int(row["epoch"]), f"Checkpoint epoch mismatch: {name}")
            require(checkpoint["config"] == config and checkpoint["output_order"] == ["DBP", "SBP"], f"Checkpoint config mismatch: {name}")
            for key, value in row.items():
                if value != "":
                    check_close(checkpoint["metrics"][key], float(value), 1e-9, f"{name} history {key}")
            for key, expected in (("bp_mean", mean), ("bp_std", deviation)):
                check_close(checkpoint["model_state_dict"][key].numpy(), expected.astype(np.float32), 0, f"{name} {key}")
            checkpoints[name] = checkpoint
        ids, truth, saved, metrics = verify_saved_predictions(read_csv(run_dir / "best_val_predictions.csv"), manifest, targets, best)
        actual_device = "cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device
        require(actual_device != "cuda" or torch.cuda.is_available(), "CUDA unavailable; select --device cpu")
        random.seed(config["seed"])
        np.random.seed(config["seed"] % 2**32)
        torch.manual_seed(config["seed"])
        if actual_device == "cuda":
            torch.cuda.manual_seed_all(config["seed"])
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        with source_modules(run_dir / "source") as (baseline, loader_module):
            dataset = loader_module.MISSION1BP_Dataset(str(raw_root / "train"), with_target=True)
            train_ids = [f"subject_{Path(path).stem}_{index}" for path, index in dataset.index if Path(path).stem in splits["train"]]
            val_indices = [i for i, (path, _) in enumerate(dataset.index) if Path(path).stem in splits["val"]]
            require(train_ids == manifest["train_ids"], "Snapshot loader training inventory mismatch")
            model = baseline.BiLSTM_BP(in_channels=17, demo_dim=4).to(actual_device)
            require(sum(p.numel() for p in model.parameters()) == config["parameters"], "Model parameter count mismatch")
            model.load_state_dict(checkpoints["best.pt"]["model_state_dict"])
            model.eval()
            loader = DataLoader(Subset(dataset, val_indices), batch_size=config["batch_size"], shuffle=False, num_workers=0)
            reproduced_ids, predicted, labels_all = [], [], []
            with torch.inference_mode():
                for signals, labels, demos, _, batch_ids, _ in tqdm(loader, desc="Verify validation", unit="batch"):
                    require(all(torch.isfinite(x).all().item() for x in (signals, labels, demos)), "Nonfinite inference inputs")
                    _, output = model(signals.to(actual_device), demos=demos.to(actual_device))
                    reproduced_ids.extend(batch_ids)
                    predicted.extend(output.cpu().numpy()[:, ::-1].astype(float))
                    labels_all.extend(labels.numpy()[:, ::-1].astype(float))
        require(reproduced_ids == ids, "Reloaded prediction inventory/order mismatch")
        check_close(labels_all, truth, 0, "Reloaded loader labels")
        prediction_difference = check_close(predicted, saved, PREDICTION_ATOL, "Reloaded predictions")
        reproduced_metrics = score(truth, predicted)
        metric_differences = {key: check_close(reproduced_metrics[key], metrics[key], INFERENCE_METRIC_ATOL, f"Reloaded {key}") for key in METRICS}
        with (output_dir / "validation_predictions.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["ID", "True_SBP", "True_DBP", "Predicted_SBP", "Predicted_DBP"])
            writer.writerows([rid, *target, *prediction] for rid, target, prediction in zip(ids, truth, predicted))
        result = {"status": "complete", "scope": "development-selection results; not competition-test scores", "units": "mmHg",
                  "best_epoch": int(best["epoch"]), "last_epoch": int(last["epoch"]), "saved_csv": metrics,
                  "reloaded_model": reproduced_metrics, "last_epoch_metrics": {key: float(last[f"val_{key}"]) for key in METRICS},
                  "train_subjects": len(splits["train"]), "validation_subjects": len(splits["val"]),
                  "train_records": config["train_records"], "validation_records": config["val_records"],
                  "maximum_prediction_difference_mmHg": prediction_difference, "metric_differences_mmHg": metric_differences,
                  "prediction_absolute_tolerance_mmHg": PREDICTION_ATOL, "metric_absolute_tolerance_mmHg": INFERENCE_METRIC_ATOL,
                  "device": actual_device, "duration_seconds": time.perf_counter() - started}
        atomic_json(output_dir / "validation_metrics.json", result)
        require(original_hashes == {name: file_hash(run_dir / name) for name in artifacts},
                "Original run artifacts changed during verification")
        atomic_json(output_dir / "provenance.json", {"run_dir": str(run_dir), "data_root": str(raw_root),
                    "split_manifest": str(split_manifest), "split_sha256": file_hash(split_manifest), "split_identity": digest(manifest),
                    "run_artifacts_sha256": original_hashes,
                    "source_snapshot_sha256": source_hashes, "raw_training_file_sha256": raw_hashes,
                    "input_manifest_sha256": input_hash, "feature_cache_checks": cache_checks,
                    "verifier_sha256": file_hash(__file__), "environment": {"python": platform.python_version(),
                    "numpy": np.__version__, "torch": torch.__version__, "cuda": torch.version.cuda},
                    "created_at": datetime.now(timezone.utc).isoformat()})
        report = f"""# CNN + BiLSTM checkpoint verification

Verified run `{run_dir.name}`: {result['train_subjects']} training subjects / {result['train_records']} recordings and {result['validation_subjects']} validation subjects / {result['validation_records']} recordings. The best checkpoint is epoch **{result['best_epoch']}** of {config['epochs']}.

| Validation result | SBP MAE | DBP MAE | Weighted MAE |
|---|---:|---:|---:|
| Saved predictions | {metrics['sbp_mae']:.4f} | {metrics['dbp_mae']:.4f} | {metrics['weighted_mae']:.4f} |
| Reloaded checkpoint | {reproduced_metrics['sbp_mae']:.4f} | {reproduced_metrics['dbp_mae']:.4f} | {reproduced_metrics['weighted_mae']:.4f} |

Errors are record-weighted, in mmHg; weighted MAE = 0.6 × SBP MAE + 0.4 × DBP MAE. These are development-selection results, not official test scores. The validation set selected the checkpoint.

The verifier checks source snapshots, the seeded subject/recording split, all epoch inventories and weighted metrics, both checkpoint metadata, training-only target scales, raw cuff averages, and saved predictions. It then runs inference on every validation recording using the source snapshots. Maximum prediction difference: {prediction_difference:.9g} mmHg on `{actual_device}`. Cross-device float32 tolerance is {PREDICTION_ATOL} mmHg per prediction and {INFERENCE_METRIC_ATOL} mmHg per MAE; the saved-CSV/history comparison uses {HISTORY_METRIC_ATOL} mmHg. No model training occurs.

- [Verification metrics](validation_metrics.json)
- [Verification provenance](provenance.json)
- Local generated artifact: `validation_predictions.csv` (individual predictions; excluded from the public aggregate report).
- Local original run: `{run_dir.name}` (checkpoints, raw inputs, and original prediction CSV remain local).
"""
        (output_dir / "report.md").write_text(report)
        atomic_json(output_dir / "status.json", {"status": "complete", "duration_seconds": result["duration_seconds"]})
        return result
    except BaseException as error:
        atomic_json(output_dir / "status.json", {"status": "failed", "error": f"{type(error).__name__}: {error}"})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Completed subject-held-out baseline run")
    parser.add_argument("--output-dir", type=Path, required=True, help="New verification directory outside the original run")
    parser.add_argument("--split-manifest", type=Path, default=PROJECT_ROOT / "reproducibility/track1/subject_holdout_80_20_seed42.json")
    parser.add_argument("--data-root", type=Path, help="Relocated competition data directory containing train/")
    parser.add_argument("--feature-cache", type=Path, help="Optional frozen feature cache for additional target/checksum cross-checks")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    result = evaluate(**vars(args))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
