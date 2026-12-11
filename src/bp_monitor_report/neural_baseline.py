"""N01 seed recovery with frozen split membership and archived model sources.

Only seeds 43 and 44 are fitted, for exactly 15 epochs. Seed 42 is reused after
saved-checkpoint replay. Training helpers are loaded from its accepted snapshot;
the historical runner and all historical artifacts remain read-only.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import importlib.util
from importlib import metadata
import json
import math
from pathlib import Path
import random
import shutil
import sys
import time
import zlib

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset, get_worker_info

from bp_monitor.experiments import baseline_validation as legacy
from .classical_utils import hash_file, read_json, write_json

ROOT = Path(__file__).resolve().parents[2]
HISTORICAL = ROOT / "results/track1/cnn_bilstm/20261006_114047_904409_holdout_seed42"
SPLIT = ROOT / "reproducibility/track1/subject_holdout_80_20_seed42.json"
SPLIT_HASH = "57a84f3927aee0e4c241b004d5d0c4a0204844b65714d0c1ee81b498560d267a"
PROTOCOL = ROOT / "dev_plans/report_comparison_v1/01_protocol.md"
INVENTORY = ROOT / "dev_plans/report_comparison_v1/inventory.json"
AUDIT = ROOT / "dev_plans/report_comparison_v1/artifact_audit.json"
DATA_ROOT = ROOT / "data/bhi-2026-data-challenge-competition-track1"
STUDY = "report_neural_baseline_v1"
SEEDS = (42, 43, 44)
NEW_SEEDS = (43, 44)
RECIPE = {"epochs": 15, "batch_size": 16, "lr": .001, "num_workers": 4,
          "optimizer": "Adam", "loss": "SmoothL1Loss (equal target weights, beta=1)",
          "parameters": 951724, "val_fraction": .2, "target_order": ["DBP", "SBP"],
          "normalization": "training-subject targets only"}
SOURCE_HASHES = {
    "Baseline.py": "3cb24632e442e40628104cf981d69958192bb6d243d4e44da12eb8ca5c3e1c93",
    "Data_Loader.py": "d29c705c715acf59dca2e0370cdb10e4c0c1fc78a8c7fc06d031a5ea7f5c1180",
    "run_track1_baseline.py": "99cd6c106d241f4eba3cc6be7eeb3c7861c8ac4c4f831eec0ec511be6bb43ef1",
}
FAILED_ATTEMPT = ROOT / "results/track1/report_neural_v1/20261022_baseline"
RETRY_POLICY = {"exception_type": "TypeError", "exact_message": "Expecting matrix here",
                "additional_exception_types": ["zlib.error"],
                "maximum_additional_reads": 2, "same_file": True, "no_record_skipping": True}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hash_file(path)}


def now():
    return datetime.now(timezone.utc).isoformat()


def selected_epoch(rows):
    """Strict score improvement: exact ties retain the earlier epoch."""
    require(bool(rows), "Missing epoch history")
    best, chosen = math.inf, None
    for row in rows:
        value = float(row["val_weighted_mae"])
        require(math.isfinite(value), "Nonfinite checkpoint-selection score")
        if value < best:
            best, chosen = value, int(row["epoch"])
    return chosen


class DecodeRetryDataset(Dataset):
    """Bounded retries of one observed deterministic MAT decoding failure.

    The original dataset supplies every value. This wrapper never changes an
    index, skips a record, samples randomness, or replaces a failed sample.
    """

    def __init__(self, dataset, log_directory, scope):
        self.dataset, self.log_directory, self.scope = dataset, str(log_directory), scope
        Path(self.log_directory).mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.dataset)

    def _event(self, kind, index, attempt, error):
        worker = get_worker_info()
        path, segment = self.dataset.index[index]
        value = {"event": kind, "attempt": attempt, "scope": self.scope,
                 "worker": worker.id if worker else -1, "path": str(path),
                 "record_id": f"subject_{Path(path).stem}_{segment}", "dataset_index": index,
                 "created_utc": now(), "exception": repr(error),
                 "exception_type": type(error).__module__ + "." + type(error).__name__}
        destination = Path(self.log_directory) / f"worker_{value['worker']}.jsonl"
        with destination.open("a") as stream:
            stream.write(json.dumps(value) + "\n")
            stream.flush()

    def __getitem__(self, index):
        previous_error = None
        for attempt in range(1, 4):
            try:
                value = self.dataset[index]
            except (TypeError, zlib.error) as error:
                if isinstance(error, TypeError) and str(error) != RETRY_POLICY["exact_message"]:
                    raise
                previous_error = error
                self._event("decode_retry" if attempt < 3 else "decode_retry_exhausted", index, attempt, error)
                if attempt == 3:
                    raise
            else:
                if attempt > 1:
                    self._event("decode_recovered", index, attempt, previous_error)
                return value


def execution_amendment():
    """Account for the preserved interrupted attempt without reusing its fit."""
    failure = read_json(FAILED_ATTEMPT / "failure.json")
    batch_log = FAILED_ATTEMPT / "seeds/seed43/batches.csv"
    rows = legacy.read_csv(batch_log)
    require(failure["status"] == "failed" and len(failure["fit_events"]) == 1
            and failure["fit_events"][0]["event"] == "fit_started"
            and failure["fit_events"][0]["seed"] == 43, "Failed fit accounting changed")
    require(len(rows) == 25 and [int(row["batch"]) for row in rows] == list(range(1, 26))
            and all(row["phase"] == "train" and int(row["epoch"]) == 1 for row in rows),
            "Aborted optimizer-update accounting differs")
    require(not legacy.read_csv(FAILED_ATTEMPT / "seeds/seed43/epochs.csv")
            and not list((FAILED_ATTEMPT / "seeds/seed43").glob("*.pt")),
            "Failed attempt unexpectedly retained an epoch/checkpoint")
    diagnostic_root = FAILED_ATTEMPT.parent
    evidence = {name: reference(diagnostic_root / directory / "result.json") for name, directory in (
        ("fresh_single_batch26", "20261022_baseline_input_single"),
        ("same_seed_workers4_first32", "20261022_baseline_input_workers4"))}
    require(all(read_json(item["path"])["status"] == "completed" for item in evidence.values()),
            "Input-only diagnostics did not complete")
    startup = FAILED_ATTEMPT.with_name("20261022_baseline_v2")
    startup_failure = read_json(startup / "failure.json")
    require(startup_failure["status"] == "failed" and startup_failure["fit_events"] == []
            and not (startup / "seeds/seed43").exists() and not (startup / "seeds/seed44").exists(),
            "Second attempt no longer represents a zero-fit startup failure")
    return {"schema_version": 1, "study": STUDY, "created_utc": now(),
            "reason": "A MAT decode raised TypeError once; unchanged inputs subsequently decoded in fresh single-file and identical four-worker input checks; underlying cause is unconfirmed",
            "decode_retry_policy": RETRY_POLICY, "diagnostic_evidence": evidence,
            "startup_failures": [{"run": str(startup), "failure": reference(startup / "failure.json"),
                "configuration": reference(startup / "configuration.json"),
                "source_manifest": reference(startup / "failed_attempt_source_manifest.json"),
                "fit_starts": 0, "optimizer_updates": 0, "completed_fits": 0,
                "reason": "zlib.error during reused seed42 clean export before any new fit"}],
            "preflight_stops": [{"attempt": "20261022_baseline_v3", "fit_starts": 0, "optimizer_updates": 0,
                "output_created": False, "reason": "Raw training MAT identity mismatch before output creation",
                "sources": reference(FAILED_ATTEMPT.parent / "20261022_baseline_v3_preflight_sources/manifest.json"),
                "hash_diagnostic": reference(FAILED_ATTEMPT.parent / "20261022_hash_diagnostic/result.json")}],
            "export_order": "Complete both new seed fits before all clean checkpoint exports",
            "scientific_recipe_unchanged": True,
            "previous_attempt": {"run": str(FAILED_ATTEMPT), "failure": reference(FAILED_ATTEMPT / "failure.json"),
                "configuration": reference(FAILED_ATTEMPT / "configuration.json"), "batch_log": reference(batch_log),
                "source_manifest": reference(FAILED_ATTEMPT / "failed_attempt_source_manifest.json"),
                "fit_starts": 1, "completed_fits": 0, "completed_epochs": 0, "optimizer_updates": 25,
                "training_seed": 43, "retained_checkpoints": 0},
            "current_attempt": {"new_training_seeds": [43, 44], "expected_fit_starts": 2, "expected_completed_fits": 2},
            "task_counts_status": "planned_before_current_attempt",
            "task_counts": {"training_attempts": 3, "completed_fits": 2, "failed_attempts": 1, "discarded_updates": 25},
            "totals_after_completion": {"fit_starts": 3, "completed_fits": 2, "aborted_fits": 1,
                                        "aborted_optimizer_updates": 25}}


def validate_seed_split(config, splits, manifest):
    require(config["seed"] in SEEDS and config["split_seed"] == 42
            and splits["seed"] == 42 and config["training_seed"] == config["seed"],
            "Training seed must be independent of frozen split seed 42")
    # Historical validation checks the exact split-generation algorithm. Supply
    # only its split seed to that check; the actual model seed remains separate.
    adapted = dict(config, seed=config["split_seed"])
    legacy.verify_split(manifest, splits, adapted)


def check_preservation():
    audit = read_json(AUDIT)
    checked = 0
    for entry in audit["files"]:
        path = Path(entry["path"])
        path = path if path.is_absolute() else ROOT / path
        if entry["exists"]:
            require(path.is_file() and hash_file(path) == entry["sha256"], "Historical artifact changed: " + str(path))
            checked += 1
        else:
            require(not path.exists(), "Previously absent historical artifact was created")
    return {"status": "passed", "files_checked": checked}


def preflight(data_root=DATA_ROOT, evidence_dir=None):
    """Identity, targets and recipe checks; no forward pass and no model fit."""
    data_root = Path(data_root).resolve()
    require(hash_file(SPLIT) == SPLIT_HASH, "Frozen split changed")
    config, manifest = read_json(HISTORICAL / "config.json"), read_json(SPLIT)
    acceptance = read_json(HISTORICAL / "acceptance.json")
    require(acceptance["status"] == "passed", "Seed 42 has no accepted checkpoint replay")
    for name, checksum in acceptance["artifact_sha256"].items():
        require(hash_file(HISTORICAL / name) == checksum, "Accepted seed42 artifact changed: " + name)
    for name, checksum in SOURCE_HASHES.items():
        require(config["source_sha256"][name] == checksum
                and hash_file(HISTORICAL / "source" / name) == checksum, "Archived source changed: " + name)
    require(all(config[key] == value for key, value in RECIPE.items()), "Archived N01 recipe differs")
    legacy.verify_split(manifest, read_json(HISTORICAL / "splits.json"), config)
    history = legacy.read_csv(HISTORICAL / "epochs.csv")
    best, final = legacy.verify_history(history, config, read_json(HISTORICAL / "summary.json"))
    require(selected_epoch(history) == int(best["epoch"]) == 13 and int(final["epoch"]) == 15,
            "Historical selected/final checkpoint policy differs")
    targets, raw_hashes = legacy.load_raw_targets(data_root, manifest)
    old_provenance_path = HISTORICAL.with_name(HISTORICAL.name + "_verification") / "provenance.json"
    old_provenance = read_json(old_provenance_path)
    if evidence_dir is not None:
        write_json(Path(evidence_dir) / "raw_input_hash_check.json", {
            "data_root": str(data_root), "expected_provenance": reference(old_provenance_path),
            "actual_raw_training_file_sha256": raw_hashes,
            "mismatches": [{"path": name, "actual": checksum,
                            "expected": old_provenance["raw_training_file_sha256"].get(name)}
                           for name, checksum in raw_hashes.items()
                           if checksum != old_provenance["raw_training_file_sha256"].get(name)]})
    require(raw_hashes == old_provenance["raw_training_file_sha256"], "Raw training MATs changed")
    mean, std = legacy.training_scales(targets, manifest)
    legacy.check_close(mean, config["bp_mean"], 1e-12, "Training-only mean")
    legacy.check_close(std, config["bp_std"], 1e-12, "Training-only standard deviation")
    legacy.verify_saved_predictions(legacy.read_csv(HISTORICAL / "best_val_predictions.csv"), manifest, targets, best)
    for filename, epoch in (("best.pt", 13), ("last.pt", 15)):
        checkpoint = torch.load(HISTORICAL / filename, map_location="cpu", weights_only=True)
        require(checkpoint["epoch"] == epoch and checkpoint["config"] == config
                and checkpoint["output_order"] == ["DBP", "SBP"], "Archived checkpoint metadata differs")
        for key, expected in (("bp_mean", mean), ("bp_std", std)):
            legacy.check_close(checkpoint["model_state_dict"][key].numpy(), expected.astype(np.float32), 0, key)
    pins = {name: reference(path) for name, path in (
        ("protocol", PROTOCOL), ("inventory", INVENTORY), ("artifact_audit", AUDIT), ("split", SPLIT),
        ("seed42_acceptance", HISTORICAL / "acceptance.json"),
        ("seed42_verification_provenance", old_provenance_path))}
    if (data_root / "input_view.json").is_file():
        pins["recovered_input_view"] = reference(data_root / "input_view.json")
        pins["raw_hash_diagnostic"] = reference(FAILED_ATTEMPT.parent / "20261022_hash_diagnostic/result.json")
    source_paths = [Path(__file__), ROOT / "scripts/run_track1_report_baseline.py", Path(legacy.__file__),
                    Path(__file__).with_name("classical_utils.py")]
    result = {"schema_version": 1, "study": STUDY, "status": "passed", "created_utc": now(),
              "pins": pins, "recipe": RECIPE, "training_seeds": list(SEEDS), "new_training_seeds": list(NEW_SEEDS),
              "split_seed": 42, "source_sha256": SOURCE_HASHES, "data_root": str(data_root),
              "raw_training_file_sha256": raw_hashes, "preprocessing": {
                  "target_order": ["DBP", "SBP"], "bp_mean": mean.tolist(), "bp_std": std.tolist(),
                  "fitted_ids": manifest["train_ids"], "fitted_subjects": manifest["train_subjects"],
                  "signal_channels": "16 PPG then ECG", "signal_length": 30000,
                  "demographics": ["age", "sex", "height", "weight"], "personal_calibration": False},
              "historical_preservation": check_preservation(),
              "source_files": {str(path.relative_to(ROOT)): hash_file(path) for path in source_paths},
              "environment": {"python": sys.version, "torch": str(torch.__version__),
                              "packages": {name: metadata.version(name) for name in
                                           ("numpy", "scipy", "torch", "pytorch-lightning")}},
              "new_model_fits": 0}
    return result, manifest, targets


@contextmanager
def archived_modules(source):
    """Use exact accepted snapshots, including in spawned loader workers."""
    source = Path(source).resolve()
    for name, checksum in SOURCE_HASHES.items():
        require(hash_file(source / name) == checksum, "Unverified source snapshot: " + name)
    name = "run_track1_baseline"
    previous, old_path, bytecode = sys.modules.get(name), list(sys.path), sys.dont_write_bytecode
    sys.path.insert(0, str(source))
    sys.dont_write_bytecode = True
    try:
        with legacy.source_modules(source) as (baseline, loader):
            spec = importlib.util.spec_from_file_location(name, source / (name + ".py"))
            runner = importlib.util.module_from_spec(spec)
            sys.modules[name] = runner
            spec.loader.exec_module(runner)
            yield baseline, loader, runner
    finally:
        sys.path[:] = old_path
        sys.dont_write_bytecode = bytecode
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


def partition_indices(dataset, manifest):
    ids = [f"subject_{Path(path).stem}_{index}" for path, index in dataset.index]
    require(len(ids) == len(set(ids)) and set(ids) == set(manifest["train_ids"] + manifest["validation_ids"]),
            "Raw dataset inventory differs")
    mapping = {record_id: index for index, record_id in enumerate(ids)}
    return {part: [mapping[rid] for rid in manifest[part + "_ids"]] for part in ("train", "validation")}


def seed_everything(seed, device):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def inference(model, dataset, indices, expected_ids, device):
    """Clean, ordered evaluation; output columns are [SBP, DBP]."""
    model.eval()
    values, labels, ids = [], [], []
    loader = DataLoader(Subset(dataset, indices), batch_size=16, shuffle=False, num_workers=0)
    with torch.inference_mode():
        for signals, targets, demos, _, batch_ids, _ in loader:
            require(all(torch.isfinite(value).all().item() for value in (signals, targets, demos)), "Nonfinite evaluation inputs")
            _, predicted = model(signals.to(device), demos=demos.to(device))
            values.append(predicted.cpu().numpy()[:, ::-1].astype(np.float64))
            labels.append(targets.numpy()[:, ::-1].astype(np.float64))
            ids.extend(batch_ids)
    require(ids == expected_ids, "Evaluation ID order differs")
    result = np.concatenate(values)
    require(np.isfinite(result).all(), "Nonfinite evaluation predictions")
    return result, np.concatenate(labels)


def score(targets, predictions):
    result = legacy.score(targets, predictions)
    return {"SBP_MAE": result["sbp_mae"], "DBP_MAE": result["dbp_mae"], "weighted_MAE": result["weighted_mae"]}


def train_seed(seed, destination, manifest, preprocessing, device, data_root=DATA_ROOT):
    require(seed in NEW_SEEDS and not destination.exists(), "Only fresh seeds 43/44 may be fitted")
    destination.mkdir(parents=True)
    shutil.copytree(HISTORICAL / "source", destination / "source", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(SPLIT, destination / "split_manifest.json")
    config = dict(read_json(HISTORICAL / "config.json"), seed=seed, training_seed=seed, split_seed=42,
                  run_dir=str(destination), data_root=str(Path(data_root).resolve()), started_at=now(), device=str(device),
                  source_runner="accepted snapshot helpers with explicit frozen-manifest partition",
                  checkpoint_selection="strict improvement; zero tolerance; exact ties keep earlier epoch",
                  input_decode_retry_policy=RETRY_POLICY)
    splits = {"seed": 42, "training_seed": seed, "train": manifest["train_subjects"],
              "val": manifest["validation_subjects"], "test": []}
    validate_seed_split(config, splits, manifest)
    write_json(destination / "config.json", config)
    write_json(destination / "splits.json", splits)
    write_json(destination / "preprocessing.json", preprocessing)
    summary = {"status": "running", "started_at": now(), "epochs_completed": 0,
               "train_records": 2896, "val_records": 724, "best_epoch": None, "best_val_weighted_mae": None}
    write_json(destination / "summary.json", summary)
    with archived_modules(destination / "source") as (baseline, loader_module, runner):
        seed_everything(seed, device)
        dataset = loader_module.MISSION1BP_Dataset(str(Path(data_root) / "train"), with_target=True)
        indices = partition_indices(dataset, manifest)
        dataset = DecodeRetryDataset(dataset, destination / "decode_events", "training_and_validation")
        generator = torch.Generator().manual_seed(seed)
        sampler = runner.NonSingletonBatchSampler(len(indices["train"]), 16, generator)
        options = {"num_workers": 4, "pin_memory": device.type == "cuda", "worker_init_fn": runner.seed_worker,
                   "generator": torch.Generator().manual_seed(seed + 1),
                   "multiprocessing_context": "spawn", "persistent_workers": True}
        training = DataLoader(Subset(dataset, indices["train"]), batch_sampler=sampler, **options)
        validation = DataLoader(Subset(dataset, indices["validation"]), batch_size=16, shuffle=False, **options)
        model = baseline.BiLSTM_BP(in_channels=17, demo_dim=4).to(device)
        require(sum(p.numel() for p in model.parameters()) == 951724, "Architecture parameter count differs")
        with torch.no_grad():
            model.bp_mean.copy_(torch.tensor(preprocessing["bp_mean"], device=device))
            model.bp_std.copy_(torch.tensor(preprocessing["bp_std"], device=device))
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        metric_names = ["loss", "sbp_mae", "dbp_mae", "weighted_mae"]
        epoch_fields = ["epoch", "learning_rate", "epoch_seconds", "cuda_peak_memory_mb"] + [
            phase + "_" + name for phase in ("train", "val") for name in ["records"] + metric_names]
        batch_fields = ["epoch", "phase", "batch", "batch_records", "batch_loss", "records"] + metric_names + ["elapsed_seconds"]
        best = math.inf
        with (destination / "batches.csv").open("w", newline="") as batches, (destination / "epochs.csv").open("w", newline="") as epochs:
            bw, ew = csv.DictWriter(batches, fieldnames=batch_fields), csv.DictWriter(epochs, fieldnames=epoch_fields)
            bw.writeheader()
            ew.writeheader()
            for epoch in range(1, 16):
                started = time.monotonic()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                tm, _ = runner.run_epoch(model, training, device, epoch, 15, optimizer, bw, batches, False, 50)
                vm, rows = runner.run_epoch(model, validation, device, epoch, 15, None, bw, batches, False, 50)
                row = {"epoch": epoch, "learning_rate": .001, "epoch_seconds": time.monotonic() - started,
                       "cuda_peak_memory_mb": torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else None,
                       **{"train_" + key: value for key, value in tm.items()}, **{"val_" + key: value for key, value in vm.items()}}
                ew.writerow(row)
                epochs.flush()
                runner.save_checkpoint(destination / "last.pt", model, optimizer, epoch, config, row)
                if vm["weighted_mae"] < best:
                    best = vm["weighted_mae"]
                    runner.save_checkpoint(destination / "best.pt", model, optimizer, epoch, config, row)
                    runner.write_rows(destination / "best_val_predictions.csv", rows,
                                      ["ID", "True_SBP", "True_DBP", "Predicted_SBP", "Predicted_DBP"])
                    summary.update(best_epoch=epoch, best_val_weighted_mae=best)
                summary.update(epochs_completed=epoch, last_epoch=row)
                write_json(destination / "summary.json", summary)
                print(f"N01 seed {seed} epoch {epoch}/15: validation WMAE {vm['weighted_mae']:.9f}; best epoch {summary['best_epoch']}", flush=True)
        # Shut down worker pools while their snapshot modules remain importable.
        del training, validation, dataset, model, optimizer
    summary.update(status="completed", finished_at=now())
    write_json(destination / "summary.json", summary)
    legacy.verify_history(legacy.read_csv(destination / "epochs.csv"), config, summary)


def export_seed(seed, directory, manifest, targets, device, data_root=DATA_ROOT):
    config = read_json(directory / "config.json")
    arrays, epochs = {}, {}
    with archived_modules(directory / "source") as (baseline, loader_module, _):
        seed_everything(seed, device)
        dataset = loader_module.MISSION1BP_Dataset(str(Path(data_root) / "train"), with_target=True)
        indices = partition_indices(dataset, manifest)
        dataset = DecodeRetryDataset(dataset, directory / "decode_events", "clean_export")
        model = baseline.BiLSTM_BP(in_channels=17, demo_dim=4).to(device)
        for policy, filename in (("selected", "best.pt"), ("final", "last.pt")):
            checkpoint = torch.load(directory / filename, map_location="cpu", weights_only=True)
            require(checkpoint["config"] == config, "Checkpoint configuration mismatch")
            model.load_state_dict(checkpoint["model_state_dict"])
            epochs[policy] = checkpoint["epoch"]
            for part in ("train", "validation"):
                prediction, labels = inference(model, dataset, indices[part], manifest[part + "_ids"], device)
                expected = np.asarray([targets[rid] for rid in manifest[part + "_ids"]], np.float64)
                legacy.check_close(labels, expected, 0, "Raw cuff versus loader targets")
                arrays[f"{policy}_seed{seed}_{part}"] = prediction
    saved = legacy.read_csv(directory / "best_val_predictions.csv")
    expected = np.asarray([[float(row["Predicted_SBP"]), float(row["Predicted_DBP"])] for row in saved])
    require([row["ID"] for row in saved] == manifest["validation_ids"], "Saved validation order differs")
    difference = legacy.check_close(arrays[f"selected_seed{seed}_validation"], expected,
                                    legacy.PREDICTION_ATOL, "Selected checkpoint prediction replay")
    warnings = []
    if difference > 0:
        warnings.append({"kind": "nonzero_prediction_replay_difference_within_tolerance", "maximum_difference": difference,
                         "tolerance": legacy.PREDICTION_ATOL})
    for key, value in legacy.score(np.asarray([targets[rid] for rid in manifest["validation_ids"]]), expected).items():
        if key != "records":
            replayed = legacy.score(np.asarray([targets[rid] for rid in manifest["validation_ids"]]), arrays[f"selected_seed{seed}_validation"])[key]
            delta = legacy.check_close(replayed, value, legacy.INFERENCE_METRIC_ATOL, "Selected checkpoint replay metric")
            if delta > 0:
                warnings.append({"kind": "nonzero_metric_replay_difference_within_tolerance", "metric": key,
                                 "difference": delta, "tolerance": legacy.INFERENCE_METRIC_ATOL})
    write_json(directory / "numerical_replay_warnings.json", warnings)
    return arrays, epochs, difference


def _run_precreated(output, device, data_root):
    device = torch.device(device)
    require(device.type == "cuda" and torch.cuda.is_available(), "The frozen recovery run requires an available CUDA device")
    checked, manifest, targets = preflight(data_root, evidence_dir=output)
    amendment = execution_amendment()
    write_json(output / "execution_amendment.json", amendment)
    write_json(output / "preflight.json", checked)
    write_json(output / "configuration.json", {**checked, "status": "frozen_before_fit", "device": str(device),
               "gpu": torch.cuda.get_device_name(0), "expected_new_fit_count": 2})
    shutil.copyfile(SPLIT, output / "split_manifest.json")
    write_json(output / "preprocessing.json", checked["preprocessing"])
    events, per_seed, predictions = [], {}, {}
    def event(kind, seed):
        item = {"event": kind, "seed": seed, "epochs": 15, "created_utc": now()}
        events.append(item)
        with (output / "fit_events.jsonl").open("a") as handle:
            handle.write(json.dumps(item) + "\n")
            handle.flush()
    try:
        seed42 = output / "seeds/seed42"
        seed42.mkdir(parents=True)
        for name in ("config.json", "epochs.csv", "summary.json", "splits.json", "split_manifest.json",
                     "best.pt", "last.pt", "best_val_predictions.csv", "acceptance.json"):
            shutil.copyfile(HISTORICAL / name, seed42 / name)
        shutil.copytree(HISTORICAL / "source", seed42 / "source", ignore=shutil.ignore_patterns("__pycache__"))
        for seed in NEW_SEEDS:
            event("fit_started", seed)
            destination = output / f"seeds/seed{seed}"
            train_seed(seed, destination, manifest, checked["preprocessing"], device, data_root)
            event("fit_completed", seed)
        # Finish both planned fits before any optional clean-export checks.
        for seed in SEEDS:
            destination = output / f"seeds/seed{seed}"
            exported, epochs, difference = export_seed(seed, destination, manifest, targets, device, data_root)
            predictions.update(exported)
            if seed == 42:
                write_json(output / "reuse_preflight.json", {"status": "passed", "seed": 42,
                    "selected_epoch": epochs["selected"], "final_epoch": epochs["final"],
                    "max_prediction_difference": difference, "new_fit_starts_so_far": 2,
                    "historical_run": str(HISTORICAL), "created_utc": now(),
                    "export_timing": "after both new fits, before combined results",
                    "previous_exact_replay": reference(FAILED_ATTEMPT / "reuse_preflight.json")})
        for part in ("train", "validation"):
            ids = manifest[part + "_ids"]
            predictions[part + "_ids"] = np.asarray(ids, dtype=str)
            predictions[part + "_subjects"] = np.asarray([legacy.subject_of(rid) for rid in ids], dtype=str)
            predictions[part + "_targets"] = np.asarray([targets[rid] for rid in ids], np.float64)
            for policy in ("selected", "final"):
                predictions[policy + "_ensemble_" + part] = np.stack([
                    predictions[f"{policy}_seed{seed}_{part}"] for seed in SEEDS]).mean(axis=0, dtype=np.float64)
        np.savez_compressed(output / "predictions.npz", **predictions)
        policies, epochs = {}, {"main": {}, "final": {}}
        for seed in SEEDS:
            directory = output / f"seeds/seed{seed}"
            best_epoch = selected_epoch(legacy.read_csv(directory / "epochs.csv"))
            per_seed[str(seed)] = {"origin": "reused" if seed == 42 else "trained", "run": str(directory),
                "historical_run": str(HISTORICAL) if seed == 42 else None, "history": reference(directory / "epochs.csv"),
                "config": reference(directory / "config.json"), "selected_epoch": best_epoch,
                "selected_checkpoint": reference(directory / "best.pt"), "final_checkpoint": reference(directory / "last.pt")}
            epochs["main"][str(seed)], epochs["final"][str(seed)] = best_epoch, 15
        for policy in ("selected", "final"):
            policies[policy] = {"per_seed": {str(seed): {part: score(predictions[part + "_targets"], predictions[f"{policy}_seed{seed}_{part}"])
                                 for part in ("train", "validation")} for seed in SEEDS},
                                "ensemble": {part: score(predictions[part + "_targets"], predictions[f"{policy}_ensemble_{part}"])
                                             for part in ("train", "validation")}}
        write_json(output / "metrics.json", {"schema_version": 1, "study": STUDY, "target_order": ["SBP", "DBP"],
            "candidates": {"N01-01": {"seeds": list(SEEDS), "main_policy": "best_validation_selected",
                         "epochs": epochs, "policies": policies, "selection_tolerance_mmHg": 0.0}}, "new_fit_count": 2})
        write_json(output / "source_manifest.json", {"schema_version": 1, "study": STUDY, "per_seed": per_seed,
                   "new_training_seeds": list(NEW_SEEDS), "reused_training_seeds": [42], "new_fit_count": 2,
                   "fit_events": events, "source_files": checked["source_files"], "pins": checked["pins"],
                   "execution_amendment": reference(output / "execution_amendment.json")})
        for name, checksum in checked["source_files"].items():
            require(hash_file(ROOT / name) == checksum, "Source changed during training: " + name)
        write_json(output / "preservation_after.json", check_preservation())
        write_json(output / "complete.json", {"schema_version": 1, "study": STUDY, "status": "training_complete",
                   "new_fit_count": 2, "new_training_seeds": [43, 44], "reused_training_seeds": [42],
                   "attempt_accounting": amendment["totals_after_completion"],
                   "task_counts": amendment["task_counts"], "task_counts_status": "actual_after_completion",
                   "files": {str(path.relative_to(output)): hash_file(path) for path in sorted(output.rglob("*")) if path.is_file()}})
        return {"status": "training_complete", "run": str(output), "new_fit_count": 2}
    except BaseException as error:
        write_json(output / "failure.json", {"status": "failed", "error": repr(error), "fit_events": events,
                   "automatic_retry": False})
        raise


def run(output, device="cuda", data_root=DATA_ROOT):
    """Capture startup failures as well as failures after a fit has started."""
    output, data_root = Path(output).resolve(), Path(data_root).resolve()
    require(not output.exists(), "Use a fresh baseline run; automatic resume/retry is forbidden")
    output.mkdir(parents=True)
    write_json(output / "launch.json", {"schema_version": 1, "study": STUDY, "created_utc": now(),
               "data_root": str(data_root), "device": device, "new_fit_starts": 0,
               "trainer": reference(__file__), "runner": reference(ROOT / "scripts/run_track1_report_baseline.py")})
    try:
        return _run_precreated(output, device, data_root)
    except BaseException as error:
        if not (output / "failure.json").exists():
            write_json(output / "failure.json", {"status": "failed", "stage": "startup_preflight",
                       "error": repr(error), "fit_events": [], "optimizer_updates": 0, "automatic_retry": False})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    args = parser.parse_args(argv)
    if args.preflight_only:
        require(not args.run_dir.exists(), "Use a fresh preflight output")
        args.run_dir.mkdir(parents=True)
        try:
            result, _, _ = preflight(args.data_root, evidence_dir=args.run_dir)
            write_json(args.run_dir / "preflight.json", result)
        except BaseException as error:
            write_json(args.run_dir / "failure.json", {"status": "failed", "stage": "startup_preflight",
                       "error": repr(error), "fit_events": [], "optimizer_updates": 0, "automatic_retry": False})
            raise
        print(json.dumps({"status": "passed", "new_model_fits": 0, "output": str(args.run_dir)}), flush=True)
    else:
        print(json.dumps(run(args.run_dir, data_root=args.data_root)), flush=True)


if __name__ == "__main__":
    main()
