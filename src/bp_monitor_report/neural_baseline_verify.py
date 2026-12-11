"""Independent checkpoint replay for the three-seed report CNN baseline.

Only the frozen architecture and raw-data loader snapshots are imported from a
training run. Split, cuff labels, preprocessing statistics, checkpoint choice,
saved output order and raw metric arithmetic are checked independently.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
import csv
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch
import zlib

import numpy as np
from scipy.io import loadmat

from . import neural_verify as audit


PREDICTION_ATOL = .002
METRIC_ATOL = .0002
ROOT = Path(__file__).resolve().parents[2]
INPUT_MANIFEST_SHA256 = "d58a3b3cd88ef2ea720e4bbb3bb64e8afdaa185438d7a1c148ca7b0bbd99a738"


def close(actual, expected, tolerance, label):
    actual, expected = np.asarray(actual, np.float64), np.asarray(expected, np.float64)
    audit.require(actual.shape == expected.shape and actual.size
                  and np.isfinite(actual).all() and np.isfinite(expected).all(),
                  "Malformed replay arrays: " + label)
    difference = float(np.max(np.abs(actual - expected)))
    audit.require(difference <= tolerance, "Checkpoint replay differs: " + label)
    return difference


def replay_close(actual, expected, tolerance, label, warnings):
    """Accept established numerical bounds and retain every nonzero difference."""
    difference = close(actual, expected, tolerance, label)
    if difference:
        warnings.append({"kind": "numerical_replay_difference", "comparison": label,
                         "maximum_absolute_difference_mmHg": difference,
                         "allowed_tolerance_mmHg": tolerance,
                         "disposition": "accepted_within_existing_tolerance"})
    return difference


def bounded_mat_decode(read, context, events):
    """Retry only the observed MAT decoder errors, always the identical read."""
    for attempt in range(1, 4):
        try:
            result = read()
        except (TypeError, zlib.error) as error:
            if not isinstance(error, zlib.error) and str(error) != "Expecting matrix here":
                raise
            event = {"context": context, "read_attempt": attempt,
                     "exception_type": type(error).__name__, "exception_repr": repr(error),
                     "exception_module": type(error).__module__,
                     "status": "retrying" if attempt < 3 else "failed_after_bounded_retries"}
            events.append(event)
            print(json.dumps({"mat_decode": event}), flush=True)
            if attempt == 3:
                raise
        else:
            if attempt > 1:
                event = {"context": context, "read_attempt": attempt, "status": "recovered_same_read"}
                events.append(event)
                print(json.dumps({"mat_decode": event}), flush=True)
            return result


class DecodeRetryDataset:
    """Keep the archived loader and exact index; skip or replace no recording."""
    def __init__(self, dataset, events, context=None):
        self.dataset, self.events = dataset, events
        self.context = dict(context or {})

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return bounded_mat_decode(lambda: self.dataset[index],
                                  {"kind": "dataset_record", **self.context, "index": int(index)}, self.events)


@contextmanager
def snapshot_modules(directory):
    """Import verified run snapshots without changing them or module globals."""
    names = ("Data_Loader", "Baseline")
    previous = {name: sys.modules.get(name) for name in names}
    bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        loaded = {}
        for name in names:
            spec = importlib.util.spec_from_file_location(name, Path(directory) / (name + ".py"))
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            loaded[name] = module
        yield loaded["Baseline"], loaded["Data_Loader"]
    finally:
        sys.dont_write_bytecode = bytecode
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


@contextmanager
def prohibit_training():
    import torch
    def forbidden(*args, **kwargs):
        raise RuntimeError("Model fitting is forbidden during CNN verification")
    with ExitStack() as stack:
        for optimizer in (torch.optim.Adam, torch.optim.AdamW, torch.optim.SGD):
            stack.enter_context(patch.object(optimizer, "step", forbidden))
        stack.enter_context(patch.object(torch.Tensor, "backward", forbidden))
        stack.enter_context(patch.object(torch.autograd, "backward", forbidden))
        yield


def raw_targets(data_root, split, decode_events=None):
    """Recompute adjacent-cuff averages and bind every labelled MAT file."""
    manifest_path = ROOT / "reproducibility/track1/input_manifest.json"
    source_rows = [item for item in audit.read_json(manifest_path) if item["split"] == "train"]
    expected_paths = {item["path"]: item["sha256"] for item in source_rows}
    actual_paths = sorted((data_root / "train").glob("*.mat"))
    audit.require({"train/" + path.name for path in actual_paths} == set(expected_paths),
                  "Raw labelled subject inventory differs")
    targets, hashes = {}, {}
    decode_events = [] if decode_events is None else decode_events
    for path in actual_paths:
        name = "train/" + path.name
        digest = audit.hash_file(path)
        audit.require(digest == expected_paths[name], "Raw labelled input identity changed: " + name)
        hashes[name] = digest
        loaded = bounded_mat_decode(lambda: loadmat(path, variable_names=["sbpdbp"]),
                                    {"kind": "raw_cuff_targets", "file": name}, decode_events)
        cuffs = np.asarray(loaded["sbpdbp"], np.float64)
        audit.require((cuffs.ndim == 1 and cuffs.size % 2 == 0)
                      or (cuffs.ndim == 2 and cuffs.shape[1] == 2), "Invalid raw cuff shape")
        cuffs = cuffs.reshape(-1, 2)
        audit.require(len(cuffs) > 1 and np.isfinite(cuffs).all(), "Invalid raw cuff values")
        for index, values in enumerate((cuffs[:-1] + cuffs[1:]) / 2, 1):
            targets[f"subject_{path.stem}_{index}"] = values
    audit.require(set(targets) == set(split["train_ids"] + split["validation_ids"]),
                  "Raw cuff recording inventory differs")
    return targets, hashes, {"path": str(manifest_path), "sha256": audit.hash_file(manifest_path)}


def effective_data_root(run, complete, override=None):
    """Use the completed run's input location, independent of reused config42."""
    documents = {}
    for name in ("preflight.json", "configuration.json"):
        audit.require(name in complete["files"] and audit.hash_file(run / name) == complete["files"][name],
                      "CNN effective input location is not completion-bound: " + name)
        documents[name] = audit.read_json(run / name)
    preflight, configuration = documents["preflight.json"], documents["configuration.json"]
    audit.require(preflight.get("status") == "passed" and configuration.get("status") == "frozen_before_fit",
                  "CNN input preflight or frozen configuration is incomplete")
    recorded = Path(preflight["data_root"])
    audit.require(recorded.is_absolute() and Path(configuration["data_root"]).resolve() == recorded.resolve(),
                  "CNN effective input locations disagree")
    effective = Path(override).resolve() if override is not None else recorded.resolve()
    return effective, {"recorded_data_root": str(recorded.resolve()), "effective_data_root": str(effective),
                       "explicit_relocation_override": override is not None,
                       "preflight": {"path": str(run / "preflight.json"),
                                     "sha256": complete["files"]["preflight.json"]},
                       "configuration": {"path": str(run / "configuration.json"),
                                         "sha256": complete["files"]["configuration.json"]}}


def verify_checkpoint(checkpoint, config, row, mean, deviation, label):
    audit.require(checkpoint["epoch"] == int(row["epoch"])
                  and checkpoint["config"] == config and checkpoint["output_order"] == ["DBP", "SBP"],
                  "Checkpoint epoch, configuration or target order differs: " + label)
    for key, value in row.items():
        if value != "":
            close(checkpoint["metrics"][key], float(value), 1e-9, label + " history " + key)
    for key, expected in (("bp_mean", mean), ("bp_std", deviation)):
        close(checkpoint["model_state_dict"][key].cpu().numpy(), expected.astype(np.float32), 0,
              label + " training-only " + key)


def replay_partition(model, dataset, indices, expected_ids, expected_targets, batch_size, device):
    import torch
    from torch.utils.data import DataLoader, Subset
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False, num_workers=0)
    ids, predictions, targets = [], [], []
    model.eval()
    with torch.inference_mode():
        for signals, labels, demos, _, batch_ids, _ in loader:
            audit.require(all(torch.isfinite(values).all().item() for values in (signals, labels, demos)),
                          "Nonfinite CNN replay inputs")
            _, output = model(signals.to(device), demos=demos.to(device))
            ids.extend(batch_ids)
            predictions.append(output.cpu().numpy()[:, ::-1].astype(np.float64))
            targets.append(labels.numpy()[:, ::-1].astype(np.float64))
    audit.exact(ids, expected_ids, "CNN replay IDs")
    audit.exact(np.concatenate(targets), np.asarray(expected_targets, np.float32).astype(np.float64),
                "CNN replay loader labels versus raw cuff targets")
    return np.concatenate(predictions)


def _verify(run, device, data_root=None, decode_events=None):
    import torch
    complete_path = run / "complete.json"
    complete = audit.checked_complete(complete_path, "training_complete")
    audit.require(not (run / "failure.json").exists(), "A failed CNN source run is ineligible")
    for name in ("source_manifest.json", "metrics.json", "predictions.npz"):
        audit.require(name in complete["files"], "CNN source output is not completion-bound")
    manifest = audit.read_json(run / "source_manifest.json")
    exported = audit.load_arrays(run / "predictions.npz")
    metrics = audit.read_json(run / "metrics.json")
    audit.require(metrics["schema_version"] == 1 and metrics["target_order"] == ["SBP", "DBP"]
                  and set(metrics["candidates"]) == {"N01-01"}, "CNN candidate coverage or target order differs")
    inventory_path = ROOT / "dev_plans/report_comparison_v1/inventory.json"
    audit.require(audit.hash_file(inventory_path) == audit.PINS["inventory"], "Frozen inventory changed")
    condition = audit.candidate_inventory(audit.read_json(inventory_path))["N01-01"][1]
    audit.verify_baseline_sources(metrics["candidates"]["N01-01"], condition, (run, complete, None))
    split_path = ROOT / "reproducibility/track1/subject_holdout_80_20_seed42.json"
    audit.require(audit.hash_file(split_path) == audit.PINS["split"], "Frozen split changed")
    split = audit.read_json(split_path)
    audit.require(audit.hash_file(ROOT / "reproducibility/track1/input_manifest.json") == INPUT_MANIFEST_SHA256,
                  "Frozen raw input manifest changed")
    config42 = audit.read_json(run / "seeds/seed42/config.json")
    data_root, input_location = effective_data_root(run, complete, data_root)
    decode_events = [] if decode_events is None else decode_events
    truth, raw_hashes, raw_manifest = raw_targets(data_root, split, decode_events)
    audit.require(raw_hashes == audit.read_json(run / "preflight.json")["raw_training_file_sha256"],
                  "CNN replay inputs disagree with completed run preflight")
    for part in audit.PARTITIONS:
        ids = split[part + "_ids"]
        targets = np.asarray([truth[identity] for identity in ids], np.float64)
        audit.exact(exported[part + "_ids"], ids, part + " frozen IDs")
        audit.exact(exported[part + "_subjects"], [identity.split("_")[1] for identity in ids],
                    part + " frozen subjects")
        audit.exact(exported[part + "_targets"], targets, part + " raw cuff targets", float64=True)
    train = exported["train_targets"][:, ::-1]
    mean, deviation = train.mean(axis=0), train.std(axis=0)
    actual_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    audit.require(not str(actual_device).startswith("cuda") or torch.cuda.is_available(), "Requested CUDA is unavailable")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    source_pins, checkpoint_results, reproduced = {}, {}, {}
    warnings = []
    parameter_count = None
    for seed in (42, 43, 44):
        directory = run / "seeds" / f"seed{seed}"
        config = audit.read_json(directory / "config.json")
        if seed != 42:
            audit.require(str(Path(config["data_root"]).resolve()) == input_location["recorded_data_root"],
                          "CNN trained seed input location disagrees with preflight")
        with (directory / "epochs.csv").open(newline="", encoding="utf-8") as handle:
            history = list(csv.DictReader(handle))
        best = metrics["candidates"]["N01-01"]["epochs"]["main"][str(seed)]
        with (directory / "best_val_predictions.csv").open(newline="", encoding="utf-8") as handle:
            csv_rows = list(csv.DictReader(handle))
        audit.exact([row["ID"] for row in csv_rows], split["validation_ids"], "CNN saved best CSV IDs")
        csv_targets = np.asarray([[float(row["True_SBP"]), float(row["True_DBP"])] for row in csv_rows])
        csv_predictions = np.asarray([[float(row["Predicted_SBP"]), float(row["Predicted_DBP"])] for row in csv_rows])
        audit.exact(csv_targets, exported["validation_targets"].astype(np.float32).astype(np.float64),
                    "CNN saved best CSV labels")
        csv_metrics = audit.score(csv_targets, csv_predictions)
        for reported, historical in (("SBP_MAE", "val_sbp_mae"), ("DBP_MAE", "val_dbp_mae"),
                                     ("weighted_MAE", "val_weighted_mae")):
            close(csv_metrics[reported], float(history[best - 1][historical]), 1e-6,
                  "CNN saved best CSV history metric")
        replay_close(csv_predictions, exported[f"selected_seed{seed}_validation"], PREDICTION_ATOL,
                     f"CNN seed{seed} selected export versus original best CSV", warnings)
        for name in ("Baseline.py", "Data_Loader.py", "run_track1_baseline.py"):
            source_path = directory / "source" / name
            expected_hash = config42["source_sha256"][name]
            audit.require(audit.hash_file(source_path) == expected_hash, "CNN archived source identity differs: " + name)
            source_pins[str(source_path)] = expected_hash
        with snapshot_modules(directory / "source") as (baseline, loader_module):
            dataset = bounded_mat_decode(lambda: loader_module.MISSION1BP_Dataset(str(data_root / "train"), with_target=True),
                                         {"kind": "dataset_index", "seed": seed}, decode_events)
            all_ids = [f"subject_{Path(path).stem}_{index}" for path, index in dataset.index]
            audit.require(len(all_ids) == len(set(all_ids)) and set(all_ids) == set(truth),
                          "Archived loader recording coverage differs")
            positions = {identity: index for index, identity in enumerate(all_ids)}
            dataset = DecodeRetryDataset(dataset, decode_events, {"seed": seed})
            model = baseline.BiLSTM_BP(in_channels=17, demo_dim=4).to(actual_device)
            parameter_count = sum(parameter.numel() for parameter in model.parameters())
            audit.require(parameter_count == 951724 == config["parameters"], "CNN architecture parameter count differs")
            for policy, name, epoch in (("selected", "best.pt", best), ("final", "last.pt", 15)):
                label = f"seed{seed}/{name}"
                checkpoint = torch.load(directory / name, map_location="cpu", weights_only=True)
                verify_checkpoint(checkpoint, config, history[epoch - 1], mean, deviation, label)
                model.load_state_dict(checkpoint["model_state_dict"], strict=True)
                result = {"epoch": epoch, "checkpoint_sha256": audit.hash_file(directory / name), "partitions": {}}
                for part in audit.PARTITIONS:
                    key = f"{policy}_seed{seed}_{part}"
                    print("Independent CNN replay " + key, flush=True)
                    dataset.context.update(policy=policy, partition=part)
                    targets = exported[part + "_targets"]
                    audit.finite_predictions(exported[key], (len(targets), 2), key)
                    actual = replay_partition(model, dataset, [positions[identity] for identity in split[part + "_ids"]],
                                              split[part + "_ids"], targets, config["batch_size"], actual_device)
                    difference = replay_close(actual, exported[key], PREDICTION_ATOL, key, warnings)
                    actual_metrics, expected_metrics = audit.score(targets, actual), audit.score(targets, exported[key])
                    metric_difference = {metric: replay_close(actual_metrics[metric], expected_metrics[metric], METRIC_ATOL,
                                                               key + " " + metric, warnings) for metric in actual_metrics}
                    result["partitions"][part] = {"maximum_prediction_difference": difference,
                        "metric_differences": metric_difference, "metrics": actual_metrics,
                        "records": len(actual), "evaluation_mode": True}
                    reproduced[key] = actual
                checkpoint_results[label] = result
            del model, dataset
        if str(actual_device).startswith("cuda"):
            torch.cuda.empty_cache()
    for policy in ("selected", "final"):
        for part in audit.PARTITIONS:
            values = np.stack([exported[f"{policy}_seed{seed}_{part}"] for seed in (42, 43, 44)]).astype(np.float64)
            audit.exact(exported[f"{policy}_ensemble_{part}"], values.mean(axis=0, dtype=np.float64),
                        policy + " CNN ensemble " + part, float64=True)
            policy_metrics = metrics["candidates"]["N01-01"]["policies"][policy]
            for index, seed in enumerate((42, 43, 44)):
                audit.check_score(policy_metrics["per_seed"][str(seed)][part],
                                  audit.score(exported[part + "_targets"], values[index]),
                                  f"CNN {policy} seed{seed} {part}")
            audit.check_score(policy_metrics["ensemble"][part],
                              audit.score(exported[part + "_targets"], values.mean(axis=0, dtype=np.float64)),
                              f"CNN {policy} ensemble {part}")
    audit.require(audit.checked_complete(complete_path, "training_complete") == complete,
                  "CNN source artifacts changed during independent replay")
    audit.source_files(source_pins, "CNN snapshots after replay")
    for name, digest in raw_hashes.items():
        audit.require(audit.hash_file(data_root / name) == digest, "Raw input changed during CNN replay: " + name)
    source_files = {"src/bp_monitor_report/neural_baseline_verify.py": audit.hash_file(Path(__file__)),
                    "src/bp_monitor_report/neural_verify.py": audit.hash_file(Path(audit.__file__))}
    result = {"schema_version": 1, "study": "report_neural_baseline_v1", "status": "passed", "run": str(run),
        "complete_sha256": audit.hash_file(complete_path), "created_utc": datetime.now(timezone.utc).isoformat(),
        "new_model_fits": 0, "phase3_new_model_fits": 2, "model_forward_passes": 12,
        "phase3_new_model_fits_definition": "Completed new seed fits; the separately bound aborted attempt is retained.",
        "training_attempt_totals": audit.verify_execution_amendment(run, complete, manifest),
        "startup_failures_without_fitting": 1,
        "warnings": warnings, "numerical_warning_count": len(warnings),
        "mat_decode_events": decode_events,
        "mat_decode_retry_policy": {"maximum_additional_reads": 2, "same_index_or_file": True,
                                    "no_record_skipping": True, "type_error_exact_message": "Expecting matrix here",
                                    "additional_exception_type": "zlib.error"},
        "training_forbidden": True, "device": str(actual_device), "parameters": parameter_count,
        "prediction_absolute_tolerance_mmHg": PREDICTION_ATOL, "metric_absolute_tolerance_mmHg": METRIC_ATOL,
        "max_prediction_difference": max(part["maximum_prediction_difference"]
            for result in checkpoint_results.values() for part in result["partitions"].values()),
        "checks": {"frozen_membership_separate_from_training_seed": "passed", "raw_cuff_targets": "exact",
                   "training_only_target_statistics": "exact", "snapshot_sources": "exact",
                   "checkpoint_epoch_and_history": "passed", "clean_train_and_validation_replay": 12,
                   "seed42_reuse": "exact", "new_training_seeds": [43, 44]},
        "checkpoint_replays": checkpoint_results, "raw_input_manifest": raw_manifest,
        "input_location": input_location,
        "raw_input_files": raw_hashes, "verifier_sources": source_files,
        "source_files": source_pins, "environment": {"numpy": np.__version__, "torch": torch.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()}}
    return result, reproduced


def verify(run, output, *, device="auto", data_root=None):
    run, output = Path(run).resolve(), Path(output).resolve()
    audit.require(run.is_dir() and not output.exists() and not output.is_relative_to(run)
                  and not run.is_relative_to(output), "CNN verification output must be a fresh separate directory")
    decode_events = []
    try:
        with prohibit_training():
            result, reproduced = _verify(run, device, data_root, decode_events)
    except BaseException as error:
        if decode_events:
            output.mkdir(parents=True)
            (output / "failure.json").write_text(json.dumps({"status": "failed", "run": str(run),
                "error": repr(error), "mat_decode_events": decode_events}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        raise
    output.mkdir(parents=True)
    np.savez_compressed(output / "replayed_predictions.npz", **reproduced)
    result["replayed_predictions"] = {"path": str(output / "replayed_predictions.npz"),
                                      "sha256": audit.hash_file(output / "replayed_predictions.npz")}
    (output / "verification.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result
