"""Independently verify Phase 3 exports, selection and raw blend arithmetic.

This verifier does not import model, exporter, assembly or metric code and does
not perform a model forward pass. Saved-model replay is evidenced by the bound
export receipts; every assembled prediction, score and selection is recomputed
here from their source-bound per-seed arrays.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
STUDY = "report_comparison_v1"
TARGETS = ["SBP", "DBP"]
PARTITIONS = ("train", "validation")
TOLERANCE = 1e-9
PINS = {
    "protocol": "bbe5b41c0ef0ab719c741e066817f715b3f2175d338d14e51d3fc40fabe4a66c",
    "inventory": "57a6a6ef1731901d683549e65052e4584074f18dc538dd647a9008f68d4375f5",
    "split": "57a84f3927aee0e4c241b004d5d0c4a0204844b65714d0c1ee81b498560d267a",
    "artifact_audit": "4d790dbabb4c97320442fc9a606fb62b951b418fc486cdc05760d8e863734f5d",
}
CANDIDATES = (
    "N01-01", "N02-01", "N03-01", "N03-02", "N03-03", "N03-04",
    "N04-01", "N04-02", "N04-03", "N04-04", "N05-01", "N06-01",
    "N07-01", "N08-01", "N09-01", "N10-01",
)
CLASSICAL = tuple(f"C{i:02d}" for i in range(10))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve_source(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def bounded_file(root, name):
    root, name = Path(root).resolve(), Path(name)
    require(not name.is_absolute() and ".." not in name.parts,
            "Artifact path escapes run: " + str(name))
    path = root / name
    require(path.is_file() and not path.is_symlink()
            and path.resolve().is_relative_to(root), "Missing or unsafe artifact: " + str(path))
    return path


def pinned_source(reference, label):
    require(isinstance(reference, dict) and {"path", "sha256"} <= reference.keys(),
            "Malformed source reference: " + label)
    path = resolve_source(reference["path"])
    require(path.is_file() and not path.is_symlink()
            and hash_file(path) == reference["sha256"], "Source identity changed: " + label)
    return path.resolve()


def source_files(mapping, label):
    require(isinstance(mapping, dict) and mapping, "Missing source files: " + label)
    for name, digest in mapping.items():
        pinned_source({"path": name, "sha256": digest}, label + ": " + name)


def checked_complete(path, required_status=None):
    path = Path(path).resolve()
    result = read_json(path)
    require(result.get("schema_version") == 1 and isinstance(result.get("files"), dict)
            and result["files"], "Malformed completion manifest")
    if required_status is not None:
        require(result.get("status") == required_status, "Incorrect completion status")
    for name, digest in result["files"].items():
        require(hash_file(bounded_file(path.parent, name)) == digest,
                "Completed artifact changed: " + name)
    return result


def accepted_input(reference, label):
    """A passed receipt must name the exact source run and current completion."""
    require(isinstance(reference, dict), "Missing input: " + label)
    run = resolve_source(reference["run"]).resolve()
    complete_path = pinned_source(reference["complete"], label + " complete")
    require(complete_path == run / "complete.json", "Input completion run differs: " + label)
    complete = checked_complete(complete_path)
    require("failure.json" not in complete["files"] and not (run / "failure.json").exists(),
            "Failed source export is ineligible: " + label)
    receipt_path = pinned_source(reference["verification"], label + " verification")
    receipt = read_json(receipt_path)
    require(receipt.get("status") == "passed"
            and Path(receipt.get("run", "")).resolve() == run
            and receipt.get("complete_sha256") == hash_file(complete_path),
            "Verification is not bound to input completion: " + label)
    for key in ("source_files", "verifier_sources"):
        if key in receipt:
            source_files(receipt[key], label + " " + key)
    return run, complete, receipt


def load_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def exact(actual, expected, label, float64=False):
    actual, expected = np.asarray(actual), np.asarray(expected)
    require(actual.shape == expected.shape, "Array shape differs: " + label)
    if float64:
        require(actual.dtype == np.dtype("float64"), "Array must be float64: " + label)
    require(np.array_equal(actual, expected), "Array values differ: " + label)


def finite_predictions(values, shape, label):
    values = np.asarray(values)
    require(values.dtype == np.dtype("float64") and values.shape == shape
            and np.isfinite(values).all(), "Malformed float64 predictions: " + label)


def score(targets, predictions):
    targets, predictions = np.asarray(targets, np.float64), np.asarray(predictions, np.float64)
    require(targets.shape == predictions.shape and targets.ndim == 2
            and targets.shape[1] == 2 and len(targets)
            and np.isfinite(targets).all() and np.isfinite(predictions).all(),
            "Metrics require finite (N,2) arrays")
    errors = np.mean(np.abs(predictions - targets), axis=0, dtype=np.float64)
    return {"SBP_MAE": float(errors[0]), "DBP_MAE": float(errors[1]),
            "weighted_MAE": float(.6 * errors[0] + .4 * errors[1])}


def check_score(actual, expected, label):
    require(isinstance(actual, dict) and set(actual) == set(expected),
            "Metric inventory differs: " + label)
    for key, value in expected.items():
        require(isinstance(actual[key], (int, float)) and np.isfinite(actual[key])
                and abs(actual[key] - value) <= 1e-12, "Metric differs: " + label + " " + key)


def choose_minimum(scores):
    """Tolerance is relative to the global minimum, never a moving incumbent."""
    require(scores and all(np.isfinite(value) for value in scores.values()),
            "Selection requires finite candidate scores")
    minimum = min(scores.values())
    return min(key for key, value in scores.items() if value <= minimum + TOLERANCE)


def historical_best_epoch(epoch_scores, tolerance):
    require(epoch_scores and [epoch for epoch, _ in epoch_scores]
            == list(range(1, len(epoch_scores) + 1)), "Incomplete chronological epoch history")
    incumbent, best_epoch = float("inf"), None
    for epoch, value in epoch_scores:
        require(np.isfinite(value), "Nonfinite checkpoint score")
        if value < incumbent - tolerance:
            incumbent, best_epoch = value, epoch
    return best_epoch


def candidate_inventory(inventory):
    result = {}
    for architecture in inventory["dnn"]["architectures"]:
        for condition in architecture["conditions"]:
            key = condition["report_candidate_id"]
            require(key not in result, "Duplicate inventory candidate")
            result[key] = (architecture, condition)
    require(set(result) == set(CANDIDATES), "Frozen candidate inventory differs")
    return result


def verify_population(arrays, canonical, split):
    for partition, records, subjects in (("train", 2896, 720), ("validation", 724, 180)):
        ids = arrays[partition + "_ids"]
        require(len(ids) == records and len(set(ids.tolist())) == records,
                "Recording count or unique IDs differs: " + partition)
        exact(ids, split[partition + "_ids"], partition + " frozen IDs")
        for field in ("ids", "subjects", "targets", "rounds"):
            key = partition + "_" + field
            exact(arrays[key], canonical[key], key)
        actual_subjects = arrays[partition + "_subjects"]
        require(len(set(actual_subjects.tolist())) == subjects,
                "Subject count differs: " + partition)
        require(set(actual_subjects.tolist()) == set(split[partition + "_subjects"]),
                "Subject membership differs: " + partition)
        require(arrays[partition + "_targets"].shape == (records, 2)
                and np.isfinite(arrays[partition + "_targets"]).all(), "Malformed targets")
    require(set(arrays["train_subjects"]).isdisjoint(arrays["validation_subjects"]),
            "Subject crossover between train and validation")


def verify_classical(metrics, arrays, original_metrics, original_predictions):
    require(set(metrics) == set(CLASSICAL), "Classical candidate inventory differs")
    require(metrics == original_metrics["methods"], "Classical source metrics changed")
    count, scores = 0, {}
    for method in CLASSICAL:
        for partition in PARTITIONS:
            key = method + "_ensemble_" + partition
            expected = original_predictions[key]
            exact(arrays[key], expected, key, float64=True)
            if method != "C00":
                seeds = np.stack([original_predictions[f"{method}_seed{seed}_{partition}"]
                                  for seed in (0, 1, 2)]).astype(np.float64)
                exact(arrays[f"{method}_per_seed_{partition}"], seeds,
                      method + " seeds " + partition, float64=True)
                exact(expected, seeds.mean(axis=0, dtype=np.float64), key + " seed mean", float64=True)
                for index in range(3):
                    check_score(metrics[method]["per_seed"][str(index)][partition],
                                score(arrays[partition + "_targets"], seeds[index]),
                                f"{method} seed{index} {partition}")
                    count += 1
            else:
                medians = np.median(arrays["train_targets"], axis=0)
                exact(expected, np.tile(medians, (len(expected), 1)), "Training median reference")
            value = score(arrays[partition + "_targets"], expected)
            check_score(metrics[method]["ensemble"][partition], value, key)
            count += 1
            if partition == "validation" and method != "C00":
                scores[method] = value["weighted_MAE"]
    return scores, count


def verify_candidates(metrics, arrays, inventory, exports):
    require(set(metrics) == set(CANDIDATES), "Neural candidate inventory differs")
    conditions = candidate_inventory(inventory)
    scores, count = {}, 0
    for candidate in CANDIDATES:
        architecture, condition = conditions[candidate]
        item, source = metrics[candidate], exports["baseline" if candidate == "N01-01" else "existing"]
        seeds = [42, 43, 44] if candidate == "N01-01" else [0, 1, 2]
        require(item["architecture_id"] == architecture["protocol_row_id"]
                and item["condition_id"] == condition["condition_id"]
                and item["name"] == architecture["name"]
                and item["seeds"] == seeds
                and item["main_policy"] == condition["new_report_candidate_policy"],
                "Candidate recipe or checkpoint policy differs: " + candidate)
        for partition in PARTITIONS:
            for field in ("ids", "subjects", "targets"):
                key = partition + "_" + field
                exact(source[key], arrays[key], candidate + " source " + key)
        for policy in ("main", "final"):
            require(set(item[policy]["per_seed"]) == set(map(str, seeds)),
                    "Per-seed metric inventory differs: " + candidate)
            for partition in PARTITIONS:
                prefix = candidate + "__" + policy + "__"
                seed_key, mean_key = prefix + "per_seed_" + partition, prefix + partition
                seed_predictions = arrays[seed_key]
                finite_predictions(seed_predictions, (3, len(arrays[partition + "_ids"]), 2), seed_key)
                if candidate == "N01-01":
                    cnn_policy = "selected" if policy == "main" else "final"
                    source_seeds = np.stack([source[f"{cnn_policy}_seed{seed}_{partition}"]
                                             for seed in seeds]).astype(np.float64)
                    source_mean = source[f"{cnn_policy}_ensemble_{partition}"]
                else:
                    source_seeds, source_mean = source[seed_key], source[mean_key]
                exact(seed_predictions, source_seeds, seed_key + " exported", float64=True)
                expected = seed_predictions.mean(axis=0, dtype=np.float64)
                exact(arrays[mean_key], expected, mean_key, float64=True)
                exact(source_mean, expected, mean_key + " exported", float64=True)
                for index, seed in enumerate(seeds):
                    check_score(item[policy]["per_seed"][str(seed)][partition],
                                score(arrays[partition + "_targets"], seed_predictions[index]),
                                f"{candidate} {policy} seed{seed} {partition}")
                    count += 1
                value = score(arrays[partition + "_targets"], expected)
                check_score(item[policy]["ensemble"][partition], value, mean_key)
                count += 1
                if policy == "main" and partition == "validation":
                    scores[candidate] = value["weighted_MAE"]
                if condition["new_report_candidate_policy"] == "final":
                    exact(arrays[seed_key], arrays[f"{candidate}__final__per_seed_{partition}"],
                          candidate + " fixed-final main")
        require(set(item["epochs"]) == {"main", "final"}, "Epoch policy inventory differs")
        for policy in ("main", "final"):
            require(set(item["epochs"][policy]) == set(map(str, seeds)), "Epoch seed inventory differs")
        require(all(value == condition["epochs"] for value in item["epochs"]["final"].values()),
                "Final checkpoint epoch differs: " + candidate)
    return scores, count


def verify_selection(selection, classical_scores, neural_scores):
    require(set(selection) == {"classical", "best_by_architecture", "dnn", "alpha_index", "alpha", "tolerance"},
            "Selection field inventory differs")
    require(selection["tolerance"] == TOLERANCE, "Selection tie tolerance differs")
    require(selection["classical"] == choose_minimum(classical_scores), "Classical selection differs")
    require(selection["dnn"] == choose_minimum(neural_scores), "Neural selection differs")
    best = {architecture: choose_minimum({key: value for key, value in neural_scores.items()
                                         if key.split("-")[0] == architecture})
            for architecture in sorted({key.split("-")[0] for key in neural_scores})}
    require(selection["best_by_architecture"] == best, "Best per architecture differs")


def verify_blends(metrics, arrays, selection):
    require(isinstance(metrics, list) and len(metrics) == 11, "All eleven alpha candidates are required")
    scores = {}
    for index, item in enumerate(metrics):
        alpha = index / 10
        require(set(item) == {"alpha_index", "alpha", "train", "validation"}
                and item["alpha_index"] == index and item["alpha"] == alpha,
                "Alpha grid or candidate order differs")
        for partition in PARTITIONS:
            classical = arrays[f"{selection['classical']}_ensemble_{partition}"]
            neural = arrays[f"{selection['dnn']}__main__{partition}"]
            expected = (1 - alpha) * classical + alpha * neural
            key = f"hybrid__alpha{index}__{partition}"
            exact(arrays[key], expected, key, float64=True)
            value = score(arrays[partition + "_targets"], expected)
            check_score(item[partition], value, key)
            if partition == "validation":
                scores[index] = value["weighted_MAE"]
    selected = choose_minimum(scores)
    require(selection["alpha_index"] == selected and selection["alpha"] == selected / 10,
            "Raw alpha selection differs")
    return 22


def verify_reference_tree(value, label):
    """Check nested path/digest references without relying on exporter helpers."""
    count = 0
    if isinstance(value, dict):
        if {"path", "sha256"} <= value.keys():
            pinned_source(value, label)
            count += 1
        for key, child in value.items():
            if key not in ("path", "sha256"):
                count += verify_reference_tree(child, label + "/" + key)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            count += verify_reference_tree(child, label + "/" + str(index))
    return count


def historical_validation(condition, artifact, policy):
    """Recover archived rows independently, using explicit ID joins."""
    reference = artifact["predictions"][policy]
    path = resolve_source(reference["path"])
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            values = archive[reference["array"]]
            if "index" in reference:
                values = values[reference["index"]]
    elif path.suffix == ".npy":
        values = np.load(path, allow_pickle=False)
    else:
        raise ValueError("Unexpected historical prediction format: " + str(path))
    csv_paths = [resolve_source(name) for name in condition["identity_artifacts"] if name.endswith(".csv")]
    require(len(csv_paths) == 1, "Historical validation identity source is ambiguous")
    with csv_paths[0].open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    ids = [row["ID"] for row in rows]
    require(len(ids) == len(values) and len(set(ids)) == len(ids), "Historical prediction IDs differ")
    return ids, np.asarray(values, np.float64)


def historical_training(condition, artifact, policy):
    """Read accepted clean-training monitoring arrays for the 32-epoch fits."""
    reference = artifact["predictions"][policy]
    with np.load(resolve_source(reference["path"]), allow_pickle=False) as archive:
        values = archive["train"][reference["index"]]
    run = resolve_source(condition["run"])
    rows_path = run / "rows_train.csv"
    if rows_path.is_file():
        with rows_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        ids = [row["ID"] for row in rows]
        targets = np.asarray([[float(row["SBP"]), float(row["DBP"])] for row in rows], np.float64)
    else:
        with np.load(run / "inputs.npz", allow_pickle=False) as archive:
            ids = archive["train_ids"].tolist()
            targets = archive["train_targets"]
    require(len(ids) == len(values) and len(set(ids)) == len(ids), "Historical training IDs differ")
    return ids, np.asarray(values, np.float64), targets


def verify_baseline_sources(item, condition, accepted):
    """Check the two new CNN fits and exact reuse of historical seed 42."""
    run, complete, receipt = accepted
    manifest = read_json(run / "source_manifest.json")
    verify_reference_tree(manifest, "CNN export source")
    for key in ("source_files", "export_sources"):
        if key in manifest:
            source_files(manifest[key], "CNN exporter")
    directories = {}
    for name in complete["files"]:
        if Path(name).name != "config.json":
            continue
        config_path = bounded_file(run, name)
        if not (config_path.parent / "epochs.csv").is_file():
            continue
        config = read_json(config_path)
        seed = config.get("training_seed", config.get("seed"))
        require(seed in (42, 43, 44) and seed not in directories, "CNN seed directory inventory differs")
        directories[seed] = (config_path.parent, config)
    require(set(directories) == {42, 43, 44}, "Exactly three completed CNN seed directories are required")
    original = resolve_source(condition["run"])
    old_config = read_json(original / "config.json")
    split = read_json(ROOT / "reproducibility/track1/subject_holdout_80_20_seed42.json")
    saved = load_arrays(run / "predictions.npz")
    mean = saved["train_targets"][:, ::-1].mean(axis=0)
    std = saved["train_targets"][:, ::-1].std(axis=0)
    checkpoints = set()
    for seed, (directory, config) in directories.items():
        require(config["seed"] == seed, "CNN declared training seed differs")
        if seed != 42:
            require(config["training_seed"] == seed and config["split_seed"] == 42,
                    "CNN training seed and frozen split seed are not separate")
        seed_source = manifest["per_seed"][str(seed)]
        require(seed_source["origin"] == ("reused" if seed == 42 else "trained")
                and Path(seed_source["run"]).resolve() == directory,
                "CNN source seed identity differs")
        for field, name in (("config", "config.json"), ("history", "epochs.csv"),
                            ("selected_checkpoint", "best.pt"), ("final_checkpoint", "last.pt")):
            require(pinned_source(seed_source[field], "CNN seed source " + field) == directory / name,
                    "CNN source artifact does not match seed directory")
        for key in ("epochs", "batch_size", "lr", "num_workers", "optimizer", "loss", "target_order",
                    "normalization", "train_subjects", "val_subjects", "train_records", "val_records", "parameters"):
            require(config[key] == old_config[key], "CNN historical training recipe differs: " + key)
        require(config["skip_predict"] is True, "CNN test inference must be disabled")
        require(np.allclose(config["bp_mean"], mean, rtol=0, atol=1e-12)
                and np.allclose(config["bp_std"], std, rtol=0, atol=1e-12),
                "CNN target statistics are not training-only")
        for name in ("epochs.csv", "summary.json", "splits.json", "best.pt", "last.pt"):
            relative = str((directory / name).relative_to(run))
            require(relative in complete["files"], "CNN seed artifact is not completion-bound: " + relative)
        membership = read_json(directory / "splits.json")
        require(membership["seed"] == 42 and membership["train"] == split["train_subjects"]
                and membership["val"] == split["validation_subjects"],
                "CNN split membership differs from frozen seed42 manifest")
        with (directory / "epochs.csv").open(newline="", encoding="utf-8") as handle:
            history = list(csv.DictReader(handle))
        require(len(history) == 15, "CNN history does not contain fifteen completed epochs")
        chosen = historical_best_epoch([(int(row["epoch"]), float(row["val_weighted_mae"]))
                                        for row in history], 0)
        summary = read_json(directory / "summary.json")
        require(summary["status"] == "completed" and summary["epochs_completed"] == 15 and summary["best_epoch"] == chosen
                and seed_source["selected_epoch"] == chosen
                and item["epochs"]["main"][str(seed)] == chosen
                and item["epochs"]["final"][str(seed)] == 15,
                "CNN chronological checkpoint selection differs")
        for row in history:
            require(int(row["train_records"]) == 2896 and int(row["val_records"]) == 724,
                    "CNN epoch coverage differs")
        for name in ("best.pt", "last.pt"):
            digest = hash_file(directory / name)
            checkpoints.add(digest)
            if seed == 42:
                require(digest == hash_file(original / name), "CNN seed42 checkpoint reuse is not exact")
        if seed == 42:
            require(hash_file(directory / "epochs.csv") == hash_file(original / "epochs.csv"),
                    "CNN seed42 history was altered")
    require(len(checkpoints) >= 3, "CNN seeds do not contain distinct checkpoint states")
    verify_baseline_fit_ledger(run, complete, manifest, receipt)
    return 3


def verify_baseline_fit_ledger(run, complete, manifest, receipt=None):
    require(complete["status"] == "training_complete", "CNN source run is not training-complete")
    require(manifest["new_training_seeds"] == [43, 44] and manifest["reused_training_seeds"] == [42]
            and manifest["new_fit_count"] == 2 and set(manifest["per_seed"]) == {"42", "43", "44"},
            "CNN new/reused fit inventory differs")
    require(complete["new_fit_count"] == 2 and complete["new_training_seeds"] == [43, 44]
            and complete["reused_training_seeds"] == [42], "CNN completion fitting inventory differs")
    events = manifest["fit_events"]
    require(isinstance(events, list) and len(events) == 4, "CNN requires exactly two start/completion event pairs")
    for seed in (43, 44):
        seed_events = [item for item in events if item.get("seed") == seed]
        require([item["event"] for item in seed_events] == ["fit_started", "fit_completed"]
                and all(item["epochs"] == 15 for item in seed_events),
                "CNN fitting event ledger differs")
    require({item["seed"] for item in events} == {43, 44}, "Unexpected CNN model fitting seed")
    require("fit_events.jsonl" in complete["files"], "CNN fitting ledger is not completion-bound")
    ledger = [json.loads(line) for line in (Path(run) / "fit_events.jsonl").read_text().splitlines() if line.strip()]
    require(ledger == events, "CNN persisted fitting ledger differs from manifest")
    totals = verify_execution_amendment(run, complete, manifest)
    if receipt is not None:
        require(receipt["new_model_fits"] == 0 and receipt["phase3_new_model_fits"] == 2
                and receipt["model_forward_passes"] == 12 and receipt["training_forbidden"] is True,
                "CNN verification replay or fitting scope differs")
        require(receipt["training_attempt_totals"] == totals, "CNN task-wide attempt accounting differs")
        require(receipt["startup_failures_without_fitting"] == 1, "CNN startup-failure accounting differs")


def verify_execution_amendment(run, complete, manifest):
    """Keep the aborted decoder attempt separate from two completed new fits."""
    run = Path(run).resolve()
    require("execution_amendment.json" in complete["files"], "CNN execution amendment is not completion-bound")
    path = pinned_source(manifest["execution_amendment"], "CNN execution amendment")
    require(path == run / "execution_amendment.json", "CNN execution amendment path differs")
    amendment = read_json(path)
    verify_reference_tree(amendment, "CNN execution amendment evidence")
    previous = amendment["previous_attempt"]
    require({key: previous[key] for key in ("fit_starts", "completed_fits", "completed_epochs", "optimizer_updates",
                                            "training_seed", "retained_checkpoints")} == {
                "fit_starts": 1, "completed_fits": 0, "completed_epochs": 0, "optimizer_updates": 25,
                "training_seed": 43, "retained_checkpoints": 0},
            "Aborted CNN attempt accounting differs")
    prior_run = Path(previous["run"]).resolve()
    require(prior_run != run and not prior_run.is_relative_to(run) and not run.is_relative_to(prior_run),
            "Aborted and completed CNN runs must remain separate")
    failure_path = pinned_source(previous["failure"], "Aborted CNN failure")
    require(failure_path == prior_run / "failure.json", "Aborted CNN failure path differs")
    failure = read_json(failure_path)
    require(failure["status"] == "failed" and "Expecting matrix here" in failure["error"],
            "Prior CNN failure is not the documented MAT decoding error")
    for key in ("configuration", "batch_log", "source_manifest"):
        evidence_path = pinned_source(previous[key], "Aborted CNN " + key)
        require(evidence_path.is_relative_to(prior_run), "Aborted CNN evidence is outside its preserved run")
    with pinned_source(previous["batch_log"], "Aborted CNN batches").open(newline="", encoding="utf-8") as handle:
        batches = list(csv.DictReader(handle))
    require(len(batches) == 25 and all(row["phase"] == "train" and int(row["epoch"]) == 1 for row in batches),
            "Aborted CNN update count differs from preserved batch log")
    require(not list(prior_run.glob("seeds/seed4[34]/*.pt")), "The aborted attempt unexpectedly retained a checkpoint")
    startups = amendment["startup_failures"]
    require(isinstance(startups, list) and len(startups) == 1, "CNN startup-failure inventory differs")
    startup = startups[0]
    startup_run = Path(startup["run"]).resolve()
    require(startup_run not in (run, prior_run) and startup["fit_starts"] == 0
            and startup["optimizer_updates"] == 0 and startup["completed_fits"] == 0,
            "CNN startup failure must contain no fitting")
    for key in ("failure", "configuration", "source_manifest"):
        evidence_path = pinned_source(startup[key], "CNN startup failure " + key)
        require(evidence_path.is_relative_to(startup_run), "CNN startup evidence is outside its preserved run")
    startup_failure = read_json(pinned_source(startup["failure"], "CNN startup failure"))
    require(startup_failure["status"] == "failed" and startup_failure.get("fit_events", []) == []
            and not list(startup_run.glob("seeds/seed4[34]/*.pt")),
            "CNN startup failure contains unexpected training evidence")
    require(all(amendment["current_attempt"].get(key) == value for key, value in {
        "new_training_seeds": [43, 44], "expected_fit_starts": 2, "expected_completed_fits": 2}.items()),
        "CNN completed-run plan differs")
    totals = {"fit_starts": 3, "completed_fits": 2, "aborted_fits": 1, "aborted_optimizer_updates": 25}
    require(amendment["totals_after_completion"] == totals, "CNN total attempt accounting differs")
    require(all(amendment["decode_retry_policy"].get(key) == value for key, value in {
        "exception_type": "TypeError", "exact_message": "Expecting matrix here", "maximum_additional_reads": 2,
        "same_file": True, "no_record_skipping": True}.items()), "CNN documented decoding retry policy differs")
    require(amendment["decode_retry_policy"]["additional_exception_types"] == ["zlib.error"],
            "CNN additional decoding exception policy differs")
    require(len(amendment["diagnostic_evidence"]) >= 2, "Missing bounded MAT-decoder diagnostic evidence")
    return totals


def verify_checkpoint_sources(metrics, inventory, inputs):
    conditions = candidate_inventory(inventory)
    source_run, source_complete, receipt = inputs["existing"]
    require(receipt.get("optimizer_updates") == 0, "Existing export performed optimizer updates")
    manifest = read_json(source_run / "source_manifest.json")
    verify_reference_tree(manifest, "existing export source")
    source_files(manifest["export_sources"], "existing exporter")
    source_files(manifest["historical_files"], "existing historical files")
    require(manifest["fitting_performed"] is False and manifest["optimizer_updates"] == 0
            and manifest["target_order"] == TARGETS, "Existing export scope or target order differs")
    require(set(manifest["candidates"]) == set(CANDIDATES) - {"N01-01"},
            "Existing export checkpoint inventory differs")
    saved = load_arrays(source_run / "predictions.npz")
    canonical_ids = saved["validation_ids"].tolist()
    checkpoint_paths = set()
    for candidate in CANDIDATES[1:]:
        _, condition = conditions[candidate]
        records = manifest["candidates"][candidate]["per_seed"]
        require(set(records) == {"0", "1", "2"}, "Existing checkpoint seed coverage differs")
        for artifact in condition["per_seed_artifacts"]:
            seed = artifact["seed"]
            record = records[str(seed)]
            for policy in ("main", "final"):
                old_policy = condition["new_report_candidate_policy"] if policy == "main" else "final"
                expected_epoch = condition["policies"][old_policy]["epochs_by_seed"][str(seed)]
                require(record[policy + "_epoch"] == expected_epoch
                        and metrics[candidate]["epochs"][policy][str(seed)] == expected_epoch,
                        "Historical selected epoch changed: " + candidate)
                checkpoint = pinned_source(record[policy + "_checkpoint"], candidate + " checkpoint")
                require(checkpoint == resolve_source(artifact["checkpoints"][old_policy]).resolve(),
                        "Historical checkpoint path differs: " + candidate)
                if policy == "main":
                    require(checkpoint not in checkpoint_paths, "A historical seed fit was counted twice")
                    checkpoint_paths.add(checkpoint)
                ids, values = historical_validation(condition, artifact, old_policy)
                require(set(ids) == set(canonical_ids), "Historical validation ID membership differs")
                position = {identity: index for index, identity in enumerate(ids)}
                aligned = values[[position[identity] for identity in canonical_ids]]
                exact(saved[f"{candidate}__{policy}__per_seed_validation"][seed], aligned,
                      f"{candidate} seed{seed} {policy} archived validation", float64=True)
                if condition["epochs"] == 32:
                    train_ids, train_values, train_targets = historical_training(condition, artifact, old_policy)
                    canonical_train = saved["train_ids"].tolist()
                    require(set(train_ids) == set(canonical_train), "Historical training ID membership differs")
                    positions = {identity: index for index, identity in enumerate(train_ids)}
                    order = [positions[identity] for identity in canonical_train]
                    exact(saved[f"{candidate}__{policy}__per_seed_train"][seed], train_values[order],
                          f"{candidate} seed{seed} {policy} archived clean train", float64=True)
                    exact(saved["train_targets"], train_targets[order], candidate + " historical train targets")
            if "manifest" in artifact:
                fit_manifest_path = pinned_source(record["manifest"], candidate + " fit manifest")
                require(fit_manifest_path == resolve_source(artifact["manifest"]).resolve(),
                        "Historical fit manifest path differs")
                fit_manifest = read_json(fit_manifest_path)
                history_path = fit_manifest_path.parent / "history.json"
            else:
                history_path = resolve_source(artifact["history"])
                fit_manifest = None
            require(pinned_source(record["history"], candidate + " history") == history_path.resolve(),
                    "Historical checkpoint history path differs")
            history = read_json(history_path)
            epochs = history["epochs"] if isinstance(history, dict) else history
            require([row["epoch"] for row in epochs] == list(range(1, condition["epochs"] + 1)),
                    "Historical checkpoint history is incomplete")
            if condition["new_report_candidate_policy"] != "final":
                chosen = historical_best_epoch([(row["epoch"], row["validation"]["weighted_mae"])
                                                for row in epochs], 1e-9)
                require(chosen == record["main_epoch"] == fit_manifest["best_epoch"],
                        "Historical checkpoint selection rule differs: " + candidate)
                require(fit_manifest["best_selection"]["tolerance"] == 1e-9,
                        "Historical checkpoint tolerance differs")
    require(len(checkpoint_paths) == 45, "Existing neural seed fit count differs")
    require("replay.json" in source_complete["files"], "Existing replay evidence is not completion-bound")
    replays = read_json(source_run / "replay.json")
    require(replays["status"] == "passed" and replays["optimizer_updates"] == 0
            and replays["checkpoint_states"] == len(replays["checkpoints"]) == 81
            and replays["new_clean_train_forward_states"] == 9
            and replays["historical_clean_train_states_reused"] == 72,
            "Existing saved-model replay accounting differs")
    expected_replays = set()
    for candidate in CANDIDATES[1:]:
        condition = conditions[candidate][1]
        for seed in (0, 1, 2):
            for policy in set((condition["new_report_candidate_policy"], "final")):
                key = f"{candidate}/seed{seed}/{policy}"
                expected_replays.add(key)
                entry = replays["checkpoints"][key]
                receipt_path = pinned_source(entry, "Existing model replay " + key)
                replay = read_json(receipt_path)
                label = "main" if policy == condition["new_report_candidate_policy"] else "final"
                detail = manifest["candidates"][candidate]["per_seed"][str(seed)]
                require(replay["status"] == "passed" and replay["optimizer_updates"] == 0
                        and replay["validation_replay_exact"] is True
                        and replay["historical_forward_arithmetic_retained"] is True
                        and replay["identity"] == {
                            "source_manifest_sha256": hash_file(source_run / "source_manifest.json"),
                            "candidate": candidate, "seed": seed, "policy": policy,
                            "epoch": detail[label + "_epoch"], "checkpoint": detail[label + "_checkpoint"]},
                        "Existing replay identity differs: " + key)
                prediction_path = receipt_path.with_suffix(".npz")
                require(prediction_path.is_file() and hash_file(prediction_path) == replay["predictions_sha256"],
                        "Replay prediction artifact changed: " + key)
                replay_arrays = load_arrays(prediction_path)
                for partition in PARTITIONS:
                    exact(saved[f"{candidate}__{label}__per_seed_{partition}"][seed],
                          replay_arrays[partition].astype(np.float64), key + " replay " + partition,
                          float64=True)
    require(set(replays["checkpoints"]) == expected_replays, "Existing replay candidate inventory differs")
    baseline_count = verify_baseline_sources(metrics["N01-01"], conditions["N01-01"][1], inputs["baseline"])
    return {"existing_seed_fits": 45, "cnn_seed_fits": baseline_count,
            "selected_and_final_policies": "passed", "archived_validation_predictions": "exact",
            "archived_clean_train_states": 72}


def verify_historical_preservation(audit):
    existing = missing = 0
    for item in audit["files"]:
        path = resolve_source(item["path"])
        if item["exists"]:
            pinned_source(item, "Phase 1 preserved artifact")
            existing += 1
        else:
            require(item["expected_absence"] and not path.exists(), "Known absent historical artifact changed")
            missing += 1
    require((existing, missing) == (602, 9), "Historical audit inventory differs")
    return {"existing_files_checked": existing, "expected_absent_files": missing, "status": "passed"}


def _verify(run):
    complete_path = run / "complete.json"
    complete = checked_complete(complete_path, "analysis_complete")
    require(complete.get("study") == STUDY and complete.get("phase") == 3,
            "Wrong assembled study or phase")
    for name in ("metrics.json", "selection.json", "source_manifest.json", "predictions.npz"):
        require(name in complete["files"], "Required assembled file is not completion-bound: " + name)
    manifest = read_json(run / "source_manifest.json")
    require(manifest.get("schema_version") == 1 and manifest.get("study") == STUDY
            and manifest.get("phase") == 3, "Wrong source manifest study or phase")
    source_files(manifest["source_files"], "assembler")
    pins = {}
    for name in ("protocol", "inventory", "split"):
        reference = manifest["pins"][name]
        require(reference["sha256"] == PINS[name], "Frozen source digest differs: " + name)
        pins[name] = pinned_source(reference, name)
    audit_path = ROOT / "dev_plans/report_comparison_v1/artifact_audit.json"
    require(hash_file(audit_path) == PINS["artifact_audit"], "Frozen artifact audit differs")
    inputs = {name: accepted_input(manifest["inputs"][name], name)
              for name in ("classical", "baseline", "existing")}
    classical_run, classical_complete, classical_receipt = inputs["classical"]
    require(classical_complete.get("study") == "report_classical_v1"
            and classical_complete.get("status") == "training_complete"
            and classical_receipt.get("new_model_fits") == 0,
            "Classical acceptance has wrong experiment or replay scope")
    for name in ("data.npz", "predictions.npz", "metrics.json"):
        require(name in classical_complete["files"], "Classical source file is not completion-bound")
    canonical = load_arrays(classical_run / "data.npz")
    original_predictions = load_arrays(classical_run / "predictions.npz")
    original_metrics = read_json(classical_run / "metrics.json")
    arrays, metrics, selection = load_arrays(run / "predictions.npz"), read_json(run / "metrics.json"), read_json(run / "selection.json")
    require(metrics.get("schema_version") == 1 and metrics.get("study") == STUDY
            and metrics.get("phase") == 3 and metrics.get("target_order") == TARGETS,
            "Metric study, phase or target order differs")
    inventory = read_json(pins["inventory"])
    verify_population(arrays, canonical, read_json(pins["split"]))
    exports = {}
    for name in ("baseline", "existing"):
        source_run, source_complete, _ = inputs[name]
        for required in ("predictions.npz", "source_manifest.json"):
            require(required in source_complete["files"], "Export source file is not completion-bound: " + name)
        exports[name] = load_arrays(source_run / "predictions.npz")
    classical_scores, classical_count = verify_classical(metrics["classical"], arrays, original_metrics, original_predictions)
    neural_scores, neural_count = verify_candidates(metrics["candidates"], arrays, inventory, exports)
    checkpoint_checks = verify_checkpoint_sources(metrics["candidates"], inventory, inputs)
    verify_selection(selection, classical_scores, neural_scores)
    blend_count = verify_blends(metrics["hybrids"], arrays, selection)
    preservation = verify_historical_preservation(read_json(audit_path))
    expected_keys = {f"{partition}_{field}" for partition in PARTITIONS
                     for field in ("ids", "subjects", "targets", "rounds")}
    expected_keys.update(f"{method}_ensemble_{partition}" for method in CLASSICAL for partition in PARTITIONS)
    expected_keys.update(f"{method}_per_seed_{partition}" for method in CLASSICAL[1:] for partition in PARTITIONS)
    expected_keys.update(f"{candidate}__{policy}__{kind}{partition}" for candidate in CANDIDATES
                         for policy in ("main", "final") for kind in ("", "per_seed_") for partition in PARTITIONS)
    expected_keys.update(f"hybrid__alpha{index}__{partition}" for index in range(11) for partition in PARTITIONS)
    require(set(arrays) == expected_keys, "Assembled prediction array inventory differs")
    return {
        "schema_version": 1, "study": STUDY, "phase": 3, "status": "passed", "run": str(run),
        "complete_sha256": hash_file(complete_path), "created_utc": datetime.now(timezone.utc).isoformat(),
        "new_model_fits": 0, "model_forward_passes": 0, "training_forbidden": True,
        "verification_scope": "Independent source/receipt binding and saved-array arithmetic; model replay is certified by bound export receipts.",
        "phase3_new_model_fits": 2, "unique_neural_seed_fits": 48,
        "phase3_new_model_fits_definition": "Completed new seed fits; a separately bound aborted attempt is retained.",
        "training_attempt_totals": inputs["baseline"][2]["training_attempt_totals"],
        "startup_failures_without_fitting": inputs["baseline"][2]["startup_failures_without_fitting"],
        "selection": selection, "max_prediction_difference": 0.0,
        "checks": {"artifact_checksums": len(complete["files"]), "source_acceptance_bindings": 3,
                   "exact_frozen_population_and_targets": "passed", "conditions": 16,
                   "architecture_variants": 10, "checkpoint_policies": checkpoint_checks,
                   "float64_seed_ensembles": "passed", "raw_metric_sets_recomputed": classical_count + neural_count + blend_count,
                   "global_minimum_tie_rules": "passed", "all_raw_alpha_candidates": 11,
                   "historical_preservation": preservation},
        "source_files": manifest["source_files"],
        "verifier_sources": {"src/bp_monitor_report/neural_verify.py": hash_file(Path(__file__))},
    }


def verify(run, output):
    run, output = Path(run).resolve(), Path(output).resolve()
    require(run.is_dir() and not output.exists() and not output.is_relative_to(run)
            and not run.is_relative_to(output), "Verification output must be a fresh separate directory")
    result = _verify(run)
    output.mkdir(parents=True)
    (output / "verification.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result
