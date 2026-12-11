"""Assemble the fixed DNN candidate pool and select the raw component blend.

This module performs no training or checkpoint inference. It consumes accepted,
source-bound exports and recomputes all ensembles and scores in float64.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .classical_utils import ROOT, hash_file, metrics, read_json, write_json

STUDY = "report_comparison_v1"
TOLERANCE = 1e-9
ALPHAS = [i / 10 for i in range(11)]
DEFAULT_CONFIG = ROOT / "configs/methods/report_neural_v1.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hash_file(path)}


def read_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def accepted_export(directory, receipt_path):
    directory, receipt_path = Path(directory).resolve(), Path(receipt_path).resolve()
    completion = directory / "complete.json"
    receipt = read_json(receipt_path)
    require(receipt["status"] == "passed" and receipt["run"] == str(directory),
            "Acceptance belongs to a different or failed run")
    require(receipt["complete_sha256"] == hash_file(completion), "Stale acceptance")
    complete = read_json(completion)
    require("failure.json" not in complete["files"] and not (directory / "failure.json").exists(),
            "Failed source run is ineligible")
    for name, checksum in complete["files"].items():
        path = (directory / name).resolve()
        require(not Path(name).is_absolute() and path.is_relative_to(directory)
                and not (directory / name).is_symlink(), "Unsafe completion artifact path")
        require(path.is_file() and hash_file(path) == checksum, "Changed source artifact: " + name)
    return {"run": str(directory), "complete": reference(completion),
            "verification": reference(receipt_path)}


def choose(scores, tolerance=TOLERANCE):
    """Choose the first ID within tolerance of the global minimum."""
    require(bool(scores) and all(np.isfinite(score) for score in scores.values()),
            "Selection requires a complete finite candidate set")
    minimum = min(scores.values())
    return min(key for key, score in scores.items() if score <= minimum + tolerance)


def ensemble(values, count):
    values = np.asarray(values)
    require(values.shape == (3, count, 2) and np.isfinite(values).all(),
            "Exactly three aligned finite seed predictions are required")
    values = values.astype(np.float64)
    return values, np.mean(values, axis=0, dtype=np.float64)


def score_policy(per_seed, seeds, targets):
    result = {"per_seed": {str(seed): {} for seed in seeds}, "ensemble": {}}
    ensembles = {}
    for partition in ("train", "validation"):
        values, mean = ensemble(per_seed[partition], len(targets[partition]))
        ensembles[partition] = mean
        for index, seed in enumerate(seeds):
            result["per_seed"][str(seed)][partition] = metrics(targets[partition], values[index])
        result["ensemble"][partition] = metrics(targets[partition], mean)
    return result, ensembles


def aligned_metadata(export, canonical):
    for partition in ("train", "validation"):
        for suffix in ("ids", "subjects", "targets"):
            key = partition + "_" + suffix
            require(key in export and np.array_equal(export[key], canonical[key]),
                    "Export identity/order/targets differ: " + key)


def preserve(audit):
    existing = absent = 0
    for item in audit["files"]:
        path = Path(item["path"])
        path = path if path.is_absolute() else ROOT / path
        if item["exists"]:
            require(path.is_file() and hash_file(path) == item["sha256"],
                    "Historical artifact changed: " + str(path))
            existing += 1
        else:
            require(not path.exists(), "Historical absence changed: " + str(path))
            absent += 1
    return {"status": "passed", "existing_files_checked": existing,
            "expected_absent_files": absent}


def planned_candidates(inventory):
    result = {}
    for architecture in inventory["dnn"]["architectures"]:
        for condition in architecture["conditions"]:
            key = condition["report_candidate_id"]
            require(key not in result, "Duplicate candidate in inventory")
            result[key] = (architecture, condition)
    require(sorted(result) == inventory["selection"]["dnn_eligible_candidate_ids"]
            and len(result) == 16, "The fixed sixteen-condition pool is incomplete")
    return result


def validate_epochs(item, architecture, condition):
    seeds = architecture["planned_main_seeds"]
    require(item["seeds"] == seeds and item["main_policy"] == condition["new_report_candidate_policy"],
            "Export seed or checkpoint policy differs from inventory")
    require(set(item["epochs"]) == {"main", "final"}, "Checkpoint epoch policies missing")
    for policy in ("main", "final"):
        epochs = item["epochs"][policy]
        require(set(epochs) == set(map(str, seeds)), "Checkpoint seed coverage differs")
        for seed in seeds:
            epoch = epochs[str(seed)]
            require(isinstance(epoch, int) and 1 <= epoch <= condition["epochs"],
                    "Checkpoint epoch is outside planned training")
            if policy == "final":
                require(epoch == condition["epochs"], "Final epoch differs")
            original_policy = "final" if policy == "final" else condition["new_report_candidate_policy"]
            historical = condition["policies"][original_policy]["epochs_by_seed"]
            if str(seed) in historical:
                require(epoch == historical[str(seed)], "Historical checkpoint changed")


def assemble(output, classical, classical_verification, baseline, baseline_verification,
             existing, existing_verification, config_path=DEFAULT_CONFIG):
    output = Path(output).resolve()
    require(not output.exists(), "Use a fresh comparison output directory")
    config_path = Path(config_path).resolve()
    config = read_json(config_path)
    require(config["study"] == STUDY and config["phase"] == 3
            and config["alpha_grid"] == ALPHAS and config["tie_tolerance"] == TOLERANCE
            and config["new_model_fits"] == 2 and config["test_evaluation"] is False
            and config["postprocessing"] is False, "Frozen comparison settings differ")
    for pin in config["pins"].values():
        path = Path(pin["path"])
        path = path if path.is_absolute() else ROOT / path
        require(hash_file(path) == pin["sha256"], "Frozen input changed: " + str(path))
    inventory = read_json(ROOT / config["pins"]["inventory"]["path"])
    candidates = planned_candidates(inventory)
    audit = read_json(ROOT / config["pins"]["artifact_audit"]["path"])
    sources = {}
    for name, directory, verification in (("classical", classical, classical_verification),
                                         ("baseline", baseline, baseline_verification),
                                         ("existing", existing, existing_verification)):
        directory = Path(directory).resolve()
        require(not output.is_relative_to(directory) and not directory.is_relative_to(output),
                "Comparison output overlaps a source directory")
        sources[name] = accepted_export(directory, verification)
    preservation_before = preserve(audit)
    classical, baseline, existing = [Path(sources[name]["run"]) for name in ("classical", "baseline", "existing")]
    original = read_arrays(classical / "predictions.npz")
    identity_keys = {part + "_" + suffix for part in ("train", "validation")
                     for suffix in ("ids", "subjects", "targets", "rounds")}
    arrays = {key: original[key] for key in identity_keys}
    targets = {part: arrays[part + "_targets"] for part in ("train", "validation")}
    exported = {"baseline": read_arrays(baseline / "predictions.npz"),
                "existing": read_arrays(existing / "predictions.npz")}
    export_metrics = {"baseline": read_json(baseline / "metrics.json")["candidates"],
                      "existing": read_json(existing / "metrics.json")["candidates"]}
    require(set(export_metrics["baseline"]) == {"N01-01"}
            and set(export_metrics["existing"]) == set(candidates) - {"N01-01"},
            "Source exports do not cover the required candidate pool")
    for values in exported.values():
        aligned_metadata(values, arrays)
    classical_metrics = read_json(classical / "metrics.json")["methods"]
    require(set(classical_metrics) == {f"C{i:02d}" for i in range(10)}, "Classical candidate pool differs")
    for method in classical_metrics:
        for part in ("train", "validation"):
            if method == "C00":
                mean = np.tile(np.median(targets["train"], axis=0), (len(targets[part]), 1))
            else:
                values, mean = ensemble(np.stack([original[f"{method}_seed{s}_{part}"]
                                                  for s in range(3)]), len(targets[part]))
                arrays[f"{method}_per_seed_{part}"] = values
            require(np.array_equal(mean, original[f"{method}_ensemble_{part}"]),
                    "Accepted classical ensemble arithmetic differs")
            require(metrics(targets[part], mean) == classical_metrics[method]["ensemble"][part],
                    "Accepted classical metrics differ")
            arrays[f"{method}_ensemble_{part}"] = mean
    output_metrics = {"schema_version": 1, "study": STUDY, "phase": 3,
                      "target_order": ["SBP", "DBP"], "classical": classical_metrics,
                      "candidates": {}, "hybrids": []}
    for key, (architecture, condition) in candidates.items():
        source = "baseline" if key == "N01-01" else "existing"
        item = export_metrics[source][key]
        validate_epochs(item, architecture, condition)
        seeds = architecture["planned_main_seeds"]
        entry = {"architecture_id": architecture["protocol_row_id"],
                 "condition_id": condition["condition_id"], "name": architecture["name"],
                 "seeds": seeds, "main_policy": item["main_policy"], "epochs": item["epochs"]}
        for policy in ("main", "final"):
            predictions = {}
            for part in ("train", "validation"):
                if source == "baseline":
                    prefix = "selected" if policy == "main" else "final"
                    values = np.stack([exported[source][f"{prefix}_seed{s}_{part}"] for s in seeds])
                    saved_mean = exported[source][f"{prefix}_ensemble_{part}"]
                else:
                    values = exported[source][f"{key}__{policy}__per_seed_{part}"]
                    saved_mean = exported[source][f"{key}__{policy}__{part}"]
                values, mean = ensemble(values, len(targets[part]))
                require(np.array_equal(mean, saved_mean), "Export ensemble arithmetic differs")
                predictions[part] = values
                arrays[f"{key}__{policy}__per_seed_{part}"] = values
                arrays[f"{key}__{policy}__{part}"] = mean
            entry[policy], _ = score_policy(predictions, seeds, targets)
        output_metrics["candidates"][key] = entry
    classical_scores = {key: classical_metrics[key]["ensemble"]["validation"]["weighted_MAE"]
                        for key in inventory["selection"]["classical_eligible_rows"]}
    neural_scores = {key: value["main"]["ensemble"]["validation"]["weighted_MAE"]
                     for key, value in output_metrics["candidates"].items()}
    chosen_classical, chosen_neural = choose(classical_scores), choose(neural_scores)
    architecture_winners = {architecture["protocol_row_id"]: choose({
        key: neural_scores[key] for key, (owner, _) in candidates.items()
        if owner["protocol_row_id"] == architecture["protocol_row_id"]})
        for architecture in inventory["dnn"]["architectures"]}
    for index, alpha in enumerate(ALPHAS):
        row = {"alpha_index": index, "alpha": alpha}
        for part in ("train", "validation"):
            prediction = ((1.0 - alpha) * arrays[f"{chosen_classical}_ensemble_{part}"]
                          + alpha * arrays[f"{chosen_neural}__main__{part}"])
            arrays[f"hybrid__alpha{index}__{part}"] = prediction
            row[part] = metrics(targets[part], prediction)
        output_metrics["hybrids"].append(row)
    alpha_index = choose({row["alpha_index"]: row["validation"]["weighted_MAE"]
                          for row in output_metrics["hybrids"]})
    selection = {"classical": chosen_classical, "best_by_architecture": architecture_winners,
                 "dnn": chosen_neural, "alpha_index": alpha_index, "alpha": ALPHAS[alpha_index],
                 "tolerance": TOLERANCE}
    source_paths = [Path(__file__), Path(__file__).with_name("classical_utils.py"),
                    ROOT / "scripts/run_track1_report_comparison.py", config_path]
    source_manifest = {"schema_version": 1, "study": STUDY, "phase": 3,
                       "inputs": sources, "pins": config["pins"],
                       "source_files": {str(path.relative_to(ROOT)): hash_file(path) for path in source_paths}}
    output.mkdir(parents=True)
    write_json(output / "configuration.json", config)
    write_json(output / "source_manifest.json", source_manifest)
    np.savez_compressed(output / "predictions.npz", **arrays)
    write_json(output / "metrics.json", output_metrics)
    write_json(output / "selection.json", selection)
    write_json(output / "preservation.json", {"before": preservation_before, "after": preserve(audit)})
    for name, expected in source_manifest["source_files"].items():
        require(hash_file(ROOT / name) == expected, "Assembly source changed during execution")
    for name in sources:
        require(accepted_export(sources[name]["run"], sources[name]["verification"]["path"]) == sources[name],
                "Source export changed during assembly")
    complete = {"schema_version": 1, "study": STUDY, "phase": 3, "status": "analysis_complete",
                "files": {str(path.relative_to(output)): hash_file(path) for path in sorted(output.rglob('*'))
                          if path.is_file()}}
    write_json(output / "complete.json", complete)
    return {"status": "analysis_complete", "run": str(output), "selection": selection}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    for name in ("classical", "baseline", "existing"):
        parser.add_argument("--" + name, required=True, type=Path)
        parser.add_argument("--" + name + "-verification", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    print(json.dumps(assemble(args.output, args.classical, args.classical_verification,
                              args.baseline, args.baseline_verification,
                              args.existing, args.existing_verification, args.config), indent=2))


if __name__ == "__main__":
    main()
