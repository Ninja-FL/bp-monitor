"""Assemble the matched-recipe fusion comparison from accepted predictions.

The existing Phase 1--4 artifacts remain immutable. This additive analysis
reuses their classical and eligible neural predictions, adds the three fresh
upstream FusionNet runs, and repeats raw component and blend selection.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from .classical_utils import ROOT, hash_file, metrics, read_json, write_json
from .neural_comparison import (ALPHAS, TOLERANCE, accepted_export, choose,
                               ensemble, read_arrays, reference, require,
                               score_policy)

STUDY = "report_matched_fusion_v1"
CANDIDATES = ("N01-01", "N02-02", "N03-02", "N04-02", "N05-01", "N06-01",
              "N07-01", "N08-01", "N09-01", "N10-01")
DEFAULT_CONFIG = ROOT / "configs/methods/report_matched_fusion_v1.json"


def checked_pins(config):
    for item in config["pins"].values():
        path = Path(item["path"])
        path = path if path.is_absolute() else ROOT / path
        require(path.is_file() and hash_file(path) == item["sha256"],
                "Pinned input changed: " + str(path))


def diagnostic_close(actual, expected, label, warnings, atol=1e-9):
    """Material discrepancies fail; arithmetic roundoff is recorded, not gated."""
    actual, expected = np.asarray(actual, np.float64), np.asarray(expected, np.float64)
    require(actual.shape == expected.shape and np.isfinite(actual).all()
            and np.isfinite(expected).all(), "Invalid numeric comparison: " + label)
    maximum = float(np.max(np.abs(actual - expected)))
    require(maximum <= atol, "Accepted prediction/metric mismatch: " + label)
    if maximum:
        warnings.append({"kind": "numerical_roundoff", "label": label,
                         "maximum_difference": maximum, "tolerance": atol})


def compare_metrics(actual, expected, label, warnings):
    diagnostic_close([actual[key] for key in ("SBP_MAE", "DBP_MAE", "weighted_MAE")],
                     [expected[key] for key in ("SBP_MAE", "DBP_MAE", "weighted_MAE")],
                     label, warnings)


def check_identity(arrays, canonical):
    for part in ("train", "validation"):
        for suffix in ("ids", "subjects", "targets", "rounds"):
            key = part + "_" + suffix
            require(key in arrays and np.array_equal(arrays[key], canonical[key]),
                    "Population identity/order/target differs: " + key)


def check_population(arrays, config):
    pin = config["pins"]["split"]
    path = Path(pin["path"])
    split = read_json(path if path.is_absolute() else ROOT / path)
    for part, nrecord, nsubject in (("train", 2896, 720), ("validation", 724, 180)):
        ids, subjects = arrays[part + "_ids"], arrays[part + "_subjects"]
        require(ids.tolist() == split[part + "_ids"] and len(set(ids.tolist())) == nrecord
                and sorted(set(subjects.tolist())) == sorted(split[part + "_subjects"])
                and len(set(subjects.tolist())) == nsubject,
                "Frozen subject population differs: " + part)
        require(arrays[part + "_targets"].shape == (nrecord, 2)
                and np.isfinite(arrays[part + "_targets"]).all(), "Target shape/values differ")
    require(set(arrays["train_subjects"]).isdisjoint(arrays["validation_subjects"]),
            "Training/validation subject overlap")


def validate_candidate(key, entry):
    seeds = [42, 43, 44] if key == "N01-01" else [0, 1, 2]
    epochs = 15 if key == "N01-01" else 32
    require(entry["architecture_id"] == key[:3] and entry["seeds"] == seeds
            and entry["main_policy"] == "best_validation_selected",
            "Candidate identity/selection policy differs: " + key)
    require(set(entry["epochs"]) == {"main", "final"}, "Checkpoint policies missing")
    for policy in ("main", "final"):
        require(set(entry["epochs"][policy]) == set(map(str, seeds)), "Checkpoint seed coverage differs")
        for seed in seeds:
            epoch = entry["epochs"][policy][str(seed)]
            require(isinstance(epoch, int) and 1 <= epoch <= epochs
                    and (policy != "final" or epoch == epochs), "Checkpoint epoch differs: " + key)
    return seeds


def assemble(output, historical, historical_verification, upstream, upstream_verification,
             config_path=DEFAULT_CONFIG):
    output, config_path = Path(output).resolve(), Path(config_path).resolve()
    require(not output.exists(), "Use a fresh comparison output directory")
    config = read_json(config_path)
    require(config["schema_version"] == 1 and config["study"] == STUDY and config["phase"] == 3
            and config["stage"] == "raw_comparison" and config["candidate_ids"] == list(CANDIDATES)
            and config["alpha_grid"] == ALPHAS and config["tie_tolerance"] == TOLERANCE
            and config["official_baseline_eligible"] is True, "Matched comparison settings differ")
    checked_pins(config)
    sources = {}
    for name, directory, receipt in (("historical", historical, historical_verification),
                                      ("upstream", upstream, upstream_verification)):
        directory = Path(directory).resolve()
        require(not output.is_relative_to(directory) and not directory.is_relative_to(output),
                "Comparison output overlaps a source directory")
        sources[name] = accepted_export(directory, receipt)
    historical, upstream = Path(sources["historical"]["run"]), Path(sources["upstream"]["run"])
    old = read_arrays(historical / "predictions.npz")
    new = read_arrays(upstream / "predictions.npz")
    check_identity(new, old)
    check_population(old, config)
    old_metrics = read_json(historical / "metrics.json")
    new_candidates = read_json(upstream / "metrics.json")["candidates"]
    require(set(new_candidates) == {"N02-02"}, "Expected only the new upstream32 candidate")
    arrays = {part + "_" + suffix: old[part + "_" + suffix].copy()
              for part in ("train", "validation") for suffix in ("ids", "subjects", "targets", "rounds")}
    targets = {part: arrays[part + "_targets"] for part in ("train", "validation")}
    warnings = []
    classical = deepcopy(old_metrics["classical"])
    require(set(classical) == {f"C{i:02d}" for i in range(10)}, "Classical pool differs")
    for method, entry in classical.items():
        for part in ("train", "validation"):
            if method == "C00":
                mean = np.tile(np.median(targets["train"], axis=0), (len(targets[part]), 1))
            else:
                values, mean = ensemble(old[f"{method}_per_seed_{part}"], len(targets[part]))
                arrays[f"{method}_per_seed_{part}"] = values
                for index in range(3):
                    score = metrics(targets[part], values[index])
                    compare_metrics(score, entry["per_seed"][str(index)][part], method + " seed " + str(index) + " " + part, warnings)
                    entry["per_seed"][str(index)][part] = score
            diagnostic_close(mean, old[f"{method}_ensemble_{part}"], method + " " + part, warnings)
            score = metrics(targets[part], mean)
            compare_metrics(score, entry["ensemble"][part], method + " ensemble " + part, warnings)
            entry["ensemble"][part] = score
            arrays[f"{method}_ensemble_{part}"] = mean
    result = {"schema_version": 1, "study": STUDY, "phase": 3, "stage": "raw_comparison",
              "target_order": ["SBP", "DBP"], "classical": classical, "candidates": {}, "hybrids": []}
    for key in CANDIDATES:
        item = new_candidates[key] if key == "N02-02" else old_metrics["candidates"][key]
        seeds = validate_candidate(key, item)
        entry = {field: deepcopy(item[field]) for field in ("architecture_id", "condition_id", "name", "seeds", "main_policy", "epochs")}
        entry["comparison_role"] = "official_recipe_reference" if key == "N01-01" else "matched_fusion"
        for policy in ("main", "final"):
            predictions = {}
            for part in ("train", "validation"):
                if key == "N02-02":
                    prefix = "selected" if policy == "main" else "final"
                    values = np.stack([new[f"{prefix}_seed{seed}_{part}"] for seed in seeds])
                    saved_mean = new[f"{prefix}_ensemble_{part}"]
                else:
                    values = old[f"{key}__{policy}__per_seed_{part}"]
                    saved_mean = old[f"{key}__{policy}__{part}"]
                values, mean = ensemble(values, len(targets[part]))
                diagnostic_close(mean, saved_mean, key + " " + policy + " " + part, warnings)
                predictions[part] = values
                arrays[f"{key}__{policy}__per_seed_{part}"] = values
                arrays[f"{key}__{policy}__{part}"] = mean
            entry[policy], _ = score_policy(predictions, seeds, targets)
            for part in ("train", "validation"):
                compare_metrics(entry[policy]["ensemble"][part], item[policy]["ensemble"][part], key + " " + policy + " metric " + part, warnings)
                for seed in seeds:
                    compare_metrics(entry[policy]["per_seed"][str(seed)][part], item[policy]["per_seed"][str(seed)][part],
                                    key + " " + policy + " seed metric " + str(seed) + " " + part, warnings)
        result["candidates"][key] = entry
    classical_scores = {key: value["ensemble"]["validation"]["weighted_MAE"]
                        for key, value in classical.items() if key != "C00"}
    neural_scores = {key: value["main"]["ensemble"]["validation"]["weighted_MAE"]
                     for key, value in result["candidates"].items()}
    chosen_classical, chosen_neural = choose(classical_scores), choose(neural_scores)
    for index, alpha in enumerate(ALPHAS):
        row = {"alpha_index": index, "alpha": alpha}
        for part in ("train", "validation"):
            prediction = ((1.0 - alpha) * arrays[f"{chosen_classical}_ensemble_{part}"]
                          + alpha * arrays[f"{chosen_neural}__main__{part}"])
            arrays[f"hybrid__alpha{index}__{part}"] = prediction
            row[part] = metrics(targets[part], prediction)
        result["hybrids"].append(row)
    alpha_index = choose({row["alpha_index"]: row["validation"]["weighted_MAE"] for row in result["hybrids"]})
    selection = {"classical": chosen_classical, "dnn": chosen_neural, "alpha_index": alpha_index,
                 "alpha": ALPHAS[alpha_index], "tolerance": TOLERANCE,
                 "best_by_architecture": {key[:3]: key for key in CANDIDATES},
                 "candidate_pool": list(CANDIDATES), "official_baseline_eligible": True}
    source_paths = (Path(__file__), Path(__file__).with_name("neural_comparison.py"),
                    Path(__file__).with_name("classical_utils.py"),
                    ROOT / "scripts/run_track1_matched_comparison.py", config_path)
    source_manifest = {"schema_version": 1, "study": STUDY, "phase": 3, "stage": "raw_comparison",
                       "inputs": sources, "pins": config["pins"], "source_files": {
                           str(path.relative_to(ROOT)): hash_file(path) for path in source_paths}}
    output.mkdir(parents=True)
    write_json(output / "configuration.json", config)
    write_json(output / "source_manifest.json", source_manifest)
    write_json(output / "metrics.json", result)
    write_json(output / "selection.json", selection)
    write_json(output / "numerical_warnings.json", warnings)
    np.savez_compressed(output / "predictions.npz", **arrays)
    checked_pins(config)
    for source in sources.values():
        require(accepted_export(source["run"], source["verification"]["path"]) == source,
                "Source export changed during assembly")
    for path, expected in source_manifest["source_files"].items():
        require(hash_file(ROOT / path) == expected, "Assembly implementation changed during execution")
    complete = {"schema_version": 1, "study": STUDY, "phase": 3, "stage": "raw_comparison",
                "status": "analysis_complete", "new_model_fits": 0, "model_forward_passes": 0,
                "candidate_count": len(CANDIDATES), "alpha_count": len(ALPHAS),
                "files": {str(path.relative_to(output)): hash_file(path) for path in sorted(output.iterdir()) if path.is_file()}}
    write_json(output / "complete.json", complete)
    return {"status": "analysis_complete", "run": str(output), "selection": selection, "warnings": len(warnings)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    for name in ("historical", "upstream"):
        parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--" + name + "-verification", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    print(json.dumps(assemble(args.output, args.historical, args.historical_verification,
                              args.upstream, args.upstream_verification, args.config), indent=2))


if __name__ == "__main__":
    main()
