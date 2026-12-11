"""Frozen Phase 4 postprocessing and paired subject-bootstrap analysis.

Consumes accepted prediction arrays only. No model fitting, checkpoint loading,
raw signal reading, model selection or model forward pass occurs here.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
STUDY = "report_comparison_v1"
DEFAULT_CONFIG = ROOT / "configs/methods/report_final_v1.json"
INPUT_COMPLETE_SHA256 = "159a9b50d47ea7a1994e19c9e8b7efeb2ad3f4715dab95930c328e5041aa4154"
METRICS = ("SBP_MAE", "DBP_MAE", "weighted_MAE")
STAGES = ("raw", "subject_average", "round_corrected", "stretch_1p3", "stretch_1p7")
ARMS = ("classical", "neural", "hybrid")
FIXED_SELECTION = {"classical": "C09", "dnn": "N08-01", "alpha": .4}
SETTINGS = {
    "bootstrap_draws": 10000, "bootstrap_seed": 20261022,
    "bootstrap_unit": "whole subject", "subject_order": "sorted",
    "resampled_subjects_per_draw": 180, "metric_weights": [.6, .4],
    "percentiles": [2.5, 97.5], "percentile_method": "linear",
    "stretch_factors": [1.3, 1.7], "selection_changed": False,
    "interval_scope": "conditional pointwise development intervals; not selection-adjusted or training-uncertainty intervals",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": file_hash(path)}


def checked_reference(value):
    path = resolve(value["path"])
    require(path.is_file() and file_hash(path) == value["sha256"], "Input identity changed: " + str(path))
    return path


def finite_pairs(value, label):
    value = np.asarray(value, dtype=np.float64)
    require(value.ndim == 2 and value.shape[1] == 2 and len(value) > 0
            and np.isfinite(value).all(), "Expected finite nonempty (N,2) array: " + label)
    return value


def subject_average(values, subjects):
    values = finite_pairs(values, "subject averaging")
    subjects = np.asarray(subjects, dtype=str)
    require(subjects.shape == (len(values),), "Subject/prediction alignment differs")
    _, inverse, counts = np.unique(subjects, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), 2), dtype=np.float64)
    np.add.at(sums, inverse, values)
    return (sums / counts[:, None])[inverse]


def fit_calibration(targets, subjects, rounds, ids):
    """Training-only median round deviations and recording-level medians."""
    targets = finite_pairs(targets, "calibration targets")
    subjects, rounds, ids = np.asarray(subjects, str), np.asarray(rounds), np.asarray(ids, str)
    require(subjects.shape == rounds.shape == ids.shape == (len(targets),)
            and len(set(ids.tolist())) == len(ids), "Calibration population identity differs")
    require(np.isfinite(rounds).all() and np.all(rounds > 0) and np.all(rounds == np.floor(rounds)),
            "Calibration rounds must be positive integers")
    deviations = targets - subject_average(targets, subjects)
    return {"schema_version": 1, "target_order": ["SBP", "DBP"],
            "round_offsets": {str(int(number)): np.median(deviations[rounds == number], axis=0).tolist()
                              for number in sorted(set(rounds.tolist()))},
            "target_medians": np.median(targets, axis=0).tolist(),
            "fit_ids": ids.tolist(), "fit_subjects": sorted(set(subjects.tolist())),
            "fit_records": len(ids), "fit_subject_count": len(set(subjects.tolist())),
            "offset_estimator": "per-round median of target minus that training subject's mean target",
            "unknown_round_offset": [0., 0.], "validation_labels_used": False}


def pipeline_stages(raw, subjects, rounds, calibration):
    raw = finite_pairs(raw, "raw pipeline predictions")
    rounds = np.asarray(rounds)
    require(rounds.shape == (len(raw),) and np.isfinite(rounds).all()
            and np.all(rounds > 0) and np.all(rounds == np.floor(rounds)), "Pipeline rounds are invalid")
    averaged = subject_average(raw, subjects)
    offsets = np.asarray([calibration["round_offsets"].get(str(int(number)), [0., 0.]) for number in rounds], np.float64)
    corrected = averaged + offsets - subject_average(offsets, subjects)
    centre = np.asarray(calibration["target_medians"], np.float64)
    result = {"raw": raw.copy(), "subject_average": averaged, "round_corrected": corrected}
    for factor, name in ((1.3, "stretch_1p3"), (1.7, "stretch_1p7")):
        result[name] = np.where(corrected > centre, centre + factor * (corrected - centre), corrected)
    return result


def metric_values(targets, predictions):
    targets, predictions = finite_pairs(targets, "metric targets"), finite_pairs(predictions, "metric predictions")
    require(targets.shape == predictions.shape, "Metric shape differs")
    sbp, dbp = np.mean(np.abs(targets - predictions), axis=0, dtype=np.float64)
    return np.asarray([sbp, dbp, .6 * sbp + .4 * dbp], np.float64)


def metric_dict(values):
    return {name: float(value) for name, value in zip(METRICS, values)}


def draw_subjects(subjects, draws=10000, seed=20261022):
    subjects = np.asarray(subjects, dtype=str)
    unique, inverse, record_counts = np.unique(subjects, return_inverse=True, return_counts=True)
    require(len(unique) > 1, "Bootstrap requires multiple subjects")
    indices = np.random.default_rng(seed).integers(0, len(unique), size=(draws, len(unique)))
    counts = np.zeros((draws, len(unique)), dtype=np.int64)
    np.add.at(counts, (np.repeat(np.arange(draws), len(unique)), indices.ravel()), 1)
    return {"subjects": unique, "inverse": inverse, "draw_indices": indices,
            "multiplicities": counts, "record_counts": record_counts,
            "sample_record_counts": counts @ record_counts}


def bootstrap_metrics(targets, predictions, plan):
    """Sum each sampled subject's errors and records, preserving multiplicity."""
    targets = finite_pairs(targets, "bootstrap targets")
    predictions = np.asarray(predictions, np.float64)
    require(predictions.ndim == 3 and predictions.shape[1:] == targets.shape and np.isfinite(predictions).all(),
            "Bootstrap row/record/target dimensions differ")
    errors = np.abs(predictions - targets[None, :, :]).transpose(1, 0, 2)
    subject_sums = np.zeros((len(plan["subjects"]), predictions.shape[0], 2), np.float64)
    np.add.at(subject_sums, plan["inverse"], errors)
    totals = plan["multiplicities"] @ subject_sums.reshape(len(plan["subjects"]), -1)
    bp = totals.reshape(len(plan["draw_indices"]), predictions.shape[0], 2) / plan["sample_record_counts"][:, None, None]
    return np.concatenate([bp, (.6 * bp[:, :, 0] + .4 * bp[:, :, 1])[:, :, None]], axis=2)


def interval_dict(samples):
    limits = np.percentile(samples, [2.5, 97.5], axis=0, method="linear")
    return {name: [float(limits[0, index]), float(limits[1, index])] for index, name in enumerate(METRICS)}


def catalog_rows(source_metrics):
    rows = {}
    for number in range(10):
        method = f"C{number:02d}"
        rows["raw_classical_" + method] = {"kind": "raw_classical", "method_id": method, "policy": "reference" if number == 0 else "main",
            "stage": "raw", "exploratory": False, "source_key": method + "_ensemble_{partition}",
            "label": source_metrics["classical"][method]["name"]}
    for policy in ("main", "final"):
        for method, entry in sorted(source_metrics["candidates"].items()):
            if policy == "final" and entry["main_policy"] == "final":
                continue
            rows[f"raw_neural_{method}_{policy}"] = {"kind": "raw_neural_" + policy, "method_id": method,
                "policy": policy, "stage": "raw", "exploratory": False,
                "source_key": method + "__" + policy + "__{partition}", "label": entry["name"],
                "architecture_id": entry["architecture_id"], "condition_id": entry["condition_id"],
                "epochs": entry["epochs"][policy], "main_checkpoint_policy": entry["main_policy"]}
    keys = {"classical": "C09_ensemble_{partition}", "neural": "N08-01__main__{partition}",
            "hybrid": "hybrid__alpha4__{partition}"}
    methods = {"classical": "C09", "neural": "N08-01", "hybrid": "C09+N08-01_alpha0.4"}
    for arm in ARMS:
        for stage in STAGES:
            rows[f"selected_{arm}_{stage}"] = {"kind": "selected_pipeline", "arm": arm, "method_id": methods[arm],
                "policy": "main", "stage": stage, "exploratory": stage.startswith("stretch"),
                "source_key": keys[arm], "label": arm + " / " + stage}
    require(len(rows) == 54, "Expected 39 raw comparison rows and 15 pipeline rows")
    return {"schema_version": 1, "row_order": list(rows), "rows": rows}


def contrast_rows():
    rows = {}
    def add(left, right, category, exploratory=False):
        rows[left + "__minus__" + right] = {"left": left, "right": right, "category": category,
                                             "exploratory": exploratory, "direction": "negative favours left"}
    for stage in STAGES:
        for arm in ("classical", "neural"):
            add("selected_hybrid_" + stage, "selected_" + arm + "_" + stage,
                "hybrid_minus_component", stage.startswith("stretch"))
    for arm in ARMS:
        add("selected_" + arm + "_subject_average", "selected_" + arm + "_raw", "averaging_minus_raw")
        add("selected_" + arm + "_round_corrected", "selected_" + arm + "_subject_average", "correction_minus_averaging")
        for stage in ("stretch_1p3", "stretch_1p7"):
            add("selected_" + arm + "_" + stage, "selected_" + arm + "_round_corrected", "stretch_minus_corrected", True)
    for reference_method in ("C07", "C08"):
        add("raw_classical_C09", "raw_classical_" + reference_method, "classical_feature_comparison")
    require(len(rows) == 24 and sum(not row["exploratory"] for row in rows.values()) == 14, "Contrast inventory differs")
    return rows


def coverage_summary(arrays):
    result = {}
    for part in ("train", "validation"):
        subjects = arrays[part + "_subjects"]
        _, counts = np.unique(subjects, return_counts=True)
        multiplicities, frequency = np.unique(counts, return_counts=True)
        rounds, round_counts = np.unique(arrays[part + "_rounds"], return_counts=True)
        target = arrays[part + "_targets"]
        summaries = {}
        for index, name in enumerate(("SBP", "DBP")):
            values = target[:, index]
            summaries[name] = {"mean": float(values.mean()), "population_std": float(values.std()),
                "minimum": float(values.min()), "q25": float(np.percentile(values, 25, method="linear")),
                "median": float(np.median(values)), "q75": float(np.percentile(values, 75, method="linear")), "maximum": float(values.max())}
        result[part] = {"recordings": len(subjects), "subjects": len(counts),
            "recordings_per_subject_frequency": {str(int(number)): int(count) for number, count in zip(multiplicities, frequency)},
            "recordings_by_round": {str(int(number)): int(count) for number, count in zip(rounds, round_counts)},
            "target_summary_recording_weighted": summaries}
    return {"schema_version": 1, "unit": "mmHg", "partitions": result, "train_validation_subject_overlap": 0}


def load_inputs(config):
    require(config["schema_version"] == 1 and config["study"] == STUDY and config["phase"] == 4
            and config["settings"] == SETTINGS and config["fixed_selection"] == FIXED_SELECTION,
            "Phase4 configuration differs from the frozen settings")
    pins = {name: checked_reference(value) for name, value in config["pins"].items()}
    run = resolve(config["input_run"]).resolve()
    complete = read_json(pins["phase3_complete"])
    receipt = read_json(pins["phase3_verification"])
    require(file_hash(pins["phase3_complete"]) == INPUT_COMPLETE_SHA256
            and complete["status"] == "analysis_complete" and complete["phase"] == 3,
            "Expected the accepted Phase3 complete manifest")
    require(receipt["status"] == "passed" and Path(receipt["run"]).resolve() == run
            and receipt["complete_sha256"] == INPUT_COMPLETE_SHA256, "Phase3 acceptance is not bound to this run")
    for name, checksum in complete["files"].items():
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts
                and file_hash(run / relative) == checksum, "Phase3 artifact changed: " + name)
    require(pins["phase3_predictions"].resolve() == run / "predictions.npz"
            and pins["phase3_selection"].resolve() == run / "selection.json"
            and pins["phase3_metrics"].resolve() == run / "metrics.json", "Input pins refer to different Phase3 runs")
    selection = read_json(pins["phase3_selection"])
    require(all(selection[key] == value for key, value in FIXED_SELECTION.items()), "Frozen raw selection changed")
    with np.load(pins["phase3_predictions"], allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    split = read_json(pins["split"])
    for part, records, subjects in (("train", 2896, 720), ("validation", 724, 180)):
        require(arrays[part + "_ids"].tolist() == split[part + "_ids"]
                and len(arrays[part + "_ids"]) == records and len(set(arrays[part + "_ids"].tolist())) == records
                and sorted(set(arrays[part + "_subjects"].tolist())) == sorted(split[part + "_subjects"])
                and len(set(arrays[part + "_subjects"].tolist())) == subjects, "Frozen population differs: " + part)
        require(finite_pairs(arrays[part + "_targets"], part).shape == (records, 2), "Target population differs")
    require(set(arrays["train_subjects"]).isdisjoint(arrays["validation_subjects"]), "Subject leakage")
    return arrays, read_json(pins["phase3_metrics"]), selection


def analyze(config_path, output):
    config_path, output = Path(config_path).resolve(), Path(output).resolve()
    require(not output.exists(), "Analysis output must be a fresh directory")
    config = read_json(config_path)
    require(not output.is_relative_to(resolve(config["input_run"]).resolve()), "Analysis must not write inside the accepted run")
    arrays, source_metrics, selection = load_inputs(config)
    catalog = catalog_rows(source_metrics)
    calibration = fit_calibration(arrays["train_targets"], arrays["train_subjects"], arrays["train_rounds"], arrays["train_ids"])
    predictions = {part + "_" + name: arrays[part + "_" + name].copy()
                   for part in ("train", "validation") for name in ("ids", "subjects", "rounds", "targets")}
    warnings = []
    for part in ("train", "validation"):
        raw = {"classical": arrays["C09_ensemble_" + part], "neural": arrays["N08-01__main__" + part]}
        raw["hybrid"] = .6 * raw["classical"] + .4 * raw["neural"]
        difference = float(np.max(np.abs(raw["hybrid"] - arrays["hybrid__alpha4__" + part])))
        require(difference <= 1e-9, "Frozen hybrid differs beyond numerical tolerance")
        if difference:
            warnings.append({"kind": "hybrid_arithmetic_difference", "partition": part, "maximum_difference": difference})
        stages = {arm: pipeline_stages(value, arrays[part + "_subjects"], arrays[part + "_rounds"], calibration)
                  for arm, value in raw.items()}
        for row, entry in catalog["rows"].items():
            value = stages[entry["arm"]][entry["stage"]] if entry["kind"] == "selected_pipeline" else arrays[entry["source_key"].format(partition=part)]
            predictions[row + "__" + part] = finite_pairs(value, row).copy()
    row_order = catalog["row_order"]
    point = {part: np.stack([metric_values(arrays[part + "_targets"], predictions[row + "__" + part]) for row in row_order])
             for part in ("train", "validation")}
    plan = draw_subjects(arrays["validation_subjects"], SETTINGS["bootstrap_draws"], SETTINGS["bootstrap_seed"])
    samples = bootstrap_metrics(arrays["validation_targets"], np.stack([predictions[row + "__validation"] for row in row_order]), plan)
    metrics = {"schema_version": 1, "study": STUDY, "phase": 4, "target_order": ["SBP", "DBP"],
               "selection": selection, "interval_scope": SETTINGS["interval_scope"], "rows": {
                   row: {"train": metric_dict(point["train"][index]), "validation": metric_dict(point["validation"][index]),
                         "validation_ci95": interval_dict(samples[:, index])} for index, row in enumerate(row_order)}}
    contrasts = contrast_rows()
    contrast_samples = []
    for entry in contrasts.values():
        left, right = row_order.index(entry["left"]), row_order.index(entry["right"])
        delta = samples[:, left] - samples[:, right]
        entry.update(point=metric_dict(point["validation"][left] - point["validation"][right]), ci95=interval_dict(delta))
        contrast_samples.append(delta)
    output.mkdir(parents=True)
    source_files = {str(path.relative_to(ROOT)): file_hash(path) for path in
                    (Path(__file__), ROOT / "scripts/run_track1_report_analysis.py")}
    runtime = {"schema_version": 1, "study": STUDY, "phase": 4, "created_utc": datetime.now(timezone.utc).isoformat(),
               "config_source": reference(config_path), "pins": config["pins"], "input_run": str(resolve(config["input_run"]).resolve()),
               "settings": SETTINGS, "selection": selection, "source_files": source_files,
               "environment": {"python": platform.python_version(), "numpy": np.__version__},
               "new_model_fits": 0, "model_forward_passes": 0, "calibration_fit_count": 1,
               "calibration_fit_population": "development training only", "selection_changed": False,
               "postprocessing_definitions": config["postprocessing_definitions"],
               "exploratory_stretch_provenance": config["exploratory_stretch_provenance"]}
    write_json(output / "configuration.json", runtime)
    write_json(output / "source_manifest.json", {"schema_version": 1, "study": STUDY, "phase": 4,
               "inputs": {"phase3": {"run": runtime["input_run"], "complete": config["pins"]["phase3_complete"],
                   "verification": config["pins"]["phase3_verification"], "predictions": config["pins"]["phase3_predictions"],
                   "metrics": config["pins"]["phase3_metrics"], "selection": config["pins"]["phase3_selection"],
                   "source_manifest": config["pins"]["phase3_source_manifest"]}},
               "protocol": config["pins"]["protocol"], "inventory": config["pins"]["inventory"],
               "split": config["pins"]["split"], "source_files": source_files})
    write_json(output / "catalog.json", catalog)
    write_json(output / "calibration.json", calibration)
    write_json(output / "coverage.json", coverage_summary(arrays))
    write_json(output / "metrics.json", metrics)
    write_json(output / "contrasts.json", {"schema_version": 1, "contrast_order": list(contrasts),
               "interval_scope": SETTINGS["interval_scope"], "contrasts": contrasts})
    write_json(output / "numerical_warnings.json", warnings)
    np.savez_compressed(output / "predictions.npz", **predictions)
    np.savez_compressed(output / "bootstrap.npz", subjects=plan["subjects"], draw_indices=plan["draw_indices"],
                        record_counts=plan["record_counts"], sample_record_counts=plan["sample_record_counts"],
                        row_order=np.asarray(row_order), metric_order=np.asarray(METRICS), metrics=samples,
                        contrast_order=np.asarray(list(contrasts)), contrast_differences=np.stack(contrast_samples, axis=1))
    for name, value in config["pins"].items():
        checked_reference(value)
    require(file_hash(config_path) == runtime["config_source"]["sha256"], "Configuration changed during analysis")
    require(all(file_hash(ROOT / name) == checksum for name, checksum in source_files.items()), "Analysis source changed during execution")
    complete = {"schema_version": 1, "study": STUDY, "phase": 4, "status": "analysis_complete",
                "new_model_fits": 0, "model_forward_passes": 0, "calibration_fit_count": 1,
                "metric_rows": len(row_order), "contrasts": len(contrasts), "bootstrap_draws": len(samples),
                "files": {str(path.relative_to(output)): file_hash(path) for path in sorted(output.iterdir()) if path.is_file()}}
    write_json(output / "complete.json", complete)
    return {"status": "analysis_complete", "output": str(output), "metric_rows": 54, "contrasts": 24,
            "bootstrap_draws": 10000, "new_model_fits": 0, "model_forward_passes": 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(analyze(args.config, args.output), indent=2))


if __name__ == "__main__":
    main()
