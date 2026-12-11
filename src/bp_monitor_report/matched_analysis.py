"""Postprocess and bootstrap the accepted matched-recipe raw comparison.

All selections are inherited from the new raw comparison. Numerical algorithms
are reused unchanged from the accepted Phase 4 implementation; historical
artifacts and source files are read only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

import numpy as np

from .final_analysis import (ARMS, METRICS, SETTINGS, STAGES, bootstrap_metrics,
                             contrast_rows, coverage_summary, draw_subjects,
                             finite_pairs, fit_calibration, interval_dict,
                             metric_dict, metric_values, pipeline_stages)
from .matched_comparison import (CANDIDATES, STUDY, check_population,
                                 checked_pins, diagnostic_close)
from .neural_comparison import accepted_export, read_arrays, require
from .classical_utils import ROOT, hash_file, read_json, write_json

DEFAULT_CONFIG = ROOT / "configs/methods/report_matched_fusion_final_v1.json"


def selected_predictions(arrays, selection, partition, warnings):
    raw = {"classical": arrays[selection["classical"] + "_ensemble_" + partition],
           "neural": arrays[selection["dnn"] + "__main__" + partition]}
    alpha = selection["alpha"]
    raw["hybrid"] = (1.0 - alpha) * raw["classical"] + alpha * raw["neural"]
    diagnostic_close(raw["hybrid"], arrays[f"hybrid__alpha{selection['alpha_index']}__{partition}"],
                     "fixed hybrid " + partition, warnings)
    return raw


def catalog_rows(source_metrics, selection):
    """Thirty raw comparison rows plus fifteen selected pipeline stages."""
    rows = {}
    require(set(source_metrics["candidates"]) == set(CANDIDATES), "Matched candidate pool differs")
    for number in range(10):
        method = f"C{number:02d}"
        rows["raw_classical_" + method] = {
            "kind": "raw_classical", "method_id": method,
            "policy": "reference" if number == 0 else "main", "stage": "raw", "exploratory": False,
            "source_key": method + "_ensemble_{partition}", "label": source_metrics["classical"][method]["name"]}
    for policy in ("main", "final"):
        for method in CANDIDATES:
            entry = source_metrics["candidates"][method]
            rows[f"raw_neural_{method}_{policy}"] = {
                "kind": "raw_neural_" + policy, "method_id": method, "policy": policy,
                "stage": "raw", "exploratory": False, "source_key": method + "__" + policy + "__{partition}",
                "label": entry["name"], "architecture_id": entry["architecture_id"],
                "condition_id": entry["condition_id"], "epochs": entry["epochs"][policy],
                "main_checkpoint_policy": entry["main_policy"], "comparison_role": entry["comparison_role"]}
    classical, neural, index = selection["classical"], selection["dnn"], selection["alpha_index"]
    require(classical in source_metrics["classical"] and classical != "C00" and neural in CANDIDATES,
            "Selected component is outside the eligible pool")
    require(isinstance(index, int) and 0 <= index <= 10 and selection["alpha"] == index / 10,
            "Selected blend grid differs")
    keys = {"classical": classical + "_ensemble_{partition}", "neural": neural + "__main__{partition}",
            "hybrid": "hybrid__alpha" + str(index) + "__{partition}"}
    methods = {"classical": classical, "neural": neural,
               "hybrid": classical + "+" + neural + "_alpha" + str(selection["alpha"])}
    for arm in ARMS:
        for stage in STAGES:
            rows[f"selected_{arm}_{stage}"] = {
                "kind": "selected_pipeline", "arm": arm, "method_id": methods[arm], "policy": "main",
                "stage": stage, "exploratory": stage.startswith("stretch"), "source_key": keys[arm],
                "label": arm + " / " + stage}
    require(len(rows) == 45, "Expected30 raw rows and15 selected pipeline rows")
    return {"schema_version": 1, "row_order": list(rows), "rows": rows}


def analyze(config_path, output, input_run, input_verification):
    config_path, output, input_run = Path(config_path).resolve(), Path(output).resolve(), Path(input_run).resolve()
    require(not output.exists(), "Use a fresh final analysis output directory")
    require(not output.is_relative_to(input_run) and not input_run.is_relative_to(output),
            "Analysis output overlaps accepted raw run")
    config = read_json(config_path)
    require(config["schema_version"] == 1 and config["study"] == STUDY and config["phase"] == 4
            and config["stage"] == "final_analysis" and config["settings"] == SETTINGS,
            "Matched final analysis settings differ")
    checked_pins(config)
    source = accepted_export(input_run, input_verification)
    arrays = read_arrays(input_run / "predictions.npz")
    source_metrics, selection = read_json(input_run / "metrics.json"), read_json(input_run / "selection.json")
    require(source_metrics["study"] == STUDY, "Expected the matched-recipe raw analysis")
    check_population(arrays, config)
    catalog = catalog_rows(source_metrics, selection)
    calibration = fit_calibration(arrays["train_targets"], arrays["train_subjects"], arrays["train_rounds"], arrays["train_ids"])
    predictions = {part + "_" + suffix: arrays[part + "_" + suffix].copy()
                   for part in ("train", "validation") for suffix in ("ids", "subjects", "rounds", "targets")}
    warnings = []
    for part in ("train", "validation"):
        raw = selected_predictions(arrays, selection, part, warnings)
        stages = {arm: pipeline_stages(value, arrays[part + "_subjects"], arrays[part + "_rounds"], calibration)
                  for arm, value in raw.items()}
        for row, entry in catalog["rows"].items():
            value = (stages[entry["arm"]][entry["stage"]] if entry["kind"] == "selected_pipeline"
                     else arrays[entry["source_key"].format(partition=part)])
            predictions[row + "__" + part] = finite_pairs(value, row).copy()
    row_order = catalog["row_order"]
    point = {part: np.stack([metric_values(arrays[part + "_targets"], predictions[row + "__" + part]) for row in row_order])
             for part in ("train", "validation")}
    plan = draw_subjects(arrays["validation_subjects"], SETTINGS["bootstrap_draws"], SETTINGS["bootstrap_seed"])
    require(len(plan["subjects"]) == SETTINGS["resampled_subjects_per_draw"], "Bootstrap subject population differs")
    samples = bootstrap_metrics(arrays["validation_targets"],
                                np.stack([predictions[row + "__validation"] for row in row_order]), plan)
    result = {"schema_version": 1, "study": STUDY, "phase": 4, "stage": "final_analysis",
              "target_order": ["SBP", "DBP"], "selection": selection, "interval_scope": SETTINGS["interval_scope"],
              "rows": {row: {"train": metric_dict(point["train"][index]),
                             "validation": metric_dict(point["validation"][index]),
                             "validation_ci95": interval_dict(samples[:, index])}
                       for index, row in enumerate(row_order)}}
    contrasts, contrast_samples = contrast_rows(), []
    for entry in contrasts.values():
        left, right = row_order.index(entry["left"]), row_order.index(entry["right"])
        difference = samples[:, left] - samples[:, right]
        entry.update(point=metric_dict(point["validation"][left] - point["validation"][right]),
                     ci95=interval_dict(difference))
        contrast_samples.append(difference)
    paths = (Path(__file__), Path(__file__).with_name("final_analysis.py"),
             Path(__file__).with_name("matched_comparison.py"), Path(__file__).with_name("neural_comparison.py"),
             Path(__file__).with_name("classical_utils.py"), ROOT / "scripts/run_track1_matched_analysis.py")
    source_files = {str(path.relative_to(ROOT)): hash_file(path) for path in paths}
    runtime = {"schema_version": 1, "study": STUDY, "phase": 4, "stage": "final_analysis",
               "created_utc": datetime.now(timezone.utc).isoformat(),
               "config_source": {"path": str(config_path), "sha256": hash_file(config_path)},
               "pins": config["pins"], "input_run": str(input_run), "settings": SETTINGS,
               "selection": selection, "source_files": source_files,
               "environment": {"python": platform.python_version(), "numpy": np.__version__},
               "new_model_fits": 0, "model_forward_passes": 0, "calibration_fit_count": 1,
               "calibration_fit_population": "development training only", "selection_changed": False,
               "selection_scope": "Components and alpha reselected in accepted matched raw comparison; fixed throughout this analysis.",
               "postprocessing_definitions": config["postprocessing_definitions"],
               "exploratory_stretch_provenance": config["exploratory_stretch_provenance"]}
    output.mkdir(parents=True)
    write_json(output / "configuration.json", runtime)
    write_json(output / "source_manifest.json", {"schema_version": 1, "study": STUDY, "phase": 4,
               "stage": "final_analysis", "inputs": {"raw": source}, "pins": config["pins"], "source_files": source_files})
    write_json(output / "catalog.json", catalog)
    write_json(output / "calibration.json", calibration)
    write_json(output / "coverage.json", coverage_summary(arrays))
    write_json(output / "metrics.json", result)
    write_json(output / "contrasts.json", {"schema_version": 1, "contrast_order": list(contrasts),
               "interval_scope": SETTINGS["interval_scope"], "contrasts": contrasts})
    write_json(output / "numerical_warnings.json", warnings)
    np.savez_compressed(output / "predictions.npz", **predictions)
    np.savez_compressed(output / "bootstrap.npz", subjects=plan["subjects"], draw_indices=plan["draw_indices"],
                        record_counts=plan["record_counts"], sample_record_counts=plan["sample_record_counts"],
                        row_order=np.asarray(row_order), metric_order=np.asarray(METRICS), metrics=samples,
                        contrast_order=np.asarray(list(contrasts)), contrast_differences=np.stack(contrast_samples, axis=1))
    checked_pins(config)
    require(accepted_export(input_run, input_verification) == source, "Accepted raw source changed during analysis")
    require(hash_file(config_path) == runtime["config_source"]["sha256"], "Configuration changed during analysis")
    require(all(hash_file(ROOT / path) == checksum for path, checksum in source_files.items()),
            "Analysis implementation changed during execution")
    complete = {"schema_version": 1, "study": STUDY, "phase": 4, "stage": "final_analysis",
                "status": "analysis_complete", "new_model_fits": 0, "model_forward_passes": 0,
                "calibration_fit_count": 1, "metric_rows": len(row_order), "contrasts": len(contrasts),
                "bootstrap_draws": len(samples), "files": {
                    str(path.relative_to(output)): hash_file(path) for path in sorted(output.iterdir()) if path.is_file()}}
    write_json(output / "complete.json", complete)
    return {"status": "analysis_complete", "output": str(output), "metric_rows": len(row_order),
            "contrasts": len(contrasts), "bootstrap_draws": len(samples), "new_model_fits": 0,
            "model_forward_passes": 0, "selection": selection, "warnings": len(warnings)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--input-verification", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(analyze(args.config, args.output, args.input, args.input_verification), indent=2))


if __name__ == "__main__":
    main()
