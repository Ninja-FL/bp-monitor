"""Render aggregate Phase 2 results without fitting, inference or model selection."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
from urllib.parse import quote


STUDY = "report_classical_v1"
METHODS = tuple(f"C{index:02d}" for index in range(10))
PARTITIONS = ("train", "validation")
METRICS = ("SBP_MAE", "DBP_MAE", "weighted_MAE")
SEEDS = ("0", "1", "2")
FEATURE_COUNTS = (0, 9, 153, 125, 37, 17, 153, 161, 171, 175)
EXPECTED_COUNTS = {
    "new_models": 142,
    "reused_models": 2,
    "new_bp_models": 64,
    "new_age_models": 78,
    "primary_configuration_seed_jobs": 27,
    "new_primary_jobs": 26,
    "reused_primary_jobs": 1,
}
OPTIONAL_COUNTS = {
    "total_model_records": 144,
    "final_bp_models": 54,
    "sbp_oof_models": 12,
    "standard_bp_models": 48,
    "age_oof_models": 65,
    "age_full_models": 13,
}
METRIC_DESCRIPTION = "raw recording-weighted 0.6SBP+0.4DBP MAE"


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def _fit_counts(value: object) -> None:
    if (not isinstance(value, dict) or not set(EXPECTED_COUNTS).issubset(value)
            or any(type(number) is not int or number < 0 for number in value.values())):
        raise ValueError("Fit counts must contain the complete nonnegative integer inventory")
    for key, expected in {**EXPECTED_COUNTS, **OPTIONAL_COUNTS}.items():
        if key in value and value[key] != expected:
            raise ValueError(f"Fit count differs from the Phase 2 protocol: {key}")


def _metric(value: object, context: str) -> None:
    if not isinstance(value, dict) or set(value) != set(METRICS):
        raise ValueError(f"Metric fields differ: {context}")
    if any(type(value[key]) not in (int, float) or not math.isfinite(value[key])
           or value[key] < 0 for key in METRICS):
        raise ValueError(f"Invalid MAE: {context}")
    weighted = 0.6 * value["SBP_MAE"] + 0.4 * value["DBP_MAE"]
    if not math.isclose(value["weighted_MAE"], weighted, abs_tol=1e-10, rel_tol=0):
        raise ValueError(f"Weighted MAE arithmetic differs: {context}")


def _partition_metrics(value: object, context: str) -> None:
    if not isinstance(value, dict) or set(value) != set(PARTITIONS):
        raise ValueError(f"Expected both training and validation: {context}")
    for partition in PARTITIONS:
        _metric(value[partition], f"{context}/{partition}")


def validate_metrics(metrics: dict) -> None:
    """Validate aggregate schema, cohort recipe and metric math; never select a model."""
    if (metrics.get("schema_version") != 1 or metrics.get("study") != STUDY
            or metrics.get("metric") != METRIC_DESCRIPTION
            or metrics.get("target_order") != ["SBP", "DBP"]
            or metrics.get("selection_performed") is not False):
        raise ValueError("Unexpected Phase 2 report schema or selection state")
    methods = metrics.get("methods")
    if not isinstance(methods, dict) or set(methods) != set(METHODS):
        raise ValueError("Expected all ten configurations C00 through C09")
    _fit_counts(metrics.get("fit_counts"))
    for index, method_id in enumerate(METHODS):
        method = methods[method_id]
        if not isinstance(method, dict):
            raise ValueError(f"Invalid method: {method_id}")
        name = method.get("name")
        if (not isinstance(name, str) or not name.strip()
                or any(ord(character) < 32 for character in name)):
            raise ValueError(f"Invalid display name: {method_id}")
        for target in ("sbp", "dbp"):
            expected = FEATURE_COUNTS[index] + int(method_id == "C09" and target == "dbp")
            feature_count = method.get(f"features_{target}")
            if type(feature_count) is not int or feature_count != expected:
                raise ValueError(f"Feature count differs: {method_id}/{target}")
        per_seed = method.get("per_seed")
        if (not isinstance(per_seed, dict)
                or set(per_seed) != (set() if method_id == "C00" else set(SEEDS))):
            raise ValueError(f"Seed inventory differs: {method_id}")
        for seed in SEEDS if method_id != "C00" else ():
            _partition_metrics(per_seed[seed], f"{method_id}/seed{seed}")
        _partition_metrics(method.get("ensemble"), f"{method_id}/ensemble")


def metric_rows(metrics: dict) -> list[dict]:
    """Canonical configuration order, with the median control represented only once."""
    rows = []
    for method_id in METHODS:
        method = metrics["methods"][method_id]
        entries = [("seed", seed, method["per_seed"][seed]) for seed in SEEDS
                   if method_id != "C00"]
        entries.append(("reference" if method_id == "C00" else "ensemble", "", method["ensemble"]))
        for aggregation, seed, values in entries:
            for partition in PARTITIONS:
                rows.append({"method": method_id, "name": method["name"],
                             "features_sbp": method["features_sbp"],
                             "features_dbp": method["features_dbp"],
                             "partition": partition, "aggregation": aggregation, "seed": seed,
                             **values[partition]})
    return rows


def seed_spread_rows(metrics: dict) -> list[dict]:
    """Descriptive population spread of three seed MAEs, distinct from ensemble MAE."""
    rows = []
    for method_id in METHODS[1:]:
        per_seed = metrics["methods"][method_id]["per_seed"]
        for partition in PARTITIONS:
            for metric in METRICS:
                values = [float(per_seed[seed][partition][metric]) for seed in SEEDS]
                mean = math.fsum(values) / len(values)
                rows.append({"method": method_id, "partition": partition, "metric": metric,
                             "seed_count": len(values), "seed_mae_mean": mean,
                             "seed_mae_std_population": math.sqrt(math.fsum(
                                 (value - mean) ** 2 for value in values) / len(values)),
                             "seed_mae_min": min(values), "seed_mae_max": max(values)})
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _link(path: Path, output: Path) -> str:
    return quote(os.path.relpath(path, output), safe="/.-_")


def _name(value: str) -> str:
    return value.replace("\\", "\\\\").replace("|", "\\|")


def _markdown(metrics: dict, run: Path, verification: Path, output: Path) -> str:
    lines = ["# Classical methods: Phase 2 raw development results", "",
             "All nine LightGBM configurations and the median reference are reported in their "
             "declared C00–C09 order. **No model selection has been performed.** Classical/DNN "
             "component selection and blending belong to Phase 3.", "",
             "The frozen development split contains **720 training subjects / 2,896 recordings** "
             "and **180 validation subjects / 724 recordings**. Every result is raw and "
             "recording-weighted, in mmHg: `WMAE = 0.6 × SBP MAE + 0.4 × DBP MAE`. "
             "No subject averaging, round correction, high-BP stretching or test evaluation "
             "is included.", "",
             "## Ensemble and reference results", "",
             "C01–C09 average unrounded predictions from seeds **0, 1 and 2** in float64 "
             "before calculating error. C00 is one deterministic training-median reference; "
             "it has no seed ensemble and is excluded from later classical-component selection. "
             "Only displayed numbers are rounded to four decimal places.", "",
             "| Method | Inputs | SBP / DBP features | Train SBP MAE | Train DBP MAE | Train WMAE | "
             "Validation SBP MAE | Validation DBP MAE | Validation WMAE |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method_id in METHODS:
        method = metrics["methods"][method_id]
        values = [method["ensemble"][partition][metric] for partition in PARTITIONS for metric in METRICS]
        lines.append(f"| {method_id} | {_name(method['name'])} | "
                     f"{method['features_sbp']} / {method['features_dbp']} | "
                     + " | ".join(f"{value:.4f}" for value in values) + " |")
    lines += ["", "## Per-seed results", "",
              "These rows describe optimization variability on the same subjects. The three "
              "seeds are not independent validation cohorts. Their MAE mean and spread are "
              "descriptive statistics, not the prediction-ensemble MAE or confidence intervals.", "",
              "| Method | Seed | Train SBP MAE | Train DBP MAE | Train WMAE | "
              "Validation SBP MAE | Validation DBP MAE | Validation WMAE |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method_id in METHODS[1:]:
        for seed in SEEDS:
            values = metrics["methods"][method_id]["per_seed"][seed]
            lines.append(f"| {method_id} | {seed} | " + " | ".join(
                f"{values[partition][metric]:.4f}" for partition in PARTITIONS for metric in METRICS) + " |")
    lines += ["", "## Execution and interpretation", "",
              "The model inventory contains **142 new LightGBM fits**: **64 BP regressors** "
              "and **78 auxiliary age regressors**. The accepted C07 seed-0 SBP/DBP pair supplies "
              "**two reused models**. Across 27 configuration-seed jobs, 26 are new and one "
              "is reused. C00 medians require no booster fit. The nested models are included "
              "in these counts.", "",
              "BP regressors use 500 boosting iterations and auxiliary age regressors use "
              "400, without validation early stopping. C09's learned age features are fitted "
              "only on the applicable training subjects, including nested subject folds for "
              "SBP-to-DBP chaining. Its DBP regressor receives predicted SBP as its 176th input. "
              "This is the adapted training-only method, not the archived transductive model "
              "whose age stage included validation and test subjects.", "",
              "Training errors use the fitted inference pipeline. For C09 this means the "
              "full-training age predictor and final SBP-to-DBP chain; construction-time "
              "out-of-fold age/SBP values are not substituted for training inference.", "",
              "Metadata includes age, sex, height, weight, BMI, medication history/today/type "
              "and recording round. C02 also retains recording round. Original shared feature "
              "values are preserved; C08/C09 add the ten ECG-shape features by verified recording ID.", "",
              "Validation results are development evidence from a repeatedly examined cohort. "
              "They are not independent test estimates, clinical validation or proof that a "
              "particular feature causes an improvement. Cross-family model selection, paired "
              "uncertainty analysis and postprocessing remain later phases.", "",
              "## Verified artifacts", "",
              f"- [Completed run]({_link(run / 'complete.json', output)})",
              f"- [Independent verification]({_link(verification, output)})",
              f"- [Source metrics]({_link(run / 'metrics.json', output)})",
              "- [Aggregate report summary](summary.json)",
              "- [Unrounded per-seed and ensemble table](raw_metrics.csv)",
              "- [Descriptive per-seed MAE spread](seed_spread.csv)",
              "- [Report manifest](manifest.json)", ""]
    return "\n".join(lines)


def report(run_dir: str | Path, verification_path: str | Path,
           output_dir: str | Path) -> dict:
    """Render only complete, independently verified results into a new directory."""
    run, verification, output = (Path(value).resolve()
                                 for value in (run_dir, verification_path, output_dir))
    if (output.exists() or output.is_relative_to(run) or run.is_relative_to(output)
            or verification.is_relative_to(output)):
        raise ValueError("Report output must be new and separate from immutable inputs")
    complete_path, metrics_path = run / "complete.json", run / "metrics.json"
    complete, receipt, metrics = (_read_json(value)
                                  for value in (complete_path, verification, metrics_path))
    complete_hash = _hash_file(complete_path)
    if (complete.get("schema_version") != 1 or complete.get("study") != STUDY
            or complete.get("status") != "training_complete"):
        raise ValueError("A complete Phase 2 training run is required")
    if (receipt.get("status") != "passed" or receipt.get("run") != str(run)
            or receipt.get("complete_sha256") != complete_hash):
        raise ValueError("Independent verification does not bind this exact completed run")
    if complete.get("files", {}).get("metrics.json") != _hash_file(metrics_path):
        raise ValueError("Completed-run metrics checksum differs")
    validate_metrics(metrics)
    if (complete.get("fit_counts") != metrics["fit_counts"]
            or receipt.get("fit_counts") != metrics["fit_counts"]):
        raise ValueError("Fit inventories differ between metrics, completion and verification")
    rows, spreads = metric_rows(metrics), seed_spread_rows(metrics)
    source_artifacts = {name: {"path": str(value), "sha256": _hash_file(value)}
                        for name, value in (("complete", complete_path), ("verification", verification),
                                            ("metrics", metrics_path))}
    summary = {"schema_version": 1, "study": STUDY, "phase": 2,
               "scope": "raw development results; no model selection or postprocessing",
               "target_order": ["SBP", "DBP"], "metric": metrics["metric"],
               "cohorts": {"train": {"subjects": 720, "recordings": 2896},
                           "validation": {"subjects": 180, "recordings": 724}},
               "methods": metrics["methods"], "fit_counts": metrics["fit_counts"],
               "selection_performed": False, "postprocessing_performed": False,
               "test_performance_available": False, "source_artifacts": source_artifacts,
               "seed_spread": spreads}
    markdown = _markdown(metrics, run, verification, output)
    output.mkdir(parents=True, exist_ok=False)
    _write_csv(output / "raw_metrics.csv", rows)
    _write_csv(output / "seed_spread.csv", spreads)
    _write_json(output / "summary.json", summary)
    (output / "README.md").write_text(markdown, encoding="utf-8")
    manifest = {"schema_version": 1, "study": STUDY, "status": "complete",
                "source_artifacts": source_artifacts,
                "renderer": {"path": str(Path(__file__).resolve()),
                             "sha256": _hash_file(Path(__file__).resolve())},
                "metric_rows": len(rows), "seed_spread_rows": len(spreads),
                "selection_performed": False, "postprocessing_performed": False,
                "files": {name: _hash_file(output / name) for name in
                          ("README.md", "summary.json", "raw_metrics.csv", "seed_spread.csv")}}
    _write_json(output / "manifest.json", manifest)
    return {"output": str(output), "manifest": str(output / "manifest.json"),
            "metric_rows": len(rows), "seed_spread_rows": len(spreads)}
