#!/usr/bin/env python3
"""Export training-only, record-independent BP predictions and report results.

Reuse the complete three-seed development-trained C09 and mean-beat FusionNet
pipelines. No fitting, checkpoint selection, blend search or Kaggle upload.
The fixed 50/50 blend and optional stretches act on each record independently.
Historical subject-averaged submissions and their analysis remain unchanged.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))
from bp_monitor_report.final_analysis import (
    bootstrap_metrics, draw_subjects, interval_dict, metric_dict, metric_values,
)

COLUMNS = ["ID", "Predicted_SBP", "Predicted_DBP"]
ROWS = (
    ("lightgbm", "LightGBM (core + ECG shape + aux.)",
     "01_lightgbm_core_ecg_shape_aux_per_record.csv"),
    ("fusionnet", "FusionNet (mean beat embeddings)",
     "02_fusionnet_mean_beat_embeddings_per_record.csv"),
    ("hybrid", "Hybrid (50% LightGBM + 50% FusionNet)",
     "03_hybrid_50pct_lightgbm_50pct_mean_beats_per_record.csv"),
    ("hybrid_stretch_1p3", "Hybrid + stretch k=1.3",
     "04_hybrid_50pct_lightgbm_50pct_mean_beats_per_record_stretch_1p3.csv"),
    ("hybrid_stretch_1p7", "Hybrid + stretch k=1.7",
     "05_hybrid_50pct_lightgbm_50pct_mean_beats_per_record_stretch_1p7.csv"),
)
BASELINE = "cnn_bilstm"
BOOTSTRAP_SEED = 20261022
BOOTSTRAP_DRAWS = 10000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_npz(path):
    with np.load(path, allow_pickle=False) as values:
        return {key: values[key].copy() for key in values.files}


def reorder(ids, desired):
    ids, desired = np.asarray(ids, str), np.asarray(desired, str)
    require(len(set(ids)) == len(ids) and len(set(desired)) == len(desired), "Duplicate recording ID")
    require(set(ids) == set(desired), "Recording populations differ")
    positions = {value: index for index, value in enumerate(ids)}
    return np.asarray([positions[value] for value in desired])


def predict_rows(classical, neural, centre):
    """Pointwise transformation: no subject IDs, rounds or cohort statistics."""
    classical, neural = np.asarray(classical, np.float64), np.asarray(neural, np.float64)
    centre = np.asarray(centre, np.float64)
    require(classical.shape == neural.shape and classical.ndim == 2 and classical.shape[1] == 2,
            "Expected aligned (record, SBP/DBP) predictions")
    require(centre.shape == (2,) and np.isfinite(centre).all(), "Invalid fixed training medians")
    require(np.isfinite(classical).all() and np.isfinite(neural).all(), "Nonfinite predictions")
    blend = 0.5 * classical + 0.5 * neural
    return {
        "lightgbm": classical.copy(), "fusionnet": neural.copy(), "hybrid": blend,
        "hybrid_stretch_1p3": blend + 0.3 * np.maximum(blend - centre, 0.0),
        "hybrid_stretch_1p7": blend + 0.7 * np.maximum(blend - centre, 0.0),
    }


def independence_check(classical, neural, centre):
    expected = predict_rows(classical, neural, centre)
    variants = {
        "reversed_batch": {key: value[::-1] for key, value in
                           predict_rows(classical[::-1], neural[::-1], centre).items()},
        "singleton_batches": {key: np.concatenate([
            predict_rows(classical[i:i + 1], neural[i:i + 1], centre)[key]
            for i in range(len(classical))]) for key in expected},
    }
    differences = {name: max(float(np.max(np.abs(values[key] - expected[key])))
                             for key in expected) for name, values in variants.items()}
    # Alter every other recipient prediction; the first record must not change.
    c, n = classical.copy(), neural.copy()
    c[1:] += 50.0
    n[1:] -= 25.0
    changed = predict_rows(c, n, centre)
    differences["other_records_changed"] = max(float(np.max(np.abs(changed[key][0] - expected[key][0])))
                                                for key in expected)
    require(all(value <= 1e-12 for value in differences.values()), "Cross-record dependency detected")
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component-dir", type=Path, default=ROOT / "results/track1/table3_submissions/20261030")
    parser.add_argument("--validation-reference", type=Path,
                        default=ROOT / "results/track1/report_comparison_v1/20261023_final/predictions.npz")
    parser.add_argument("--sample-submission", type=Path,
                        default=ROOT / "data/bhi-2026-data-challenge-competition-track1/Sample_Submission.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "submissions/record_independent_20261031")
    parser.add_argument("--result-dir", type=Path, default=ROOT / "results/track1/record_independent_20261031")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports/track1/record_independent_20261031")
    args = parser.parse_args()

    source = load_npz(args.validation_reference)
    components = {arm: load_npz(args.component_dir / f"{arm}_raw.npz") for arm in ("classical", "neural")}
    provenance = {arm: json.loads((args.component_dir / f"{arm}_provenance.json").read_text())
                  for arm in components}
    with args.sample_submission.open(newline="", encoding="utf-8-sig") as handle:
        sample = list(csv.reader(handle))
    require(sample[0] == COLUMNS, "Sample submission columns differ")
    test_ids = np.asarray([row[0] for row in sample[1:]], str)
    require(len(test_ids) == 401, "Unexpected test population")
    for arm, component in components.items():
        require(component["target_order"].tolist() == ["SBP", "DBP"] and
                component["seeds"].tolist() == [0, 1, 2], "Component schema differs: " + arm)
        require(component["per_seed"].shape == (3, len(test_ids), 2), "Seed prediction dimensions differ")
        require(np.allclose(component["predictions"], component["per_seed"].mean(axis=0, dtype=np.float64), rtol=0, atol=1e-10),
                "Component is not the saved seed mean: " + arm)
        order = reorder(component["ids"], test_ids)
        for key in ("ids", "subjects", "rounds", "predictions"):
            component[key] = component[key][order]
    require(np.array_equal(components["classical"]["subjects"], components["neural"]["subjects"]),
            "Test subjects differ across components")
    train_subjects = set(source["train_subjects"].astype(str))
    validation_subjects = set(source["validation_subjects"].astype(str))
    test_subjects = set(components["classical"]["subjects"].astype(str))
    require((len(train_subjects), len(validation_subjects), len(test_subjects)) == (720, 180, 100),
            "Unexpected subject counts")
    require(not (train_subjects & validation_subjects or train_subjects & test_subjects or
                 validation_subjects & test_subjects), "Fitting/evaluation subjects overlap")
    require(len(source["train_ids"]) == 2896 and len(source["validation_ids"]) == 724,
            "Unexpected development recording counts")
    require(provenance["classical"]["method_id"] == "C09" and
            all(model["fit_subjects"] == 720 for model in provenance["classical"]["models"].values()),
            "Classical estimator was not trained only on development training")
    require(provenance["neural"]["training_subjects"] == 720 and
            provenance["neural"]["training_rows"] == 2896, "Neural training population differs")

    # Full validation comes from the report archive, never the 32-row neural replay subset.
    vclassical = source["selected_classical_raw__validation"]
    vneural = source["selected_neural_raw__validation"]
    vc_order = reorder(components["classical"]["validation_ids"], source["validation_ids"])
    classical_replay = float(np.max(np.abs(components["classical"]["validation_predictions"][vc_order] - vclassical)))
    require(classical_replay <= 1e-10, "Classical validation source differs")
    validation_lookup = {str(value): i for i, value in enumerate(source["validation_ids"])}
    nn_rows = [validation_lookup[str(value)] for value in components["neural"]["validation_ids"]]
    neural_replay = float(np.max(np.abs(components["neural"]["validation_per_seed"].mean(axis=0, dtype=np.float64) - vneural[nn_rows])))
    require(neural_replay <= provenance["neural"]["validation_replay_tolerance_mmhg"],
            "Neural replay exceeds the previously accepted numerical tolerance")

    centre = np.median(source["train_targets"], axis=0)
    require(np.array_equal(centre, [115.0, 75.0]), "Training stretch medians differ")
    train = predict_rows(source["selected_classical_raw__train"], source["selected_neural_raw__train"], centre)
    validation = predict_rows(vclassical, vneural, centre)
    test = predict_rows(components["classical"]["predictions"], components["neural"]["predictions"], centre)
    train[BASELINE] = source["raw_neural_N01-01_main__train"]
    validation[BASELINE] = source["raw_neural_N01-01_main__validation"]
    order = [BASELINE] + [row[0] for row in ROWS]
    labels = {BASELINE: "CNN–BiLSTM (supplied baseline reproduction)", **{row[0]: row[1] for row in ROWS}}
    plan = draw_subjects(source["validation_subjects"], draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED)
    bootstrap = bootstrap_metrics(source["validation_targets"], np.stack([validation[key] for key in order]), plan)
    rows = {}
    for index, key in enumerate(order):
        rows[key] = {
            "label": labels[key], "validation": metric_dict(metric_values(source["validation_targets"], validation[key])),
            "validation_ci95": interval_dict(bootstrap[:, index]),
            "train": metric_dict(metric_values(source["train_targets"], train[key])),
            "test_metrics": None,
        }
    comparisons = (
        ("fusionnet", "lightgbm"), ("fusionnet", BASELINE),
        ("hybrid", "lightgbm"), ("hybrid", "fusionnet"), ("hybrid", BASELINE),
        ("hybrid_stretch_1p3", "hybrid"), ("hybrid_stretch_1p7", "hybrid"),
        ("hybrid_stretch_1p7", "hybrid_stretch_1p3"),
    )
    contrasts = {}
    for candidate, reference_key in comparisons:
        delta = np.asarray(list(rows[candidate]["validation"].values())) - np.asarray(list(rows[reference_key]["validation"].values()))
        contrasts[candidate + "_minus_" + reference_key] = {
            "candidate": candidate, "reference": reference_key, "difference": metric_dict(delta),
            "ci95": interval_dict(bootstrap[:, order.index(candidate)] - bootstrap[:, order.index(reference_key)]),
            "direction": "negative favours candidate",
        }
    for path in (args.output_dir, args.result_dir, args.report_dir):
        path.mkdir(parents=True, exist_ok=True)
    exports = []
    for key, label, filename in ROWS:
        path = args.output_dir / filename
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(COLUMNS)
            writer.writerows((record_id, f"{values[0]:.6f}", f"{values[1]:.6f}")
                             for record_id, values in zip(test_ids, test[key]))
        with path.open(newline="") as handle:
            reread = list(csv.reader(handle))
        require(reread[0] == COLUMNS and [row[0] for row in reread[1:]] == test_ids.tolist(), "CSV identity changed")
        restored = np.asarray([row[1:] for row in reread[1:]], np.float64)
        require(np.isfinite(restored).all() and np.allclose(restored, test[key], rtol=0, atol=5.1e-7), "CSV rounding differs")
        exports.append({"method": key, "label": label, "filename": filename, **reference(path)})
    prediction_path = args.result_dir / "predictions.npz"
    np.savez_compressed(prediction_path,
        train_ids=source["train_ids"], train_subjects=source["train_subjects"], train_targets=source["train_targets"],
        validation_ids=source["validation_ids"], validation_subjects=source["validation_subjects"],
        validation_targets=source["validation_targets"], test_ids=test_ids,
        test_subjects=components["classical"]["subjects"],
        **{f"{key}__{part}": value for part, data in (("train", train), ("validation", validation), ("test", test))
           for key, value in data.items()})
    np.savez_compressed(args.result_dir / "bootstrap.npz", row_order=np.asarray(order),
                        metrics=bootstrap, subject_draw_indices=plan["draw_indices"], subjects=plan["subjects"])
    metrics = {
        "scope": "Development-trained models; each recording processed independently",
        "row_order": order, "rows": rows, "paired_contrasts": contrasts,
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "unit": "subject",
                      "recording_weighted": True, "interval": "percentile 95%",
                      "interpretation": "Conditional on fitted models and prior selection; pointwise, not multiplicity adjusted"},
        "baseline_test_reference": {"score": 0.08119, "approximate_WMAE": 1 / 0.08119 - 1,
                                    "source": "User-reported organisers baseline; not an output of this export"},
    }
    write_json(args.result_dir / "metrics.json", metrics)
    checks = {
        "validation_classical_replay_max_abs_mmhg": classical_replay,
        "validation_neural_32row_ensemble_replay_max_abs_mmhg": neural_replay,
        "previously_accepted_neural_replay_tolerance_mmhg": provenance["neural"]["validation_replay_tolerance_mmhg"],
        "validation_pointwise_invariance": independence_check(vclassical, vneural, centre),
        "test_pointwise_invariance": independence_check(components["classical"]["predictions"], components["neural"]["predictions"], centre),
        "csv_rows": 401, "csv_ids_equal_official_sample": True, "csv_finite": True,
        "train_validation_test_subjects_disjoint": True,
    }
    write_json(args.result_dir / "checks.json", checks)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "schema_version": 1,
        "purpose": "Replacement for historical submissions with evaluation-fitted age helpers and cross-record postprocessing",
        "training_subjects": 720, "training_records": 2896, "validation_subjects": 180, "validation_records": 724,
        "test_subjects": 100, "test_records": 401, "new_training": False, "refit_on_900": False,
        "seeds_per_component": [0, 1, 2], "neural_checkpoint_epochs": provenance["neural"]["epochs"],
        "age_model_policy": "Training-only subject-OOF construction; frozen 720-subject age estimator at inference",
        "blend": {"lightgbm": 0.5, "fusionnet": 0.5, "selection": "Fixed user-requested equal weight; not re-optimized"},
        "postprocessing": {"subject_averaging": False, "round_correction": False,
                           "recipient_cohort_statistics": False, "stretch_factors": [1.3, 1.7],
                           "target_medians": centre.tolist(), "median_fit_population": "720 development-training subjects",
                           "formula": "raw_blend + (k - 1) * max(raw_blend - training_median, 0), independently for SBP and DBP"},
        "test_metrics_available": False, "uploaded_to_kaggle": False,
        "inputs": {"validation_reference": reference(args.validation_reference), "sample_submission": reference(args.sample_submission),
                   **{arm + "_predictions": reference(args.component_dir / f"{arm}_raw.npz") for arm in components},
                   **{arm + "_provenance": reference(args.component_dir / f"{arm}_provenance.json") for arm in components}},
        "implementation": reference(__file__), "shared_metrics_implementation": reference(ROOT / "src/bp_monitor_report/final_analysis.py"),
        "unrounded_predictions": reference(prediction_path), "submissions": exports,
        "note": "Historical Kaggle scores and app resource measurements must not be assigned to these revised pipelines.",
    }
    write_json(args.output_dir / "manifest.json", manifest)
    write_json(args.result_dir / "manifest.json", manifest)
    readme = [
        "BHI 2026 TRACK 1: TRAINING-ONLY, RECORD-INDEPENDENT SUBMISSIONS", "",
        "Five revised CSVs. Same frozen three-seed models trained on 720 subjects; no full-900 refit.",
        "LightGBM uses the complete training-only C09 pipeline, including its age estimator and SBP/DBP regressors.",
        "FusionNet uses mean beat embeddings. Hybrid weight is fixed at 50% for each component.",
        "No subject averaging or recording-round correction. Every result uses only its own record inputs.",
        "Stretch is applied directly to the raw hybrid using training medians SBP=115, DBP=75 mmHg.",
        "401 test rows; official IDs/order/columns; six decimal places.",
        "These files have NOT been uploaded. Previous Kaggle scores do NOT apply.", "",
    ] + [f"{filename}: {label}" for _, label, filename in ROWS]
    readme += ["", "Validation results and update instructions are separate from this submission archive.",
               "Do not confuse this archive with the earlier full-data-fit or round-corrected submissions.",
               "Recreate: python scripts/export_track1_record_independent_submissions.py", ""]
    (args.output_dir / "README.txt").write_text("\n".join(readme))
    zip_path = args.output_dir.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for filename in [row[2] for row in ROWS] + ["README.txt", "manifest.json"]:
            bundle.write(args.output_dir / filename, arcname=filename)

    table = ["# Updated validation performance", "", "All errors are mmHg. Three-seed component ensembles; fixed equal-weight hybrid.",
             "", "| Method | SBP MAE | DBP MAE | WMAE | 95% CI |", "|---|---:|---:|---:|---|"]
    for key in order:
        values, interval = rows[key]["validation"], rows[key]["validation_ci95"]["weighted_MAE"]
        table.append(f"| {labels[key]} | {values['SBP_MAE']:.3f} | {values['DBP_MAE']:.3f} | {values['weighted_MAE']:.3f} | [{interval[0]:.3f}, {interval[1]:.3f}] |")
    table += ["", "No new test scores are available. The organisers' separately reported baseline score is unchanged.",
              "", "## Paired validation differences", "", "Negative values favour the first method. Same 10,000 subject-bootstrap samples.",
              "", "| Comparison | Delta WMAE | 95% CI |", "|---|---:|---|"]
    for contrast in contrasts.values():
        interval = contrast["ci95"]["weighted_MAE"]
        table.append(f"| {labels[contrast['candidate']]} minus {labels[contrast['reference']]} | {contrast['difference']['weighted_MAE']:+.3f} | [{interval[0]:+.3f}, {interval[1]:+.3f}] |")
    table += ["", "Intervals are conditional development-cohort intervals; model selection and repeated examination of validation data are not accounted for.", ""]
    (args.report_dir / "validation_results.md").write_text("\n".join(table))
    tex = [r"\begin{table*}[t]", r"\centering", r"\caption{Validation performance of independently processed recordings (mmHg).}",
           r"\label{tab:hybrid_postprocessing}", r"\small", r"\setlength{\tabcolsep}{4pt}",
           r"\begin{tabularx}{\textwidth}{@{}Xcccc@{}}", r"\toprule",
           r"Model & SBP MAE & DBP MAE & WMAE [95\% CI] & Public-test WMAE \\", r"\midrule"]
    latex_names = {BASELINE: r"CNN--BiLSTM (supplied baseline)", "lightgbm": "LightGBM (core + ECG shape + aux.)",
                   "fusionnet": "FusionNet (mean beat embeddings)", "hybrid": "Hybrid (50/50)",
                   "hybrid_stretch_1p3": r"Hybrid + stretch $k=1.3$", "hybrid_stretch_1p7": r"Hybrid + stretch $k=1.7$"}
    best = min(order, key=lambda key: rows[key]["validation"]["weighted_MAE"])
    for key in order:
        values, interval = rows[key]["validation"], rows[key]["validation_ci95"]["weighted_MAE"]
        score = f"{values['weighted_MAE']:.3f}"
        if key == best:
            score = r"\textbf{" + score + "}"
        public = "11.317" if key == BASELINE else "---"
        tex.append(f"{latex_names[key]} & {values['SBP_MAE']:.3f} & {values['DBP_MAE']:.3f} & {score} [{interval[0]:.3f}, {interval[1]:.3f}] & {public} " + r"\\")
    tex += [r"\bottomrule", r"\end{tabularx}", r"\vspace{2pt}", r"\parbox{\textwidth}{\footnotesize",
            r"Three-seed component ensembles trained on 720 subjects; hybrid weights fixed at 50/50. No subject averaging or round correction. Stretch uses training medians (SBP 115, DBP 75 mmHg). Brackets: 95\% CIs from 10,000 subject-bootstrap resamples. Revised test scores are pending; the baseline test value is the separately reported organisers' reference.}",
            r"\end{table*}", ""]
    (args.report_dir / "replacement_table.tex").write_text("\n".join(tex))
    print(json.dumps({"archive": str(zip_path), "results": str(args.report_dir),
                      "validation": {key: rows[key]["validation"] for key in order}, "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
