#!/usr/bin/env python3
"""Export the five Table 3 pipelines from saved development-model test predictions.

No fitting, model selection, calibration fitting, or Kaggle upload occurs here.
Run the classical and neural component exporters first.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))
from bp_monitor_report.final_analysis import metric_values, pipeline_stages

ROWS = (
    ("01_lightgbm_core_ecg_shape_aux_round_corrected.csv",
     "LightGBM (core + ECG shape + aux.)", "classical", "round_corrected", 6.439),
    ("02_fusionnet_mean_beat_embeddings_round_corrected.csv",
     "FusionNet (mean beat embeddings)", "neural", "round_corrected", 6.462),
    ("03_hybrid_60pct_lightgbm_40pct_fusionnet_round_corrected.csv",
     "Hybrid (60% LightGBM + 40% FusionNet)", "hybrid", "round_corrected", 6.325),
    ("04_hybrid_60pct_lightgbm_40pct_fusionnet_round_corrected_stretch_1p3.csv",
     "Hybrid, k=1.3", "hybrid", "stretch_1p3", 6.415),
    ("05_hybrid_60pct_lightgbm_40pct_fusionnet_round_corrected_stretch_1p7.csv",
     "Hybrid, k=1.7", "hybrid", "stretch_1p7", 6.972),
)
COLUMNS = ["ID", "Predicted_SBP", "Predicted_DBP"]


def file_reference(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "sha256": digest.hexdigest()}


def load_component(path, sample_ids):
    with np.load(path, allow_pickle=False) as archive:
        # Accept the explicit test_* names used by some component exporters.
        def field(name, alternate):
            return archive[name] if name in archive.files else archive[alternate]
        ids = field("ids", "test_ids").astype(str)
        subjects = field("subjects", "test_subjects").astype(str)
        rounds = field("rounds", "test_rounds")
        predictions = field("predictions", "test_ensemble").astype(np.float64)
        per_seed = field("per_seed", "test_per_seed").astype(np.float64)
        seeds = archive["seeds"]
        target_order = archive["target_order"].tolist()
    if len(set(ids)) != len(ids) or set(ids) != set(sample_ids):
        raise ValueError(f"Test IDs differ from the official sample: {path}")
    if seeds.tolist() != [0, 1, 2] or target_order != ["SBP", "DBP"]:
        raise ValueError(f"Unexpected seeds or target order: {path}")
    if predictions.shape != (len(ids), 2) or per_seed.shape != (3, len(ids), 2):
        raise ValueError(f"Unexpected prediction dimensions: {path}")
    if not np.isfinite(per_seed).all() or not np.isfinite(predictions).all():
        raise ValueError(f"Nonfinite component predictions: {path}")
    if not np.allclose(predictions, per_seed.mean(axis=0), rtol=0, atol=1e-10):
        raise ValueError(f"Ensemble differs from the three-seed prediction mean: {path}")
    lookup = {record_id: i for i, record_id in enumerate(ids)}
    order = np.asarray([lookup[record_id] for record_id in sample_ids])
    return {"subjects": subjects[order], "rounds": rounds[order],
            "predictions": predictions[order], "per_seed": per_seed[:, order]}


def check_validation_reference(path, calibration):
    """Check the processing recipe against all five frozen Table 3 predictions."""
    result = {}
    with np.load(path, allow_pickle=False) as archive:
        for arm in ("classical", "neural", "hybrid"):
            raw = archive[f"selected_{arm}_raw__validation"]
            stages = pipeline_stages(raw, archive["validation_subjects"],
                                     archive["validation_rounds"], calibration)
            for _, label, row_arm, stage, printed_wmae in ROWS:
                if arm != row_arm:
                    continue
                expected = archive[f"selected_{arm}_{stage}__validation"]
                max_difference = float(np.max(np.abs(stages[stage] - expected)))
                if max_difference > 1e-10:
                    raise ValueError(f"Postprocessing does not reproduce Table 3: {label}")
                sbp, dbp, wmae = metric_values(archive["validation_targets"], expected)
                if round(float(wmae), 3) != printed_wmae:
                    raise ValueError(f"Wrong Table 3 validation reference: {label}")
                result[label] = {"SBP_MAE": float(sbp), "DBP_MAE": float(dbp),
                                 "WMAE": float(wmae),
                                 "postprocessing_replay_max_abs_difference_mmHg": max_difference}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component-dir", type=Path,
                        default=ROOT / "results/track1/table3_submissions/20261030")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "submissions/table3_20261030")
    parser.add_argument("--sample-submission", type=Path,
                        default=ROOT / "data/bhi-2026-data-challenge-competition-track1/Sample_Submission.csv")
    parser.add_argument("--calibration", type=Path,
                        default=ROOT / "results/track1/report_comparison_v1/20261023_final/calibration.json")
    parser.add_argument("--validation-reference", type=Path,
                        default=ROOT / "results/track1/report_comparison_v1/20261023_final/predictions.npz")
    args = parser.parse_args()
    sample = pd.read_csv(args.sample_submission, dtype={"ID": str})
    if sample.columns.tolist() != COLUMNS or not sample.ID.is_unique or len(sample) != 401:
        raise ValueError("Official sample submission schema or population differs")
    ids = sample.ID.to_numpy(str)
    calibration = json.loads(args.calibration.read_text())
    if (calibration["fit_subject_count"], calibration["fit_records"]) != (720, 2896):
        raise ValueError("Calibration must use the same development training split as Table 3")
    validation_metrics = check_validation_reference(args.validation_reference, calibration)
    components = {arm: load_component(args.component_dir / f"{arm}_raw.npz", ids)
                  for arm in ("classical", "neural")}
    classical, neural = components["classical"], components["neural"]
    for key in ("subjects", "rounds"):
        if not np.array_equal(classical[key], neural[key]):
            raise ValueError(f"Component {key} do not match after joining by test ID")
    if len(set(classical["subjects"])) != 100:
        raise ValueError("Expected 100 test subjects")
    if set(classical["subjects"]) & set(calibration["fit_subjects"]):
        raise ValueError("Test subjects overlap development training subjects")
    raw = {arm: value["predictions"] for arm, value in components.items()}
    raw["hybrid"] = 0.6 * raw["classical"] + 0.4 * raw["neural"]
    stages = {arm: pipeline_stages(values, classical["subjects"], classical["rounds"], calibration)
              for arm, values in raw.items()}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inputs = {"sample_submission": file_reference(args.sample_submission),
              "calibration": file_reference(args.calibration),
              "validation_reference": file_reference(args.validation_reference)}
    for arm in components:
        inputs[arm + "_predictions"] = file_reference(args.component_dir / f"{arm}_raw.npz")
        inputs[arm + "_provenance"] = file_reference(args.component_dir / f"{arm}_provenance.json")
    exported = []
    for filename, label, arm, stage, _ in ROWS:
        prediction = stages[arm][stage]
        if not np.isfinite(prediction).all() or not (prediction[:, 0] > prediction[:, 1]).all():
            raise ValueError(f"Invalid BP predictions: {label}")
        frame = pd.DataFrame({"ID": ids, "Predicted_SBP": prediction[:, 0],
                              "Predicted_DBP": prediction[:, 1]})
        destination = args.output_dir / filename
        # No intermediate rounding; final rounding error is at most 0.0000005 mmHg.
        frame.to_csv(destination, index=False, float_format="%.6f")
        reread = pd.read_csv(destination, dtype={"ID": str})
        if reread.columns.tolist() != COLUMNS or reread.ID.tolist() != ids.tolist():
            raise ValueError(f"Written CSV schema or ID order differs: {filename}")
        if not np.allclose(reread[COLUMNS[1:]].to_numpy(), prediction, rtol=0, atol=5.1e-7):
            raise ValueError(f"Written CSV does not preserve predictions: {filename}")
        exported.append({"table3_method": label, "filename": filename, "arm": arm,
                         "stage": stage, "file": file_reference(destination),
                         "validation": validation_metrics[label], "test_metrics": None,
                         "SBP_range": [float(prediction[:, 0].min()), float(prediction[:, 0].max())],
                         "DBP_range": [float(prediction[:, 1].min()), float(prediction[:, 1].max())]})
    archive_path = args.component_dir / "table3_test_predictions.npz"
    np.savez_compressed(archive_path, ids=ids, subjects=classical["subjects"], rounds=classical["rounds"],
                        **{f"{arm}__{stage}": value for arm, items in stages.items() for stage, value in items.items()})
    manifest = {"purpose": "Exact current Table 3 pipelines evaluated on competition test inputs",
                "training_subjects": 720, "training_records": 2896,
                "validation_subjects_used_for_selection": 180,
                "refit_on_all_labelled_subjects": False, "new_model_training": False,
                "seeds": [0, 1, 2], "neural_selected_epochs": [11, 23, 9],
                "neural_weight": 0.4, "target_order": ["SBP", "DBP"],
                "test_records": 401, "test_subjects": 100, "uploaded_to_kaggle": False,
                "csv_decimal_places": 6, "inputs": inputs,
                "unrounded_predictions": file_reference(archive_path), "submissions": exported,
                "postprocessing": {
                    "all_rows": "within-subject averaging then training-derived centered recording-round correction",
                    "target_medians_mmHg": calibration["target_medians"],
                    "round_offsets_mmHg": calibration["round_offsets"],
                    "stretch": "Only above the training median: median + k * (corrected_prediction - median)"}}
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    lines = ["KAGGLE SUBMISSIONS MATCHING CURRENT REPORT TABLE 3", "",
             "Five new CSVs, in table-row order. All include subject averaging + recording-round correction.",
             "Models are the SAME three-seed development fits used for Table 3 (720 training subjects).",
             "They are not full-data refits, and are not the historical October 12/16/19 submissions.",
             "The hybrid uses 60% updated LightGBM and 40% FusionNet with mean beat embeddings.",
             "Calibration is frozen from the development training split; stretch medians are SBP=115, DBP=75 mmHg.",
             "401 test records, in official Sample_Submission.csv order; columns ID,Predicted_SBP,Predicted_DBP.",
             "All arithmetic precedes final rounding to six decimal places. No test labels were used.", "",
             "Method | Validation WMAE (mmHg) | Submission filename"]
    lines.extend(f"{entry['table3_method']} | {entry['validation']['WMAE']:.3f} | {entry['filename']}" for entry in exported)
    lines.extend(["", "Validation values above are existing report results, NOT Kaggle test scores.",
                  "The files have not been uploaded. Obtain test results by submitting each CSV to Kaggle.",
                  "Provenance and checksums: manifest.json", "", "Recreate after running both component exporters:",
                  "  /home/hshi/anaconda3/envs/bp-monitor/bin/python scripts/export_track1_table3_submissions.py", ""])
    (args.output_dir / "README.txt").write_text("\n".join(lines))
    zip_path = args.output_dir.parent / (args.output_dir.name + ".zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for filename in [row[0] for row in ROWS] + ["README.txt", "manifest.json"]:
            bundle.write(args.output_dir / filename, arcname=args.output_dir.name + "/" + filename)
    print(json.dumps({"output_dir": str(args.output_dir), "zip": str(zip_path),
                      "csv_count": len(exported), "test_records": len(ids),
                      "validation_replay": validation_metrics}, indent=2))


if __name__ == "__main__":
    main()
