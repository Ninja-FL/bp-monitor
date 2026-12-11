"""Frozen output conventions and record-local ensemble transformations."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
COLUMNS = ["ID", "Predicted_SBP", "Predicted_DBP"]
METHODS = [
    ("lightgbm", "LightGBM: core + ECG shape + auxiliary features", "01_lightgbm_core_ecg_shape_aux_full900_per_record.csv"),
    ("fusionnet", "FusionNet: mean beat embeddings", "02_fusionnet_mean_beat_embeddings_full900_per_record.csv"),
    ("hybrid", "50/50 LightGBM--FusionNet hybrid", "03_hybrid_50pct_lightgbm_50pct_mean_beats_full900_per_record.csv"),
    ("hybrid_stretch_1p3", "Hybrid + upper-tail stretch k=1.3", "04_hybrid_50pct_lightgbm_50pct_mean_beats_full900_per_record_stretch_1p3.csv"),
    ("hybrid_stretch_1p7", "Hybrid + upper-tail stretch k=1.7", "05_hybrid_50pct_lightgbm_50pct_mean_beats_full900_per_record_stretch_1p7.csv"),
]


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def pipeline_config(medians=(115.0, 74.5)):
    return {"schema_version": 1, "training_subjects": 900, "training_recordings": 3620,
            "target_order": ["SBP", "DBP"], "lightgbm_seeds": [0, 1, 2],
            "fusionnet_seeds": [1000, 1001, 1002],
            "blend_weights": {"lightgbm": 0.5, "fusionnet": 0.5},
            "stretch_medians": list(medians), "stretch_factors": [1.3, 1.7],
            "stretch_formula": "prediction + (k - 1) * max(prediction - training_median, 0)",
            "subject_averaging": False, "round_correction": False,
            "inference_fitting": False, "test_cohort_normalization": False}


def load_config(model_dir):
    path = Path(model_dir) / "pipeline.json"
    value = json.loads(path.read_text())
    if value != pipeline_config():
        raise ValueError("Model pipeline settings differ from the frozen full900 recipe")
    return value


def combine(classical, neural, config):
    classical, neural = np.asarray(classical, np.float64), np.asarray(neural, np.float64)
    if classical.shape != neural.shape or classical.ndim != 2 or classical.shape[1] != 2:
        raise ValueError("Component predictions must share shape (recordings, 2)")
    if not np.isfinite(classical).all() or not np.isfinite(neural).all():
        raise ValueError("Nonfinite component predictions")
    blend = 0.5 * classical + 0.5 * neural
    center = np.asarray(config["stretch_medians"], np.float64)
    predictions = {"lightgbm": classical, "fusionnet": neural, "hybrid": blend}
    for key, factor in (("hybrid_stretch_1p3", 1.3), ("hybrid_stretch_1p7", 1.7)):
        predictions[key] = blend + (factor - 1) * np.maximum(blend - center, 0)
    return predictions


def csv_bytes(ids, predictions):
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(COLUMNS)
    for rid, (sbp, dbp) in zip(ids, predictions, strict=True):
        writer.writerow([rid, f"{sbp:.6f}", f"{dbp:.6f}"])
    return output.getvalue().encode("utf-8")


def write_predictions(output_dir, ids, predictions):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    files = {}
    for key, label, filename in METHODS:
        path = output / filename
        path.write_bytes(csv_bytes(ids, predictions[key]))
        files[key] = {"file": filename, "sha256": sha256(path), "label": label}
    (output / "final_submission.csv").write_bytes((output / METHODS[-1][2]).read_bytes())
    return files


def official_order(data_root, ids):
    """Use supplied sample IDs if present; extraction is canonical otherwise."""
    root = Path(data_root)
    candidates = [root / "Sample_Submission.csv", root.parent / "Sample_Submission.csv"]
    sample = next((path for path in candidates if path.is_file()), None)
    if sample is None:
        return list(range(len(ids))), "canonical subject/recording order (no sample CSV supplied)"
    with sample.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != COLUMNS:
            raise ValueError("Unexpected sample-submission columns")
        ordered = [row["ID"] for row in reader]
    if len(ordered) != len(set(ordered)) or set(ordered) != set(ids):
        raise ValueError("Sample-submission IDs differ from extracted recordings")
    positions = {rid: index for index, rid in enumerate(ids)}
    return [positions[rid] for rid in ordered], "supplied Sample_Submission.csv IDs only"
