#!/usr/bin/env python3
"""Package five independent-recording submissions from full-900 component fits.

Consumes saved raw component predictions only. No fitting, checkpoint selection,
validation reevaluation, cross-record adjustment, or Kaggle upload occurs here.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import zipfile

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from export_track1_record_independent_submissions import (
    independence_check, load_npz, predict_rows, reference, reorder, require,
)

COLUMNS = ["ID", "Predicted_SBP", "Predicted_DBP"]
EXPECTED_SEEDS = {"classical": [0, 1, 2], "neural": [1000, 1001, 1002]}
ROWS = (
    ("lightgbm", "LightGBM C09, three full-900 seeds",
     "01_lightgbm_core_ecg_shape_aux_full900_per_record.csv"),
    ("fusionnet", "FusionNet mean beat embeddings, three full-900 seeds",
     "02_fusionnet_mean_beat_embeddings_full900_per_record.csv"),
    ("hybrid", "Fixed 50% LightGBM + 50% FusionNet",
     "03_hybrid_50pct_lightgbm_50pct_mean_beats_full900_per_record.csv"),
    ("hybrid_stretch_1p3", "Hybrid + upper-tail stretch k=1.3",
     "04_hybrid_50pct_lightgbm_50pct_mean_beats_full900_per_record_stretch_1p3.csv"),
    ("hybrid_stretch_1p7", "Hybrid + upper-tail stretch k=1.7",
     "05_hybrid_50pct_lightgbm_50pct_mean_beats_full900_per_record_stretch_1p7.csv"),
)


def json_bytes(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def content_reference(path, content):
    return {"path": str(Path(path).resolve()),
            "sha256": hashlib.sha256(content).hexdigest()}


def read_sample(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    require(bool(rows) and rows[0] == COLUMNS, "Official sample columns differ")
    require(len(rows) == 402 and all(len(row) == 3 for row in rows[1:]),
            "Expected exactly 401 official sample rows with three columns")
    ids = np.asarray([row[0] for row in rows[1:]], str)
    require(len(set(ids)) == 401, "Official sample contains duplicate IDs")
    parts = [re.fullmatch(r"subject_(\d{4})_(\d+)", value) for value in ids]
    require(all(part is not None for part in parts), "Unexpected official recording ID format")
    subjects = np.asarray([part.group(1) for part in parts], str)
    rounds = np.asarray([int(part.group(2)) for part in parts], np.int64)
    require(len(set(subjects)) == 100, "Expected 100 official test subjects")
    return ids, subjects, rounds


def validate_component(arm, arrays, provenance, ids, subjects, rounds):
    required = {"ids", "subjects", "rounds", "predictions", "per_seed", "seeds", "target_order"}
    require(required <= arrays.keys(), "Missing raw component keys: " + arm)
    require(arrays["target_order"].tolist() == ["SBP", "DBP"], "Target order differs: " + arm)
    require(arrays["seeds"].tolist() == EXPECTED_SEEDS[arm], "Seed selection differs: " + arm)
    require(provenance["training_subjects"] == 900 and provenance["training_rows"] == 3620,
            "Component was not fitted on all 900 labelled subjects: " + arm)
    require(provenance["seeds"] == EXPECTED_SEEDS[arm], "Provenance seed selection differs: " + arm)
    require(arrays["predictions"].shape == (401, 2) and arrays["per_seed"].shape == (3, 401, 2),
            "Invalid component prediction dimensions: " + arm)
    require(np.isfinite(arrays["predictions"]).all() and np.isfinite(arrays["per_seed"]).all(),
            "Nonfinite raw component predictions: " + arm)
    average = arrays["per_seed"].mean(axis=0, dtype=np.float64)
    max_error = float(np.max(np.abs(arrays["predictions"] - average)))
    require(max_error <= 1e-10, "Component is not the three-seed arithmetic mean: " + arm)
    order = reorder(arrays["ids"], ids)
    aligned = {key: arrays[key][order] for key in ("ids", "subjects", "rounds", "predictions")}
    aligned["per_seed"] = arrays["per_seed"][:, order]
    require(np.array_equal(aligned["subjects"].astype(str), subjects), "Subject IDs differ: " + arm)
    require(np.array_equal(aligned["rounds"], rounds), "Recording rounds differ: " + arm)
    return aligned, max_error


def csv_content(ids, predictions):
    handle = io.StringIO(newline="")
    writer = csv.writer(handle, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows((record_id, f"{value[0]:.6f}", f"{value[1]:.6f}")
                     for record_id, value in zip(ids, predictions))
    content = handle.getvalue().encode()
    rows = list(csv.reader(io.StringIO(content.decode(), newline="")))
    require(rows[0] == COLUMNS and len(rows) == 402, "CSV dimensions or schema changed")
    require([row[0] for row in rows[1:]] == ids.tolist(), "CSV IDs or order changed")
    restored = np.asarray([row[1:] for row in rows[1:]], np.float64)
    error = float(np.max(np.abs(restored - predictions)))
    require(np.isfinite(restored).all() and error <= 5.1e-7, "CSV rounding or finiteness check failed")
    return content, error


def export(component_dir, sample_path, output_dir):
    component_dir, sample_path, output_dir = (Path(path).resolve()
                                             for path in (component_dir, sample_path, output_dir))
    archive_path = output_dir.with_suffix(".zip")
    result_names = ["submission_predictions.npz", "submission_manifest.json", "submission_checks.json"]
    require(not output_dir.exists() and not archive_path.exists()
            and not any((component_dir / name).exists() for name in result_names),
            "Refusing to replace existing full-900 submission artifacts")
    ids, subjects, rounds = read_sample(sample_path)
    raw = {arm: load_npz(component_dir / f"{arm}_raw.npz") for arm in EXPECTED_SEEDS}
    provenance = {arm: json.loads((component_dir / f"{arm}_provenance.json").read_text())
                  for arm in EXPECTED_SEEDS}
    aligned, mean_errors = {}, {}
    for arm in EXPECTED_SEEDS:
        if "output" in provenance[arm]:
            require(reference(component_dir / f"{arm}_raw.npz")["sha256"]
                    == provenance[arm]["output"]["sha256"], "Raw component checksum differs: " + arm)
        aligned[arm], mean_errors[arm] = validate_component(
            arm, raw[arm], provenance[arm], ids, subjects, rounds)
    require(provenance["classical"]["method_id"] == "C09", "Expected full-900 C09")
    require(provenance["neural"]["architecture"] == "mean_beat_embeddings", "Expected Mean Beats")
    require(provenance["neural"]["epochs"] == {str(seed): 11 for seed in EXPECTED_SEEDS["neural"]},
            "Expected fixed epoch-11 full-data neural checkpoints")

    classical = raw["classical"]
    require({"train_ids", "train_subjects", "train_targets"} <= classical.keys(),
            "Classical export must identify the full fitting population and targets")
    require(classical["train_targets"].shape == (3620, 2)
            and classical["train_ids"].shape == (3620,)
            and classical["train_subjects"].shape == (3620,), "Full-training arrays differ")
    require(np.isfinite(classical["train_targets"]).all(), "Nonfinite training targets")
    train_ids = set(classical["train_ids"].astype(str))
    train_subjects = set(classical["train_subjects"].astype(str))
    require(len(train_ids) == 3620 and len(train_subjects) == 900, "Full-training population differs")
    require(not train_ids.intersection(ids) and not train_subjects.intersection(subjects),
            "Training and test populations overlap")
    medians = np.median(classical["train_targets"], axis=0)
    require(np.array_equal(medians, [115.0, 74.5])
            and np.array_equal(medians, provenance["classical"]["target_medians"]),
            "Full-training stretch medians differ")
    predictions = predict_rows(aligned["classical"]["predictions"],
                               aligned["neural"]["predictions"], medians)
    invariance = independence_check(aligned["classical"]["predictions"],
                                    aligned["neural"]["predictions"], medians)
    for key in predictions:
        require(predictions[key].shape == (401, 2) and np.isfinite(predictions[key]).all(),
                "Invalid transformed predictions: " + key)
    # Check the mathematical definition independently of the shared helper.
    blend = (aligned["classical"]["predictions"] + aligned["neural"]["predictions"]) / 2.0
    formula_errors = {"hybrid": float(np.max(np.abs(predictions["hybrid"] - blend)))}
    for key, factor in (("hybrid_stretch_1p3", 1.3), ("hybrid_stretch_1p7", 1.7)):
        expected = np.where(blend > medians, medians + factor * (blend - medians), blend)
        formula_errors[key] = float(np.max(np.abs(predictions[key] - expected)))
    require(max(formula_errors.values()) <= 1e-10, "Fixed blend/stretch formula differs")

    contents, exports, rounding_errors = {}, [], {}
    for key, label, filename in ROWS:
        contents[filename], rounding_errors[key] = csv_content(ids, predictions[key])
        exports.append({"method": key, "label": label, "filename": filename,
                        **content_reference(output_dir / filename, contents[filename])})
    saved = io.BytesIO()
    np.savez_compressed(saved, ids=ids, subjects=subjects, rounds=rounds,
                        target_order=np.asarray(["SBP", "DBP"]), target_medians=medians,
                        classical_seeds=np.asarray(EXPECTED_SEEDS["classical"]),
                        neural_seeds=np.asarray(EXPECTED_SEEDS["neural"]),
                        **predictions)
    prediction_bytes = saved.getvalue()
    manifest = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Final inference from models fitted on all 900 labelled subjects",
        "training_subjects": 900, "training_records": 3620,
        "test_subjects": 100, "test_records": 401,
        "seeds": EXPECTED_SEEDS, "target_order": ["SBP", "DBP"],
        "neural_checkpoint_epochs": provenance["neural"]["epochs"],
        "neural_refit_policy": "Reuse first three registered full-data seeds, 11 fixed epochs; no new seed selection",
        "blend": {"lightgbm": 0.5, "fusionnet": 0.5, "selection": "Fixed equal weight; not optimized"},
        "postprocessing": {"subject_averaging": False, "round_correction": False,
                           "recipient_cohort_statistics": False, "stretch_factors": [1.3, 1.7],
                           "target_medians": medians.tolist(),
                           "median_fit_population": "All 900 labelled subjects / 3620 recordings",
                           "formula": "raw_blend + (k - 1) * max(raw_blend - training_median, 0)"},
        "development_validation": "Unchanged historical 720/180 evaluation; full-900 models are not evaluated on former validation subjects",
        "test_metrics_available": False, "uploaded_to_kaggle": False,
        "prior_kaggle_scores_applicable": False,
        "inputs": {"sample_submission": reference(sample_path),
                   **{arm + "_predictions": reference(component_dir / f"{arm}_raw.npz") for arm in EXPECTED_SEEDS},
                   **{arm + "_provenance": reference(component_dir / f"{arm}_provenance.json") for arm in EXPECTED_SEEDS}},
        "implementation": reference(__file__),
        "pointwise_implementation": reference(ROOT / "scripts/export_track1_record_independent_submissions.py"),
        "unrounded_predictions": content_reference(component_dir / result_names[0], prediction_bytes),
        "submissions": exports,
        "note": "Historical Kaggle scores and prototype hardware costs cannot be assigned to these final-900 pipelines.",
    }
    contents["manifest.json"] = json_bytes(manifest)
    readme = [
        "BHI 2026 TRACK 1: FULL-900, INDEPENDENT-RECORDING FINAL SUBMISSIONS", "",
        "Five CSVs from models fitted on all 900 labelled subjects / 3620 recordings.",
        "LightGBM: complete C09 pipeline, seeds 0/1/2, training-only auxiliary models.",
        "FusionNet: mean beat embeddings, existing full-data seeds 1000/1001/1002, 11 fixed epochs each.",
        "Hybrid: fixed 50% LightGBM + 50% FusionNet, independently for every recording.",
        "No subject averaging, post-hoc round correction, or recipient-cohort statistics.",
        "Upper-tail stretch acts directly on the raw hybrid; full-900 medians are SBP=115, DBP=74.5 mmHg.",
        "The unchanged development-validation calculation uses the separate 720-subject models.",
        "No validation score is claimed for these refits: the former 180 validation subjects were used in fitting.",
        "401 test rows, official columns and ID order, six decimal places.",
        "These files have NOT been uploaded. Earlier Kaggle scores do NOT apply.", "",
        *[f"{filename}: {label}" for _, label, filename in ROWS], "",
        "Distinct from the earlier 720-subject record_independent_20261031 archive and all round-corrected exports.",
        "Historical submission directories are preserved. None of these commands uploads predictions.",
        "Development validation: reports/track1/record_independent_20261031/validation_results.md",
        "Report update guide: reports/track1/final900_record_independent_20261031/report_update_notes.md", "",
        "Reproduce from the repository root in the project Python environment (new output paths are required if artifacts exist):",
        "python scripts/fit_track1_final900_classical.py",
        "python scripts/export_track1_final900_neural.py",
        "python scripts/export_track1_final900_submissions.py", "",
    ]
    contents["README.txt"] = "\n".join(readme).encode()
    bundle_buffer = io.BytesIO()
    with zipfile.ZipFile(bundle_buffer, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for filename, content in contents.items():
            bundle.writestr(filename, content)
    archive_bytes = bundle_buffer.getvalue()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as bundle:
        require(bundle.testzip() is None and set(bundle.namelist()) == set(contents), "ZIP integrity failed")
        require(all(bundle.read(name) == data for name, data in contents.items()), "ZIP contents differ")
    checks = {
        "status": "passed", "training_subjects": 900, "training_rows": 3620,
        "test_subjects": 100, "csv_rows_each": 401, "csv_count": 5,
        "official_schema_and_id_order": True, "finite_predictions": True,
        "train_test_subjects_disjoint": True, "training_medians": medians.tolist(),
        "component_seed_mean_max_abs_mmhg": mean_errors,
        "pointwise_invariance_max_abs_mmhg": invariance,
        "independent_formula_max_abs_mmhg": formula_errors,
        "csv_rounding_max_abs_mmhg": rounding_errors,
        "zip_contents_equal_files": True, "archive": content_reference(archive_path, archive_bytes),
        "validation_recomputed": False, "test_metrics_available": False,
    }
    # All validation finishes before any final artifacts are written.
    output_dir.mkdir(parents=True)
    for filename, content in contents.items():
        (output_dir / filename).write_bytes(content)
    archive_path.write_bytes(archive_bytes)
    (component_dir / result_names[0]).write_bytes(prediction_bytes)
    (component_dir / result_names[1]).write_bytes(contents["manifest.json"])
    (component_dir / result_names[2]).write_bytes(json_bytes(checks))
    print(json.dumps({"output": str(output_dir), "archive": str(archive_path), "checks": checks}, indent=2))
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component-dir", type=Path,
                        default=ROOT / "results/track1/final900_record_independent_20261031")
    parser.add_argument("--sample-submission", type=Path,
                        default=ROOT / "data/bhi-2026-data-challenge-competition-track1/Sample_Submission.csv")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "submissions/final900_record_independent_20261031")
    arguments = parser.parse_args()
    export(arguments.component_dir, arguments.sample_submission, arguments.output_dir)
