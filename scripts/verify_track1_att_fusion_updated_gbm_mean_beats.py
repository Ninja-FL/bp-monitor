#!/usr/bin/env python3
"""Independent acceptance of the frozen updated-GBM/Mean-Beats comparison.

Reopens saved source predictions and recomputes the registered analysis without
importing its runner, fitting a model, or reading competition-test BP labels.
This command writes only to a new verification directory.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("_saved_prediction_independent_science",
    ROOT / "scripts/verify_track1_att_fusion_mean_beat_hybrid.py")
science = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(science)
require, hash_file, hash_json = science.require, science.hash_file, science.hash_json
read_json, sealed, verify_files = science.read_json, science.sealed, science.verify_files
load_npz, arrays_close, close_values = science.load_npz, science.arrays_close, science.close_values
atomic_json, output_lock = science.atomic_json, science.output_lock
prediction, metrics, subject_average = science.prediction, science.metrics, science.subject_average

ARMS = ("original_gbm_mean_beats", "updated_gbm_fusion", "updated_gbm_mean_beats")
STAGES = ("gbm_raw", "fusion_raw", "blend_raw", "gbm_subject_average", "fusion_subject_average",
          "blend_subject_average", "blend_round_corrected", "blend_high_bp_1_3", "blend_high_bp_1_7")
CONTRASTS = {"primary": (ARMS[2], ARMS[1]), "secondary": (ARMS[2], ARMS[0])}
METRICS = science.METRICS
WEIGHTS = tuple(float(value) for value in np.arange(0., 1.01, .1))
TIE_TOLERANCE = 1e-9
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 10000, 20261019
METHOD = "updated_gbm_mean_beats_v1"
CONFIG_SHA256 = "3c6e0e3f9a10bcaa13526b0c4fe2fa3721feed7ec4c84e76e6f2694711457f4d"


def apply_rounds(values, subjects, rounds, calibration):
    values = prediction(values)
    rounds = science.round_values(rounds, subjects, len(values))
    offsets = np.asarray([calibration["round_offsets"].get(str(number), [0., 0.])
                          for number in rounds], dtype=np.float64)
    require(offsets.shape == values.shape and np.isfinite(offsets).all(), "Invalid fitted round offsets")
    return values + (offsets - subject_average(offsets, subjects))


def stretch(values, centre, factor):
    values = prediction(values)
    centre = np.asarray(centre, dtype=np.float64)
    require(centre.shape == (2,) and np.isfinite(centre).all() and factor in (1.3, 1.7),
            "Unregistered high-BP transformation")
    return np.where(values > centre, centre + factor * (values - centre), values)


def select_weight(targets, subjects, rounds, gbm, neural, calibration):
    """Score after averaging AND training-derived round correction, before stretch."""
    targets = prediction(targets)
    gbm, neural = prediction(gbm, len(targets)), prediction(neural, len(targets))
    candidates, selected, best = [], 0., np.inf
    for weight in WEIGHTS:
        raw = (1. - weight) * gbm + weight * neural
        corrected = apply_rounds(subject_average(raw, subjects), subjects, rounds, calibration)
        score = metrics(targets, corrected)
        candidates.append({"weight": weight, **score})
        if best - score["weighted_MAE"] > TIE_TOLERANCE:
            selected, best = weight, score["weighted_MAE"]
    return {"weight": selected, "candidates": candidates}


def pipeline(subjects, rounds, gbm, neural, weight, calibration):
    require(weight in WEIGHTS, "Unregistered blend weight")
    gbm = prediction(gbm)
    neural = prediction(neural, len(gbm))
    raw = (1. - weight) * gbm + weight * neural
    averaged = subject_average(raw, subjects)
    corrected = apply_rounds(averaged, subjects, rounds, calibration)
    values = (gbm, neural, raw, subject_average(gbm, subjects), subject_average(neural, subjects),
              averaged, corrected, stretch(corrected, calibration["centre"], 1.3),
              stretch(corrected, calibration["centre"], 1.7))
    return dict(zip(STAGES, values))


def paired_bootstrap(targets, candidate, control, subjects, *, draws=BOOTSTRAP_DRAWS,
                     seed=BOOTSTRAP_SEED):
    """Candidate minus control; whole-subject resampling, recording-weighted MAE."""
    samples, intervals = science.bootstrap(targets, candidate, control, subjects, draws=draws, seed=seed)
    first, second = metrics(targets, candidate), metrics(targets, control)
    return samples, {
        "point_delta": {key: first[key] - second[key] for key in METRICS},
        "ci_low": {key: intervals[key][0] for key in METRICS},
        "ci_high": {key: intervals[key][1] for key in METRICS},
    }


def submission_bytes(recording_ids, values, sample_ids):
    """Rebuild official two-decimal CSV bytes, checking every ID and BP column."""
    import pandas as pd
    ids, sample = np.asarray(recording_ids, dtype=str), np.asarray(sample_ids, dtype=str)
    values = prediction(values, len(ids))
    require(ids.ndim == sample.ndim == 1 and len(set(ids.tolist())) == len(ids)
            and len(set(sample.tolist())) == len(sample) and set(ids) == set(sample),
            "Submission IDs are missing, duplicated, or unexpected")
    require(np.all(values[:, 0] > values[:, 1]), "Submission SBP/DBP ordering differs")
    frame = pd.DataFrame({"ID": ids, "Predicted_SBP": values[:, 0], "Predicted_DBP": values[:, 1]})
    frame = pd.DataFrame({"ID": sample}).merge(frame, on="ID", how="left").round(2)
    require(np.all(frame.Predicted_SBP > frame.Predicted_DBP), "Rounded submission SBP/DBP ordering differs")
    return frame.to_csv(index=False).encode()


def check_submission(path, ids, values, sample_ids):
    expected = submission_bytes(ids, values, sample_ids)
    require(Path(path).read_bytes() == expected, "Submission bytes differ: " + str(path))
    return {"path": str(path), "sha256": hashlib.sha256(expected).hexdigest(),
            "rows": len(ids), "official_order": True, "finite": True, "sbp_above_dbp": True}


def check_identity(ids, subjects, expected_ids, expected_subjects, name):
    ids, subjects = np.asarray(ids, str), np.asarray(subjects, str)
    require(ids.ndim == subjects.ndim == 1 and ids.shape == subjects.shape
            and len(set(ids.tolist())) == len(ids), "Invalid recording identity: " + name)
    arrays_close(ids, np.asarray(expected_ids, str), name + " recording IDs", exact=True)
    arrays_close(subjects, np.asarray(expected_subjects, str), name + " subject IDs", exact=True)


def validate_npz(actual, expected, name):
    require(set(actual) == set(expected), "Array inventory differs: " + name)
    for key, values in expected.items():
        arrays_close(actual[key], values, name + " " + key, exact=True)


def bound_reference(path, digest):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and hash_file(path) == digest,
            "Pinned source checksum differs: " + str(path))
    return path


def check_archive_checksums(manifest_path):
    path = Path(manifest_path).resolve()
    names = set()
    for line in path.read_text().splitlines():
        digest, relative = line.split(None, 1)
        relative = relative.lstrip(" *")
        source = path.parent / relative
        require(relative not in names and not Path(relative).is_absolute()
                and source.resolve().is_relative_to(path.parent) and not source.is_symlink(),
                "Archive checksum inventory escapes root or duplicates a file")
        require(source.is_file() and hashlib.md5(source.read_bytes()).hexdigest() == digest,
                "Archived MD5 checksum differs: " + relative)
        names.add(relative)
    require(names, "Empty archive checksum inventory")
    return {"manifest_sha256": hash_file(path), "checked_files": len(names), "all_match": True}


def write_receipt(output, receipt):
    atomic_json(Path(output) / "verification.json", {**receipt, "sha256": hash_json(receipt)})


def independently_recompute(inputs):
    calibration = {}
    for key, role in (("development", "train"), ("final", "all_labelled")):
        calibration[key] = science.fit_calibration(inputs[role + "_targets"], inputs[role + "_subjects"],
            inputs[role + "_rounds"], inputs[role + "_ids"])
    pairs = {ARMS[0]: ("original_gbm", "mean_beats"), ARMS[1]: ("updated_gbm", "updated_fusion"),
             ARMS[2]: ("updated_gbm", "mean_beats")}
    selection = {"schema_version": 1, "selection_stage": "blend_round_corrected", "arms": {}}
    predictions, scores = {}, {}
    for arm, (gbm, neural) in pairs.items():
        chosen = select_weight(inputs["validation_targets"], inputs["validation_subjects"],
            inputs["validation_rounds"], inputs[gbm + "_validation"], inputs[neural + "_validation"],
            calibration["development"])
        selection["arms"][arm] = chosen
        for role, cal in (("validation", "development"), ("test", "final")):
            stages = pipeline(inputs[role + "_subjects"], inputs[role + "_rounds"], inputs[gbm + "_" + role],
                inputs[neural + "_" + role], chosen["weight"], calibration[cal])
            predictions.update({role + "__" + arm + "__" + name: value for name, value in stages.items()})
            if role == "validation":
                scores[arm] = {name: metrics(inputs["validation_targets"], value) for name, value in stages.items()}
    subject_ids = np.asarray(sorted(set(inputs["validation_subjects"].tolist())), dtype=str)
    samples = {"indices": np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(subject_ids),
        size=(BOOTSTRAP_DRAWS, len(subject_ids))), "subject_ids": subject_ids}
    contrasts = {}
    for name, (candidate, reference) in CONTRASTS.items():
        draws, summary = paired_bootstrap(inputs["validation_targets"],
            predictions["validation__" + candidate + "__blend_round_corrected"],
            predictions["validation__" + reference + "__blend_round_corrected"], inputs["validation_subjects"])
        samples[name] = draws
        contrasts[name] = {"candidate": candidate, "reference": reference, "stage": "blend_round_corrected",
            **summary, "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
            "conditional_on_selected_models_and_weights": True}
    return {"selection": selection, "calibration": calibration, "predictions": predictions,
            "metrics": {"schema_version": 1, "validation": scores, "contrasts": contrasts}, "bootstrap": samples}


def resolve_path(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def check_config(path, upstream_root=None):
    import yaml
    require(hash_file(path) == CONFIG_SHA256, "Frozen configuration checksum differs")
    config = yaml.safe_load(Path(path).read_text())
    require(config["method"] == METHOD and config["schema_version"] == 1,
            "Frozen method/schema differs")
    require(config["settings"] == {"weights": [index / 10 for index in range(11)],
        "tie_tolerance": 1e-9, "bootstrap_iterations": BOOTSTRAP_DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED, "high_bp_factors": [1.3, 1.7]},
        "Frozen scientific settings differ")
    for key in ("protocol", "preservation_before"):
        bound_reference(resolve_path(config[key]["path"]), config[key]["sha256"])
    references = {}
    old_root = Path(config["upstream_root"])
    for role, value in config["frozen_inputs"].items():
        source = resolve_path(value["path"])
        if upstream_root is not None and source.is_relative_to(old_root):
            source = Path(upstream_root).resolve() / source.relative_to(old_root)
        references[role] = bound_reference(source, value["sha256"])
    require(len(references) == 32, "Frozen source inventory differs")
    return config, references


def reorder(source_ids, wanted_ids, name):
    source_ids, wanted_ids = np.asarray(source_ids, str), np.asarray(wanted_ids, str)
    require(len(set(source_ids.tolist())) == len(source_ids) and len(set(wanted_ids.tolist())) == len(wanted_ids)
            and set(source_ids) == set(wanted_ids), "Source recording population differs: " + name)
    lookup = {value: index for index, value in enumerate(source_ids.tolist())}
    return np.asarray([lookup[value] for value in wanted_ids.tolist()], dtype=np.int64)


def load_bound_inputs(references):
    """Independently bind ID-less upstream arrays to their archived row inventory."""
    import pandas as pd
    split, upstream_split = read_json(references["project_split"]), read_json(references["upstream_split"])
    for name in ("train_ids", "validation_ids", "train_subjects", "validation_subjects", "seed"):
        require(split[name] == upstream_split[name], "Upstream/project frozen split differs: " + name)
    old = load_npz(references["historical_inputs"])
    historical = sealed(references["historical_manifest"])
    require(historical["status"] == "complete" and historical["method"] == "m6_mean_beat_hybrid_v1",
            "Historical development comparison is incomplete")
    verify_files(references["historical_manifest"].parent, historical["files"])
    accepted = sealed(references["historical_acceptance"])
    require(accepted["status"] == "passed" and accepted["development_comparison_complete"] is True,
            "Historical development acceptance is missing")
    require(accepted["study_manifest"]["sha256"] == hash_file(references["historical_manifest"])
            and historical["files"]["inputs.npz"] == hash_file(references["historical_inputs"]),
            "Historical accepted prediction binding differs")
    prior = read_json(references["historical_provenance"])
    require(prior["source_hashes"] == historical["source_hashes"], "Historical provenance differs")
    final = load_npz(references["mean_final_predictions"])
    final_complete, bundle = sealed(references["mean_final_complete"]), sealed(references["mean_final_bundle"])
    require(final_complete["status"] == bundle["status"] == "complete"
            and final_complete["method"] == bundle["method"] == "m6_mean_beat_final_v2"
            and bundle["training_rows"] == 3620 and bundle["training_subjects"] == 900
            and bundle["seeds"] == list(range(1000, 1005)) and bundle["epochs"] == 11
            and bundle["schedule_epochs"] == 32 and bundle["test_targets_used"] is False,
            "Accepted full-data Mean Beats recipe differs")
    require(bundle["files"]["test_predictions.npz"] == hash_file(references["mean_final_predictions"])
            and final_complete["files"]["final/bundle.json"] == hash_file(references["mean_final_bundle"]),
            "Final source prediction binding differs")
    receipt = sealed(references["mean_final_verification"])
    accepted_final = sealed(references["mean_final_acceptance"])
    require(receipt["status"] == "passed" and accepted_final["status"] == "complete"
            and receipt["test_targets_used"] is accepted_final["test_targets_used"] is False,
            "Full-data Mean Beats acceptance is missing")
    require(receipt["identity"]["complete_sha256"] == hash_file(references["mean_final_complete"]),
            "Accepted full-data completion identity differs")
    frame = pd.read_csv(references["upstream_features"], dtype={"ID": str, "pid": str},
                        float_precision="round_trip")
    require(frame.ID.is_unique and set(frame.split) == {"train", "test"}, "Upstream inventory differs")
    labelled = frame[frame.split == "train"].reset_index(drop=True)
    test = frame[frame.split == "test"].reset_index(drop=True)
    require(test[["sbp", "dbp"]].isna().all().all(), "Competition-test labels must be absent")
    require(set(labelled.ID) == set(split["train_ids"]) | set(split["validation_ids"]),
            "Labelled source inventory differs")
    require(not set(labelled.ID) & set(test.ID) and not set(labelled.pid) & set(test.pid),
            "Labelled/test populations overlap")
    sample = pd.read_csv(references["sample_submission"], dtype={"ID": str})
    require(list(sample.columns) == ["ID", "Predicted_SBP", "Predicted_DBP"] and len(sample) == 401,
            "Official submission schema/count differs")
    index = frame.set_index("ID", drop=False)
    arrays, alignment = {}, {}
    for role, ids, count, subjects in (("train", split["train_ids"], 2896, 720),
            ("validation", split["validation_ids"], 724, 180),
            ("all_labelled", labelled.ID.tolist(), 3620, 900),
            ("test", sample.ID.tolist(), 401, 100)):
        rows = index.loc[ids]
        require(len(rows) == count and rows.pid.nunique() == subjects, "Partition population differs: " + role)
        arrays[role + "_ids"] = rows.ID.to_numpy(dtype=str)
        arrays[role + "_subjects"] = rows.pid.to_numpy(dtype=str)
        arrays[role + "_rounds"] = science.round_values(rows["round"].to_numpy(), rows.pid, len(rows))
        if role != "test":
            arrays[role + "_targets"] = prediction(rows[["sbp", "dbp"]].to_numpy())
            require(np.all(arrays[role + "_targets"][:, 0] > arrays[role + "_targets"][:, 1]),
                    "Labelled BP column ordering differs")
        if role in ("train", "validation"):
            require(set(rows.pid) == set(split[role + "_subjects"]), "Frozen subject membership differs")
            for key in ("ids", "subjects", "rounds", "targets"):
                arrays_close(arrays[role + "_" + key], old[role + "_" + key],
                             "historical " + role + " " + key, exact=True)
    validation_source = labelled[labelled.pid.isin(split["validation_subjects"])]
    for role, source_rows in (("validation", validation_source), ("test", test)):
        order = reorder(source_rows.ID, arrays[role + "_ids"], "updated " + role)
        alignment["upstream_validation_to_project" if role == "validation" else "upstream_test_to_sample"] = order.tolist()
        alignment["upstream_" + role + "_source_ids"] = source_rows.ID.tolist()
        for source in ("updated_gbm", "updated_fusion"):
            raw = prediction(np.load(references[source + "_" + role], allow_pickle=False), len(source_rows))
            arrays[source + "_" + role] = raw[order]
    arrays["original_gbm_validation"] = prediction(old["gbm"], 724)
    arrays["mean_beats_validation"] = prediction(old["candidate_nn"], 724)
    require(old["candidate_per_seed"].shape == (3, 724, 2), "Mean Beats development seed inventory differs")
    arrays_close(arrays["mean_beats_validation"], old["candidate_per_seed"].mean(axis=0),
                 "Mean Beats development ensemble", exact=True)
    order = reorder(final["test_ids"], arrays["test_ids"], "Mean Beats final")
    alignment["mean_final_test_to_sample"] = order.tolist()
    alignment["mean_final_test_source_ids"] = final["test_ids"].tolist()
    arrays_close(final["test_subjects"][order], arrays["test_subjects"], "final test subjects", exact=True)
    arrays_close(final["test_rounds"][order], arrays["test_rounds"], "final test rounds", exact=True)
    arrays["original_gbm_test"] = prediction(final["gbm"], 401)[order]
    arrays["mean_beats_test"] = prediction(final["neural"], 401)[order]
    require(final["neural_per_seed"].shape == final["gbm_per_seed"].shape == (5, 401, 2),
            "Full-data source seed inventory differs")
    arrays_close(final["neural"], final["neural_per_seed"].astype(np.float64).mean(axis=0),
                 "Mean Beats final ensemble", exact=True)
    arrays_close(final["gbm"], final["gbm_per_seed"].astype(np.float64).mean(axis=0),
                 "Original GBM final ensemble", exact=True)
    for role in ("validation", "test"):
        for source in ("original_gbm", "updated_gbm", "updated_fusion", "mean_beats"):
            value = arrays[source + "_" + role]
            require(np.all(value[:, 0] > value[:, 1]), "Raw prediction BP column ordering differs")
    return arrays, sample.ID.to_numpy(dtype=str), alignment


def completed_run(run, config_path, config):
    run = Path(run).resolve()
    manifest = sealed(run / "complete.json")
    require(manifest["status"] == "complete" and manifest["method"] == METHOD
            and manifest["schema_version"] == 1 and manifest["test_rows"] == 401
            and manifest["validation_rows"] == 724, "Comparison completion status differs")
    for name in ("new_model_fits", "model_forward_passes", "optimizer_updates"):
        require(manifest[name] == 0, "Saved-prediction comparison must not execute models")
    for name in ("test_targets_used", "test_performance_available", "submission_upload"):
        require(manifest[name] is False, "Comparison test-data scope differs")
    require(manifest["configuration_sha256"] == hash_file(config_path) == hash_file(run / "configuration.yaml")
            and manifest["protocol_sha256"] == config["protocol"]["sha256"], "Completed configuration/protocol differs")
    verify_files(run, manifest["files"], exact=True, exclusions=("complete.json",))
    verify_files(ROOT, manifest["source_hashes"])
    return manifest


def check_provenance(path, manifest, config_path, config, references, alignment):
    value = read_json(path)
    require(value["source_hashes"] == manifest["source_hashes"] and value["method"] == METHOD
            and value["upstream_commit"] == config["upstream_commit"]
            and value["test_targets_used"] is False and value["test_score_used_for_selection"] is False
            and value["upstream_high17_has_public_leaderboard_informed_origin"] is True,
            "Comparison provenance/scope differs")
    require(value["alignment"] == alignment, "Source alignment provenance differs")
    all_paths = {**references, "configuration": Path(config_path).resolve(),
                 "protocol": resolve_path(config["protocol"]["path"]),
                 "preservation_before": resolve_path(config["preservation_before"]["path"])}
    expected = {name: {"path": str(source.resolve()), "sha256": hash_file(source), "bytes": source.stat().st_size}
                for name, source in all_paths.items()}
    require(value["references"] == value["frozen_inputs"] == expected,
            "Saved input-reference inventory differs")
    require(value["config"] == expected["configuration"] and value["protocol"] == expected["protocol"],
            "Saved configuration reference differs")
    previous = read_json(references["historical_provenance"])
    require(value["selected_development_checkpoints"] == previous["selected_checkpoints"],
            "Historical checkpoint choices changed")
    return value


def compare_numeric_npz(actual, expected, name):
    require(set(actual) == set(expected), "Output array inventory differs: " + name)
    for key, values in expected.items():
        arrays_close(actual[key], values, name + " " + key,
                     exact=(np.asarray(values).dtype.kind in "USiu"))


def verify(run, output, config_path, upstream_root=None):
    run, output, config_path = Path(run).resolve(), Path(output).resolve(), Path(config_path).resolve()
    require(not output.is_relative_to(run), "Verification output must be outside the completed run")
    with output_lock(output):
        require(not output.exists(), "Verification output exists; use a new directory")
        output.mkdir(parents=True)
        started = time.monotonic()
        try:
            config, references = check_config(config_path, upstream_root)
            preservation = science.preservation(resolve_path(config["preservation_before"]["path"]))
            manifest = completed_run(run, config_path, config)
            inputs, sample_ids, alignment = load_bound_inputs(references)
            validate_npz(load_npz(run / "inputs.npz"), inputs, "bound inputs")
            check_provenance(run / "provenance.json", manifest, config_path, config, references, alignment)
            archive_checksums = check_archive_checksums(references["upstream_checksums"])
            expected = independently_recompute(inputs)
            for name in ("selection", "calibration", "metrics"):
                close_values(read_json(run / (name + ".json")), expected[name], "independent " + name)
            compare_numeric_npz(load_npz(run / "predictions.npz"), expected["predictions"], "predictions")
            compare_numeric_npz(load_npz(run / "bootstrap.npz"), expected["bootstrap"], "paired bootstrap")
            submissions, archived = {}, {}
            names = (("sub_blend.csv", "blend_round_corrected", "upstream_standard_csv"),
                     ("sub_blend_aami.csv", "blend_high_bp_1_3", "upstream_high13_csv"),
                     ("sub_blend_stretch_k1_7.csv", "blend_high_bp_1_7", "upstream_high17_csv"))
            for filename, stage, source in names:
                predictions = expected["predictions"]
                submissions[filename] = check_submission(run / "final" / filename, inputs["test_ids"],
                    predictions["test__updated_gbm_mean_beats__" + stage], sample_ids)
                archived[filename] = check_submission(references[source], inputs["test_ids"],
                    predictions["test__updated_gbm_fusion__" + stage], sample_ids)
            parity = read_json(run / "upstream_reproduction.json")
            require(parity == {stage: {"numeric_csv_values_exact": True, "rows": 401}
                               for _, stage, _ in names}, "Recorded upstream parity differs")
            atomic_json(output / "independent_metrics.json", expected["metrics"])
            atomic_json(output / "independent_selection.json", expected["selection"])
            np.savez_compressed(output / "independent_predictions.npz", **expected["predictions"])
            require(completed_run(run, config_path, config) == manifest, "Completed artifacts changed during verification")
            require(science.preservation(resolve_path(config["preservation_before"]["path"])) == preservation,
                    "Historical preservation changed during verification")
            receipt = {"schema_version": 1, "method": METHOD, "status": "passed",
                "created_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.monotonic() - started,
                "run_complete": {"path": str(run / "complete.json"), "sha256": hash_file(run / "complete.json")},
                "identity": {"run": str(run), "complete_sha256": hash_file(run / "complete.json")},
                "configuration_sha256": hash_file(config_path), "protocol_sha256": config["protocol"]["sha256"],
                "verifier_sha256": hash_file(Path(__file__)), "scientific_helper_sha256": hash_file(Path(science.__file__)),
                "source_references_verified": len(references), "input_arrays_verified": len(inputs),
                "prediction_arrays_verified": len(expected["predictions"]), "blend_candidates_per_arm": 11,
                "bootstrap_iterations": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
                "bootstrap_contrasts_verified": 2, "preservation": preservation,
                "archive_checksums": archive_checksums, "archived_submissions": archived,
                "submissions": submissions, "validation_rows": 724, "validation_subjects": 180,
                "test_rows": 401, "test_subjects": 100, "new_model_fits": 0, "model_forward_passes": 0,
                "optimizer_updates": 0, "test_targets_used": False, "test_performance_available": False,
                "submission_upload": False, "evaluation_scope": "development-selection",
                "numerical_tolerance": {"atol": 1e-12, "rtol": 1e-12},
                "files": {path.name: hash_file(path) for path in sorted(output.iterdir()) if path.is_file()}}
            write_receipt(output, receipt)
            return receipt
        except Exception as error:
            import traceback
            failed = {"status": "failed", "error": repr(error), "traceback": traceback.format_exc(),
                      "verifier_sha256": hash_file(Path(__file__)), "new_model_fits": 0, "optimizer_updates": 0}
            atomic_json(output / "failure.json", {**failed, "sha256": hash_json(failed)})
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/methods/att_fusion/updated_gbm_mean_beats_v1.yaml")
    parser.add_argument("--upstream-root", type=Path)
    args = parser.parse_args()
    receipt = verify(args.run, args.output, args.config, args.upstream_root)
    print(json.dumps({key: receipt[key] for key in ("status", "prediction_arrays_verified", "preservation")}, indent=2))
