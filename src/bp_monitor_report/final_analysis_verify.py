"""Independent saved-array verification of Phase 4 processing and uncertainty.

No analysis implementation, model, feature pipeline or fitting API is imported.
Numerical comparisons allow 1e-9 mmHg for floating-point accumulation order;
source identities, recording membership and bootstrap draws remain exact.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from . import neural_verify as provenance


ROOT = Path(__file__).resolve().parents[2]
ATOL = 1e-9
METRICS = ("SBP_MAE", "DBP_MAE", "weighted_MAE")
PARTITIONS = ("train", "validation")
STAGES = ("raw", "subject_average", "round_corrected", "stretch_1p3", "stretch_1p7")
ARMS = ("classical", "neural", "hybrid")
DRAWS = 10000
SEED = 20261022
PHASE3_COMPLETE_SHA256 = "159a9b50d47ea7a1994e19c9e8b7efeb2ad3f4715dab95930c328e5041aa4154"
REQUIRED_SETTINGS = {
    "bootstrap_draws": DRAWS, "bootstrap_seed": SEED, "bootstrap_unit": "whole subject",
    "subject_order": "sorted", "resampled_subjects_per_draw": 180, "metric_weights": [.6, .4],
    "percentiles": [2.5, 97.5], "percentile_method": "linear", "stretch_factors": [1.3, 1.7],
    "selection_changed": False,
    "interval_scope": "conditional pointwise development intervals; not selection-adjusted or training-uncertainty intervals",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, label, tolerance=ATOL):
    actual, expected = np.asarray(actual, np.float64), np.asarray(expected, np.float64)
    require(actual.shape == expected.shape and actual.size and np.isfinite(actual).all()
            and np.isfinite(expected).all(), "Malformed numeric values: " + label)
    difference = float(np.max(np.abs(actual - expected)))
    require(difference <= tolerance, f"Numerical discrepancy in {label}: {difference} > {tolerance}")
    return difference


def grouped_mean(values, subjects):
    """Broadcast each recipient subject's own recording mean; no labels needed."""
    values, subjects = np.asarray(values, np.float64), np.asarray(subjects, str)
    require(values.ndim == 2 and values.shape == (len(subjects), 2) and len(values)
            and np.isfinite(values).all(), "Invalid within-subject averaging inputs")
    averaged = np.empty_like(values)
    for subject in np.unique(subjects):
        indices = np.flatnonzero(subjects == subject)
        averaged[indices] = values[indices].sum(axis=0) / len(indices)
    return averaged


def fit_training_calibration(targets, subjects, rounds):
    """Fit offsets from within-subject training-label deviations only."""
    targets = np.asarray(targets, np.float64)
    rounds = np.asarray(rounds)
    require(rounds.shape == (len(targets),) and np.isfinite(rounds).all()
            and np.all(rounds >= 1) and np.all(rounds == np.floor(rounds)), "Invalid training rounds")
    deviations = targets - grouped_mean(targets, subjects)
    return ({str(int(number)): np.median(deviations[rounds == number], axis=0)
             for number in np.unique(rounds)}, np.median(targets, axis=0))


def processed_stages(raw, subjects, rounds, offsets, medians):
    """Apply one fixed stage sequence to predictions without recipient labels."""
    raw, rounds, medians = np.asarray(raw, np.float64), np.asarray(rounds), np.asarray(medians, np.float64)
    require(rounds.shape == (len(raw),) and medians.shape == (2,), "Invalid stage metadata")
    averaged = grouped_mean(raw, subjects)
    recipient_offsets = np.asarray([offsets.get(str(int(number)), [0., 0.]) for number in rounds], np.float64)
    corrected = averaged + recipient_offsets - grouped_mean(recipient_offsets, subjects)
    result = {"raw": raw, "subject_average": averaged, "round_corrected": corrected}
    for stage, factor in (("stretch_1p3", 1.3), ("stretch_1p7", 1.7)):
        result[stage] = corrected + (factor - 1.) * np.maximum(corrected - medians, 0.)
    return result


def metric_vector(targets, predictions):
    targets, predictions = np.asarray(targets, np.float64), np.asarray(predictions, np.float64)
    require(targets.shape == predictions.shape and targets.ndim == 2 and targets.shape[1] == 2
            and len(targets) and np.isfinite(targets).all() and np.isfinite(predictions).all(),
            "Metrics need aligned finite BP arrays")
    errors = np.abs(predictions - targets).sum(axis=0) / len(targets)
    return np.r_[errors, np.dot(errors, [.6, .4])]


def metric_dict(vector):
    return dict(zip(METRICS, np.asarray(vector).tolist()))


def subject_draws(subjects, draws=DRAWS, seed=SEED):
    unique = np.unique(np.asarray(subjects, str))
    indices = np.random.default_rng(seed).integers(0, len(unique), size=(draws, len(unique)))
    return unique, indices


def bootstrap_errors(targets, predictions, subjects, draws):
    """Use subject multiplicities and recording counts, never subject-MAE means."""
    targets, predictions = np.asarray(targets, np.float64), np.asarray(predictions, np.float64)
    subjects = np.asarray(subjects, str)
    unique = np.unique(subjects)
    draws = np.asarray(draws)
    require(draws.ndim == 2 and draws.shape[1] == len(unique) and draws.dtype.kind in "iu"
            and draws.min() >= 0 and draws.max() < len(unique), "Invalid subject bootstrap draws")
    totals = np.array([np.abs(predictions[subjects == subject] - targets[subjects == subject]).sum(axis=0)
                       for subject in unique])
    counts = np.array([np.count_nonzero(subjects == subject) for subject in unique], np.int64)
    multiplicities = np.array([np.bincount(draw, minlength=len(unique)) for draw in draws], np.int64)
    denominators = multiplicities @ counts
    errors = (multiplicities @ totals) / denominators[:, None]
    return np.column_stack([errors, errors @ np.array([.6, .4])]), counts, denominators


def percentile_interval(samples):
    return np.percentile(samples, [2.5, 97.5], axis=0, method="linear").T


def verify_metric_mapping(actual, expected, label):
    require(set(actual) == set(METRICS), "Metric names differ: " + label)
    return close([actual[key] for key in METRICS], expected, label)


def verify_interval_mapping(actual, expected, label):
    require(set(actual) == set(METRICS), "Interval metric names differ: " + label)
    return close([actual[key] for key in METRICS], expected, label)


def expected_rows(source, offsets, medians):
    """Derive the entire frozen catalog from accepted Phase 3 predictions."""
    rows = {}
    for method in provenance.CLASSICAL:
        rows["raw_classical_" + method] = {part: source[method + "_ensemble_" + part] for part in PARTITIONS}
    for candidate in provenance.CANDIDATES:
        rows["raw_neural_" + candidate + "_main"] = {
            part: source[candidate + "__main__" + part] for part in PARTITIONS}
    for candidate in provenance.CANDIDATES:
        if candidate not in ("N02-01", "N03-01", "N04-01"):
            rows["raw_neural_" + candidate + "_final"] = {
                part: source[candidate + "__final__" + part] for part in PARTITIONS}
    for arm in ARMS:
        stage_partitions = {}
        for part in PARTITIONS:
            classical, neural = source["C09_ensemble_" + part], source["N08-01__main__" + part]
            raw = {"classical": classical, "neural": neural, "hybrid": .6 * classical + .4 * neural}[arm]
            stage_partitions[part] = processed_stages(raw, source[part + "_subjects"], source[part + "_rounds"],
                                                     offsets, medians)
        for stage in STAGES:
            rows[f"selected_{arm}_{stage}"] = {part: stage_partitions[part][stage] for part in PARTITIONS}
    return rows


def expected_contrasts():
    """Pairs are directional: left error minus right error; no reselection."""
    pairs = {}
    for stage in STAGES:
        for component in ("classical", "neural"):
            pairs[(f"selected_hybrid_{stage}", f"selected_{component}_{stage}")] = stage.startswith("stretch")
    for arm in ARMS:
        pairs[(f"selected_{arm}_subject_average", f"selected_{arm}_raw")] = False
        pairs[(f"selected_{arm}_round_corrected", f"selected_{arm}_subject_average")] = False
        for stage in STAGES[3:]:
            pairs[(f"selected_{arm}_{stage}", f"selected_{arm}_round_corrected")] = True
    for baseline in ("C07", "C08"):
        pairs[("raw_classical_C09", "raw_classical_" + baseline)] = False
    return pairs


def bootstrap_all_rows(targets, rows, subjects, draws):
    """One multiplicity matrix preserves pairing across every row and target."""
    subjects = np.asarray(subjects, str)
    unique = np.unique(subjects)
    predictions = np.stack([row["validation"] for row in rows.values()], axis=1)
    errors = np.abs(predictions - np.asarray(targets, np.float64)[:, None, :])
    totals = np.stack([errors[subjects == subject].sum(axis=0) for subject in unique])
    counts = np.array([np.count_nonzero(subjects == subject) for subject in unique], np.int64)
    multiplicities = np.array([np.bincount(draw, minlength=len(unique)) for draw in draws], np.int64)
    denominators = multiplicities @ counts
    bp = (multiplicities @ totals.reshape(len(unique), -1)) / denominators[:, None]
    bp = bp.reshape(len(draws), len(rows), 2)
    return np.concatenate([bp, (.6 * bp[:, :, 0] + .4 * bp[:, :, 1])[:, :, None]], axis=2), counts, denominators


def verify_catalog(catalog, source_metrics):
    for name, entry in catalog["rows"].items():
        if name.startswith("raw_classical_"):
            method = name.removeprefix("raw_classical_")
            expected = {"kind": "raw_classical", "method_id": method, "stage": "raw", "exploratory": False,
                        "policy": "reference" if method == "C00" else "main", "source_key": method + "_ensemble_{partition}",
                        "label": source_metrics["classical"][method]["name"]}
        elif name.startswith("raw_neural_"):
            method, policy = name.removeprefix("raw_neural_").rsplit("_", 1)
            original = source_metrics["candidates"][method]
            expected = {"kind": "raw_neural_" + policy, "method_id": method, "policy": policy, "stage": "raw",
                        "exploratory": False, "source_key": method + "__" + policy + "__{partition}",
                        "label": original["name"], "architecture_id": original["architecture_id"],
                        "condition_id": original["condition_id"], "epochs": original["epochs"][policy],
                        "main_checkpoint_policy": original["main_policy"]}
        else:
            arm, stage = name.removeprefix("selected_").split("_", 1)
            method = {"classical": "C09", "neural": "N08-01", "hybrid": "C09+N08-01_alpha0.4"}[arm]
            source_key = {"classical": "C09_ensemble_{partition}", "neural": "N08-01__main__{partition}",
                          "hybrid": "hybrid__alpha4__{partition}"}[arm]
            expected = {"kind": "selected_pipeline", "arm": arm, "method_id": method, "policy": "main",
                        "stage": stage, "exploratory": stage.startswith("stretch"), "source_key": source_key}
        require(all(entry.get(key) == value for key, value in expected.items()), "Catalog row is mislabeled: " + name)


def verify_saved_math(run, source, source_metrics, selection):
    """Reconstruct outputs from the accepted source, not from saved processing."""
    calibration = provenance.read_json(run / "calibration.json")
    catalog = provenance.read_json(run / "catalog.json")
    metrics = provenance.read_json(run / "metrics.json")
    contrasts = provenance.read_json(run / "contrasts.json")["contrasts"]
    predictions = provenance.load_arrays(run / "predictions.npz")
    bootstrap = provenance.load_arrays(run / "bootstrap.npz")
    require(metrics.get("schema_version") == 1 and metrics.get("study") == "report_comparison_v1"
            and metrics.get("phase") == 4 and metrics.get("target_order") == ["SBP", "DBP"]
            and metrics.get("selection") == selection
            and metrics.get("interval_scope") == REQUIRED_SETTINGS["interval_scope"], "Metric interpretation differs")
    differences = []
    for part in PARTITIONS:
        for field in ("ids", "subjects", "rounds", "targets"):
            key = part + "_" + field
            provenance.exact(predictions[key], source[key], "Frozen source metadata " + key)
    require(calibration["target_order"] == ["SBP", "DBP"], "Calibration target order differs")
    require(calibration.get("validation_labels_used") is False and calibration.get("unknown_round_offset") == [0., 0.]
            and calibration.get("fit_records") == 2896 and calibration.get("fit_subject_count") == 720,
            "Calibration population or unknown-round policy differs")
    provenance.exact(calibration["fit_ids"], source["train_ids"], "Training-only calibration IDs")
    provenance.exact(calibration["fit_subjects"], np.unique(source["train_subjects"]), "Training-only calibration subjects")
    offsets, medians = fit_training_calibration(source["train_targets"], source["train_subjects"], source["train_rounds"])
    require(set(calibration["round_offsets"]) == set(offsets), "Training round coverage differs")
    for number, expected in offsets.items():
        differences.append(close(calibration["round_offsets"][number], expected, "Round offset " + number))
    differences.append(close(calibration["target_medians"], medians, "Training recording medians"))
    expected = expected_rows(source, offsets, medians)
    order = catalog["row_order"]
    require(len(order) == len(set(order)) == 54 and set(order) == set(expected)
            and set(catalog["rows"]) == set(expected) and set(metrics["rows"]) == set(expected),
            "Frozen row coverage differs")
    rows = {name: expected[name] for name in order}
    verify_catalog(catalog, source_metrics)
    expected_keys = {part + "_" + field for part in PARTITIONS for field in ("ids", "subjects", "rounds", "targets")}
    expected_keys.update(name + "__" + part for name in rows for part in PARTITIONS)
    require(set(predictions) == expected_keys, "Saved prediction coverage differs")
    for name, row in rows.items():
        for part in PARTITIONS:
            values = predictions[name + "__" + part]
            require(values.dtype == np.float64, "Prediction dtype is not float64: " + name)
            differences.append(close(values, row[part], name + " " + part))
            differences.append(verify_metric_mapping(metrics["rows"][name][part],
                metric_vector(source[part + "_targets"], row[part]), name + " " + part + " errors"))
    for part in PARTITIONS:
        differences.append(close(rows["selected_hybrid_raw"][part], source["hybrid__alpha4__" + part],
                                 "Frozen Phase 3 hybrid " + part))
    unique, draws = subject_draws(source["validation_subjects"])
    require(len(unique) == 180 and len(source["validation_ids"]) == 724, "Frozen validation population differs")
    provenance.exact(bootstrap["subjects"], unique, "Sorted bootstrap subjects")
    provenance.exact(bootstrap["draw_indices"], draws, "Seeded whole-subject draws")
    require(bootstrap["draw_indices"].dtype == np.int64, "Bootstrap draw dtype differs")
    provenance.exact(bootstrap["row_order"], order, "Bootstrap row order")
    provenance.exact(bootstrap["metric_order"], METRICS, "Bootstrap metric order")
    samples, counts, denominators = bootstrap_all_rows(source["validation_targets"], rows,
                                                     source["validation_subjects"], draws)
    provenance.exact(bootstrap["record_counts"], counts, "Subject recording counts")
    provenance.exact(bootstrap["sample_record_counts"], denominators, "Sampled recording denominators")
    differences.append(close(bootstrap["metrics"], samples, "Paired recording-weighted bootstrap errors"))
    for index, name in enumerate(rows):
        differences.append(verify_interval_mapping(metrics["rows"][name]["validation_ci95"],
            percentile_interval(samples[:, index]), name + " percentile interval"))
    pairs = expected_contrasts()
    require(len(contrasts) == 24 and len({(item["left"], item["right"]) for item in contrasts.values()}) == 24
            and {(item["left"], item["right"]) for item in contrasts.values()} == set(pairs),
            "Required paired contrast coverage differs")
    contrast_order = bootstrap["contrast_order"].tolist()
    require(len(contrast_order) == len(set(contrast_order)) == 24 and set(contrast_order) == set(contrasts),
            "Bootstrap contrast order differs")
    contrast_document = provenance.read_json(run / "contrasts.json")
    provenance.exact(contrast_document["contrast_order"], contrast_order, "Contrast document order")
    require(contrast_document["interval_scope"] == REQUIRED_SETTINGS["interval_scope"], "Contrast interval scope differs")
    contrast_samples = []
    positions = {name: index for index, name in enumerate(rows)}
    for name in contrast_order:
        item = contrasts[name]
        left, right = item["left"], item["right"]
        require(item["exploratory"] is pairs[(left, right)], "Contrast interpretation differs: " + name)
        require(item["direction"] == "negative favours left", "Contrast direction label differs: " + name)
        difference = samples[:, positions[left]] - samples[:, positions[right]]
        contrast_samples.append(difference)
        point = metric_vector(source["validation_targets"], rows[left]["validation"]) - metric_vector(
            source["validation_targets"], rows[right]["validation"])
        differences.append(verify_metric_mapping(item["point"], point, name + " signed point difference"))
        differences.append(verify_interval_mapping(item["ci95"], percentile_interval(difference),
                                                   name + " paired percentile interval"))
    differences.append(close(bootstrap["contrast_differences"], np.stack(contrast_samples, axis=1),
                             "Saved paired difference samples"))
    return {"raw_and_processed_rows": 54, "prediction_arrays": 108, "train_validation_metric_sets": 108,
            "bootstrap_draws": DRAWS, "bootstrap_subjects": len(unique), "error_interval_sets": 54,
            "paired_contrasts": 24, "standard_contrasts": sum(not value for value in pairs.values()),
            "exploratory_contrasts": sum(pairs.values()), "train_only_calibration": "passed",
            "recording_weighted_subject_multiplicity": "passed", "shared_draws_and_linear_percentiles": "passed",
            "maximum_numeric_difference_mmHg": max(differences)}


def verify_coverage(run, source):
    coverage = provenance.read_json(run / "coverage.json")
    require(coverage["schema_version"] == 1 and coverage["unit"] == "mmHg"
            and coverage["train_validation_subject_overlap"] == 0, "Coverage scope differs")
    for part, n_records, n_subjects in (("train", 2896, 720), ("validation", 724, 180)):
        actual = coverage["partitions"][part]
        subjects, rounds, targets = (source[part + "_" + field] for field in ("subjects", "rounds", "targets"))
        require(actual["recordings"] == n_records and actual["subjects"] == n_subjects, "Coverage denominators differ")
        counts = [np.count_nonzero(subjects == subject) for subject in np.unique(subjects)]
        frequencies = {str(number): counts.count(number) for number in sorted(set(counts))}
        round_counts = {str(int(number)): int(np.count_nonzero(rounds == number)) for number in np.unique(rounds)}
        require(actual["recordings_per_subject_frequency"] == frequencies
                and actual["recordings_by_round"] == round_counts, "Coverage distributions differ")
        for index, target in enumerate(("SBP", "DBP")):
            values = targets[:, index]
            expected = {"mean": values.mean(), "population_std": values.std(), "minimum": values.min(),
                        "q25": np.percentile(values, 25, method="linear"), "median": np.median(values),
                        "q75": np.percentile(values, 75, method="linear"), "maximum": values.max()}
            reported = actual["target_summary_recording_weighted"][target]
            require(set(reported) == set(expected), "Coverage target statistics differ")
            close([reported[key] for key in expected], list(expected.values()), part + " coverage " + target)


def verify_sources(run, complete):
    required = {"configuration.json", "source_manifest.json", "catalog.json", "calibration.json", "coverage.json",
                "metrics.json", "contrasts.json", "predictions.npz", "bootstrap.npz", "numerical_warnings.json"}
    require(required <= complete["files"].keys(), "Required Phase 4 artifacts are not completion-bound")
    runtime = provenance.read_json(run / "configuration.json")
    manifest = provenance.read_json(run / "source_manifest.json")
    config_path = provenance.pinned_source(runtime["config_source"], "Frozen analysis configuration")
    config = provenance.read_json(config_path)
    for document in (runtime, manifest, config):
        require(document["schema_version"] == 1 and document["study"] == "report_comparison_v1"
                and document["phase"] == 4, "Phase 4 source schema differs")
    require(runtime["settings"] == config["settings"] == REQUIRED_SETTINGS
            and config["fixed_selection"] == {"classical": "C09", "dnn": "N08-01", "alpha": .4}
            and runtime["pins"] == config["pins"] and runtime["source_files"] == manifest["source_files"],
            "Frozen analysis settings or sources differ")
    require(runtime["selection_changed"] is False and runtime["calibration_fit_population"] == "development training only"
            and runtime["new_model_fits"] == runtime["model_forward_passes"] == 0
            and runtime["calibration_fit_count"] == 1, "Analysis execution scope differs")
    provenance.source_files(manifest["source_files"], "Analysis implementation")
    paths = {name: provenance.pinned_source(reference, "Analysis input " + name)
             for name, reference in runtime["pins"].items()}
    for name in ("protocol", "inventory", "split"):
        require(runtime["pins"][name]["sha256"] == provenance.PINS[name]
                and manifest[name] == runtime["pins"][name], "Frozen protocol input differs: " + name)
    require(set(manifest["inputs"]) == {"phase3"}, "Unexpected analysis input run")
    reference = manifest["inputs"]["phase3"]
    input_run, input_complete, receipt = provenance.accepted_input(reference, "Phase 3")
    require(input_run == provenance.resolve_source(config["input_run"]).resolve()
            == provenance.resolve_source(runtime["input_run"]).resolve()
            and input_complete["phase"] == 3 and input_complete["status"] == "analysis_complete"
            and provenance.hash_file(input_run / "complete.json") == PHASE3_COMPLETE_SHA256,
            "Analysis input differs from the accepted Phase 3 result")
    for key, name in (("complete", "complete.json"), ("predictions", "predictions.npz"), ("metrics", "metrics.json"),
                      ("selection", "selection.json"), ("source_manifest", "source_manifest.json")):
        require(reference[key] == runtime["pins"]["phase3_" + key]
                and paths["phase3_" + key] == input_run / name, "Phase 3 input pin refers to another run: " + key)
    require(reference["verification"] == runtime["pins"]["phase3_verification"], "Phase 3 acceptance pin differs")
    selection = provenance.read_json(input_run / "selection.json")
    require(runtime["selection"] == selection == receipt["selection"]
            and selection["classical"] == "C09" and selection["dnn"] == "N08-01"
            and selection["alpha_index"] == 4 and selection["alpha"] == .4, "Raw component pair or weight changed")
    source = provenance.load_arrays(input_run / "predictions.npz")
    split = provenance.read_json(paths["split"])
    for part, records, subjects in (("train", 2896, 720), ("validation", 724, 180)):
        provenance.exact(source[part + "_ids"], split[part + "_ids"], "Frozen " + part + " identities")
        provenance.exact(source[part + "_subjects"], [identity.split("_")[1] for identity in split[part + "_ids"]],
                         "Frozen " + part + " subject assignments")
        provenance.exact(source[part + "_rounds"], [int(identity.rsplit("_", 1)[1]) for identity in split[part + "_ids"]],
                         "Frozen " + part + " rounds")
        require(len(source[part + "_ids"]) == records and len(np.unique(source[part + "_subjects"])) == subjects,
                "Frozen partition counts differ")
    require(set(source["train_subjects"]).isdisjoint(source["validation_subjects"]), "Training/validation subject overlap")
    return source, provenance.read_json(input_run / "metrics.json"), selection, runtime


def verify(run, output):
    run, output = Path(run).resolve(), Path(output).resolve()
    require(run.is_dir() and not output.exists() and not output.is_relative_to(run)
            and not run.is_relative_to(output), "Verification requires a fresh separate output directory")
    complete = provenance.checked_complete(run / "complete.json", "analysis_complete")
    require(complete.get("study") == "report_comparison_v1" and complete.get("phase") == 4
            and complete["new_model_fits"] == complete["model_forward_passes"] == 0
            and complete["calibration_fit_count"] == 1 and complete["metric_rows"] == 54
            and complete["contrasts"] == 24 and complete["bootstrap_draws"] == DRAWS
            and not (run / "failure.json").exists(), "Phase 4 completion scope differs")
    source, source_metrics, selection, runtime = verify_sources(run, complete)
    checks = verify_saved_math(run, source, source_metrics, selection)
    verify_coverage(run, source)
    require(provenance.checked_complete(run / "complete.json", "analysis_complete") == complete,
            "Analysis artifacts changed during verification")
    result = {"schema_version": 1, "study": "report_comparison_v1", "phase": 4, "status": "passed",
              "run": str(run), "complete_sha256": provenance.hash_file(run / "complete.json"),
              "created_utc": datetime.now(timezone.utc).isoformat(), "new_model_fits": 0, "model_forward_passes": 0,
              "selection": selection, "absolute_tolerance_mmHg": ATOL, "checks": checks,
              "max_prediction_difference": checks["maximum_numeric_difference_mmHg"],
              "source_files": runtime["source_files"], "input_pins": runtime["pins"],
              "verifier_sources": {str(path.relative_to(ROOT)): provenance.hash_file(path) for path in
                                   (Path(__file__), Path(provenance.__file__), ROOT / "scripts/verify_track1_report_analysis.py")},
              "verification_scope": "Independent prediction-stage, training-only calibration, recording-weighted paired bootstrap and interval reconstruction from accepted Phase 3 arrays.",
              "environment": {"numpy": np.__version__}}
    output.mkdir(parents=True)
    (output / "verification.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return result
