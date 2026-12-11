"""Independent saved-array checks for the harmonized fusion comparison.

The analysis implementations are not imported. Provenance helpers and the
independent Phase 4 arithmetic are reused without changing their frozen files.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from . import neural_verify as audit
from . import final_analysis_verify as math


ROOT = Path(__file__).resolve().parents[2]
STUDY = "report_matched_fusion_v1"
PARTITIONS = ("train", "validation")
CANDIDATES = ("N01-01", "N02-02", "N03-02", "N04-02", "N05-01", "N06-01",
              "N07-01", "N08-01", "N09-01", "N10-01")
CLASSICAL = tuple(f"C{i:02d}" for i in range(10))
ATOL = 1e-9


def metric_check(actual, targets, predictions, label):
    return math.verify_metric_mapping(actual, math.metric_vector(targets, predictions), label)


def verify_selection(selection, classical_scores, neural_scores):
    audit.require(selection["tolerance"] == audit.TOLERANCE and selection["classical"] == audit.choose_minimum(classical_scores)
                  and selection["dnn"] == audit.choose_minimum(neural_scores), "Matched component selection differs")
    audit.require(set(neural_scores) == set(CANDIDATES)
                  and selection["best_by_architecture"] == {key[:3]: key for key in CANDIDATES}
                  and selection["candidate_pool"] == list(CANDIDATES)
                  and selection["official_baseline_eligible"] is True, "Matched selection pool differs")


def verify_blends(metrics, arrays, selection):
    audit.require(len(metrics) == 11, "Blend grid inventory differs")
    scores, differences = {}, []
    for index, item in enumerate(metrics):
        alpha = index / 10
        audit.require(item["alpha_index"] == index and item["alpha"] == alpha, "Blend grid order differs")
        for part in PARTITIONS:
            expected = ((1 - alpha) * arrays[selection["classical"] + "_ensemble_" + part]
                        + alpha * arrays[selection["dnn"] + "__main__" + part])
            differences.append(math.close(arrays[f"hybrid__alpha{index}__{part}"], expected, "Raw blend " + str(index)))
            differences.append(metric_check(item[part], arrays[part + "_targets"], expected, "Raw blend score " + str(index)))
            if part == "validation":
                scores[index] = math.metric_vector(arrays[part + "_targets"], expected)[2]
    selected = audit.choose_minimum(scores)
    audit.require(selection["alpha_index"] == selected and selection["alpha"] == selected / 10,
                  "Matched alpha selection differs")
    return differences


def checked_run(run, phase):
    run = Path(run).resolve()
    complete = audit.checked_complete(run / "complete.json", "analysis_complete")
    audit.require(complete.get("study") == STUDY and complete.get("phase") == phase
                  and not (run / "failure.json").exists(), "Unexpected or failed matched-analysis run")
    for name in ("configuration.json", "source_manifest.json", "metrics.json", "predictions.npz"):
        audit.require(name in complete["files"], "Unbound analysis artifact: " + name)
    manifest = audit.read_json(run / "source_manifest.json")
    runtime = audit.read_json(run / "configuration.json")
    for document in (runtime, manifest):
        audit.require(document.get("study") == STUDY and document.get("phase") == phase,
                      "Matched-analysis source identity differs")
    for document in (runtime, manifest):
        if "source_files" in document:
            audit.source_files(document["source_files"], "Matched analysis implementation")
        for label, reference in document.get("pins", {}).items():
            audit.pinned_source(reference, label)
    if "config_source" in runtime:
        audit.pinned_source(runtime["config_source"], "Matched analysis configuration")
    return run, complete, runtime, manifest


def verify_raw_arrays(arrays, metrics, selection, historical, historical_metrics, upstream, upstream_metrics):
    """Reconstruct the ten-condition pool and selection from accepted inputs."""
    split = audit.read_json(ROOT / "reproducibility/track1/subject_holdout_80_20_seed42.json")
    audit.verify_population(arrays, historical, split)
    for part in PARTITIONS:
        for field in ("ids", "subjects", "targets", "rounds"):
            audit.exact(upstream[part + "_" + field], historical[part + "_" + field],
                        "Upstream canonical " + part + " " + field)
    audit.require(set(metrics["classical"]) == set(CLASSICAL)
                  and set(metrics["candidates"]) == set(CANDIDATES), "Matched candidate pool differs")
    differences, classical_scores, neural_scores = [], {}, {}
    for method in CLASSICAL:
        audit.require(metrics["classical"][method]["name"] == historical_metrics["classical"][method]["name"],
                      "Historical classical label changed: " + method)
        for part in PARTITIONS:
            key = method + "_ensemble_" + part
            differences.append(math.close(arrays[key], historical[key], "Unchanged " + key))
            targets = arrays[part + "_targets"]
            differences.append(metric_check(metrics["classical"][method]["ensemble"][part], targets,
                                            arrays[key], key))
            if method != "C00":
                seed_key = method + "_per_seed_" + part
                audit.exact(arrays[seed_key], historical[seed_key], "Unchanged " + seed_key, float64=True)
                differences.append(math.close(arrays[key], arrays[seed_key].mean(axis=0), key + " ensemble"))
                for seed in range(3):
                    differences.append(metric_check(metrics["classical"][method]["per_seed"][str(seed)][part],
                                                    targets, arrays[seed_key][seed], seed_key))
            else:
                differences.append(math.close(arrays[key], np.tile(np.median(arrays["train_targets"], axis=0),
                                               (len(targets), 1)), "Training-median reference"))
        if method != "C00":
            classical_scores[method] = math.metric_vector(arrays["validation_targets"],
                                                          arrays[method + "_ensemble_validation"])[2]
    for method in CANDIDATES:
        item = metrics["candidates"][method]
        source_item = upstream_metrics["candidates"][method] if method == "N02-02" else historical_metrics["candidates"][method]
        seeds = [42, 43, 44] if method == "N01-01" else [0, 1, 2]
        audit.require(item["seeds"] == seeds and item["architecture_id"] == method[:3]
                      and item["epochs"] == source_item["epochs"], "Candidate seed or epoch identity differs: " + method)
        for policy in ("main", "final"):
            for part in PARTITIONS:
                stem = method + "__" + policy + "__"
                seed_key, mean_key = stem + "per_seed_" + part, stem + part
                expected = (np.stack([upstream[f'{"selected" if policy == "main" else "final"}_seed{seed}_{part}']
                                      for seed in seeds]) if method == "N02-02" else historical[seed_key])
                audit.finite_predictions(arrays[seed_key], (3, len(arrays[part + "_ids"]), 2), seed_key)
                audit.exact(arrays[seed_key], expected, seed_key + " source", float64=True)
                differences.append(math.close(arrays[mean_key], expected.mean(axis=0, dtype=np.float64), mean_key))
                for index, seed in enumerate(seeds):
                    differences.append(metric_check(item[policy]["per_seed"][str(seed)][part],
                        arrays[part + "_targets"], expected[index], f"{method} {policy} seed{seed} {part}"))
                differences.append(metric_check(item[policy]["ensemble"][part], arrays[part + "_targets"],
                                                arrays[mean_key], mean_key))
        neural_scores[method] = math.metric_vector(arrays["validation_targets"], arrays[method + "__main__validation"])[2]
    verify_selection(selection, classical_scores, neural_scores)
    audit.require(selection["classical"] == "C09", "Unexpected classical winner in unchanged candidate pool")
    differences.extend(verify_blends(metrics["hybrids"], arrays, selection))
    expected_keys = {part + "_" + field for part in PARTITIONS for field in ("ids", "subjects", "targets", "rounds")}
    expected_keys.update(method + "_ensemble_" + part for method in CLASSICAL for part in PARTITIONS)
    expected_keys.update(method + "_per_seed_" + part for method in CLASSICAL[1:] for part in PARTITIONS)
    expected_keys.update(method + "__" + policy + "__" + suffix + part for method in CANDIDATES
                         for policy in ("main", "final") for suffix in ("", "per_seed_") for part in PARTITIONS)
    expected_keys.update(f"hybrid__alpha{index}__{part}" for index in range(11) for part in PARTITIONS)
    audit.require(set(arrays) == expected_keys, "Matched raw prediction inventory differs")
    return {"classical_configurations": 10, "neural_conditions": 10, "fusion_architectures_common_recipe": 9,
            "official_baseline_references": 1, "blend_weights": 11, "raw_seed_fits": 30,
            "new_model_fits_in_analysis": 0, "maximum_numeric_difference_mmHg": max(differences),
            "canonical_population": "passed", "accepted_source_predictions": "passed",
            "ensemble_and_selection_arithmetic": "passed"}


def final_expected_rows(source, selection, offsets, medians):
    rows = {}
    for method in CLASSICAL:
        rows["raw_classical_" + method] = {part: source[method + "_ensemble_" + part] for part in PARTITIONS}
    for policy in ("main", "final"):
        for method in CANDIDATES:
            rows[f"raw_neural_{method}_{policy}"] = {part: source[f"{method}__{policy}__{part}"] for part in PARTITIONS}
    for arm in math.ARMS:
        partitions = {}
        for part in PARTITIONS:
            classical = source[selection["classical"] + "_ensemble_" + part]
            neural = source[selection["dnn"] + "__main__" + part]
            hybrid = (1. - selection["alpha"]) * classical + selection["alpha"] * neural
            raw = {"classical": classical, "neural": neural, "hybrid": hybrid}[arm]
            partitions[part] = math.processed_stages(raw, source[part + "_subjects"], source[part + "_rounds"], offsets, medians)
        for stage in math.STAGES:
            rows[f"selected_{arm}_{stage}"] = {part: partitions[part][stage] for part in PARTITIONS}
    return rows


def verify_final_catalog(catalog, source_metrics, selection):
    for name, item in catalog["rows"].items():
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
                        "epochs": original["epochs"][policy], "main_checkpoint_policy": original["main_policy"]}
        else:
            arm, stage = name.removeprefix("selected_").split("_", 1)
            source_key = {"classical": selection["classical"] + "_ensemble_{partition}",
                          "neural": selection["dnn"] + "__main__{partition}",
                          "hybrid": f"hybrid__alpha{selection['alpha_index']}__{{partition}}"}[arm]
            expected = {"kind": "selected_pipeline", "arm": arm, "policy": "main", "stage": stage,
                        "exploratory": stage.startswith("stretch"), "source_key": source_key}
        audit.require(all(item.get(key) == value for key, value in expected.items()), "Matched catalog label differs: " + name)


def verify_final_arrays(run, source, source_metrics, selection):
    calibration = audit.read_json(run / "calibration.json")
    catalog = audit.read_json(run / "catalog.json")
    metrics = audit.read_json(run / "metrics.json")
    predictions = audit.load_arrays(run / "predictions.npz")
    bootstrap = audit.load_arrays(run / "bootstrap.npz")
    contrasts_doc = audit.read_json(run / "contrasts.json")
    contrasts = contrasts_doc["contrasts"]
    audit.require(metrics["study"] == STUDY and metrics["phase"] == 4
                  and metrics["selection"] == selection and metrics["target_order"] == ["SBP", "DBP"],
                  "Matched final metric scope differs")
    for part in PARTITIONS:
        for field in ("ids", "subjects", "rounds", "targets"):
            audit.exact(predictions[part + "_" + field], source[part + "_" + field], "Frozen final " + part + " " + field)
    audit.require(calibration["validation_labels_used"] is False and calibration["fit_records"] == 2896
                  and calibration["fit_subject_count"] == 720 and calibration["unknown_round_offset"] == [0., 0.]
                  and calibration["target_order"] == ["SBP", "DBP"], "Calibration population differs")
    audit.exact(calibration["fit_ids"], source["train_ids"], "Calibration training records")
    audit.exact(calibration["fit_subjects"], np.unique(source["train_subjects"]), "Calibration training subjects")
    offsets, medians = math.fit_training_calibration(source["train_targets"], source["train_subjects"], source["train_rounds"])
    audit.require(set(calibration["round_offsets"]) == set(offsets), "Calibration round inventory differs")
    differences = [math.close(calibration["target_medians"], medians, "Training target medians")]
    differences.extend(math.close(calibration["round_offsets"][key], value, "Training round offset " + key)
                       for key, value in offsets.items())
    expected = final_expected_rows(source, selection, offsets, medians)
    order = catalog["row_order"]
    audit.require(len(order) == len(set(order)) == 45 and set(order) == set(expected)
                  and set(catalog["rows"]) == set(expected) and set(metrics["rows"]) == set(expected),
                  "Matched final row inventory differs")
    verify_final_catalog(catalog, source_metrics, selection)
    rows = {name: expected[name] for name in order}
    expected_keys = {part + "_" + field for part in PARTITIONS for field in ("ids", "subjects", "rounds", "targets")}
    expected_keys.update(name + "__" + part for name in rows for part in PARTITIONS)
    audit.require(set(predictions) == expected_keys, "Final prediction key inventory differs")
    for name, row in rows.items():
        for part in PARTITIONS:
            audit.finite_predictions(predictions[name + "__" + part], (len(source[part + "_ids"]), 2), name)
            differences.append(math.close(predictions[name + "__" + part], row[part], name + " " + part))
            differences.append(metric_check(metrics["rows"][name][part], source[part + "_targets"], row[part], name + " " + part))
    unique, draws = math.subject_draws(source["validation_subjects"])
    audit.exact(bootstrap["subjects"], unique, "Bootstrap sorted subjects")
    audit.exact(bootstrap["draw_indices"], draws, "Bootstrap seeded draws")
    audit.exact(bootstrap["row_order"], order, "Bootstrap row order")
    audit.exact(bootstrap["metric_order"], math.METRICS, "Bootstrap metric order")
    samples, counts, denominators = math.bootstrap_all_rows(source["validation_targets"], rows, source["validation_subjects"], draws)
    audit.exact(bootstrap["record_counts"], counts, "Bootstrap subject record counts")
    audit.exact(bootstrap["sample_record_counts"], denominators, "Bootstrap recording denominators")
    differences.append(math.close(bootstrap["metrics"], samples, "Paired bootstrap metrics"))
    for index, name in enumerate(rows):
        differences.append(math.verify_interval_mapping(metrics["rows"][name]["validation_ci95"],
                            math.percentile_interval(samples[:, index]), name + " interval"))
    pairs = math.expected_contrasts()
    audit.require(len(contrasts) == 24 and {(item["left"], item["right"]) for item in contrasts.values()} == set(pairs),
                  "Matched contrast inventory differs")
    contrast_order = bootstrap["contrast_order"].tolist()
    audit.require(len(contrast_order) == len(set(contrast_order)) == 24 and set(contrast_order) == set(contrasts),
                  "Contrast bootstrap order differs")
    audit.exact(contrasts_doc["contrast_order"], contrast_order, "Contrast document order")
    scope = math.REQUIRED_SETTINGS["interval_scope"]
    audit.require(metrics["interval_scope"] == contrasts_doc["interval_scope"] == scope, "Interval interpretation differs")
    positions = {name: index for index, name in enumerate(rows)}
    paired = []
    for name in contrast_order:
        item = contrasts[name]
        left, right = item["left"], item["right"]
        audit.require(item["exploratory"] is pairs[(left, right)] and item["direction"] == "negative favours left",
                      "Contrast interpretation differs: " + name)
        values = samples[:, positions[left]] - samples[:, positions[right]]
        paired.append(values)
        point = math.metric_vector(source["validation_targets"], rows[left]["validation"]) - math.metric_vector(
            source["validation_targets"], rows[right]["validation"])
        differences.append(math.verify_metric_mapping(item["point"], point, name + " point"))
        differences.append(math.verify_interval_mapping(item["ci95"], math.percentile_interval(values), name + " interval"))
    differences.append(math.close(bootstrap["contrast_differences"], np.stack(paired, axis=1), "Saved paired bootstrap differences"))
    math.verify_coverage(run, source)
    return {"raw_and_processed_rows": 45, "prediction_arrays": 90, "train_validation_metric_sets": 90,
            "bootstrap_draws": 10000, "bootstrap_subjects": 180, "error_interval_sets": 45, "paired_contrasts": 24,
            "train_only_calibration": "passed", "recording_weighted_subject_multiplicity": "passed",
            "shared_draws_and_linear_percentiles": "passed", "maximum_numeric_difference_mmHg": max(differences)}


def verify(run, output, stage):
    audit.require(stage in ("raw", "final"), "Unknown matched verification stage")
    phase = 3 if stage == "raw" else 4
    run, complete, runtime, manifest = checked_run(run, phase)
    output = Path(output).resolve()
    audit.require(not output.exists() and not output.is_relative_to(run) and not run.is_relative_to(output),
                  "Verification requires a fresh separate output directory")
    selection = audit.read_json(run / "selection.json") if stage == "raw" else runtime["selection"]
    if stage == "raw":
        audit.require(set(manifest["inputs"]) == {"historical", "upstream"}, "Raw matched input scope differs")
        historical, _, _ = audit.accepted_input(manifest["inputs"]["historical"], "Accepted historical raw comparison")
        upstream, _, _ = audit.accepted_input(manifest["inputs"]["upstream"], "Accepted newly trained upstream FusionNet")
        checks = verify_raw_arrays(audit.load_arrays(run / "predictions.npz"), audit.read_json(run / "metrics.json"), selection,
                                   audit.load_arrays(historical / "predictions.npz"), audit.read_json(historical / "metrics.json"),
                                   audit.load_arrays(upstream / "predictions.npz"), audit.read_json(upstream / "metrics.json"))
    else:
        audit.require(set(manifest["inputs"]) == {"raw"}, "Final matched input scope differs")
        source, _, receipt = audit.accepted_input(manifest["inputs"]["raw"], "Accepted matched raw comparison")
        audit.require(selection == audit.read_json(source / "selection.json") == receipt["selection"],
                      "Final analysis changed raw component selection")
        audit.require(runtime["settings"] == math.REQUIRED_SETTINGS and runtime["selection_changed"] is False,
                      "Final bootstrap or processing settings differ")
        checks = verify_final_arrays(run, audit.load_arrays(source / "predictions.npz"),
                                     audit.read_json(source / "metrics.json"), selection)
    result = {"schema_version": 1, "study": STUDY, "phase": phase, "stage": stage,
              "status": "passed", "run": str(run), "complete_sha256": audit.hash_file(run / "complete.json"),
              "created_utc": datetime.now(timezone.utc).isoformat(), "selection": selection, "checks": checks,
              "new_model_fits": 0, "model_forward_passes": 0, "absolute_tolerance_mmHg": ATOL,
              "source_files": manifest.get("source_files", {}),
              "verifier_sources": {str(path.relative_to(ROOT)): audit.hash_file(path) for path in (
                  Path(__file__), Path(audit.__file__), Path(math.__file__), ROOT / "scripts/verify_track1_matched_analysis.py")},
              "environment": {"numpy": np.__version__}}
    audit.require(audit.checked_complete(run / "complete.json") == complete, "Analysis artifacts changed during verification")
    output.mkdir(parents=True)
    (output / "verification.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return result
