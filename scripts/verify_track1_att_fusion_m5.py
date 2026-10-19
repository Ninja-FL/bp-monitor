#!/usr/bin/env python3
"""Independent M5 acceptance: preserved controls, CLS readout and paired effects."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SPEC = importlib.util.spec_from_file_location("_accepted_m4_audit", ROOT / "scripts/verify_track1_att_fusion_m4_extra.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)

from bp_monitor_att_fusion import data, engine, preparation
from bp_monitor_att_fusion.runtime import atomic_json, hash_file, hash_json, output_lock, read_json

require, finite, metrics, best_epoch = audit.require, audit.finite, audit.metrics, audit.best_epoch
compare_nested, safe_path, sealed = audit.compare_nested, audit.safe_path, audit.sealed
VARIANTS = ("matched_global_v1", "temporal_patch_v1")
READOUTS = ("cls_plus_globals", "cls_only")
POLICIES = ("final", "best_validation_selected")
PARTITIONS = ("train", "validation")
SEEDS = (0, 1, 2)
METRICS = ("sbp_mae", "dbp_mae", "weighted_mae")
COUNTS = {"cls_plus_globals": 417218, "cls_only": 361794}
ATOL = 1e-10


def contrast_specs():
    return {
        "readout_global": (("cls_only", VARIANTS[0], 1), ("cls_plus_globals", VARIANTS[0], -1)),
        "readout_temporal": (("cls_only", VARIANTS[1], 1), ("cls_plus_globals", VARIANTS[1], -1)),
        "tokens_cls_plus_globals": (("cls_plus_globals", VARIANTS[1], 1), ("cls_plus_globals", VARIANTS[0], -1)),
        "tokens_cls_only": (("cls_only", VARIANTS[1], 1), ("cls_only", VARIANTS[0], -1)),
        "interaction": (("cls_only", VARIANTS[1], 1), ("cls_plus_globals", VARIANTS[1], -1),
                        ("cls_only", VARIANTS[0], -1), ("cls_plus_globals", VARIANTS[0], 1)),
    }


def independent_analysis(predictions, targets, subjects, *, draws=10000):
    """Recompute both policies; expand subject draws back to recording rows."""
    require(set(predictions) == set(READOUTS) and set(targets) == set(PARTITIONS), "M5 cell inventory differs")
    require(type(draws) is int and draws > 0 and len(subjects) == len(targets["validation"])
            and all(isinstance(subject, str) and subject for subject in subjects), "Invalid subject bootstrap")
    summary, arrays = {"readouts": {}, "contrasts": {}}, {}
    chosen, cells, seed_metrics = {}, {policy: {} for policy in POLICIES}, {policy: {} for policy in POLICIES}
    for readout in READOUTS:
        require(set(predictions[readout]) == set(VARIANTS), "Both token designs required")
        variants = {}
        for variant in VARIANTS:
            supplied = predictions[readout][variant]
            require(set(supplied) == set(SEEDS) and all(type(seed) is int for seed in supplied), "Exactly seeds 0,1,2 required")
            values, per_seed, selected = {}, {}, {}
            for seed in SEEDS:
                require(set(supplied[seed]) == set(PARTITIONS), "Both prediction partitions required")
                values[seed] = {part: finite(supplied[seed][part], (32, len(targets[part]), 2),
                    f"{readout}/{variant}/{seed}/{part}").astype(np.float64) for part in PARTITIONS}
                epochs = [{"epoch": epoch + 1, **{part: metrics(values[seed][part][epoch], targets[part])
                    for part in PARTITIONS}} for epoch in range(32)]
                best = best_epoch([row["validation"]["weighted_mae"] for row in epochs])
                selected[str(seed)] = best
                per_seed[str(seed)] = {"epochs": epochs, "best_validation_epoch": best,
                    "best_validation": {part: epochs[best - 1][part] for part in PARTITIONS},
                    "final": {part: epochs[-1][part] for part in PARTITIONS}}
                for policy, index in (("final", 31), ("best_validation_selected", best - 1)):
                    seed_metrics[policy][readout, variant, seed] = epochs[index]["validation"]
            ensembles = {part: (values[0][part] + values[1][part] + values[2][part]) / 3 for part in PARTITIONS}
            best_values = {part: sum(values[seed][part][selected[str(seed)] - 1] for seed in SEEDS) / 3 for part in PARTITIONS}
            epochs = [{"epoch": epoch + 1, **{part: metrics(ensembles[part][epoch], targets[part])
                for part in PARTITIONS}} for epoch in range(32)]
            variants[variant] = {"per_seed": per_seed, "ensemble": {"epochs": epochs,
                "final": {part: epochs[-1][part] for part in PARTITIONS},
                "best_validation_selected": {"role": "secondary_validation_selected_not_primary",
                    "epochs_by_seed": selected, **{part: metrics(best_values[part], targets[part]) for part in PARTITIONS}}}}
            for part in PARTITIONS:
                arrays[f"ensembles/{readout}/{variant}/{part}.npy"] = ensembles[part]
                arrays[f"ensembles/{readout}/{variant}/best_{part}.npy"] = best_values[part]
            cells["final"][readout, variant] = ensembles["validation"][-1]
            cells["best_validation_selected"][readout, variant] = best_values["validation"]
            chosen[readout, variant] = selected
        summary["readouts"][readout] = {"active_trainable_parameters_per_model": COUNTS[readout],
            "provenance_role": "reused_verified_m4_extra_controls" if readout == "cls_plus_globals" else "new_m5_fits",
            "variants": variants}
    groups = [np.flatnonzero(np.asarray(subjects) == subject) for subject in sorted(set(subjects))]
    sampled = np.random.default_rng(20261012).integers(0, len(groups), (draws, len(groups)))
    specs = contrast_specs()
    references = [(policy, name, expression) for policy in POLICIES for name, expression in specs.items()]
    errors = {policy: {cell: np.abs(prediction - targets["validation"]) for cell, prediction in values.items()}
              for policy, values in cells.items()}
    row_effects = np.stack([sum(coefficient * errors[policy][readout, variant]
        for readout, variant, coefficient in expression) for policy, name, expression in references])
    bootstrap = np.empty((draws, len(references), 3), dtype=np.float64)
    for index, draw in enumerate(sampled):
        rows = np.concatenate([groups[int(subject)] for subject in draw])
        target_differences = row_effects[:, rows].mean(axis=1, dtype=np.float64)
        bootstrap[index, :, :2] = target_differences
        bootstrap[index, :, 2] = .6 * target_differences[:, 0] + .4 * target_differences[:, 1]
    for index, (policy, name, expression) in enumerate(references):
        cell_metrics = {cell: metrics(prediction, targets["validation"]) for cell, prediction in cells[policy].items()}
        difference = {metric: sum(coefficient * cell_metrics[readout, variant][metric]
            for readout, variant, coefficient in expression) for metric in METRICS}
        per_seed = {str(seed): {metric: sum(coefficient * seed_metrics[policy][readout, variant, seed][metric]
            for readout, variant, coefficient in expression) for metric in METRICS} for seed in SEEDS}
        interval = np.quantile(bootstrap[:, index], [.025, .975], axis=0, method="linear")
        path = f"bootstrap/{policy}/{name}.npy"
        summary["contrasts"].setdefault(policy, {})[name] = {
            "difference": difference, "per_seed": per_seed,
            "interval95": {metric: interval[:, column].tolist() for column, metric in enumerate(METRICS)},
            "expression": [{"readout": readout, "variant": variant, "coefficient": coefficient}
                for readout, variant, coefficient in expression],
            "checkpoint_policy": policy, "bootstrap_array": path,
            "role": "primary_fixed_final_epoch_32" if policy == "final" else "secondary_validation_selected",
            "formal_advancement_gate": None, "automatic_promotion": False}
        arrays[path] = bootstrap[:, index]
    return summary, arrays


def canonical_inputs(bundle, context):
    result = {}
    for seed in SEEDS:
        value = read_json(bundle / "canonical" / f"seed{seed}.json")
        sealed(value, "M5 canonical data")
        source = context["control_study"] / "canonical" / f"seed{seed}.json"
        control = read_json(source)
        sealed(control, "Accepted control canonical data")
        require(value["seed"] == seed and value["prepared_identity"] == context["prepared_manifest"]["identity"]
                and value["control_canonical_sha256"] == hash_file(source) and value["fresh_replay_exact"] is True
                and len(value["batch_hashes"]) == 1472 and value["batch_hashes"] == control["batch_hashes"]
                and value["final_data_generator_sha256"] == control["final_data_generator_sha256"],
                "Canonical inputs do not match the accepted controls")
        result[seed] = value
    return result


def load_predictions(directory, context, label):
    with np.load(directory / "predictions.npz", allow_pickle=False) as saved:
        require(set(saved.files) == set(PARTITIONS), "Unexpected prediction partitions")
        return {part: finite(saved[part], (32, len(context["partitions"][part].ids), 2), f"{label}/{part}", "float32").copy()
                for part in PARTITIONS}


def check_recipe(directory, fit, context, canonical, variant, seed, readout):
    started = read_json(directory / "started.json")
    sealed(started, "Fitting start")
    for value in (started, fit):
        require(value["variant"] == variant and value["seed"] == seed and value["max_lr"] == .002
                and value["epochs"] == 32 and value["qa_training_only"] is False
                and value["backend"] == context["backend"], "Model recipe/backend differs")
    require(started["sha256"] == fit["identity_sha256"] and fit["completed_steps"] == fit["scheduled_steps"] == 1472
            and fit["parameter_count"] == COUNTS[readout] and fit["canonical_sampled_inputs_exact"] is True
            and fit["monitoring_preserved_model_and_rng"] is True, "Model completion/parameter count differs")
    require(started["total_steps"] == 1472 and started["batch_size"] == 64
            and started["target_state"] == context["preprocessing"]
            and started["canonical_batch_hashes_sha256"] == hash_json(canonical["batch_hashes"]),
            "Fitting inputs/target transform differ")
    require(started["optimizer"] == {"name": "AdamW", "weight_decay": .05, "betas": [.9, .999], "eps": 1e-8,
        "amsgrad": False, "gradient_clip_norm": 1.0}
        and started["scheduler"] == {"name": "OneCycleLR", "max_lr": .002, "total_steps": 1472,
            "pct_start": .15, "anneal_strategy": "cos", "cycle_momentum": True,
            "base_momentum": .85, "max_momentum": .95, "div_factor": 25., "final_div_factor": 10000.,
            "three_phase": False}, "Fixed optimizer/scheduler settings differ")
    require(started["best_selection"] == fit["best_selection"] == {
        "metric": "per_fit_validation_weighted_mae", "tolerance": 1e-9, "tie": "earliest_epoch", "early_stopping": False},
        "Checkpoint policy differs across readouts")
    for part in PARTITIONS:
        partition = context["partitions"][part]
        require(started["partitions"][part] == {"ids": list(partition.ids), "subjects": list(partition.subjects),
            "targets_sha256": hashlib.sha256(context["targets_by_partition"][part].tobytes()).hexdigest()},
            "Fit targets or subject/recording order differ")
    return started


def initial_reference(variant, seed):
    from bp_monitor_att_fusion.models import AttFusionNet
    from bp_monitor_att_fusion.readout_models import CLSOnlyFusionNet, shared_state_dict
    # Seed the CPU default generator directly, without touching CUDA/Python/
    # NumPy RNGs; restore its original state after constructing fresh references.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        original = AttFusionNet(variant)
        original_sha = engine.state_dict_sha256(original.state_dict())
        shared_sha = engine.state_dict_sha256(shared_state_dict(original))
        torch.random.default_generator.manual_seed(seed)
        model = CLSOnlyFusionNet(variant, seed=seed)
        new_sha = engine.state_dict_sha256(model.state_dict())
        require(engine.state_dict_sha256(shared_state_dict(model)) == shared_sha, "Fresh shared initialization differs")
        expected = {**model.initialization_record, "initial_shared_state_sha256": shared_sha,
                    "shared_initialization_matches_fresh_control": True}
    return original_sha, new_sha, expected


def check_cls_checkpoints(directory, context, fit, history, predictions):
    expected = {"latest.pt", "best.pt", "final.pt"}
    require({p.name for p in directory.glob("*.pt")} == expected, "Only three retained M5 checkpoints are permitted")
    for name, epoch, selection in (("best.pt", fit["best_epoch"], "best_validation_weighted_mae_earliest_tie"),
                                    ("final.pt", 32, "final_epoch")):
        value = torch.load(directory / name, map_location="cpu", weights_only=False)
        require(value["kind"] == "att_fusion_m5_cls_only_fit_weights" and value["readout"] == "cls_only"
                and value["identity_sha256"] == fit["identity_sha256"] and value["epoch"] == epoch
                and value["selection"] == selection and value["variant"] == fit["variant"]
                and value["seed"] == fit["seed"] and value["max_lr"] == .002
                and value["target_state"] == context["preprocessing"], "M5 checkpoint metadata differs")
        state_sha = engine.state_dict_sha256(value["state_dict"])
        require(state_sha == fit["best_state_sha256" if name == "best.pt" else "final_state_sha256"]
                == history["epochs"][epoch - 1]["model_state_sha256"], "M5 selected weight state differs")
        require(not any(name.startswith(("enc.ecg_r.out.", "enc.ppg_r.out.")) for name in value["state_dict"])
                and tuple(value["state_dict"]["head.1.weight"].shape) == (96, 64),
                "Checkpoint retained bypass-only parameters or wrong head")
        require(all(not tensor.is_floating_point() or bool(torch.isfinite(tensor).all())
                    for tensor in value["state_dict"].values()), "Nonfinite M5 checkpoint")
    receipt = read_json(directory / "latest.json")
    sealed(receipt, "Rolling recovery")
    require(receipt["file_sha256"] == hash_file(directory / "latest.pt") and receipt["epoch"] == 32
            and receipt["identity_sha256"] == fit["identity_sha256"], "Rolling recovery receipt differs")
    latest = torch.load(directory / "latest.pt", map_location="cpu", weights_only=False)
    require(latest["kind"] == "att_fusion_m5_cls_only_fit_recovery" and latest["readout"] == "cls_only"
            and latest["identity_sha256"] == fit["identity_sha256"] and latest["completed_epochs"] == 32
            and latest["variant"] == fit["variant"] and latest["seed"] == fit["seed"]
            and latest["max_lr"] == .002 and latest["target_state"] == context["preprocessing"]
            and latest["history"] == history, "Recovery identity/history differs")
    require(engine.state_dict_sha256(latest["model_state"]) == fit["final_state_sha256"]
            and engine.state_dict_sha256(latest["best_state"]) == fit["best_state_sha256"]
            and latest["best_epoch"] == fit["best_epoch"] and latest["best_score"] == fit["best_validation_weighted_mae"]
            and latest["scheduler_state"]["last_epoch"] == latest["scheduler_state"]["total_steps"] == 1472
            and all(int(state["step"]) == 1472 for state in latest["optimizer_state"]["state"].values()),
            "Recovery optimizer/model selection differs")
    require(set(latest["rng_state"]) == {"python", "numpy", "torch_cpu", "torch_cuda", "data_generator"}
            and latest["rng_state"]["torch_cuda"]
            and engine.tensor_sha256(latest["rng_state"]["data_generator"]) == fit["final_data_generator_sha256"],
            "Full recovery RNG is missing or differs")
    for part in PARTITIONS:
        require(np.array_equal(np.stack(latest["predictions"][part]), predictions[part]), "Recovery predictions differ")


def control_reference(bundle, key, reference, context):
    original = context["controls"][key]
    directory = original["directory"]
    variant, seed = key.split("/")[0], int(key.split("/")[1][4:])
    expected = {"readout": "cls_plus_globals", "variant": variant, "seed": seed, "source_directory": str(directory),
        "manifest_sha256": original["manifest_sha256"], "copied_path": f"controls/{key}",
        "history_sha256": hash_file(directory / "history.json"), "predictions_sha256": hash_file(directory / "predictions.npz"),
        "checkpoints": {name: hash_file(directory / name) for name in ("final.pt", "best.pt", "latest.pt")},
        "resources": original["manifest"]["resources"], "parameter_count": 417218}
    require(reference == expected, "Reused control reference differs from the accepted original")
    copied = safe_path(bundle, reference["copied_path"])
    require(read_json(copied / "reference.json") == reference
            and hash_file(copied / "history.json") == reference["history_sha256"]
            and hash_file(copied / "predictions.npz") == reference["predictions_sha256"]
            and hash_file(directory / "manifest.json") == reference["manifest_sha256"],
            "Control copies or original manifest changed")
    require({p.name for p in copied.iterdir()} == {"reference.json", "history.json", "predictions.npz"},
            "Unexpected copied control artifact inventory")
    return directory


def audit_artifacts(bundle, manifest, context):
    from bp_monitor_att_fusion import readout_engine
    require(manifest["identity"] == context["readout_identity"], "Current source/configuration/control/input identity differs")
    require(context["backend"]["device_type"] == "cuda" and context["backend"]["precision"] == "float32"
            and context["backend"]["deterministic_algorithms"] is True, "Matched deterministic CUDA required")
    require(read_json(bundle / "config.json") == context["readout_config"]
            and read_json(bundle / "preprocessing.json") == context["preprocessing"]
            and read_json(bundle / "environment.json") == {"backend": context["backend"],
                "gpu_inventory": context["study_identity"]["gpu_inventory"],
                "installed_distributions": context["study_identity"]["installed_distributions"]},
            "Saved configuration/preprocessing/environment differs")
    started = read_json(bundle / "started.json")
    sealed(started, "M5 start")
    require(started["identity"] == context["readout_identity"], "M5 root start identity differs")
    audit.verify_rows(bundle, context)
    canonical = canonical_inputs(bundle, context)
    keys = {f"{variant}/seed{seed}" for variant in VARIANTS for seed in SEEDS}
    require(set(manifest["fits"]) == set(manifest["controls"]) == keys, "Six new fits and six controls are required")
    require({str(p.parent.relative_to(bundle)) for p in (bundle / "fits").rglob("manifest.json")} == {f"fits/{key}" for key in keys},
            "Additional or missing newly fitted models")
    predictions = {readout: {variant: {} for variant in VARIANTS} for readout in READOUTS}
    details, maximum = {}, 0.
    for variant in VARIANTS:
        for seed in SEEDS:
            key = f"{variant}/seed{seed}"
            original_sha, new_sha, initialization = initial_reference(variant, seed)
            directories = {"cls_plus_globals": control_reference(bundle, key, manifest["controls"][key], context),
                           "cls_only": safe_path(bundle, manifest["fits"][key]["path"])}
            require(manifest["fits"][key]["path"] == f"fits/{key}", "New fit path differs")
            for readout, directory in directories.items():
                kind = "att_fusion_m4_extra_fit" if readout == "cls_plus_globals" else "att_fusion_m5_cls_only_fit"
                fit = audit.verify_file_manifest(directory, kind, excluded=(".fit.lock",))
                binding = manifest["controls"][key] if readout == "cls_plus_globals" else manifest["fits"][key]
                require(hash_file(directory / "manifest.json") == binding["manifest_sha256"], "Fit manifest binding differs")
                started = check_recipe(directory, fit, context, canonical[seed], variant, seed, readout)
                history = read_json(directory / "history.json")
                values = load_predictions(directory, context, f"{readout}/{key}")
                maximum = max(maximum, audit.verify_history(history, values, context["targets_by_partition"], canonical[seed], fit))
                execution = audit.verify_attempts(directory, fit, history)
                if readout == "cls_only":
                    external = {"study": context["readout_identity"], "readout": "cls_only", "variant": variant,
                        "seed": seed, "max_lr": .002, "canonical_sha256": hash_json(canonical[seed])}
                    require(started["external_identity"] == external
                            and started["external_identity_sha256"] == fit["external_identity_sha256"] == hash_json(external)
                            and started["readout"] == fit["readout"] == history["readout"] == "cls_only"
                            and started["engine_source_sha256"] == fit["engine_source_sha256"] == hash_file(Path(readout_engine.__file__)),
                            "New fit source/readout provenance differs")
                    require(fit["initialization"] == history["initialization"] == initialization
                            and fit["initial_state_sha256"] == new_sha
                            and fit["initial_shared_state_sha256"] == initialization["initial_shared_state_sha256"]
                            and initialization["fresh_control_state_sha256"] == context["controls"][key]["history"]["initial_state_sha256"],
                            "Fresh seeded shared-weight/head initialization proof differs")
                    stage = read_json(bundle / "stages" / f"{variant}_seed{seed}.json")
                    sealed(stage, "Completed new fit stage")
                    require({name: value for name, value in stage.items() if name != "sha256"} == binding,
                            "Completed new fit receipt differs")
                    check_cls_checkpoints(directory, context, fit, history, values)
                    require(execution["attempts"] == 1, "A new M5 technical incident requires a retained independent audit")
                else:
                    require(fit == context["controls"][key]["manifest"] and fit["initial_state_sha256"] == original_sha,
                            "Accepted control model or seeded initialization differs")
                    audit.verify_checkpoint_metadata(directory, context, fit, history, values)
                predictions[readout][variant][seed] = values
                details[f"{readout}/{key}"] = {"directory": str(directory), "manifest_sha256": binding["manifest_sha256"],
                    "best_epoch": fit["best_epoch"], "final_epoch": 32, "parameter_count": COUNTS[readout],
                    "execution": execution, "initialization_control_exact": True}
    return predictions, details, maximum


def replay_checkpoints(context, details, predictions):
    from bp_monitor_att_fusion import exploration_engine, readout_engine
    checks = {}
    for readout in READOUTS:
        loader = exploration_engine if readout == "cls_plus_globals" else readout_engine
        for variant in VARIANTS:
            for seed in SEEDS:
                key = f"{readout}/{variant}/seed{seed}"
                record = details[key]
                directory = Path(record["directory"])
                checks[key] = {}
                for name, epoch in (("final.pt", 32), ("best.pt", record["best_epoch"])):
                    print(f"Independent M5 GPU replay {key}/{name}, epoch {epoch}", flush=True)
                    model = loader.load_checkpoint(directory / name, device=context["backend"]["device"])
                    checks[key][name] = {}
                    for part in PARTITIONS:
                        actual = engine.predict(model, context["partitions"][part], context["preprocessing"],
                                                device=context["backend"]["device"])
                        expected = predictions[readout][variant][seed][part][epoch - 1]
                        require(actual.dtype == np.float32 and np.array_equal(actual, expected),
                                f"Saved {part} prediction replay differs: {key}/{name}")
                        checks[key][name][part] = {"exact": True, "rows": len(actual),
                            "prediction_sha256": engine.tensor_sha256(torch.from_numpy(actual))}
                    del model
    return checks


def verify_report_metadata(report):
    require(report["kind"] == "att_fusion_m5_readout_analysis" and report["stage"] == "development_selection"
            and report["counts"] == {"train_recordings": 2896, "validation_recordings": 724, "validation_subjects": 180,
                "readouts": 2, "variants": 2, "seeds_per_cell": 3, "epochs_per_fit": 32, "models": 12,
                "new_fits": 6, "reused_control_fits": 6, "contrast_definitions": 5, "checkpoint_policies": 2},
            "M5 reporting scope differs")
    require(set(report["contrasts"]) == set(POLICIES)
            and all(set(report["contrasts"][policy]) == set(contrast_specs()) for policy in POLICIES),
            "Exactly five contrasts under both policies are required")
    compare_nested(report, {
        "metric_definition": {"unit": "mmHg", "target_order": ["sbp", "dbp"], "weights": [.6, .4], "postprocessing": "none"},
        "checkpoint_policy": {"primary": "fixed_final_epoch_32", "secondary": "per_seed_best_validation_weighted_mae",
            "selection_tolerance": 1e-9, "identical_policy_across_cells": True, "early_stopping": False,
            "ensemble_epoch_selected": False, "checkpoint_reselected_in_bootstrap": False},
        "design": {"maximum_learning_rate": .002, "active_parameters": COUNTS, "parameter_reduction_cls_only": 55424,
            "equal_capacity_claim": False},
        "bootstrap": {"draws": 10000, "seed": 20261012, "unit": "subject", "subjects_per_draw": 180,
            "subject_order": "sorted_distinct_subject_ids", "replacement": True,
            "weighting": "recordings_with_sampled_subject_multiplicity",
            "same_draws_for_all_cells_contrasts_metrics_and_policies": True,
            "array_columns": list(METRICS), "interval_method": "percentile_2.5_97.5_linear",
            "multiplicity_adjustment": "none_pointwise_intervals"},
        "selection": {"formal_advancement_gate": None, "automatic_promotion": False, "recipe_selected": False}})


def preservation(before_path):
    before = read_json(before_path)
    require(len(before["files"]) == 5076 and len(before["packages"]) == 63, "Unexpected M5 preservation scope")
    for name, digest in before["files"].items():
        require(hash_file(safe_path(ROOT, name)) == digest, f"Protected historical file changed: {name}")
    installed = {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()
                 if not Path(dist.locate_file("")).resolve().is_relative_to(ROOT)}
    require(installed == before["packages"], "Installed environment packages changed")
    return {"files": 5076, "packages": 63, "unchanged": True, "snapshot_sha256": hash_file(before_path)}


def verify_acceptance(bundle, context, source):
    from bp_monitor_att_fusion import readout_study
    source = Path(source).resolve()
    value = read_json(bundle / "cuda_acceptance.json")
    require(value == read_json(source), "Copied M5 CUDA receipt differs")
    require(value["status"] == "passed" and value["sources"] == readout_study.sources() == context["readout_identity"]["sources"]
            and value["backend"] == context["backend"]
            and value["prepared_manifest_sha256"] == hash_file(context["prepared"] / "manifest.json")
            and value["preprocessing_state_sha256"] == context["preprocessing"]["state_sha256"]
            and value["control_manifest_sha256"] == readout_study.CONTROL_SHA256
            and value["total_training_only_fits"] == 6 and value["total_optimizer_updates"] == 24
            and value["script_sha256"] == hash_file(ROOT / "scripts/verify_track1_att_fusion_m5_cuda.py"),
            "M5 prerequisite source/input/backend/control scope differs")
    require(value["scope"] == "training_only_cuda_prerequisite"
            and value["validation_subjects_used_for_fitting_or_monitoring"] is False
            and value["qa_final_scores_not_development_results"] is True
            and set(value["checks"]) == set(VARIANTS), "M5 prerequisite isolation differs")
    for variant in VARIANTS:
        require(value["checks"][variant] == {
            "exact_epoch_boundary_resume": True, "monitoring_on_off_identical_training": True,
            "final_and_best_saved_predictions_exact": True, "checkpoint_file_count_each": 3,
            "shared_initialization_matches_M4": True, "parameter_count": 361794,
            "completed_training_only_fits": 3, "optimizer_updates": 12,
            "intentional_interruption_after_epoch": 1}, "M5 prerequisite replay/recovery checks differ")
    require({str(path.relative_to(source.parent)) for path in source.parent.rglob("*") if path.is_file()}
            == set(value["files"]) | {source.name}, "M5 prerequisite artifact inventory differs")
    require(not any(path.is_symlink() for path in source.parent.rglob("*")), "Prerequisite artifacts contain symbolic links")
    for name, digest in value["files"].items():
        require(hash_file(safe_path(source.parent, name)) == digest, "M5 CUDA prerequisite artifact changed")
    return {"receipt_sha256": hash_file(source), "artifact_files": len(value["files"]),
            "training_only_fits": 6, "updates": 24, "identity_exact": True}


def verify(study, output, *, device="cuda:0", prepared=None, config_path=None, acceptance=None, **paths):
    from bp_monitor_att_fusion import exploration_engine, readout_engine, readout_study, model_runs
    bundle, output = Path(study).resolve(), Path(output).resolve()
    require(not output.exists() or (output.is_dir() and not any(output.iterdir())), "Verification requires a fresh output")
    manifest = audit.verify_file_manifest(bundle, "att_fusion_m5_readout_study")
    prepared = readout_study.DEFAULT_PREPARED if prepared is None else Path(prepared)
    config_path = readout_study.DEFAULT_CONFIG if config_path is None else Path(config_path)
    acceptance = readout_study.DEFAULT_ACCEPTANCE if acceptance is None else Path(acceptance)
    with ExitStack() as guards:
        for module, name in ((engine, "fit_model"), (exploration_engine, "fit_run"), (exploration_engine, "_fit_impl"),
                             (readout_engine, "fit_run"), (readout_engine, "_fit_impl"),
                             (data, "fit_preprocessing"), (preparation, "fit_preprocessing")):
            guards.enter_context(patch.object(module, name, side_effect=AssertionError("M5 verification cannot fit")))
        context = readout_study.load_context(prepared, config_path=config_path, device=device, **paths)
        model_runs._guard_output(output, context, bundle, context["control_study"])
        require(manifest["identity"] == context["readout_identity"], "Study source/input/control identity changed")
        before = ROOT / context["readout_config"]["preservation_before"]
        preserved, prerequisite = preservation(before), verify_acceptance(bundle, context, acceptance)
        control_original = hash_file(context["control_study"] / "manifest.json")
        with output_lock(output):
            require(not output.exists() or (output.is_dir() and not any(output.iterdir())), "Verification output is not fresh")
            predictions, details, history_error = audit_artifacts(bundle, manifest, context)
            expected, arrays = independent_analysis(predictions, context["targets_by_partition"], context["subjects"])
            report = read_json(bundle / "metrics.json")
            verify_report_metadata(report)
            summary_error = compare_nested(report, expected)
            bootstrap_error = audit.verify_array_artifacts(bundle, arrays)
            replays = replay_checkpoints(context, details, predictions)
            require(audit.verify_file_manifest(bundle, "att_fusion_m5_readout_study") == manifest, "M5 study changed during verification")
            require(hash_file(context["control_study"] / "manifest.json") == control_original
                    and preservation(before) == preserved, "Protected controls/history changed during replay")
            output.mkdir(parents=True, exist_ok=True)
            for name, array in arrays.items():
                if name.startswith("bootstrap/"):
                    destination = output / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with destination.open("xb") as handle:
                        np.save(handle, array, allow_pickle=False)
            result = {"schema_version": 1, "kind": "att_fusion_m5_independent_verification", "status": "passed",
                "created_utc": datetime.now(timezone.utc).isoformat(), "study": str(bundle),
                "study_manifest_sha256": hash_file(bundle / "manifest.json"),
                "verification_script_sha256": hash_file(Path(__file__)),
                "shared_audit_source_sha256": hash_file(ROOT / "scripts/verify_track1_att_fusion_m4_extra.py"),
                "new_fits": 6, "reused_control_fits": 6, "models": 12,
                "weight_checkpoints_replayed": 24, "partition_replays": 48,
                "training_performed": False, "preprocessing_fitted": False,
                "original_targets_and_partition_ids_exact": True,
                "control_references_and_copied_predictions_exact": True,
                "shared_initialization_and_private_head_exact": True,
                "canonical_inputs_exact": True, "all_saved_model_predictions_exact": True,
                "maximum_history_metric_difference": history_error, "maximum_summary_metric_difference": summary_error,
                "independent_bootstrap": {"contrast_definitions": 5, "policies": list(POLICIES),
                    "draws_per_contrast_and_policy": 10000, "metrics": list(METRICS),
                    "method": "explicit_sampled_subject_recording_row_expansion",
                    "absolute_tolerance": ATOL, "maximum_array_difference": bootstrap_error},
                "preservation": preserved, "cuda_prerequisite": prerequisite, "backend": context["backend"],
                "model_receipts": details, "checkpoint_replays": replays,
                "files": {str(path.relative_to(output)): hash_file(path) for path in output.rglob("*") if path.is_file()}}
            result["sha256"] = hash_json(result)
            atomic_json(output / "verification.json", result)
            return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--acceptance", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--control-study", type=Path)
    parser.add_argument("--control-verification", type=Path)
    args = parser.parse_args()
    result = verify(args.study, args.output, device=args.device, prepared=args.prepared, config_path=args.config,
        acceptance=args.acceptance, data_root=args.data_root, cache_dir=args.cache, split_path=args.split,
        control_study=args.control_study, control_verification=args.control_verification)
    print(json.dumps({"status": result["status"], "output": str(args.output.resolve())}, indent=2))


if __name__ == "__main__":
    main()
