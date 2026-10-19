#!/usr/bin/env python3
"""Render a checked M5 readout study without fitting, inference or selection."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
READOUTS = ("cls_plus_globals", "cls_only")
VARIANTS = ("matched_global_v1", "temporal_patch_v1")
READOUT_LABELS = {"cls_plus_globals": "CLS + global summaries", "cls_only": "CLS-only"}
VARIANT_LABELS = {VARIANTS[0]: "Global tokens", VARIANTS[1]: "Temporal tokens"}
READOUT_COLORS = {READOUTS[0]: "#2166ac", READOUTS[1]: "#762a83"}
VARIANT_COLORS = {VARIANTS[0]: "#2166ac", VARIANTS[1]: "#d95f02"}
PART_COLORS = {"train": "#2166ac", "validation": "#d95f02"}
POLICIES = ("final", "best_validation_selected")
POLICY_LABELS = {"final": "Primary: final epoch 32", "best_validation_selected": "Secondary: best validation per seed"}
METRICS = ("sbp_mae", "dbp_mae", "weighted_mae")
METRIC_LABELS = {"sbp_mae": "SBP MAE", "dbp_mae": "DBP MAE", "weighted_mae": "Weighted MAE"}
CONTRAST_LABELS = {
    "readout_global": "CLS-only − bypass, global tokens",
    "readout_temporal": "CLS-only − bypass, temporal tokens",
    "tokens_cls_plus_globals": "Temporal − global, bypass readout",
    "tokens_cls_only": "Temporal − global, CLS-only readout",
    "interaction": "Interaction: temporal − global readout effect",
}
EPOCHS = np.arange(1, 33)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _check_seal(value):
    key = "sha256" if "sha256" in value else "manifest_sha256"
    payload = {name: item for name, item in value.items() if name != key}
    actual = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if value.get(key) != actual:
        raise ValueError("Manifest self-checksum differs")


def _checked_directory(study, relative):
    directory = (study / relative).resolve()
    if not directory.is_relative_to(study):
        raise ValueError("Artifact directory escapes the study")
    return directory


def _validate(study):
    manifest = read(study / "manifest.json")
    if manifest.get("status") != "complete" or manifest.get("kind") != "att_fusion_m5_readout_study":
        raise ValueError("A completed M5 readout study is required")
    _check_seal(manifest)
    actual = {str(path.relative_to(study)) for path in study.rglob("*") if path.is_file()}
    if actual != set(manifest["files"]) | {"manifest.json"}:
        raise ValueError("Study artifact inventory differs")
    for name, expected in manifest["files"].items():
        path = _checked_directory(study, name)
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Study checksum differs: {name}")
    keys = {f"{variant}/seed{seed}" for variant in VARIANTS for seed in range(3)}
    if set(manifest["fits"]) != keys or set(manifest["controls"]) != keys:
        raise ValueError("Exactly six new fits and six reused controls are required")
    metrics = read(study / "metrics.json")
    resources = read(study / "resources.json")
    if metrics.get("kind") != "att_fusion_m5_readout_analysis" or metrics.get("stage") != "development_selection":
        raise ValueError("Expected M5 development-selection metrics")
    if not resources.get("control_resources_are_historical"):
        raise ValueError("Reused-control resources must be labelled historical")
    histories, fits = {}, {}
    for key in sorted(keys):
        stage = manifest["fits"][key]
        directory = _checked_directory(study, stage["path"])
        if digest(directory / "manifest.json") != stage["manifest_sha256"]:
            raise ValueError(f"New fit manifest binding differs: {key}")
        fit = read(directory / "manifest.json")
        _check_seal(fit)
        if fit.get("status") != "complete" or fit.get("parameter_count") != 361794:
            raise ValueError(f"Incomplete or unexpected CLS-only model: {key}")
        fits[key] = fit
        histories[("cls_only", key)] = read(directory / "history.json")
        if len(histories[("cls_only", key)]["epochs"]) != 32:
            raise ValueError(f"Expected 32 completed epochs: {key}")
        reference = manifest["controls"][key]
        copied = _checked_directory(study, reference["copied_path"])
        if read(copied / "reference.json") != reference:
            raise ValueError(f"Copied control reference differs: {key}")
        original = Path(reference["source_directory"]).resolve()
        if digest(original / "manifest.json") != reference["manifest_sha256"]:
            raise ValueError(f"Original control manifest differs: {key}")
        for name, expected in reference["checkpoints"].items():
            if Path(name).name != name or digest(original / name) != expected:
                raise ValueError(f"Referenced control checkpoint differs: {key}/{name}")
        for name, field in (("history.json", "history_sha256"), ("predictions.npz", "predictions_sha256")):
            if digest(copied / name) != reference[field] or digest(original / name) != reference[field]:
                raise ValueError(f"Copied/original control artifact differs: {key}/{name}")
        histories[("cls_plus_globals", key)] = read(copied / "history.json")
        if len(histories[("cls_plus_globals", key)]["epochs"]) != 32:
            raise ValueError(f"Expected 32 completed control epochs: {key}")
    return manifest, metrics, resources, histories, fits


def _style(axis, *, epochs=True):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(alpha=.18)
    axis.set_axisbelow(True)
    if epochs:
        axis.set_xticks([1, 8, 16, 24, 32])
        axis.set_xlim(1, 32)
        axis.set_xlabel("Epoch")


def _save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=160)
    fig.savefig(output / f"{name}.svg")
    plt.close(fig)


def _weighted_curves(metrics, output):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True, layout="constrained")
    for row, readout in enumerate(READOUTS):
        for col, variant in enumerate(VARIANTS):
            axis = axes[row, col]
            cell = metrics["readouts"][readout]["variants"][variant]
            for partition, color in PART_COLORS.items():
                for seed in range(3):
                    curve = [epoch[partition]["weighted_mae"] for epoch in cell["per_seed"][str(seed)]["epochs"]]
                    axis.plot(EPOCHS, curve, color=color, alpha=.22, linewidth=.8)
                curve = [epoch[partition]["weighted_mae"] for epoch in cell["ensemble"]["epochs"]]
                axis.plot(EPOCHS, curve, color=color, linewidth=2, label=f"{partition.title()} ensemble")
            axis.set_title(f"{VARIANT_LABELS[variant]} · {READOUT_LABELS[readout]}", fontsize=10)
            axis.set_ylabel("Weighted MAE (mmHg)")
            _style(axis)
            if row == 0 and col == 0:
                axis.legend(fontsize=9)
    fig.suptitle("M5: deterministic five-view training and validation evaluation\nBold: three-seed prediction ensemble · faint: individual seeds", fontsize=13)
    _save(fig, output, "weighted_learning_curves")


def _target_curves(metrics, output):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), sharex=True, layout="constrained")
    for row, variant in enumerate(VARIANTS):
        for col, metric in enumerate(METRICS[:2]):
            axis = axes[row, col]
            for readout in READOUTS:
                epochs = metrics["readouts"][readout]["variants"][variant]["ensemble"]["epochs"]
                for partition, style in (("train", "--"), ("validation", "-")):
                    axis.plot(EPOCHS, [epoch[partition][metric] for epoch in epochs], color=READOUT_COLORS[readout], linestyle=style, linewidth=1.8)
            axis.set_title(f"{VARIANT_LABELS[variant]} · {METRIC_LABELS[metric]}")
            axis.set_ylabel(f"{METRIC_LABELS[metric]} (mmHg)")
            _style(axis)
    handles = [Line2D([0], [0], color=READOUT_COLORS[readout], linestyle=style,
                      label=f"{READOUT_LABELS[readout]} · {partition}")
               for readout in READOUTS for partition, style in (("train", "--"), ("validation", "-"))]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, fontsize=9)
    fig.suptitle("SBP and DBP: three-seed prediction ensembles\nDeterministic five-view evaluation; no postprocessing", fontsize=13)
    _save(fig, output, "target_learning_curves")


def _readout_effects(metrics, output):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    for axis, metric in zip(axes, METRICS):
        for variant in VARIANTS:
            curves = {readout: [epoch["validation"][metric] for epoch in metrics["readouts"][readout]["variants"][variant]["ensemble"]["epochs"]]
                      for readout in READOUTS}
            axis.plot(EPOCHS, np.asarray(curves["cls_only"]) - curves["cls_plus_globals"],
                      color=VARIANT_COLORS[variant], label=VARIANT_LABELS[variant])
        axis.axhline(0, color="#555555", linestyle="--", linewidth=.9)
        axis.set_title(METRIC_LABELS[metric])
        axis.set_ylabel("CLS-only − bypass error (mmHg)")
        _style(axis)
    axes[0].legend(fontsize=9)
    fig.suptitle("Readout effect at each common epoch\nValidation ensembles; negative favors CLS-only; descriptive trajectories", fontsize=13)
    _save(fig, output, "readout_effects")


def _contrast_forest(metrics, output):
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), layout="constrained")
    names = list(CONTRAST_LABELS)
    ys = np.arange(len(names))[::-1]
    for row, metric in enumerate(METRICS):
        for col, policy in enumerate(POLICIES):
            axis = axes[row, col]
            for y, name in zip(ys, names):
                result = metrics["contrasts"][policy][name]
                lo, hi = result["interval95"][metric]
                color = "#762a83" if name == "interaction" else "#2166ac"
                axis.hlines(y, lo, hi, color=color, linewidth=2)
                axis.plot(result["difference"][metric], y, "o", color=color, markersize=5)
            axis.axvline(0, color="#555555", linestyle="--", linewidth=.9)
            axis.set_yticks(ys, labels=[CONTRAST_LABELS[name].replace(", ", "\n") for name in names], fontsize=8)
            axis.set_xlabel(f"Difference in {METRIC_LABELS[metric]} (mmHg)")
            axis.set_title(POLICY_LABELS[policy], fontsize=10)
            axis.set_ylim(-.6, len(names)-.4)
            _style(axis, epochs=False)
    fig.suptitle("Five paired contrasts and pointwise 95% subject-bootstrap intervals\nShared 10,000 subject draws; secondary estimates condition on selected checkpoints", fontsize=13)
    _save(fig, output, "contrasts")


def _learning_rates(histories, output):
    curves = {key: np.asarray([step["learning_rate_used"] for step in value["steps"]]) for key, value in histories.items()}
    reference = next(iter(curves.values()))
    if any(not np.array_equal(value, reference) for value in curves.values()):
        raise ValueError("Actual learning-rate trajectories differ between cells/seeds")
    fig, axis = plt.subplots(figsize=(8.5, 4.3), layout="constrained")
    axis.plot(np.arange(1, len(reference)+1) / (len(reference)/32), reference, color="#2166ac")
    axis.set(title="Shared actual learning-rate schedule", ylabel="Learning rate used", xlabel="Epoch progress")
    _style(axis)
    axis.set_xlim(0, 32)
    axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    _save(fig, output, "learning_rates")


def _optimization_curves(histories, output):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True, layout="constrained")
    for row, readout in enumerate(READOUTS):
        for col, variant in enumerate(VARIANTS):
            axis = axes[row, col]
            for seed, style in enumerate(("-", "--", ":")):
                history = histories[(readout, f"{variant}/seed{seed}")]
                axis.plot(EPOCHS, [epoch["augmented_training_weighted_mae_mmhg"] for epoch in history["epochs"]],
                          color=READOUT_COLORS[readout], linestyle=style, label=f"Seed {seed}")
            axis.set_title(f"{VARIANT_LABELS[variant]} · {READOUT_LABELS[readout]}", fontsize=10)
            axis.set_ylabel("Augmented training error (mmHg)")
            _style(axis)
            if row == 0 and col == 0:
                axis.legend(fontsize=9)
    fig.suptitle("Optimization loss during training\nAugmentation and dropout enabled; separate from deterministic evaluation", fontsize=13)
    _save(fig, output, "optimization_curves")


def _recovery_accounting(study, manifest, histories, fits):
    attempts_total, interruptions, resumed = 0, [], []
    checkpoint_bytes = {name: 0 for name in ("latest.pt", "final.pt", "best.pt")}
    checkpoint_count = 0
    for key, stage in manifest["fits"].items():
        directory = study / stage["path"]
        checkpoints = sorted(path.name for path in directory.glob("*.pt"))
        if checkpoints != sorted(checkpoint_bytes):
            raise ValueError(f"Expected three retained checkpoints per new fit: {key}")
        checkpoint_count += len(checkpoints)
        for name in checkpoint_bytes:
            checkpoint_bytes[name] += (directory / name).stat().st_size
        attempts = read(directory / "attempts.json")
        if len(attempts) != fits[key]["resources"]["attempt_count"]:
            raise ValueError(f"New fit attempt count differs: {key}")
        attempts_total += len(attempts)
        if fits[key]["resumed_from_epoch"]:
            resumed.append({"fit": key, "resumed_after_epoch": fits[key]["resumed_from_epoch"]})
        for attempt in attempts:
            if attempt["status"] != "interrupted":
                continue
            item = {"fit": key, "attempt": attempt["attempt"], "last_committed_epoch": attempt["last_committed_epoch"],
                    "elapsed_seconds": attempt["elapsed_seconds"], "error": attempt.get("error"), "discarded_successful_updates": None}
            match = re.fullmatch(r"ValueError: Canonical sampled training input mismatch at step (\d+); batch and RNG saved", attempt.get("error", ""))
            if match:
                committed = sum(epoch["optimizer_steps"] for epoch in histories[("cls_only", key)]["epochs"]
                                if epoch["epoch"] <= attempt["last_committed_epoch"])
                discarded = int(match.group(1)) - 1 - committed
                if discarded < 0:
                    raise ValueError(f"Impossible discarded update count: {key}")
                item["discarded_successful_updates"] = discarded
            interruptions.append(item)
    control_checkpoint_copies = sum(len(list((study / ref["copied_path"]).rglob("*.pt"))) for ref in manifest["controls"].values())
    if control_checkpoint_copies != 0 or checkpoint_count != 18:
        raise ValueError("M5 must retain 18 new checkpoints and reference rather than copy control checkpoints")
    return {"planned_new_fits": 6, "planned_new_accepted_updates": 8832, "new_fits": len(manifest["fits"]),
            "accepted_new_updates": sum(len(histories[("cls_only", key)]["steps"]) for key in fits),
            "recorded_new_attempts": attempts_total, "caught_interruptions": interruptions, "resumed_fits": resumed,
            "new_checkpoint_files": checkpoint_count, "new_checkpoint_bytes": checkpoint_bytes,
            "control_checkpoint_copies": control_checkpoint_copies,
            "reused_control_fits": len(manifest["controls"])}


def _metric_string(value):
    return f"{value['sbp_mae']:.4f} | {value['dbp_mae']:.4f} | {value['weighted_mae']:.4f}"


def _interval_string(contrast, metric):
    lo, hi = contrast["interval95"][metric]
    return f"{contrast['difference'][metric]:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def render(study, output):
    study, output = Path(study).resolve(), Path(output).resolve()
    if not output.is_relative_to(ROOT / "reports/track1/att_fusion/m5_cls_readout_v1"):
        raise ValueError("Use a fresh reports/track1/att_fusion/m5_cls_readout_v1 child directory")
    if output.exists():
        raise ValueError("Report output exists; use a fresh directory")
    manifest, metrics, resources, histories, fits = _validate(study)
    original_hash = digest(study / "manifest.json")
    recovery = _recovery_accounting(study, manifest, histories, fits)
    storage = {"completed_study_bytes": sum(path.stat().st_size for path in study.rglob("*") if path.is_file()),
               "copied_control_evidence_bytes": sum(path.stat().st_size for ref in manifest["controls"].values()
                                                     for path in (study / ref["copied_path"]).rglob("*") if path.is_file()),
               "new_checkpoint_bytes": sum(recovery["new_checkpoint_bytes"].values())}
    output.mkdir(parents=True, exist_ok=False)
    _weighted_curves(metrics, output)
    _target_curves(metrics, output)
    _readout_effects(metrics, output)
    _contrast_forest(metrics, output)
    _learning_rates(histories, output)
    _optimization_curves(histories, output)

    counts = metrics["counts"]
    lines = ["# M5: CLS-only readout comparison", "",
             f"Exploratory development-selection results: {counts['train_recordings']:,} training recordings and {counts['validation_recordings']:,} validation recordings from {counts['validation_subjects']} validation subjects. Both global-token and temporal-token architectures compare a CLS-only readout against CLS plus five direct global branch summaries.", "",
             "Six new CLS-only fits use seeds 0, 1 and 2, maximum learning rate 0.002 and 32 fixed epochs. Six verified M4-extra models supply the matching bypass controls. All encoders remain jointly trained. Epoch 32 is primary; per-seed best-validation checkpoints are secondary. No control weights are retrained or duplicated here.", "",
             "## Learning curves", "", "![Weighted training and validation curves](weighted_learning_curves.png)", "",
             "Train and validation curves use deterministic five-view evaluation with augmentation and dropout disabled. Bold lines score the mean of the three seed predictions; faint lines show individual seeds. Averaging predictions can cancel over- and underpredictions, so the ensemble MAE need not equal the mean seed MAE.", "",
             "![SBP and DBP curves](target_learning_curves.png)", "",
             "![Readout effect at each epoch](readout_effects.png)", "",
             "Epoch-wise effects are descriptive trajectories. They do not select another common ensemble checkpoint or change the fixed final-epoch comparison.", "",
             "## Primary: final-epoch validation ensembles", "",
             "| Token design | Readout | Epochs by seed 0, 1, 2 | SBP MAE | DBP MAE | Weighted MAE |",
             "|---|---|---|---:|---:|---:|"]
    for variant in VARIANTS:
        for readout in READOUTS:
            cell = metrics["readouts"][readout]["variants"][variant]["ensemble"]
            lines.append(f"| {VARIANT_LABELS[variant]} | {READOUT_LABELS[readout]} | 32, 32, 32 | {_metric_string(cell['final']['validation'])} |")
    lines += ["", "## Secondary: best-validation checkpoint ensembles", "",
              "Each seed selects its own earliest incumbent validation minimum, requiring improvement greater than 1e-9 in weighted MAE. A seed's selected epoch applies to both its training and validation predictions. These ensembles can mix different epochs; reported validation scores and intervals condition on selection using the same labels and are optimistic.", "",
              "| Token design | Readout | Selected epochs by seed 0, 1, 2 | SBP MAE | DBP MAE | Weighted MAE |",
              "|---|---|---|---:|---:|---:|"]
    for variant in VARIANTS:
        for readout in READOUTS:
            best = metrics["readouts"][readout]["variants"][variant]["ensemble"]["best_validation_selected"]
            epochs = ", ".join(str(best["epochs_by_seed"][str(seed)]) for seed in range(3))
            lines.append(f"| {VARIANT_LABELS[variant]} | {READOUT_LABELS[readout]} | {epochs} | {_metric_string(best['validation'])} |")
    lines += ["", "## Paired contrasts and interaction", "", "![Contrast estimates and intervals](contrasts.png)", "",
              "Negative readout effects favor CLS-only; negative token effects favor temporal tokens. The interaction is (CLS-only − bypass with temporal tokens) − (CLS-only − bypass with global tokens). A negative interaction means bypass removal has a more favorable effect with temporal tokens. It does not establish that temporal alignment or attention explains the difference.", "",
              "All intervals use the same 10,000 whole-subject bootstrap draws, retain recording multiplicities, and condition on the fitted models and checkpoint selections. The interaction uses all four cells together within every draw. Intervals are pointwise, without multiplicity correction; they exclude training-seed, learning-rate-selection and checkpoint-selection uncertainty.", "",
              "| Policy | Contrast | SBP difference [95% interval] | DBP difference [95% interval] | Weighted difference [95% interval] |",
              "|---|---|---|---|---|"]
    for policy in POLICIES:
        for name, label in CONTRAST_LABELS.items():
            contrast = metrics["contrasts"][policy][name]
            lines.append(f"| {'Final, primary' if policy == 'final' else 'Best, secondary'} | {label} | " + " | ".join(_interval_string(contrast, metric) for metric in METRICS) + " |")
    lines += ["", "An interval crossing zero does not establish equivalence, CLS sufficiency or noninferiority. No original M4 advancement gate is applied, and this report does not automatically promote a recipe.", "",
              "## Individual seeds", "",
              "| Token design | Readout | Seed | Final SBP MAE | Final DBP MAE | Final weighted MAE | Best epoch | Best SBP MAE | Best DBP MAE | Best weighted MAE |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for variant in VARIANTS:
        for readout in READOUTS:
            for seed in range(3):
                cell = metrics["readouts"][readout]["variants"][variant]["per_seed"][str(seed)]
                lines.append(f"| {VARIANT_LABELS[variant]} | {READOUT_LABELS[readout]} | {seed} | {_metric_string(cell['final']['validation'])} | {cell['best_validation_epoch']} | {_metric_string(cell['best_validation']['validation'])} |")
    lines += ["", "Paired seed differences for every contrast and policy are retained in `metrics.json`. Seeds are optimization replicates, not independent participants.", "",
              "## Training schedule and optimization loss", "", "![Shared actual learning rate](learning_rates.png)", "",
              "All twelve model histories have the same actual update-wise learning rates. Maximum LR 0.002 was selected after the earlier M4 exploration on this same validation split; this is further development-selection evidence, not independent confirmation.", "",
              "![Augmented training loss](optimization_curves.png)", "",
              "The optimization losses include augmentation, modality dropout and network dropout. Their values are kept separate from the deterministic train/validation curves used to inspect generalization.", "",
              "## Parameter and runtime comparison", "",
              "| Readout | Regression head | Active trainable parameters, either token design | Difference from bypass |",
              "|---|---|---:|---:|",
              "| CLS + global summaries | 384 → 96 → 2 | 417,218 | — |",
              "| CLS-only | 64 → 96 → 2 | 361,794 | −55,424 (13.28%) |", "",
              "CLS-only removes the direct global-summary readout and the two projections used exclusively by that route. Components needed for attention remain active. This changes parameter count and capacity; it is not an equal-capacity comparison. Accuracy alone cannot establish an attention or physiological mechanism.", "",
              "| Execution context | Token design | Seed | Training seconds | Monitoring seconds | Recorded attempt seconds | Peak CUDA allocated MiB |",
              "|---|---|---:|---:|---:|---:|---:|"]
    totals = {readout: {key: 0.0 for key in ("committed_training_seconds", "committed_monitoring_seconds", "recorded_attempt_seconds")}
              for readout in READOUTS}
    unknown = {readout: 0 for readout in READOUTS}
    for readout in READOUTS:
        for variant in VARIANTS:
            for seed in range(3):
                key = f"{variant}/seed{seed}"
                resource = manifest["controls"][key]["resources"] if readout == "cls_plus_globals" else fits[key]["resources"]
                for name in totals[readout]:
                    totals[readout][name] += resource[name]
                unknown[readout] += resource["attempts_with_unknown_elapsed"]
                context = "Historical bypass control" if readout == "cls_plus_globals" else "New CLS-only fit"
                lines.append(f"| {context} | {VARIANT_LABELS[variant]} | {seed} | {resource['committed_training_seconds']:.2f} | {resource['committed_monitoring_seconds']:.2f} | {resource['recorded_attempt_seconds']:.2f} | {resource['peak_cuda_allocated_bytes']/2**20:.2f} |")
    lines += ["", "Bypass timings are historical M4 measurements, not newly measured concurrent benchmarks. They are not included in the new M5 compute budget. Allocated CUDA memory is an allocator measurement, not all occupied GPU memory. Committed epoch timings exclude discarded partial epochs; recorded attempts include publication and caught interruptions, with killed-attempt time potentially unknown.", "",
              f"New CLS-only totals: **{totals['cls_only']['committed_training_seconds']:.2f} training seconds**, **{totals['cls_only']['committed_monitoring_seconds']:.2f} monitoring seconds**, and **{totals['cls_only']['recorded_attempt_seconds']:.2f} recorded attempt seconds**. New attempts with unknown elapsed duration: **{unknown['cls_only']}**.", "",
              f"Historical reused-control totals: **{totals['cls_plus_globals']['committed_training_seconds']:.2f} training seconds**, **{totals['cls_plus_globals']['committed_monitoring_seconds']:.2f} monitoring seconds**, and **{totals['cls_plus_globals']['recorded_attempt_seconds']:.2f} recorded attempt seconds**. These are contextual measurements from the preceding experiment.", "",
              "## Storage and technical recovery", "",
              f"The new study occupies **{storage['completed_study_bytes']/2**20:.2f} MiB**. It contains **18 new checkpoints**: final, best-validation and rolling recovery for each of six fits, totaling **{storage['new_checkpoint_bytes']/2**20:.2f} MiB**. The six controls use references to their original weights; **no control checkpoint is duplicated**. Their copied histories, predictions and references occupy **{storage['copied_control_evidence_bytes']/2**20:.2f} MiB** within this study.", "",
              f"Planned new budget: **6 fits / 8,832 accepted updates**. Recorded: **{recovery['new_fits']} new fits / {recovery['accepted_new_updates']:,} accepted updates**, **{recovery['recorded_new_attempts']} attempts**, **{len(recovery['caught_interruptions'])} caught interruptions** and **{len(recovery['resumed_fits'])} resumed fits**. Historical-control and training-only correctness-test compute are separate from this budget.", ""]
    if recovery["caught_interruptions"]:
        lines += ["| Interrupted new fit | Attempt | Last committed epoch | Attempt seconds | Identifiable discarded successful updates |",
                  "|---|---:|---:|---:|---:|"]
        for item in recovery["caught_interruptions"]:
            seconds = "Unknown" if item["elapsed_seconds"] is None else f"{item['elapsed_seconds']:.3f}"
            discarded = "Unknown" if item["discarded_successful_updates"] is None else str(item["discarded_successful_updates"])
            lines.append(f"| {item['fit']} | {item['attempt']} | {item['last_committed_epoch']} | {seconds} | {discarded} |")
        lines += ["", "Resumed fits: " + "; ".join(f"`{item['fit']}` after epoch {item['resumed_after_epoch']}" for item in recovery["resumed_fits"]) + ".", "",
                  "Interrupted-attempt time can include committed work and does not equal wasted time. Canonical-input errors are checked before their failed optimizer update; an identifiable discarded-update count excludes that failed update. Separately preserved diagnostic artifacts are outside this completed-study storage count. This report does not infer an unknown failure cause.", ""]
    else:
        lines += ["No caught training interruptions are recorded among the six new fits.", ""]
    lines += ["## Provenance and interpretation limits", "",
              "The [M5 development results record](../../../../../dev_plans/att_fusion/05b_readout_results.md) contains execution, verification, preservation and any technical incident evidence.", "",
              f"Source study: `{study.relative_to(ROOT)}`.", "",
              f"Study manifest SHA256: `{original_hash}`.", "",
              "All errors are raw recording-level mmHg, with weighted MAE = 0.6 × SBP MAE + 0.4 × DBP MAE. No blending, postprocessing, all-subject refitting or competition-test prediction is performed. Full-precision per-epoch predictions, selected epochs, seed contrasts and bootstrap arrays remain in the completed study. Repeated validation use, checkpoint selection and changed model capacity limit inference; selecting any later recipe requires a separate recorded decision.", ""]
    (output / "README.md").write_text("\n".join(lines))
    if digest(study / "manifest.json") != original_hash:
        raise ValueError("Study manifest changed while rendering")
    receipt = {"kind": "att_fusion_m5_readout_report", "status": "complete",
               "study_manifest_sha256": original_hash, "report_script_sha256": digest(Path(__file__)),
               "training_performed": False, "prediction_performed": False,
               "source_identity": manifest["identity"], "storage": storage,
               "new_and_historical_timing_totals": totals, "recovery_accounting": recovery,
               "files": {path.name: digest(path) for path in sorted(output.iterdir()) if path.is_file()}}
    (output / "report.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.study, args.output)
    print(f"Report written: {args.output}")
