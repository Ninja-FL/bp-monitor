#!/usr/bin/env python3
"""Render curves and an aggregate report from a completed extra M4 study.

This is a read-only presentation of checked artifacts. It never trains,
selects a learning rate, changes a checkpoint, or runs model inference.
"""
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
RATES = {"lr_0p002": .002, "lr_0p004": .004, "lr_0p008": .008}
VARIANTS = ("matched_global_v1", "temporal_patch_v1")
LABELS = {VARIANTS[0]: "Matched global", VARIANTS[1]: "Temporal patch"}
ARCH_COLORS = {VARIANTS[0]: "#2166ac", VARIANTS[1]: "#d95f02"}
PART_COLORS = {"train": "#2166ac", "validation": "#d95f02"}
METRICS = ("sbp_mae", "dbp_mae", "weighted_mae")
EPOCHS = np.arange(1, 33)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _seal(value, key):
    payload = {name: item for name, item in value.items() if name != key}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _validate(study):
    manifest = read(study / "manifest.json")
    if manifest.get("status") != "complete" or manifest.get("kind") != "att_fusion_m4_extra_study":
        raise ValueError("A completed extra M4 study is required")
    seal_key = "manifest_sha256" if "manifest_sha256" in manifest else "sha256"
    if manifest.get(seal_key) != _seal(manifest, seal_key):
        raise ValueError("Study manifest self-checksum differs")
    actual = {str(path.relative_to(study)) for path in study.rglob("*") if path.is_file()}
    if actual != set(manifest["files"]) | {"manifest.json"}:
        raise ValueError("Study file inventory differs")
    for name, expected in manifest["files"].items():
        path = (study / name).resolve()
        if not path.is_relative_to(study) or not path.is_file() or digest(path) != expected:
            raise ValueError(f"Study checksum differs: {name}")
    expected_fits = {f"{rate}/{variant}/seed{seed}" for rate in RATES for variant in VARIANTS for seed in range(3)}
    if set(manifest["fits"]) != expected_fits:
        raise ValueError("Report requires exactly 18 complete fits")
    metrics = read(study / "metrics.json")
    if metrics.get("kind") != "att_fusion_m4_extra_analysis" or metrics.get("stage") != "development_selection":
        raise ValueError("Expected the extra M4 development-selection analysis")
    histories, fit_manifests = {}, {}
    for key, fit in manifest["fits"].items():
        directory = (study / fit["path"]).resolve()
        if not directory.is_relative_to(study) or digest(directory / "manifest.json") != fit["manifest_sha256"]:
            raise ValueError(f"Fit manifest binding differs: {key}")
        histories[key] = read(directory / "history.json")
        fit_manifests[key] = read(directory / "manifest.json")
        if fit_manifests[key].get("status") != "complete" or len(histories[key]["epochs"]) != 32:
            raise ValueError(f"Incomplete fit: {key}")
    return manifest, metrics, histories, fit_manifests


def _style(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(alpha=.18)
    axis.set_axisbelow(True)
    axis.set_xticks([1, 8, 16, 24, 32])
    axis.set_xlim(1, 32)


def _save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=160)
    fig.savefig(output / f"{name}.svg")
    plt.close(fig)


def _weighted_curves(metrics, output):
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True, layout="constrained")
    for row, (rate, lr) in enumerate(RATES.items()):
        for col, variant in enumerate(VARIANTS):
            axis = axes[row, col]
            result = metrics["rates"][rate]["variants"][variant]
            for partition, color in PART_COLORS.items():
                for seed in range(3):
                    values = [epoch[partition]["weighted_mae"] for epoch in result["per_seed"][str(seed)]["epochs"]]
                    axis.plot(EPOCHS, values, color=color, linewidth=.8, alpha=.22)
                values = [epoch[partition]["weighted_mae"] for epoch in result["ensemble"]["epochs"]]
                axis.plot(EPOCHS, values, color=color, linewidth=2, label=f"{partition.title()} ensemble")
            axis.set_title(f"{LABELS[variant]} · maximum LR {lr:g}", fontsize=11)
            axis.set_ylabel("Weighted MAE (mmHg)")
            axis.set_xlabel("Epoch")
            _style(axis)
            if row == 0 and col == 0:
                axis.legend(fontsize=9)
    fig.suptitle("Deterministic five-view evaluation each epoch\nBold: three-seed prediction ensemble · faint: individual seeds", fontsize=13)
    _save(fig, output, "weighted_learning_curves")


def _target_curves(metrics, output):
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True, layout="constrained")
    for row, (rate, lr) in enumerate(RATES.items()):
        for col, (metric, label) in enumerate((("sbp_mae", "SBP"), ("dbp_mae", "DBP"))):
            axis = axes[row, col]
            for variant in VARIANTS:
                epochs = metrics["rates"][rate]["variants"][variant]["ensemble"]["epochs"]
                for partition, style in (("train", "--"), ("validation", "-")):
                    axis.plot(EPOCHS, [epoch[partition][metric] for epoch in epochs],
                              linestyle=style, color=ARCH_COLORS[variant], linewidth=1.8,
                              label=f"{LABELS[variant]} · {partition}")
            axis.set_title(f"{label} · maximum LR {lr:g}")
            axis.set_ylabel(f"{label} MAE (mmHg)")
            axis.set_xlabel("Epoch")
            _style(axis)
    handles = [Line2D([0], [0], color=ARCH_COLORS[variant], linestyle=style,
                      label=f"{LABELS[variant]} · {partition}")
               for variant in VARIANTS for partition, style in (("train", "--"), ("validation", "-"))]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, fontsize=9)
    fig.suptitle("SBP and DBP: three-seed prediction ensembles\nDeterministic five-view evaluation; no postprocessing", fontsize=13)
    _save(fig, output, "target_learning_curves")


def _optimization_curves(histories, output):
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True, layout="constrained")
    for row, (rate, lr) in enumerate(RATES.items()):
        for col, variant in enumerate(VARIANTS):
            axis = axes[row, col]
            for seed, style in enumerate(("-", "--", ":")):
                history = histories[f"{rate}/{variant}/seed{seed}"]
                values = [epoch["augmented_training_weighted_mae_mmhg"] for epoch in history["epochs"]]
                axis.plot(EPOCHS, values, color=ARCH_COLORS[variant], linestyle=style, label=f"Seed {seed}")
            axis.set_title(f"{LABELS[variant]} · maximum LR {lr:g}")
            axis.set_ylabel("Augmented training error (mmHg)")
            axis.set_xlabel("Epoch")
            _style(axis)
            if row == 0 and col == 0:
                axis.legend(fontsize=9)
    fig.suptitle("Optimization loss during training\nAugmentation and dropout enabled; separate from deterministic evaluation", fontsize=13)
    _save(fig, output, "optimization_curves")


def _learning_rates(histories, output):
    fig, axis = plt.subplots(figsize=(9, 4.6), layout="constrained")
    for rate, lr in RATES.items():
        steps = histories[f"{rate}/{VARIANTS[0]}/seed0"]["steps"]
        reference = np.asarray([step["learning_rate_used"] for step in steps])
        for variant in VARIANTS:
            for seed in range(3):
                actual = np.asarray([step["learning_rate_used"] for step in histories[f"{rate}/{variant}/seed{seed}"]["steps"]])
                if not np.array_equal(actual, reference):
                    raise ValueError(f"Learning-rate trajectories disagree within {rate}")
        updates_per_epoch = len(steps) / 32
        axis.plot(np.arange(1, len(steps) + 1) / updates_per_epoch, reference, label=f"Maximum {lr:g}")
    axis.set(xlabel="Epoch progress", ylabel="Learning rate used", title="Actual OneCycle rates at every optimizer update")
    _style(axis)
    axis.set_xlim(0, 32)
    axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axis.legend()
    _save(fig, output, "learning_rates")


def _table_row(lr, variant, endpoint, values, epochs="32, 32, 32"):
    return (f"| {lr:g} | {LABELS[variant]} | {endpoint} | {epochs} | "
            f"{values['sbp_mae']:.4f} | {values['dbp_mae']:.4f} | {values['weighted_mae']:.4f} |")


def _recovery_accounting(study, manifest, histories, fit_manifests):
    """Read attempt records without interpreting unknown exception causes."""
    total_attempts, caught_interruptions, resumed_fits = 0, 0, []
    interruptions = []
    known_discarded_updates = 0
    other_interruptions = 0
    for key, fit in manifest["fits"].items():
        attempts = read(study / fit["path"] / "attempts.json")
        total_attempts += len(attempts)
        if len(attempts) != fit_manifests[key]["resources"]["attempt_count"]:
            raise ValueError(f"Attempt resource accounting differs: {key}")
        resumed_from = fit_manifests[key]["resumed_from_epoch"]
        if resumed_from:
            resumed_fits.append({"fit": key, "resumed_after_epoch": resumed_from})
        for attempt in attempts:
            if attempt["status"] != "interrupted":
                continue
            caught_interruptions += 1
            item = {"fit": key, "attempt": attempt["attempt"],
                    "last_committed_epoch": attempt["last_committed_epoch"],
                    "elapsed_seconds": attempt["elapsed_seconds"], "error": attempt.get("error"),
                    "discarded_successful_updates": None}
            # The canonical-input check runs before the failed batch's update.
            # Its step index and the last committed epoch establish the number
            # of completed updates that were discarded before boundary replay.
            match = re.fullmatch(r"ValueError: Canonical sampled training input mismatch at step (\d+); batch and RNG saved", attempt.get("error", ""))
            if match:
                committed = sum(epoch["optimizer_steps"] for epoch in histories[key]["epochs"]
                                if epoch["epoch"] <= attempt["last_committed_epoch"])
                discarded = int(match.group(1)) - 1 - committed
                if discarded < 0:
                    raise ValueError(f"Impossible discarded-update accounting: {key}")
                item["discarded_successful_updates"] = discarded
                known_discarded_updates += discarded
            else:
                other_interruptions += 1
            interruptions.append(item)
    accepted_updates = sum(len(history["steps"]) for history in histories.values())
    checkpoint_count = sum(len(list((study / fit["path"]).glob("*.pt"))) for fit in manifest["fits"].values())
    if checkpoint_count != 3 * len(manifest["fits"]):
        raise ValueError("Expected exactly rolling, final and best checkpoints per fit")
    return {"planned_fits": 18, "planned_accepted_updates": 26496,
            "completed_fits": len(manifest["fits"]), "accepted_updates": accepted_updates,
            "recorded_attempts": total_attempts, "caught_interruptions": caught_interruptions,
            "resumed_fits": resumed_fits, "interruptions": interruptions,
            "known_discarded_successful_updates": known_discarded_updates,
            "interruptions_without_discarded_update_count": other_interruptions,
            "retained_checkpoints": checkpoint_count,
            "retained_checkpoint_types": ["latest.pt", "final.pt", "best.pt"]}


def render(study, output):
    study, output = Path(study).resolve(), Path(output).resolve()
    if not output.is_relative_to(ROOT / "reports/track1/att_fusion/m4_extra_lr32_v1"):
        raise ValueError("Use the separate reports/track1/att_fusion/m4_extra_lr32_v1 namespace")
    if output.exists():
        raise ValueError("Report output exists; use a fresh directory")
    manifest, metrics, histories, fit_manifests = _validate(study)
    original_manifest_hash = digest(study / "manifest.json")
    read(study / "resources.json")  # Required, provenance-bound resource inventory.
    recovery = _recovery_accounting(study, manifest, histories, fit_manifests)
    output.mkdir(parents=True, exist_ok=False)
    _weighted_curves(metrics, output)
    _target_curves(metrics, output)
    _optimization_curves(histories, output)
    _learning_rates(histories, output)

    storage = {"all_study_bytes": sum(path.stat().st_size for path in study.rglob("*") if path.is_file()),
               "recovery_checkpoint_bytes": sum((study / fit["path"] / "latest.pt").stat().st_size for fit in manifest["fits"].values()),
               "final_model_bytes": sum((study / fit["path"] / "final.pt").stat().st_size for fit in manifest["fits"].values()),
               "best_model_bytes": sum((study / fit["path"] / "best.pt").stat().st_size for fit in manifest["fits"].values())}
    lines = ["# Extra M4 exploration: learning rate and 32-epoch training", "",
             "Development-selection results on the frozen development split. Eighteen new fits compare maximum learning rates 0.002, 0.004 and 0.008 in both architectures, with seeds 0, 1 and 2 and a fixed 32-epoch budget.", "",
             "The primary comparison uses the final epoch. Best-validation checkpoints are retained as a separate secondary analysis; each seed can select a different epoch. Their reported validation scores are optimistic because those same labels selected the checkpoints. No setting is automatically adopted for M5.", "",
             "## Training and validation curves", "",
             "![Weighted learning curves](weighted_learning_curves.png)", "",
             "Both partitions use deterministic five-view prediction with augmentation and dropout disabled. Bold curves score the mean of the three seed predictions; faint curves show individual seeds. This differs from averaging three seed errors.", "",
             "![SBP and DBP curves](target_learning_curves.png)", "",
             "![Actual learning rates](learning_rates.png)", "",
             "The schedule duration is 32 epochs at every rate. Scaling its maximum also scales its initial and minimum learning rates; this experiment tests the scale of the entire schedule.", "",
             "## Primary: final-epoch validation ensembles", "",
             "| Maximum LR | Architecture | Checkpoint policy | Epochs by seed 0, 1, 2 | SBP MAE | DBP MAE | Weighted MAE |",
             "|---:|---|---|---|---:|---:|---:|"]
    for rate, lr in RATES.items():
        for variant in VARIANTS:
            values = metrics["rates"][rate]["variants"][variant]["ensemble"]["final"]["validation"]
            lines.append(_table_row(lr, variant, "Final epoch", values))
    lines += ["", "## Secondary: validation-selected checkpoint ensembles", "",
              "Selection is per seed: a new epoch must improve raw validation weighted MAE by more than 1e-9; otherwise the earlier incumbent is retained. There is no early stopping. These ensembles mix independently selected epochs and do not enter the final-epoch contrasts below.", "",
              "| Maximum LR | Architecture | Checkpoint policy | Epochs by seed 0, 1, 2 | SBP MAE | DBP MAE | Weighted MAE |",
              "|---:|---|---|---|---:|---:|---:|"]
    for rate, lr in RATES.items():
        for variant in VARIANTS:
            result = metrics["rates"][rate]["variants"][variant]["ensemble"]["best_validation_selected"]
            epochs = ", ".join(str(result["epochs_by_seed"][str(seed)]) for seed in range(3))
            lines.append(_table_row(lr, variant, "Best validation per seed", result["validation"], epochs))
    lines += ["", "## Exploratory final-epoch contrasts", "",
              "Each difference is first minus second; negative favors the first condition. The 95% intervals use 10,000 common whole-subject bootstrap draws, retain recording weights and subject multiplicity, and condition on the fitted ensembles. These are pointwise intervals without multiplicity adjustment; they are not independent confirmation, equivalence tests or clinical acceptability claims.", "",
              "| First − second | Weighted MAE difference | Pointwise 95% interval |",
              "|---|---:|---|"]
    for contrast in metrics["contrasts"].values():
        a, b = contrast["first"], contrast["second"]
        label = f"{LABELS[a['variant']]} {RATES[a['rate']]:g} − {LABELS[b['variant']]} {RATES[b['rate']]:g}"
        lo, hi = contrast["interval95"]["weighted_mae"]
        lines.append(f"| {label} | {contrast['difference']['weighted_mae']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    lines += ["", "SBP and DBP contrasts and intervals are saved in the full-precision metrics artifact alongside all bootstrap arrays. The original M4 advancement rule is not applied to this exploratory search.", "",
              "## Individual seeds", "",
              "| Maximum LR | Architecture | Seed | Best validation epoch | Final SBP MAE | Final DBP MAE | Final weighted MAE | Best weighted MAE |",
              "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for rate, lr in RATES.items():
        for variant in VARIANTS:
            for seed in range(3):
                result = metrics["rates"][rate]["variants"][variant]["per_seed"][str(seed)]
                final = result["final"]["validation"]
                lines.append(f"| {lr:g} | {LABELS[variant]} | {seed} | {result['best_validation_epoch']} | {final['sbp_mae']:.4f} | {final['dbp_mae']:.4f} | {final['weighted_mae']:.4f} | {result['best_validation']['validation']['weighted_mae']:.4f} |")
    lines += ["", "## Optimization loss", "", "![Augmented training loss](optimization_curves.png)", "",
              "These batch losses include augmentation and modality/network dropout. They are retained separately and should not be compared directly to deterministic validation error as an overfitting diagnostic.", "",
              "## Runtime and retained storage", "",
              "| Maximum LR | Architecture | Seed | Committed training seconds | Monitoring seconds | Recorded attempt seconds | Peak CUDA allocated MiB |",
              "|---:|---|---:|---:|---:|---:|---:|"]
    totals = {key: 0.0 for key in ("committed_training_seconds", "committed_monitoring_seconds", "recorded_attempt_seconds")}
    unknown_attempts = 0
    for rate, lr in RATES.items():
        for variant in VARIANTS:
            for seed in range(3):
                resource = fit_manifests[f"{rate}/{variant}/seed{seed}"]["resources"]
                for key in totals:
                    totals[key] += resource[key]
                unknown_attempts += resource["attempts_with_unknown_elapsed"]
                cuda = resource["peak_cuda_allocated_bytes"]
                lines.append(f"| {lr:g} | {LABELS[variant]} | {seed} | {resource['committed_training_seconds']:.2f} | {resource['committed_monitoring_seconds']:.2f} | {resource['recorded_attempt_seconds']:.2f} | {cuda / 2**20:.2f} |")
    lines += ["", f"Committed training: **{totals['committed_training_seconds'] / 3600:.3f} hours**; deterministic monitoring: **{totals['committed_monitoring_seconds'] / 3600:.3f} hours**; summed recorded attempts: **{totals['recorded_attempt_seconds'] / 3600:.3f} hours**. Attempts with unknown elapsed duration: **{unknown_attempts}**.", "",
              "Committed timings exclude discarded partial epochs. Recorded attempt timings include caught interruptions and artifact publication; a killed attempt can have unknown duration. Peak CUDA allocation is an allocator measurement, not the GPU's total occupied memory.", "",
              f"Actual completed-study storage: **{storage['all_study_bytes'] / 2**20:.2f} MiB**. Rolling recovery checkpoints: **{storage['recovery_checkpoint_bytes'] / 2**20:.2f} MiB**; final model weights: **{storage['final_model_bytes'] / 2**20:.2f} MiB**; best-validation model weights: **{storage['best_model_bytes'] / 2**20:.2f} MiB**. Histories and predictions remain available for every epoch; epoch model weights are not all retained.", "",
              f"The completed fits retain **{recovery['retained_checkpoints']} checkpoints**, exactly three per fit: one rolling recovery checkpoint, final weights and best-validation weights. Separately preserved technical-diagnostic evidence is outside this completed-study storage count.", "",
              "## Technical recovery accounting", "",
              f"The planned budget was **18 complete fits / 26,496 accepted updates**. The completed artifacts contain **{recovery['completed_fits']} fits / {recovery['accepted_updates']:,} accepted updates**, across **{recovery['recorded_attempts']} recorded attempts**, with **{recovery['caught_interruptions']} caught interruptions** and **{len(recovery['resumed_fits'])} resumed fits**.", ""]
    if recovery["interruptions"]:
        lines += ["| Interrupted fit | Attempt | Last preserved epoch | Interrupted-attempt seconds | Discarded successful updates |",
                  "|---|---:|---:|---:|---:|"]
        for item in recovery["interruptions"]:
            elapsed = "Unknown" if item["elapsed_seconds"] is None else f"{item['elapsed_seconds']:.3f}"
            discarded = "Unknown" if item["discarded_successful_updates"] is None else str(item["discarded_successful_updates"])
            lines.append(f"| {item['fit']} | {item['attempt']} | {item['last_committed_epoch']} | {elapsed} | {discarded} |")
        lines += ["", "Resumed fits: " + "; ".join(f"`{item['fit']}` resumed after epoch {item['resumed_after_epoch']}" for item in recovery["resumed_fits"]) + ".", "",
                  f"Recorded input-check interruptions account for **{recovery['known_discarded_successful_updates']} discarded successful updates** outside the accepted budget. The failed batch itself is checked before its optimizer update. Interrupted-attempt time above includes any already committed work in that attempt and is not a measure of discarded work alone.", "",
                  "The [development results record](../../../../../dev_plans/att_fusion/04c_lr_and_duration_results.md) describes the preserved incident evidence and replay findings. This accounting does not assign a root cause to the input-hash discrepancy; accepted training retained the strict input checks and resumed from its verified epoch boundary.", ""]
    else:
        lines += ["No caught interruptions are recorded in these completed fits.", ""]
    lines += [
              "## Provenance and limits", "",
              f"Source study: `{study.relative_to(ROOT)}`.", "",
              f"Study manifest SHA256: `{original_manifest_hash}`.", "",
              "All scores are raw recording-level MAEs in mmHg, with weighted MAE = 0.6 × SBP MAE + 0.4 × DBP MAE. This uses the reused development-validation split; no competition-test evaluation, blending or postprocessing is performed. A visual plateau or an interval crossing zero does not establish equivalence. Choosing a subsequent common training recipe requires a separate recorded decision.", ""]
    (output / "README.md").write_text("\n".join(lines))
    if digest(study / "manifest.json") != original_manifest_hash:
        raise ValueError("Source study manifest changed while rendering")
    receipt = {"status": "complete", "kind": "att_fusion_m4_extra_report",
               "study_manifest_sha256": original_manifest_hash, "report_script_sha256": digest(Path(__file__)),
               "training_performed": False, "prediction_performed": False,
               "source_identity": manifest["identity"], "storage": storage, "timing_totals": totals,
               "recovery_accounting": recovery,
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
