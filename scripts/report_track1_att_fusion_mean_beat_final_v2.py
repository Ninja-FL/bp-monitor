#!/usr/bin/env python3
"""Render a verified Mean Beats v2 refit report without claiming test accuracy."""
import argparse
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bp_monitor_att_fusion.mean_beat_final_v2 import (
    METHOD, SEEDS, inventory, seal, sealed, verify_completed,
)
from bp_monitor_att_fusion.runtime import atomic_json, hash_file, read_json


def report(run, verification, output):
    run, verification, output = (Path(p).resolve() for p in (run, verification, output))
    if output.exists() or output.is_relative_to(run) or verification.is_relative_to(output):
        raise ValueError("Report requires fresh output separate from its immutable inputs")
    verify_completed(run)
    acceptance = sealed(verification)
    if (acceptance.get("status") != "passed" or acceptance.get("method") != METHOD
            or acceptance["identity"]["complete_sha256"] != hash_file(run / "complete.json")
            or acceptance.get("test_performance_available") is not False
            or not acceptance["preservation"]["all_unchanged"]):
        raise ValueError("Independent verification does not accept this completed v2 run")
    verification_hash = hash_file(verification)
    fits, histories = {}, {}
    for seed in SEEDS:
        directory = run / "fits" / f"seed{seed}"
        fits[str(seed)] = sealed(directory / "manifest.json")
        histories[str(seed)] = read_json(directory / "history.json")
        fit, history = fits[str(seed)], histories[str(seed)]
        if (fit["status"] != "complete" or fit["epochs"] != 11 or fit["completed_steps"] != 627
                or [row["epoch"] for row in history["epochs"]] != list(range(1, 12))
                or any(row["monitoring_status"] != "complete" for row in history["epochs"])):
            raise ValueError("Report requires all fixed-epoch fits and clean training metrics")
    replay = acceptance["separate_saved_pipeline_replay"]
    replay_errors = {seed: {name: value["max_absolute_difference_mmhg"]
        for name, value in comparisons.items()} for seed, comparisons in replay["per_seed"].items()}
    if any(not np.isfinite(error) for comparison in replay_errors.values() for error in comparison.values()):
        raise ValueError("Invalid accepted replay error")
    with np.load(run / "final/test_predictions.npz", allow_pickle=False) as saved:
        summaries = {}
        for stage in ("blend_round_corrected", "blend_high_bp"):
            values = saved["stage_" + stage]
            summaries[stage] = {target: {"minimum": float(values[:, index].min()),
                "mean": float(values[:, index].mean()), "maximum": float(values[:, index].max())}
                for index, target in enumerate(("SBP", "DBP"))}
    output.mkdir(parents=True)
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6), layout="constrained")
    colors = plt.get_cmap("tab10").colors
    for index, seed in enumerate(SEEDS):
        history = histories[str(seed)]
        epochs = [row["epoch"] for row in history["epochs"]]
        common = {"color": colors[index], "label": str(seed)}
        axes[0].plot(epochs, [row["augmented_training_weighted_mae_mmhg"] / 12
                             for row in history["epochs"]], marker="o", markersize=3, **common)
        axes[1].plot(epochs, [row["train"]["weighted_mae"] for row in history["epochs"]],
                     marker="o", markersize=3, **common)
        axes[2].plot([row["step"] for row in history["steps"]],
                     [row["learning_rate_used"] for row in history["steps"]], alpha=.7, **common)
    axes[0].set(title="Augmented training loss", xlabel="Completed epoch",
                ylabel="Weighted absolute loss (standardized)", xticks=[1, 3, 5, 7, 9, 11])
    axes[1].set(title="Clean five-view training MAE", xlabel="Completed epoch",
                ylabel="Weighted MAE (mmHg)", xticks=[1, 3, 5, 7, 9, 11])
    axes[2].set(title="First 627 of 1,824 scheduled updates", xlabel="Optimizer update",
                ylabel="Learning rate used")
    axes[0].legend(title="Seed", fontsize=8, ncol=2)
    axes[2].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    for axis in axes:
        axis.grid(alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Mean Beats full-data refit · five fresh seeds · fixed epoch 11", fontsize=13)
    fig.savefig(output / "training_curves.png", dpi=180, bbox_inches="tight")
    fig.savefig(output / "training_curves.pdf", bbox_inches="tight")
    plt.close(fig)

    def link(path):
        return os.path.relpath(path, output)

    preservation = acceptance["preservation"]
    text = ["# Mean Beats hybrid — v2 full-data refit", "",
        "Five fresh Mean Beats networks were refitted on **900 labelled subjects / 3,620 recordings**. "
        "Both requested **401-row** competition-test submissions passed independent verification. "
        "No test labels, leaderboard feedback or uploads were used.", "",
        "| Submission | Postprocessing |", "|---|---|",
        f"| [Standard: sub_blend.csv]({link(run / 'final/sub_blend.csv')}) | 0.7 Mean Beats + 0.3 LightGBM, subject averaging and full-training round correction |",
        f"| [High-BP: sub_blend_aami.csv]({link(run / 'final/sub_blend_aami.csv')}) | Same standard pipeline plus fixed 1.3 stretch above full-training target medians |", "",
        "The unchanged scientific recipe uses seeds **1000–1004**, **11 fixed epochs** per seed, batch size 64 "
        "and **3,135 total updates** (627 per model). The learning-rate schedule retains the first 11 epochs "
        "of the original 32-epoch OneCycle schedule, with maximum LR **0.002**. Eleven epochs is the "
        "previously selected median of development best epochs 11/23/9; no checkpoint selection occurs "
        "during this full-data application.", "",
        "The exact original full-data LightGBM ensemble is reused: five SBP/DBP pairs with seeds 0–4. "
        "Accepted full-training preprocessing, target means and scale 12 are reused, along with the "
        "frozen blend weight and upstream postprocessing. All neural fits started afresh; no completed "
        "or interrupted v1 neural checkpoint enters this ensemble.", "",
        "## Training curves and resources", "",
        "![Training curves](training_curves.png)", "",
        "These are **training metrics**, not validation or test scores. Former development-validation "
        "subjects are included in final fitting. Augmented loss is in standardized target units; clean "
        "training MAE averages five inference views. The five learning-rate curves overlap because "
        "their schedules are identical. [PDF figure](training_curves.pdf).", "",
        "| Seed | Train SBP MAE | Train DBP MAE | Train weighted MAE | Updates | Recorded fit minutes | Peak GPU MiB |",
        "|---:|---:|---:|---:|---:|---:|---:|"]
    for seed, fit in fits.items():
        metrics, resources = fit["final_training_metrics"], fit["resources"]
        text.append(f"| {seed} | {metrics['sbp_mae']:.4f} | {metrics['dbp_mae']:.4f} | "
            f"{metrics['weighted_mae']:.4f} | {fit['completed_steps']} | "
            f"{resources['recorded_attempt_seconds'] / 60:.2f} | "
            f"{resources['peak_cuda_allocated_bytes'] / (1024 ** 2):.1f} |")
    attempts = sum(fit["resources"]["attempt_count"] for fit in fits.values())
    unknown = sum(fit["resources"]["attempts_with_unknown_elapsed"] for fit in fits.values())
    text += ["", f"The five fits record **{attempts} execution attempts**; **{unknown}** have unknown elapsed time. "
        "Recorded fit time includes clean monitoring and checkpoint work; separate preparation, final inference "
        "and acceptance time are excluded. Committed training and monitoring times are retained in the "
        "machine-readable summary and each seed manifest.", "",
        "## Prediction replay and preservation", "",
        "A separate saved-model replay performs no fitting. It checks finite unrounded predictions "
        f"with the prospectively fixed rule `abs(actual-reference) <= {replay['atol_mmhg']:g} + "
        f"{replay['rtol']:g} * abs(reference)` in mmHg. The table reports the maximum absolute difference "
        "for each seed; individual-view outputs are converted into mmHg before comparison.", "",
        "| Seed | Train predictions | Test predictions | Train views | Test views |",
        "|---:|---:|---:|---:|---:|"]
    for seed in map(str, SEEDS):
        values = replay_errors[seed]
        text.append(f"| {seed} | {values['train']:.8g} | {values['test']:.8g} | "
                    f"{values['train_views']:.8g} | {values['test_views']:.8g} |")
    csv_matches = replay["submission_bytes_match_training_output"]
    equality = "; ".join(f"`{name}`: {'identical bytes' if matched else 'different rounding bytes'}"
                         for name, matched in csv_matches.items())
    text += ["", "Submission replay comparison: " + equality + ". Each output is independently checked "
        "against its own unrounded predictions and official ID order, even when permitted numerical "
        "replay differences straddle a two-decimal rounding boundary.", "",
        f"Historical preservation passed for **{preservation['protected_files']:,} files** and "
        f"**{preservation['installed_distributions']} installed distributions**. Independent acceptance "
        "also reconstructs full-training preprocessing, the schedule prefix, view/seed averaging, "
        "all postprocessing stages and official submission formatting.", ""]
    tests = acceptance.get("tests")
    if tests:
        text += [f"Bound automated-test results: `{tests}`.", ""]
    text += ["## Execution policy", "",
        "Version 2 separates optional exact numerical diagnostics from ordinary training. File checksums, "
        "recording/target alignment, schema, masks and finite-value checks remain mandatory. A completed "
        "epoch's recovery state is committed before clean training monitoring; exact batch replay is a "
        "separate diagnostic command. Saved-model replay and independent acceptance remain separate "
        "required completion checks.", "",
        "Historical BS1–BS4 and M6 development implementations/results, original submissions and the "
        "interrupted v1 final run are preserved. This execution-policy change does not establish the "
        "cause of earlier numerical discrepancies or native crashes. The completed development comparison "
        "remains **6.4282** weighted MAE for Mean Beats hybrid versus **6.5876** for the original FusionNet "
        "hybrid; those scores describe development fits, not these refitted models' test performance.", "",
        "## Test prediction ranges", "",
        "Competition-test labels are unavailable. The following are output summaries, **not test MAE or accuracy**.", "",
        "| Output | Target | Minimum | Mean | Maximum |", "|---|---|---:|---:|---:|"]
    for stage, targets in summaries.items():
        for target, values in targets.items():
            text.append(f"| {stage} | {target} | {values['minimum']:.2f} | {values['mean']:.2f} | {values['maximum']:.2f} |")
    text += ["", "## Records", "",
        f"- [Scientific recipe]({link(ROOT / 'dev_plans/att_fusion/07_mean_beat_final_refit.md')})",
        f"- [V2 execution policy]({link(ROOT / 'dev_plans/att_fusion/09_training_diagnostics_separation.md')})",
        f"- [Saved pipeline bundle]({link(run / 'final/bundle.json')})",
        f"- [Independent verification]({link(verification)})",
        f"- [Separate prediction replay]({link(Path(replay['path']) / 'replay.json')})",
        f"- [Preserved v1 execution record]({link(ROOT / 'dev_plans/att_fusion/08_mean_beat_final_results.md')})",
        "- [Machine-readable report summary](summary.json)", ""]
    (output / "README.md").write_text("\n".join(text))
    atomic_json(output / "summary.json", {"method": METHOD, "test_performance_available": False,
        "test_prediction_summaries": summaries, "replay_errors_mmhg": replay_errors,
        "submission_bytes_match_training_output": csv_matches, "preservation": preservation,
        "training_metrics": {seed: value["final_training_metrics"] for seed, value in fits.items()},
        "resources": {seed: value["resources"] for seed, value in fits.items()}})
    verify_completed(run)
    if hash_file(verification) != verification_hash:
        raise ValueError("Independent verification changed during report rendering")
    result = seal({"schema_version": 2, "status": "complete", "method": METHOD,
        "kind": "mean_beat_final_v2_report", "run_complete_sha256": hash_file(run / "complete.json"),
        "verification_sha256": verification_hash, "renderer_sha256": hash_file(__file__),
        "files": inventory(output)})
    atomic_json(output / "manifest.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "verification", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report(args.run, args.verification, args.output)
    print("Report complete:", args.output)
