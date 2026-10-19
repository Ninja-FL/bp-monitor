#!/usr/bin/env python3
"""Render the independently verified updated-LightGBM / Mean Beats comparison."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bp_monitor_att_fusion.runtime import atomic_json, hash_file, hash_json, read_json

ARMS = ("original_gbm_mean_beats", "updated_gbm_fusion", "updated_gbm_mean_beats")
LABELS = {
    "original_gbm_mean_beats": "Original GBM + Mean Beats",
    "updated_gbm_fusion": "Updated GBM + FusionNet",
    "updated_gbm_mean_beats": "Updated GBM + Mean Beats",
}
COLORS = dict(zip(ARMS, ("#68788a", "#2464a8", "#009e73")))
METRICS = ("SBP_MAE", "DBP_MAE", "weighted_MAE")
METRIC_LABELS = dict(zip(METRICS, ("SBP MAE", "DBP MAE", "Weighted MAE")))
STAGES = (
    "gbm_raw", "fusion_raw", "blend_raw", "gbm_subject_average",
    "fusion_subject_average", "blend_subject_average", "blend_round_corrected",
    "blend_high_bp_1_3", "blend_high_bp_1_7",
)
STAGE_LABELS = dict(zip(STAGES, (
    "LightGBM · raw", "Neural network · raw", "Blend · raw",
    "LightGBM · subject averaged", "Neural network · subject averaged",
    "Blend · subject averaged", "Standard blend · round corrected",
    "High-BP alternative · stretch 1.3", "High-BP alternative · stretch 1.7",
)))
PRIMARY_STAGE = "blend_round_corrected"
CONTRASTS = ("primary", "secondary")
REFERENCES = {"primary": "updated_gbm_fusion", "secondary": "original_gbm_mean_beats"}
CONTRAST_LABELS = {
    "primary": "Primary: replace FusionNet\n(updated GBM held fixed)",
    "secondary": "Secondary: replace original GBM\n(Mean Beats held fixed)",
}
CANDIDATE = "updated_gbm_mean_beats"
SUBMISSIONS = (
    ("sub_blend.csv", "Standard", "Subject averaging and recording-round correction"),
    ("sub_blend_aami.csv", "High-BP 1.3", "Standard prediction + fixed 1.3 high-BP stretch"),
    ("sub_blend_stretch_k1_7.csv", "High-BP 1.7", "Standard prediction + fixed 1.7 high-BP stretch"),
)


def _sealed(path):
    value = read_json(path)
    if value.get("sha256") != hash_json({k: v for k, v in value.items() if k != "sha256"}):
        raise ValueError(f"JSON seal mismatch: {path}")
    return value


def _metric(value, context, *, differences=False):
    if set(value) != set(METRICS):
        raise ValueError(f"Metric fields differ: {context}")
    if any(isinstance(value[key], bool) or not isinstance(value[key], (int, float))
           or not np.isfinite(value[key]) for key in METRICS):
        raise ValueError(f"Nonfinite or nonnumeric metric: {context}")
    if not differences and any(value[key] < 0 for key in METRICS):
        raise ValueError(f"MAE cannot be negative: {context}")
    if not np.isclose(value["weighted_MAE"], .6 * value["SBP_MAE"] + .4 * value["DBP_MAE"],
                      atol=1e-10, rtol=0):
        raise ValueError(f"Incorrect weighted metric: {context}")


def validate_tables(metrics, selection):
    """Check report schema and selection interpretation without rescoring predictions."""
    if (metrics.get("schema_version") != 1 or selection.get("schema_version") != 1
            or selection.get("selection_stage") != PRIMARY_STAGE
            or set(metrics.get("validation", {})) != set(ARMS)
            or set(selection.get("arms", {})) != set(ARMS)
            or set(metrics.get("contrasts", {})) != set(CONTRASTS)):
        raise ValueError("Unexpected comparison, selection stage or report schema")
    for arm in ARMS:
        stages = metrics["validation"][arm]
        if set(stages) != set(STAGES):
            raise ValueError(f"Expected all nine reporting stages: {arm}")
        for stage, values in stages.items():
            _metric(values, f"{arm}/{stage}")
        chosen = selection["arms"][arm]
        candidates = chosen["candidates"]
        if (len(candidates) != 11
                or not np.allclose([row["weight"] for row in candidates], np.arange(11) / 10,
                                   atol=1e-15, rtol=0)):
            raise ValueError("Expected all eleven ascending blend weights")
        incumbent = candidates[0]
        for row in candidates:
            _metric({key: row[key] for key in METRICS}, f"{arm}/weight{row['weight']}")
            if incumbent["weighted_MAE"] - row["weighted_MAE"] > 1e-9:
                incumbent = row
        if chosen["weight"] != incumbent["weight"]:
            raise ValueError("Blend selection violates the fixed improvement/tie rule")
        if any(abs(incumbent[key] - stages[PRIMARY_STAGE][key]) > 1e-10 for key in METRICS):
            raise ValueError("Blend selection must score AFTER subject averaging and round correction")
    for stage in ("gbm_raw", "gbm_subject_average"):
        if metrics["validation"]["updated_gbm_fusion"][stage] != metrics["validation"][CANDIDATE][stage]:
            raise ValueError("The updated GBM must be shared in the primary comparison")
    for stage in ("fusion_raw", "fusion_subject_average"):
        if metrics["validation"]["original_gbm_mean_beats"][stage] != metrics["validation"][CANDIDATE][stage]:
            raise ValueError("Mean Beats must be shared in the secondary comparison")
    for name in CONTRASTS:
        contrast = metrics["contrasts"][name]
        if (contrast["candidate"] != CANDIDATE or contrast["reference"] != REFERENCES[name]
                or contrast["stage"] != PRIMARY_STAGE or contrast["bootstrap_draws"] != 10000
                or contrast["bootstrap_seed"] != 20261019
                or contrast["conditional_on_selected_models_and_weights"] is not True):
            raise ValueError("Contrast direction, stage or conditional bootstrap policy differs")
        _metric(contrast["point_delta"], f"contrast/{name}", differences=True)
        for key in METRICS:
            expected = (metrics["validation"][CANDIDATE][PRIMARY_STAGE][key]
                        - metrics["validation"][REFERENCES[name]][PRIMARY_STAGE][key])
            if not np.isclose(expected, contrast["point_delta"][key], atol=1e-10, rtol=0):
                raise ValueError("Contrast must equal candidate minus reference")
            interval = np.asarray([contrast["ci_low"][key], contrast["ci_high"][key]], dtype=float)
            if not np.isfinite(interval).all() or interval[0] > interval[1]:
                raise ValueError("Invalid paired bootstrap interval")


def _save(fig, output, name):
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{name}.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _style(axis, direction="x"):
    axis.grid(axis=direction, alpha=.2)
    axis.spines[["top", "right"]].set_visible(False)


def figures(metrics, selection, output):
    positions = np.arange(len(STAGES))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(16, 7.1), layout="constrained", sharey=True)
    for axis, key in zip(axes, METRICS):
        for offset, arm in zip((.23, 0, -.23), ARMS):
            values = [metrics["validation"][arm][stage][key] for stage in STAGES]
            axis.barh(positions + offset, values, height=.21, label=LABELS[arm], color=COLORS[arm])
        axis.set(yticks=positions, yticklabels=[STAGE_LABELS[stage] for stage in STAGES],
                 xlabel=f"{METRIC_LABELS[key]} (mmHg)", title=METRIC_LABELS[key])
        _style(axis)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=9)
    fig.suptitle("Validation pipeline stages · same 724 recordings / 180 subjects\n"
                 "Round-corrected blend is primary; fixed high-BP alternatives are separate", fontsize=13)
    _save(fig, output, "validation_stages")

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.9), layout="constrained")
    for axis, key in zip(axes, METRICS):
        for arm in ARMS:
            chosen = selection["arms"][arm]
            candidates = chosen["candidates"]
            axis.plot([row["weight"] for row in candidates], [row[key] for row in candidates],
                      "o-", markersize=3, label=LABELS[arm], color=COLORS[arm])
            selected = next(row for row in candidates if row["weight"] == chosen["weight"])
            axis.plot(chosen["weight"], selected[key], "o", markersize=9, markerfacecolor="none",
                      markeredgewidth=2, color=COLORS[arm])
        axis.set(xlabel="Neural weight (GBM weight = 1 − neural weight)",
                 ylabel=f"{METRIC_LABELS[key]} (mmHg)", title=METRIC_LABELS[key],
                 xticks=np.arange(0, 1.01, .2), xlim=(-.025, 1.025))
        _style(axis, "both")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, fontsize=9)
    fig.suptitle("All eleven blend candidates · AFTER subject averaging and round correction\n"
                 "Ring: the weight chosen by weighted MAE, shared by SBP and DBP", fontsize=13)
    _save(fig, output, "blend_selection")

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.2), layout="constrained", sharey=True)
    for axis, key in zip(axes, METRICS):
        for position, name in zip((1, 0), CONTRASTS):
            contrast = metrics["contrasts"][name]
            color = COLORS[CANDIDATE] if name == "primary" else COLORS["original_gbm_mean_beats"]
            axis.hlines(position, contrast["ci_low"][key], contrast["ci_high"][key],
                        color=color, linewidth=2.5)
            axis.plot(contrast["point_delta"][key], position, "o", color=color, markersize=6)
        axis.axvline(0, color="#444444", linewidth=.9, linestyle="--")
        axis.set(yticks=(1, 0), yticklabels=[CONTRAST_LABELS[name] for name in CONTRASTS],
                 ylim=(-.65, 1.65), xlabel=f"Δ {METRIC_LABELS[key]} (mmHg)", title=METRIC_LABELS[key])
        _style(axis)
    fig.suptitle("Standard corrected blend · candidate minus reference\n"
                 "Negative favors updated GBM + Mean Beats; conditional 95% paired subject-bootstrap intervals",
                 fontsize=12)
    _save(fig, output, "paired_contrasts")


def _link(path, output):
    return Path(os.path.relpath(Path(path).resolve(), output)).as_posix()


def _numbers(value):
    return " | ".join(f"{value[key]:.4f}" for key in METRICS)


def _interval(contrast, key):
    return (f"{contrast['point_delta'][key]:+.4f} "
            f"[{contrast['ci_low'][key]:+.4f}, {contrast['ci_high'][key]:+.4f}]")


def markdown(metrics, selection, run, verification, output, acceptance, counts):
    candidate = metrics["validation"][CANDIDATE][PRIMARY_STAGE]
    primary = metrics["contrasts"]["primary"]
    lines = ["# Updated LightGBM + Mean Beats: saved-prediction baseline", "",
        "This baseline combines the updated upstream LightGBM predictions with our existing Mean Beats "
        "prediction ensemble. The comparison uses the frozen **720 training subjects / 2,896 recordings** "
        "and **180 validation subjects / 724 recordings**. It reuses already-fitted models' saved outputs; "
        "no model fitting or inference is performed by this study.", "",
        f"The candidate's standard, round-corrected blend has weighted validation MAE "
        f"**{candidate['weighted_MAE']:.4f} mmHg**. Against updated GBM + FusionNet, the difference is "
        f"**{_interval(primary, 'weighted_MAE')} mmHg** (conditional 95% paired subject-bootstrap interval). "
        "Negative differences favor the candidate. These are **development-selection results**, not "
        "independent test performance or evidence of an isolated architecture effect.", "",
        "## Candidate test submissions", "",
        "Only the new updated GBM + Mean Beats candidate produces test submissions. Its **401 test "
        "recordings from 100 subjects** use the upstream full-training GBM predictions and our completed "
        "five-model Mean Beats refit. The validation-selected blend weight is frozen before test output "
        "generation. No competition-test labels, new leaderboard feedback or uploads are used.", "",
        "| File | Version | Postprocessing |", "|---|---|---|"]
    for filename, label, description in SUBMISSIONS:
        lines.append(f"| [{filename}]({_link(run / 'final' / filename, output)}) | {label} | {description} |")
    lines += ["", "The 1.3 and 1.7 factors only stretch predictions above the training-target median: "
        "`median + k × (prediction − median)`. Predictions at or below the median are unchanged. "
        "The factors are predefined alternatives and do not enter blend selection. **The upstream 1.7 "
        "choice was informed by its public leaderboard; this external choice is retained explicitly, "
        "not treated as a test-independent discovery in our study.** Test MAE is unavailable.", "",
        "## Comparison arms and common selection rule", "",
        "| Arm | LightGBM predictions | Neural predictions | Role |", "|---|---|---|---|",
        "| Original GBM + Mean Beats | Existing original development GBM seed-0 pair | Existing three-seed Mean Beats best-validation ensemble | Secondary reference |",
        "| Updated GBM + FusionNet | Archived updated five-seed GBM ensemble | Archived upstream FusionNet validation ensemble | Primary reference |",
        "| Updated GBM + Mean Beats | Same archived updated five-seed GBM ensemble | Same existing Mean Beats ensemble | New candidate |", "",
        "Mean Beats development checkpoints remain seeds 0, 1 and 2 at epochs **11, 23 and 9**. "
        "The test ensemble remains the existing full-data refit: five fresh seeds **1000–1004**, "
        "each trained for **11 epochs**, using the first 11 epochs of its original 32-epoch learning-rate "
        "schedule. The imported upstream GBM test ensemble was fitted on all 900 labelled subjects. "
        "No new checkpoint selection or training-duration choice is made here.", "",
        "For **each of the three arms**, evaluate neural weights 0.0, 0.1, …, 1.0, shared across "
        "SBP and DBP. Blend raw predictions, fully average within subjects, apply training-derived "
        "recording-round correction, then minimize **0.6 × SBP MAE + 0.4 × DBP MAE**. An improvement "
        "must exceed **1e-9**; ties retain the smaller neural weight. No high-BP stretch enters selection.", "",
        "This is a **common-rule rescoring** of saved reference predictions. Historical M6 chose its "
        "weight before round correction; its recorded weights, metrics, models and submissions are "
        "preserved. The reference results below describe this new protocol and do not replace those "
        "historical records.", "",
        "| Arm | Selected neural weight | GBM weight | Standard weighted MAE |",
        "|---|---:|---:|---:|"]
    for arm in ARMS:
        weight = selection["arms"][arm]["weight"]
        lines.append(f"| {LABELS[arm]} | {weight:.1f} | {1-weight:.1f} | "
                     f"{metrics['validation'][arm][PRIMARY_STAGE]['weighted_MAE']:.4f} |")
    lines += ["", "Round offsets and high-BP centers use only the 720 training subjects for validation "
        "and all 900 labelled subjects for final test output. Round-offset additions are centered "
        "within each recipient subject, preserving that subject's mean. Each recording's own BP "
        "target is used for reporting, so subject averaging does not change the metric's denominator.", "",
        "## Validation stages", "", "![Validation stages](validation_stages.png)", "",
        "All MAEs are in mmHg and weight recordings equally. The 1.3 and 1.7 alternatives are "
        "reported separately from the primary standard blend. [PDF figure](validation_stages.pdf).", "",
        "| Stage | Arm | SBP MAE | DBP MAE | Weighted MAE |", "|---|---|---:|---:|---:|"]
    for stage in STAGES:
        for arm in ARMS:
            lines.append(f"| {STAGE_LABELS[stage]} | {LABELS[arm]} | "
                         f"{_numbers(metrics['validation'][arm][stage])} |")
    lines += ["", "[Unrounded stage metrics](stage_metrics.csv).", "",
        "## All blend candidates", "", "![Blend selection](blend_selection.png)", "",
        "Scores in this table include subject averaging **and round correction**. The ring marks "
        "the weight selected using weighted MAE; SBP and DBP do not select separate weights. "
        "[PDF figure](blend_selection.pdf).", "",
        "| Arm | Neural weight | SBP MAE | DBP MAE | Weighted MAE | Selected |",
        "|---|---:|---:|---:|---:|---|"]
    for arm in ARMS:
        chosen = selection["arms"][arm]
        for row in chosen["candidates"]:
            selected = "Yes" if row["weight"] == chosen["weight"] else ""
            lines.append(f"| {LABELS[arm]} | {row['weight']:.1f} | {_numbers(row)} | {selected} |")
    lines += ["", "[Unrounded blend-selection table](blend_candidates.csv). Ensemble predictions are "
        "averaged before errors are calculated; the final ensemble MAE is not the average of "
        "individual-seed MAEs.", "",
        "## Paired comparisons", "", "![Paired contrasts](paired_contrasts.png)", "",
        "Both contrasts use the **standard round-corrected** predictions. Values are new candidate "
        "minus reference; negative is better for the candidate. [PDF figure](paired_contrasts.pdf).", "",
        "| Comparison | Reference | Δ SBP MAE [95% interval] | Δ DBP MAE [95% interval] | Δ weighted MAE [95% interval] |",
        "|---|---|---|---|---|"]
    for name in CONTRASTS:
        contrast = metrics["contrasts"][name]
        lines.append(f"| {name.title()} | {LABELS[REFERENCES[name]]} | "
                     + " | ".join(_interval(contrast, key) for key in METRICS) + " |")
    lines += ["", "The same **10,000 paired whole-subject bootstrap draws**, NumPy default_rng seed "
        "**20261019**, preserve all recordings and multiplicities of every sampled subject. "
        "Checkpoints and selected weights remain fixed inside each resample. These percentile 95% "
        "intervals are conditional on the fitted models and selection decisions; they exclude "
        "training and model/checkpoint/blend-selection uncertainty. The intervals are pointwise, "
        "without multiplicity adjustment. An interval spanning zero does not establish equivalence. "
        "[Unrounded contrast table](paired_contrasts.csv).", "",
        "## Source policy and interpretation", "",
        "The updated GBM has **175 base inputs**, adding ten ECG morphology features, a learned "
        "vascular-age gap and three medication interaction features. Its DBP model also receives "
        "out-of-subject SBP predictions. The vascular-age helper is cross-fitted across **all 1,000 "
        "subjects**, including validation and competition-test signals and known demographic ages. "
        "It uses **no BP labels** for this age prediction. This imported, transductive preprocessing "
        "policy is reproduced explicitly. It is different from fitting every learned transformation "
        "only on the development training partition; the saved predictions cannot be relabelled as "
        "that training-only variant.", "",
        "The primary comparison holds the updated GBM predictions fixed while changing the neural "
        "ensemble. It does not isolate architecture: the networks also differ in their inputs, "
        "training schedules, checkpoint selection and execution history. The secondary comparison "
        "holds Mean Beats fixed while changing the GBM component, including its feature set, "
        "SBP-to-DBP chain, preprocessing policy and development ensemble size. Repeated development "
        "choices use the same validation cohort; better development scores do not guarantee better "
        "test performance.", "",
        "This is a **saved-prediction baseline**, not an end-to-end reproduction or a newly trained "
        "model bundle. The study imports checksum-bound upstream GBM/FusionNet arrays and reuses our "
        "accepted Mean Beats predictions. It does not train the updated GBM or its auxiliary age "
        "models, retrain Mean Beats, or reproduce the upstream model-training environment. New "
        "inference on other recordings would require a separate fitted-model integration.", "",
        "## Verification and artifacts", "",
        "Independent verification passed for source identities, row/target alignment, all declared "
        "blend candidates and stages, calibration, conditional bootstrap comparisons, and the three "
        "official-format candidate submissions. All result arrays remain unrounded; official "
        "submission CSVs use two decimals. Existing methods and artifacts remain intact.", "",
        f"- [Completed comparison]({_link(run, output)})",
        f"- [Frozen scientific protocol]({_link(ROOT / 'dev_plans/att_fusion/11_updated_gbm_mean_beats.md', output)})",
        f"- [Completion manifest]({_link(run / 'complete.json', output)})",
        f"- [Independent verification]({_link(verification, output)})",
        f"- [Resolved configuration]({_link(run / 'configuration.yaml', output)})",
        f"- [Input provenance]({_link(run / 'provenance.json', output)})",
        f"- [Unrounded predictions]({_link(run / 'predictions.npz', output)})",
        f"- [Frozen selection results]({_link(run / 'selection.json', output)})",
        f"- [Calibration]({_link(run / 'calibration.json', output)})",
        f"- [Bootstrap draws]({_link(run / 'bootstrap.npz', output)})",
        "- [Report summary](summary.json)", ""]
    preservation = acceptance.get("preservation", {})
    if preservation.get("all_unchanged") is True:
        lines += [f"Historical preservation: **{preservation.get('protected_files', 'all bound')} files** "
            f"and **{preservation.get('installed_distributions', 'all bound')} installed distributions** "
            "are unchanged.", ""]
    return "\n".join(lines)


def tables(metrics, selection, output):
    with (output / "stage_metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["arm", "stage", *METRICS])
        for arm in ARMS:
            for stage in STAGES:
                writer.writerow([arm, stage, *(metrics["validation"][arm][stage][key] for key in METRICS)])
    with (output / "blend_candidates.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["arm", "neural_weight", *METRICS, "selected", "selection_stage"])
        for arm in ARMS:
            chosen = selection["arms"][arm]
            for row in chosen["candidates"]:
                writer.writerow([arm, row["weight"], *(row[key] for key in METRICS),
                                 row["weight"] == chosen["weight"], PRIMARY_STAGE])
    with (output / "paired_contrasts.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["comparison", "candidate", "reference", "stage", "metric", "delta", "ci_low", "ci_high",
                         "bootstrap_draws", "bootstrap_seed", "conditional"])
        for name in CONTRASTS:
            contrast = metrics["contrasts"][name]
            for key in METRICS:
                writer.writerow([name, CANDIDATE, REFERENCES[name], PRIMARY_STAGE, key,
                    contrast["point_delta"][key], contrast["ci_low"][key], contrast["ci_high"][key],
                    contrast["bootstrap_draws"], contrast["bootstrap_seed"], True])


def report(run, verification, output):
    """Publish only completed, independently accepted artifacts into a fresh directory."""
    from bp_monitor_att_fusion import updated_gbm_mean_beats as comparison

    run, verification, output = (Path(path).resolve() for path in (run, verification, output))
    if (output.exists() or output.is_relative_to(run) or run.is_relative_to(output)
            or verification.is_relative_to(output)):
        raise ValueError("Report requires a fresh directory separate from its immutable inputs")
    if (tuple(comparison.ARMS), tuple(comparison.STAGES), tuple(comparison.METRICS)) != (ARMS, STAGES, METRICS):
        raise ValueError("Renderer and completed study contracts differ")
    comparison.verify_completed(run)
    complete_hash = hash_file(run / "complete.json")
    verification_hash = hash_file(verification)
    acceptance = _sealed(verification)
    if (acceptance.get("status") != "passed" or acceptance.get("method") != comparison.METHOD
            or acceptance.get("identity", {}).get("complete_sha256") != complete_hash):
        raise ValueError("Independent verification does not accept this exact completed study")
    metrics = read_json(run / "metrics.json")
    selection = read_json(run / "selection.json")
    validate_tables(metrics, selection)
    with np.load(run / "inputs.npz", allow_pickle=False) as inputs:
        counts = {"train_recordings": len(inputs["train_ids"]),
                  "train_subjects": len(np.unique(inputs["train_subjects"])),
                  "validation_recordings": len(inputs["validation_ids"]),
                  "validation_subjects": len(np.unique(inputs["validation_subjects"])),
                  "all_labelled_recordings": len(inputs["all_labelled_ids"]),
                  "all_labelled_subjects": len(np.unique(inputs["all_labelled_subjects"])),
                  "test_recordings": len(inputs["test_ids"]),
                  "test_subjects": len(np.unique(inputs["test_subjects"]))}
    if counts != {"train_recordings": 2896, "train_subjects": 720,
                  "validation_recordings": 724, "validation_subjects": 180,
                  "all_labelled_recordings": 3620, "all_labelled_subjects": 900,
                  "test_recordings": 401, "test_subjects": 100}:
        raise ValueError("Report requires the complete frozen cohorts")
    for filename, _, _ in SUBMISSIONS:
        if not (run / "final" / filename).is_file():
            raise ValueError(f"Missing verified candidate submission: {filename}")
    content = markdown(metrics, selection, run, verification, output, acceptance, counts)
    output.mkdir(parents=True, exist_ok=False)
    figures(metrics, selection, output)
    tables(metrics, selection, output)
    (output / "README.md").write_text(content)
    atomic_json(output / "summary.json", {"schema_version": 1, "method": comparison.METHOD,
        "training_performed": False, "model_inference_performed": False,
        "test_performance_available": False, "development_selection_evidence": True,
        "counts": counts, "selection": selection, "metrics": metrics,
        "source_identity": {"run_complete_sha256": complete_hash, "verification_sha256": verification_hash},
        "candidate_submissions": {filename: hash_file(run / "final" / filename)
                                  for filename, _, _ in SUBMISSIONS}})
    comparison.verify_completed(run)
    if hash_file(run / "complete.json") != complete_hash or hash_file(verification) != verification_hash:
        raise ValueError("Completed study or verification changed during reporting")
    result = {"schema_version": 1, "status": "complete", "method": comparison.METHOD,
        "kind": "updated_gbm_mean_beats_report", "run": str(run),
        "run_complete_sha256": complete_hash, "verification_sha256": verification_hash,
        "renderer_sha256": hash_file(__file__),
        "files": {str(path.relative_to(output)): hash_file(path) for path in sorted(output.rglob("*"))
                  if path.is_file()}}
    atomic_json(output / "manifest.json", {**result, "sha256": hash_json(result)})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "verification", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report(args.run, args.verification, args.output)
    print("Report complete:", args.output)
