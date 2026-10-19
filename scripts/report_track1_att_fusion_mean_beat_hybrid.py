#!/usr/bin/env python3
"""Render the frozen saved-prediction mean-beat hybrid comparison; never fit."""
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

REPORT_ROOT = ROOT / "reports/track1/att_fusion/m6_mean_beat_hybrid_v1"
ARMS = ("original", "candidate")
ARM_LABELS = {"original": "Original FusionNet hybrid", "candidate": "Mean-beat B-best hybrid"}
COLORS = {"original": "#2464a8", "candidate": "#009e73"}
METRICS = ("SBP_MAE", "DBP_MAE", "weighted_MAE")
METRIC_LABELS = dict(zip(METRICS, ("SBP MAE", "DBP MAE", "Weighted MAE")))
STAGES = (
    "gbm_raw", "fusion_raw", "blend_raw", "gbm_subject_average",
    "fusion_subject_average", "blend_subject_average", "blend_round_corrected", "blend_high_bp",
)
STAGE_LABELS = dict(zip(STAGES, (
    "LightGBM · raw", "Neural network · raw", "Blend · raw", "LightGBM · subject averaged",
    "Neural network · subject averaged", "Blend · subject averaged", "Blend · round corrected",
    "High-BP alternative · fixed 1.3 stretch",
)))
CONTRAST_STAGES = tuple(stage for stage in STAGES if not stage.startswith("gbm_"))
PRIMARY_STAGE = "blend_round_corrected"


def _metric(value, context):
    if set(value) != set(METRICS):
        raise ValueError(f"Metric fields differ: {context}")
    if any(not isinstance(value[key], (float, int)) or isinstance(value[key], bool)
           or not np.isfinite(value[key]) for key in METRICS):
        raise ValueError(f"Metrics must be finite: {context}")
    if not np.isclose(value["weighted_MAE"], .6*value["SBP_MAE"]+.4*value["DBP_MAE"], rtol=0, atol=1e-10):
        raise ValueError(f"Weighted metric differs: {context}")


def validate_metrics(summary):
    """Refuse incomplete/mislabeled tables before publishing any report files."""
    if summary["counts"] != {"validation_recordings": 724, "validation_subjects": 180}:
        raise ValueError("Expected the frozen 724-recording / 180-subject validation cohort")
    if set(summary["arms"]) != set(ARMS) or set(summary["contrasts"]) != set(CONTRAST_STAGES):
        raise ValueError("Comparison arms or contrast stages differ")
    for arm in ARMS:
        cell = summary["arms"][arm]
        if set(cell["ensemble"]) != set(STAGES) or set(cell["per_seed"]) != {"0", "1", "2"}:
            raise ValueError("Missing ensemble stages or neural seeds")
        for stage, value in cell["ensemble"].items():
            _metric(value, f"{arm}/ensemble/{stage}")
            if min(value.values()) < 0:
                raise ValueError("MAE cannot be negative")
        for seed, stages in cell["per_seed"].items():
            if set(stages) != set(STAGES):
                raise ValueError("Missing per-seed stages")
            for stage, value in stages.items():
                _metric(value, f"{arm}/seed{seed}/{stage}")
                if min(value.values()) < 0:
                    raise ValueError("MAE cannot be negative")
        selection = cell["selection"]
        candidates = selection["candidates"]
        if len(candidates) != 11 or not np.allclose([v["weight"] for v in candidates], np.arange(11)/10, rtol=0, atol=1e-15):
            raise ValueError("Expected all eleven ascending blend candidates")
        incumbent = candidates[0]
        for candidate in candidates:
            _metric({key: candidate[key] for key in METRICS}, f"{arm}/candidate")
            if incumbent["weighted_MAE"] - candidate["weighted_MAE"] > 1e-9:
                incumbent = candidate
        if selection["weight"] != incumbent["weight"]:
            raise ValueError("Selected blend weight violates the frozen tie rule")
        if any(abs(incumbent[key]-cell["ensemble"]["blend_subject_average"][key]) > 1e-10 for key in METRICS):
            raise ValueError("Selected candidate must score the subject-averaged pre-correction blend")
    for stage in STAGES:
        for key in METRICS:
            if stage.startswith("gbm_") and summary["arms"]["original"]["ensemble"][stage][key] != summary["arms"]["candidate"]["ensemble"][stage][key]:
                raise ValueError("The LightGBM comparator must be shared")
    for stage, contrast in summary["contrasts"].items():
        _metric(contrast["difference"], f"contrast/{stage}")
        for key in METRICS:
            expected = summary["arms"]["candidate"]["ensemble"][stage][key] - summary["arms"]["original"]["ensemble"][stage][key]
            if not np.isclose(contrast["difference"][key], expected, rtol=0, atol=1e-10):
                raise ValueError("Contrast direction must be candidate minus original")
            interval = np.asarray(contrast["interval95"][key])
            if interval.shape != (2,) or not np.isfinite(interval).all() or interval[0] > interval[1]:
                raise ValueError("Invalid pointwise bootstrap interval")


def _save(fig, output, name):
    for suffix in ("png", "svg"):
        fig.savefig(output / f"{name}.{suffix}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def _style(axis):
    axis.grid(axis="x", alpha=.2)
    axis.spines[["top", "right"]].set_visible(False)


def figures(summary, output):
    """Three scientific figures; all values come from the verified study."""
    positions = np.arange(len(STAGES))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.5), layout="constrained", sharey=True)
    for axis, key in zip(axes, METRICS):
        for offset, arm in ((.18, "original"), (-.18, "candidate")):
            values = [summary["arms"][arm]["ensemble"][stage][key] for stage in STAGES]
            axis.barh(positions+offset, values, height=.34, color=COLORS[arm], label=ARM_LABELS[arm])
        axis.set(yticks=positions, yticklabels=[STAGE_LABELS[stage] for stage in STAGES],
                 xlabel=f"{METRIC_LABELS[key]} (mmHg)", title=METRIC_LABELS[key])
        _style(axis)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.6, -.06), ncol=2, fontsize=9)
    fig.suptitle("Validation pipeline stages · three-seed prediction ensembles\nRound-corrected blend is primary; high-BP alternative is separate", fontsize=12)
    _save(fig, output, "pipeline_stages")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    for axis, key in zip(axes, METRICS):
        for arm in ARMS:
            selection = summary["arms"][arm]["selection"]
            weights = [row["weight"] for row in selection["candidates"]]
            values = [row[key] for row in selection["candidates"]]
            axis.plot(weights, values, "o-", markersize=3, color=COLORS[arm], label=ARM_LABELS[arm])
            selected = next(row for row in selection["candidates"] if row["weight"] == selection["weight"])
            axis.plot(selection["weight"], selected[key], "o", markersize=9, markerfacecolor="none", markeredgewidth=2, color=COLORS[arm])
        axis.set(xlabel="Neural blend weight", ylabel=f"{METRIC_LABELS[key]} (mmHg)",
                 xticks=np.arange(0, 1.01, .2), xlim=(-.025, 1.025), title=METRIC_LABELS[key])
        _style(axis)
    axes[0].legend(fontsize=8)
    fig.suptitle("Eleven-candidate blend selection · subject averaging before scoring\nRing: weight selected by weighted MAE; no round correction or high-BP stretching in selection", fontsize=12)
    _save(fig, output, "blend_weight_selection")
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained", sharey=True)
    positions = np.arange(len(CONTRAST_STAGES))[::-1]
    for axis, key in zip(axes, METRICS):
        for index, stage in enumerate(CONTRAST_STAGES):
            value = summary["contrasts"][stage]
            color = COLORS["candidate"] if stage == PRIMARY_STAGE else "#666666"
            axis.hlines(positions[index], *value["interval95"][key], color=color, linewidth=2)
            axis.plot(value["difference"][key], positions[index], "o", color=color)
        axis.axvline(0, color="#333333", linewidth=.8, linestyle="--")
        axis.set(yticks=positions, yticklabels=[STAGE_LABELS[stage] for stage in CONTRAST_STAGES],
                 xlabel=f"Difference in {METRIC_LABELS[key]} (mmHg)", title=METRIC_LABELS[key])
        _style(axis)
    fig.suptitle("Candidate − original · paired pointwise 95% subject-bootstrap intervals\nNegative favors the mean-beat pipeline; green identifies the primary corrected-blend comparison", fontsize=12)
    _save(fig, output, "paired_stage_contrasts")


def _numbers(value, *, signed=False):
    return " | ".join(format(value[key], "+.4f" if signed else ".4f") for key in METRICS)


def _interval(value, key):
    low, high = value["interval95"][key]
    return f"{value['difference'][key]:+.4f} [{low:+.4f}, {high:+.4f}]"


def _link(path, output):
    return Path(os.path.relpath(Path(path).resolve(), output)).as_posix()


def markdown(summary, study, output, manifest):
    original, candidate = (summary["arms"][arm] for arm in ARMS)
    main = summary["contrasts"][PRIMARY_STAGE]
    lines = ["# M6: mean-beat hybrid integration", "",
        "Development-selection comparison on the same **724 validation recordings from 180 subjects**. The candidate replaces the upstream FusionNet prediction ensemble with the saved BS4 B mean-beat ensemble; both pipelines use the same saved development LightGBM model and training-derived calibration.", "",
        f"The primary round-corrected blend has weighted MAE **{candidate['ensemble'][PRIMARY_STAGE]['weighted_MAE']:.4f} mmHg**, compared with **{original['ensemble'][PRIMARY_STAGE]['weighted_MAE']:.4f} mmHg** for the original pipeline. Candidate − original: **{_interval(main, 'weighted_MAE')} mmHg** (pointwise 95% subject-bootstrap interval). This is a conditional development comparison, not an independent test result or automatic promotion.", "",
        "## Frozen comparison", "",
        "- Candidate: three saved B-best checkpoints, seeds 0, 1, 2 at epochs **11, 23, 9**. Predictions are averaged before computing errors or selecting a blend weight.",
        "- Original: the saved three-seed upstream FusionNet ensemble, eight fixed training epochs per seed. Its historical saved ensemble is replayed exactly rather than changing historical floating-point averaging.",
        "- Shared LightGBM: the original development seed-0 SBP/DBP pair trained on 720 subjects / 2,896 recordings. No tree or neural model is fitted in this comparison.",
        "- Select one neural blend weight for both BP outputs from 0.0, 0.1, …, 1.0. Fully average each candidate blend within validation subjects, then minimize 0.6 × SBP MAE + 0.4 × DBP MAE **before round correction**. Improvement must exceed 1e-9; ties retain the lower weight.",
        "- Reuse the existing round offsets and target medians fitted on training recordings. Offset additions are centered over each recipient subject's available recordings. The fixed 1.3 high-BP stretch is reported separately and never enters selection.", "",
        f"Selected neural weights: **original {original['selection']['weight']:.1f}**, **candidate {candidate['selection']['weight']:.1f}**. These are neural contributions; the LightGBM contribution is one minus the weight.", "",
        "## Ensemble pipeline stages", "", "![Pipeline stage errors](pipeline_stages.png)", "",
        "All errors are recording-weighted MAE in mmHg. Subject averaging is a prediction operation: its repeated recording predictions are still evaluated against each recording's own target. The high-BP alternative is an optional separate output, not the primary standard pipeline.", "",
        "| Stage | Pipeline | SBP MAE | DBP MAE | Weighted MAE |", "|---|---|---:|---:|---:|"]
    for stage in STAGES:
        for arm in ARMS:
            lines.append(f"| {STAGE_LABELS[stage]} | {ARM_LABELS[arm]} | {_numbers(summary['arms'][arm]['ensemble'][stage])} |")
    lines += ["", "| Stage | Δ SBP MAE | Δ DBP MAE | Δ weighted MAE |", "|---|---:|---:|---:|"]
    for stage in STAGES:
        delta = {key: candidate["ensemble"][stage][key]-original["ensemble"][stage][key] for key in METRICS}
        lines.append(f"| {STAGE_LABELS[stage]} | {_numbers(delta, signed=True)} |")
    lines += ["", "Differences throughout are candidate minus original; negative values favor the candidate. Shared LightGBM stages have exactly zero differences.", "",
        "## Blend selection", "", "![Blend weight selection](blend_weight_selection.png)", "",
        "| Pipeline | Neural weight | SBP MAE | DBP MAE | Weighted MAE | Selected |", "|---|---:|---:|---:|---:|---|"]
    for arm in ARMS:
        selection = summary["arms"][arm]["selection"]
        for row in selection["candidates"]:
            selected = "Yes" if row["weight"] == selection["weight"] else ""
            lines.append(f"| {ARM_LABELS[arm]} | {row['weight']:.1f} | {_numbers(row)} | {selected} |")
    lines += ["", "These scores precede round correction. The grid is the complete declared selection exercise; no fixed-0.6 ablation or additional pipeline is introduced. A lower raw neural MAE need not produce a better blend: the overlap between neural and LightGBM errors also matters.", "",
        "## Paired uncertainty", "", "![Paired stage differences](paired_stage_contrasts.png)", "",
        "| Stage | Role | Δ SBP MAE [95% interval] | Δ DBP MAE [95% interval] | Δ weighted MAE [95% interval] |", "|---|---|---|---|---|"]
    for stage in CONTRAST_STAGES:
        value = summary["contrasts"][stage]
        role = "Primary weighted MAE; targets secondary" if stage == PRIMARY_STAGE else "Secondary descriptive"
        lines.append(f"| {STAGE_LABELS[stage]} | {role} | " + " | ".join(_interval(value, key) for key in METRICS) + " |")
    lines += ["", "The six contrasts use the same 10,000 paired whole-subject bootstrap draws (NumPy default_rng seed 20261012), preserving each sampled subject's recordings and recording multiplicities. Percentile 95% intervals use linear interpolation. Checkpoints and weights stay fixed within every resample; the intervals condition on fitted models and prior selection. They do not include model-training or checkpoint/learning-rate/blend-selection uncertainty. Intervals are pointwise, without multiplicity correction. An interval crossing zero does not establish equivalence.", "",
        "## Individual neural seeds with the ensemble-selected weight", "",
        "Each row combines one neural seed with the same shared LightGBM pair and that pipeline's **ensemble-selected** weight; no seed-specific weight is optimized. These are descriptive seed diagnostics, not three independent participant samples. Ensemble MAE is computed after averaging predictions and need not equal the mean of seed MAEs.", "",
        "| Pipeline | Neural seed | Stage | SBP MAE | DBP MAE | Weighted MAE |", "|---|---:|---|---:|---:|---:|"]
    for arm in ARMS:
        for seed in ("0", "1", "2"):
            for stage in STAGES:
                lines.append(f"| {ARM_LABELS[arm]} | {seed} | {STAGE_LABELS[stage]} | {_numbers(summary['arms'][arm]['per_seed'][seed][stage])} |")
    lines += ["", "| Neural seed | Stage | Δ SBP MAE | Δ DBP MAE | Δ weighted MAE |", "|---:|---|---:|---:|---:|"]
    for seed in ("0", "1", "2"):
        for stage in STAGES:
            delta = {key: candidate["per_seed"][seed][stage][key]-original["per_seed"][seed][stage][key] for key in METRICS}
            lines.append(f"| {seed} | {STAGE_LABELS[stage]} | {_numbers(delta, signed=True)} |")
    lines += ["", "## Interpretation and limits", "",
        "B retains the existing five template/context branches and adds a summary formed by averaging individually encoded beats. It does not replace the complete model with a beat-only network, and this integration comparison does not isolate beat retention from other architectural differences.", "",
        "The original neural models used eight fixed epochs on CPU. B used 32-epoch CUDA training at maximum learning rate 0.002, followed by per-seed best-validation checkpoint selection. Architecture, training schedule, backend and selection policy therefore differ. The B checkpoints, preceding method/learning-rate choices and now the blend weight use the same validation cohort; these development-selection scores are optimistic as estimates of future performance. Conditional bootstrap intervals cannot remove that selection bias.", "",
        "This comparison consumes saved predictions on CPU. It performs no model inference, fitting, hyperparameter search beyond the frozen eleven blend weights, all-900-subject refit, competition-test prediction, upload or test-feedback tuning. The upstream pipeline and historical studies remain unchanged. Decisions about final refitting and test evaluation require a separately recorded follow-up.", "",
        "## Provenance and reusable artifacts", "",
        f"- [Completed comparison artifacts]({_link(study, output)})", 
        f"- [Comparison metrics]({_link(study/'metrics.json', output)})",
        f"- [Comparison manifest]({_link(study/'manifest.json', output)})",
        f"- Study manifest SHA256: `{hash_file(study/'manifest.json')}`.",
        "- Unrounded ensemble and per-seed stage predictions, recording identities, all blend candidate scores and bootstrap arrays remain in the comparison artifact directory. The study manifest binds its source/configuration identities and all output checksums; the report manifest separately binds this renderer and every report artifact.", ""]
    return "\n".join(lines)


def _tables(summary, output):
    with (output / "stage_metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["arm", "scope", "seed", "stage", *METRICS])
        for arm in ARMS:
            for scope, seed, values in [("ensemble", "", summary["arms"][arm]["ensemble"])] + [
                    ("per_seed", seed, stages) for seed, stages in summary["arms"][arm]["per_seed"].items()]:
                for stage in STAGES:
                    writer.writerow([arm, scope, seed, stage, *(values[stage][key] for key in METRICS)])
    with (output / "stage_differences.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scope", "seed", "stage", *METRICS])
        for scope, seed in [("ensemble", ""), ("per_seed", "0"), ("per_seed", "1"), ("per_seed", "2")]:
            cells = {arm: summary["arms"][arm][scope] if scope == "ensemble" else summary["arms"][arm][scope][seed] for arm in ARMS}
            for stage in STAGES:
                writer.writerow([scope, seed, stage, *(cells["candidate"][stage][key]-cells["original"][stage][key] for key in METRICS)])


def render(study, output):
    study, output = Path(study).resolve(), Path(output).resolve()
    if not output.is_relative_to(REPORT_ROOT) or output == REPORT_ROOT:
        raise ValueError("Use a fresh reports/track1/att_fusion/m6_mean_beat_hybrid_v1 child directory")
    if output.exists():
        raise ValueError("Report output exists; use a fresh directory")
    # The execution module supplies the frozen source/result verification contract.
    from bp_monitor_att_fusion import mean_beat_hybrid as comparison
    manifest = comparison.verify_output(study)
    original_hash = hash_file(study / "manifest.json")
    summary = read_json(study / "metrics.json")
    validate_metrics(summary)
    content = markdown(summary, study, output, manifest)
    output.mkdir(parents=True, exist_ok=False)
    figures(summary, output)
    _tables(summary, output)
    atomic_json(output / "metrics.json", summary)
    (output / "README.md").write_text(content)
    if hash_file(study / "manifest.json") != original_hash:
        raise ValueError("Comparison manifest changed while reporting")
    comparison.verify_output(study)
    receipt = {"schema_version": 1, "kind": "att_fusion_mean_beat_hybrid_report", "status": "complete",
        "study": str(study), "study_manifest_sha256": original_hash,
        "report_script_sha256": hash_file(Path(__file__)), "training_performed": False,
        "model_inference_performed": False,
        "source_identity": {key: manifest[key] for key in ("config_sha256", "source_hashes", "environment")},
        "files": {str(path.relative_to(output)): hash_file(path) for path in sorted(output.rglob("*")) if path.is_file()}}
    receipt["manifest_sha256"] = hash_json(receipt)
    atomic_json(output / "manifest.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.study, args.output)
    print(f"Report written: {args.output}")
