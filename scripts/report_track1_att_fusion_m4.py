#!/usr/bin/env python3
"""Render aggregate M4 figures and a local report from a completed study.

This presentation step never fits, predicts or changes the comparison. It
checks the entire saved study before reading its aggregate metrics/histories.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("matched_global_v1", "temporal_patch_v1")
LABELS = ("Matched global", "Temporal patch")
COLORS = ("#2166ac", "#d95f02")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def render(study, output):
    study, output = Path(study).resolve(), Path(output).resolve()
    if not output.is_relative_to(ROOT / "reports/track1/att_fusion"):
        raise ValueError("Presentation output must use the separate att_fusion reports namespace")
    if output.exists():
        raise ValueError("Report output exists; use a fresh directory")
    manifest = read(study / "manifest.json")
    if manifest.get("status") != "complete" or manifest.get("kind") != "att_fusion_m4_study":
        raise ValueError("A completed M4 study is required")
    actual = {str(p.relative_to(study)) for p in study.rglob("*") if p.is_file()}
    if actual != set(manifest["files"]) | {"manifest.json"}:
        raise ValueError("Study file inventory differs")
    for name, expected in manifest["files"].items():
        path = (study / name).resolve()
        if not path.is_relative_to(study) or digest(path) != expected:
            raise ValueError(f"Study checksum differs: {name}")
    metrics = read(study / "metrics.json")
    resources = read(study / "resources.json")
    output.mkdir(parents=True, exist_ok=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")
    x = np.arange(4)
    for variant, label, color, offset in zip(VARIANTS, LABELS, COLORS, (-0.17, 0.17)):
        result = metrics["variants"][variant]
        values = [result["per_seed"][str(seed)]["weighted_mae"] for seed in range(3)]
        values.append(result["ensemble"]["weighted_mae"])
        axes[0].bar(x + offset, values, width=0.32, label=label, color=color)
    anchor = metrics["historical"]["metrics"]["weighted_mae"]
    axes[0].axhline(anchor, color="#555555", linestyle="--", linewidth=1.2,
                    label="Historical FusionNet")
    axes[0].set(xticks=x, xticklabels=["Seed 0", "Seed 1", "Seed 2", "Ensemble"],
                ylabel="Raw weighted MAE (mmHg)", title="Validation prediction error")
    axes[0].legend(fontsize=8, loc="lower left")

    contrast = metrics["contrast"]
    delta = contrast["ensemble"]["weighted_mae"]
    lower, upper = contrast["bootstrap"]["interval95"]
    axes[1].hlines(0, lower, upper, color=COLORS[1], linewidth=3)
    axes[1].scatter([delta], [0], color=COLORS[1], s=55, zorder=3)
    axes[1].axvline(0, color="#555555", linestyle="--", linewidth=1)
    axes[1].set(yticks=[], ylim=(-1, 1), xlabel="Temporal − global weighted MAE (mmHg)",
                title="Ensemble difference and 95% interval")
    axes[1].text(0.5, 0.12, f"Δ = {delta:.4f}\n95% interval [{lower:.4f}, {upper:.4f}]\n"
                "Negative favors temporal tokens", transform=axes[1].transAxes,
                ha="center", fontsize=9)

    for variant, label, color in zip(VARIANTS, LABELS, COLORS):
        for seed in range(3):
            stage = manifest["stages"][f"{variant}/seed{seed}"]
            history = read(study / stage["model_path"] / "history.json")
            values = [epoch["augmented_training_weighted_mae_mmhg"] for epoch in history["epochs"]]
            axes[2].plot(range(1, 9), values, color=color, alpha=0.75,
                         linestyle=("-", "--", ":")[seed], label=label if seed == 0 else None)
    axes[2].set(xlabel="Epoch", ylabel="Augmented training weighted error (mmHg)",
                xticks=range(1, 9), title="Training histories (three seeds each)")
    axes[2].legend(fontsize=8)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.18)
        axis.set_axisbelow(True)
    fig.suptitle("M4: development-selection comparison on 724 recordings / 180 subjects", fontsize=13)
    fig.savefig(output / "comparison.png", dpi=180)
    fig.savefig(output / "comparison.svg")
    plt.close(fig)

    lines = ["# M4 development comparison", "", "Development-selection results; raw recording-level predictions.",
             "", "![Comparison and training histories](comparison.png)", "",
             "| Model | Seed / ensemble | SBP MAE | DBP MAE | Weighted MAE |", "|---|---|---:|---:|---:|"]
    for variant, label in zip(VARIANTS, LABELS):
        result = metrics["variants"][variant]
        for seed in range(3):
            m = result["per_seed"][str(seed)]
            lines.append(f"| {label} | {seed} | {m['sbp_mae']:.4f} | {m['dbp_mae']:.4f} | {m['weighted_mae']:.4f} |")
        m = result["ensemble"]
        lines.append(f"| {label} | Three-seed ensemble | {m['sbp_mae']:.4f} | {m['dbp_mae']:.4f} | {m['weighted_mae']:.4f} |")
    m = metrics["historical"]["metrics"]
    lines += [f"| Historical FusionNet | Saved raw ensemble | {m['sbp_mae']:.4f} | {m['dbp_mae']:.4f} | {m['weighted_mae']:.4f} |",
              "", f"Temporal-minus-global ensemble difference: **{delta:.6f} mmHg**; paired subject-bootstrap 95% interval **[{lower:.6f}, {upper:.6f}]**.",
              f"Frozen decision: **{contrast['decision']['outcome']}**; improving paired seeds: **{contrast['decision']['improving_seed_count']}/3**.",
              "", "The interval uses 10,000 draws of whole validation subjects and recording weights. It conditions on the fitted ensembles; training-seed variation is reported separately.",
              "", "| Model / seed | Training seconds | Peak CUDA allocation, MiB | Process cumulative peak CPU RSS, MiB |",
              "|---|---:|---:|---:|"]
    for variant in VARIANTS:
        for seed in range(3):
            r = resources["per_seed"][f"{variant}/seed{seed}"]
            lines.append(f"| {variant} / {seed} | {r['training_elapsed_seconds']:.3f} | {r['peak_cuda_allocated_bytes_during_training']/2**20:.2f} | {r['process_cumulative_peak_cpu_rss_bytes']/2**20:.2f} |")
    lines += ["", "Both models have 417,218 trainable parameters. Training time includes the frozen engine's gradient/input checks. CPU RSS is the process high-water mark and is not a per-model allocation measurement.",
              "", "The historical reference differs in architecture and execution context. Neither a small accuracy difference nor attention diagnostics establishes a physiological mechanism.",
              "", f"Source study: `{study.relative_to(ROOT)}`.",
              f"Study manifest SHA256: `{digest(study / 'manifest.json')}`.",
              "", "Full-precision values, checkpoints, seed predictions, ensembles and bootstrap draws remain in the completed study. No blending, postprocessing or test prediction was performed.", ""]
    (output / "README.md").write_text("\n".join(lines))
    receipt = {"status": "complete", "study_manifest_sha256": digest(study / "manifest.json"),
               "report_script_sha256": digest(Path(__file__)), "training_performed": False,
               "files": {p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file()}}
    (output / "report.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.study, args.output)
    print(f"Report written: {args.output}")
