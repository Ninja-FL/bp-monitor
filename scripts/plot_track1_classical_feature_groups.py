#!/usr/bin/env python3
"""Publication figure: classical feature groups, ensemble WMAE and saved CIs.

Reads accepted development estimates only; no fitting or bootstrap reruns.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "results/track1/report_matched_fusion_v1/20261023_final"
VERIFICATION = ROOT / "results/track1/report_matched_fusion_v1/20261023_final_verification/verification.json"
OUTPUT = ROOT / "reports/track1/report_matched_fusion_v1/20261026_classical_feature_groups"
LABELS = {
    "C01": "Metadata",
    "C02": "All signal features",
    "C03": "Metadata + PPG",
    "C04": "Metadata + ECG",
    "C05": "Metadata + acc.",
    "C06": "Metadata + PPG + ECG",
    "C07": "All features",
    "C08": "All features + ECG shape",
    "C09": "All features + ECG shape + aux.",
}
GROUPS = (
    ("(a) Metadata and signal inputs", ("C01", "C02"), (10.4, 9.4), 11.2, 8.95, 11.65, "#356994"),
    ("(b) Signal feature groups", ("C03", "C04", "C05", "C06"), (7.5, 6.5, 5.5, 4.5), 8.3, 4.05, 8.75, "#257568"),
    ("(c) ECG shape and auxiliary features", ("C07", "C08", "C09"), (2.6, 1.6, .6), 3.4, .15, 3.85, "#A35E2D"),
)
CAPTION = (
    "Predictive performance of the classical feature configurations on the development-validation split. "
    "Panels group (a) metadata and signal inputs, (b) signal feature combinations, and (c) ECG-shape and "
    "auxiliary-feature extensions. Points show the WMAE of the three-seed prediction ensemble; horizontal "
    "lines show percentile 95% confidence intervals from 10,000 paired subject-level bootstrap resamples "
    "of 180 subjects (724 recordings). Exact plotting values are retained in figure_data.json; printed "
    "values are rounded to three decimals. All sections use the same scale; lower WMAE is better. "
    "C02 retains recording round while excluding demographic and medication variables. ECG denotes "
    "the upstream ECG/PAT feature group; acc. denotes accelerometry; aux. denotes the vascular-age gap, "
    "medication interactions and predicted SBP used by the DBP regressor. Intervals are conditional on "
    "the fitted models and do not account for validation-based selection."
)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_rows(analysis, verification):
    receipt = json.loads(verification.read_text())
    complete_path = analysis / "complete.json"
    complete = json.loads(complete_path.read_text())
    metric_path = analysis / "metrics.json"
    if (receipt["status"] != "passed" or Path(receipt["run"]).resolve() != analysis.resolve()
            or receipt["complete_sha256"] != digest(complete_path)
            or complete["files"]["metrics.json"] != digest(metric_path)):
        raise ValueError("Metrics do not match the accepted analysis")
    metrics = json.loads(metric_path.read_text())
    rows = []
    for key, label in LABELS.items():
        item = metrics["rows"]["raw_classical_" + key]
        estimate = item["validation"]["weighted_MAE"]
        low, high = item["validation_ci95"]["weighted_MAE"]
        if not np.isfinite([estimate, low, high]).all() or not low <= estimate <= high:
            raise ValueError("Invalid metric or interval: " + key)
        rows.append({"method": key, "label": label, "ensemble_WMAE": estimate,
                     "ci95_low": low, "ci95_high": high})
    return rows


def draw(rows, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.linewidth": .6, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(7.3, 4.5), facecolor="white")
    ax = fig.add_axes([.385, .19, .34, .70])
    mixed = blended_transform_factory(fig.transFigure, ax.transData)
    lookup = {row["method"]: row for row in rows}

    ax.set_xlim(5.5, 9.5)
    ax.set_ylim(-.3, 12.2)
    ax.set_xticks([6, 7, 8, 9])
    ax.set_yticks([])
    ax.tick_params(axis="x", length=3, color="#66717A", labelsize=8.5)
    for spine in ("left", "right", "top"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#9BA4AC")
    ax.set_xlabel("Weighted MAE (mmHg); lower is better", fontsize=8.4, labelpad=6)

    for title, keys, ys, heading_y, bottom, top, color in GROUPS:
        ax.add_patch(Rectangle((.015, bottom), .97, top - bottom, transform=mixed,
                              facecolor="#F3F5F7", edgecolor="none", clip_on=False, zorder=-3))
        ax.text(.025, heading_y, title, transform=mixed, ha="left", va="center",
                fontsize=9.1, weight="bold", color=color, clip_on=False)
        # Separate, same-scale guides keep section headings free of plot lines.
        ax.vlines([6, 7, 8, 9], min(ys) - .35, max(ys) + .35,
                  color="#DCE1E5", linewidth=.55, zorder=-1)
        for key, y in zip(keys, ys):
            row = lookup[key]
            estimate, low, high = (row[name] for name in ("ensemble_WMAE", "ci95_low", "ci95_high"))
            ax.errorbar(estimate, y, xerr=[[estimate - low], [high - estimate]],
                        fmt="o", markersize=4.6, color=color, ecolor=color,
                        elinewidth=1.25, capsize=2.6, capthick=.9, zorder=2)
            ax.text(.025, y, key + " " + row["label"], transform=mixed,
                    ha="left", va="center", fontsize=8.7, color="#18212A", clip_on=False)
            ax.text(.975, y, f"{estimate:.3f} [{low:.3f}, {high:.3f}]", transform=mixed,
                    ha="right", va="center", fontsize=8.5, color="#18212A", clip_on=False)

    fig.text(.025, .967, "Classical models: raw validation performance", fontsize=11,
             weight="bold", ha="left", va="top", color="#18212A")
    ax.text(.975, 12.0, "WMAE [95% CI]", transform=mixed, ha="right", va="center",
            fontsize=8.8, weight="bold", color="#38434D", clip_on=False)
    fig.text(.025, .025,
             "Points: three-seed prediction ensembles. Lines: 95% subject-bootstrap confidence intervals.\n"
             "C02 retains recording round. acc.: accelerometry; aux.: auxiliary derived features.",
             fontsize=7.2, color="#38434D", ha="left", va="bottom", linespacing=1.45)

    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / ("classical_feature_groups_wmae." + extension), dpi=400)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, default=ANALYSIS)
    parser.add_argument("--verification", type=Path, default=VERIFICATION)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if output == args.analysis.resolve() or output.is_relative_to(args.analysis.resolve()):
        raise ValueError("Figure outputs must be separate from accepted analysis")
    rows = load_rows(args.analysis, args.verification)
    output.mkdir(parents=True, exist_ok=True)
    draw(rows, output)
    sources = {name: {"path": str(path.resolve()), "sha256": digest(path)}
               for name, path in (("metrics", args.analysis / "metrics.json"),
                                   ("verification", args.verification), ("renderer", Path(__file__)))}
    data = {"metric": "WMAE = 0.6 SBP MAE + 0.4 DBP MAE", "units": "mmHg",
            "endpoint": "raw development-validation", "ensemble_seeds": [0, 1, 2],
            "bootstrap_draws": 10000, "bootstrap_unit": "subject", "rows": rows, "sources": sources}
    (output / "figure_data.json").write_text(json.dumps(data, indent=2) + "\n")
    (output / "caption.txt").write_text(CAPTION + "\n")
    (output / "README.md").write_text(
        "# Classical feature-group performance\n\n"
        "Three stacked point-and-interval sections share a common horizontal scale. "
        "The right column prints ensemble WMAE and its 95% interval to three decimal places. "
        "The nine labels follow the requested manuscript terminology.\n\n"
        "![Figure](classical_feature_groups_wmae.png)\n\n"
        "[Vector PDF](classical_feature_groups_wmae.pdf) | "
        "[Editable SVG](classical_feature_groups_wmae.svg)\n\n"
        "Recommended manuscript placement: full text width (about 7.3 inches), "
        "spanning both columns in a two-column paper.\n\n"
        "## Suggested caption\n\n" + CAPTION + "\n\n"
        "Section (a) compares metadata and signal-input alternatives; C02 versus C07 "
        "assesses adding participant metadata to the same signal features and recording round. "
        "Individual interval overlap does not replace a paired difference interval.\n")
    print(json.dumps({"output": str(output), "methods": len(rows),
                      "formats": ["png", "pdf", "svg"], "new_fits": 0,
                      "bootstrap_recomputed": False}, indent=2))


if __name__ == "__main__":
    main()
