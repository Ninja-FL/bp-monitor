#!/usr/bin/env python3
"""Plot grouped split gain from the six saved, development-trained C09 boosters.

No models are refitted, and no validation labels are used. Gain is normalized
within each seed and target before taking the mean and sample SD across seeds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bp_monitor_report.classical_data import ACC, DEMO, ECG, ECG_SHAPE, GAP, MED, PPG

RUN = ROOT / "results/track1/report_classical_v1/20261022_development"
OUTPUT = ROOT / "reports/track1/report_matched_fusion_v1/20261026_classical_gain"
SEEDS = (0, 1, 2)
GROUPS = (
    ("metadata", "Metadata", DEMO),
    ("ppg", "PPG features", PPG),
    ("medication_interactions", "Medication × age/BMI", MED),
    ("ecg_pat", "ECG timing / PAT / HRV", ECG),
    ("ecg_shape", "ECG beat shape", ECG_SHAPE),
    ("accelerometry", "Accelerometry", ACC),
    ("vascular_age_gap", "Vascular-age gap", GAP),
    ("predicted_sbp", "Predicted SBP (DBP only)", ["sbp_hat"]),
)
CAPTION = (
    "Feature-group importance in the C09 LightGBM models fitted on the common development-training "
    "partition (720 subjects; 2,896 recordings). For each target and seed, the split gains of all "
    "features in a group were summed and divided by the total split gain of that model. Bars show "
    "the mean percentage across seeds 0, 1 and 2; whiskers show one sample standard deviation across "
    "seeds, not a confidence interval. Percentages sum to 100% separately for SBP and DBP before "
    "rounding. Metadata includes demographic, medication and recording-round variables; the "
    "medication-interaction group contains the three additional age/BMI interaction features. "
    "The DBP regressor also uses predicted SBP, whose gain is shown separately and is not redistributed "
    "to its source features. Split gain describes fitted-model feature importance, not the change "
    "in validation WMAE caused by adding or removing a feature group."
)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract(run: Path) -> dict:
    complete = json.loads((run / "complete.json").read_text())
    schema = json.loads((run / "schema.json").read_text())
    records = {r["relative_path"]: r for r in json.loads((run / "model_manifest.json").read_text())["records"]}
    membership = {}
    for key, _, features in GROUPS:
        for feature in features:
            if feature in membership:
                raise ValueError(f"Overlapping feature groups: {feature}")
            membership[feature] = key
    models = []
    sources = {}
    for relative in ("schema.json", "model_manifest.json"):
        actual = digest(run / relative)
        if actual != complete["files"][relative]:
            raise ValueError(f"Changed source: {relative}")
        sources[relative] = {"path": str(run / relative), "sha256": actual}
    for target in ("sbp", "dbp"):
        for seed in SEEDS:
            relative = f"models/C09_seed{seed}_{target}.txt"
            path = run / relative
            actual = digest(path)
            if actual != complete["files"][relative]:
                raise ValueError(f"Changed source: {relative}")
            record = records[relative]
            booster = lgb.Booster(model_file=str(path))
            names = booster.feature_name()
            if names != schema["C09"][target] or set(names) - set(membership):
                raise ValueError(f"Unmapped or unexpected features: {relative}")
            gains = booster.feature_importance(importance_type="gain", iteration=-1)
            if not np.isfinite(gains).all() or np.any(gains < 0) or gains.sum() <= 0:
                raise ValueError(f"Invalid split gains: {relative}")
            total = float(gains.sum())
            features = [{"feature": name, "group": membership[name], "gain": float(gain),
                         "percent": float(100 * gain / total)} for name, gain in zip(names, gains)]
            group_rows = []
            for key, _, columns in GROUPS:
                selected = [row for row in features if row["group"] == key]
                group_rows.append({"group": key, "n_features": len(selected),
                                   "gain": sum(row["gain"] for row in selected),
                                   "percent": sum(row["percent"] for row in selected) if selected else None})
            if not np.isclose(sum(row["percent"] or 0 for row in group_rows), 100):
                raise ValueError("Feature groups do not partition total gain")
            models.append({"target": target, "seed": seed, "path": str(path), "sha256": actual,
                           "trees": booster.num_trees(), "n_features": len(names),
                           "training_subjects": len(record["fit_subjects"]),
                           "training_recordings": len(record["fit_ids"]),
                           "total_gain": total, "groups": group_rows, "features": features})
    rows = []
    for index, (key, label, features) in enumerate(GROUPS):
        row = {"group": key, "label": label, "feature_columns": features}
        for target in ("sbp", "dbp"):
            target_models = [model for model in models if model["target"] == target]
            values = [model["groups"][index]["percent"] for model in target_models]
            available = all(value is not None for value in values)
            row[target] = {"present": available, "seed_percentages": values,
                           "mean_percent": float(np.mean(values)) if available else None,
                           "sd_percent": float(np.std(values, ddof=1)) if available else None}
        rows.append(row)
    for name, path in (("renderer", Path(__file__).resolve()),
                       ("feature_definitions", ROOT / "src/bp_monitor_report/classical_data.py")):
        sources[name] = {"path": str(path), "sha256": digest(path)}
    return {"method": "C09", "metric": "share of total LightGBM split gain", "units": "%",
            "normalization": "within each seed and target, before equal-weight averaging across seeds",
            "seeds": list(SEEDS), "whiskers": "sample SD across seeds (ddof=1); not a confidence interval",
            "source_partition": "development training", "new_fits": 0, "validation_labels_used": False,
            "lightgbm_version": lgb.__version__, "groups": rows, "models": models, "sources": sources}


def draw(data: dict, output: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.linewidth": .6, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "savefig.facecolor": "white"})
    fig = plt.figure(figsize=(7.3, 4.45), facecolor="white")
    ax = fig.add_axes([.315, .21, .65, .66])
    rows = data["groups"]
    positions = np.arange(len(rows))
    ax.set_xlim(0, 50)
    ax.set_ylim(len(rows) - .45, -.55)
    ax.set_xticks(np.arange(0, 51, 10))
    ax.set_yticks(positions, [row["label"] for row in rows], fontsize=9)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", length=3, color="#9BA4AC", labelsize=8.5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E1E5E9", linewidth=.6)
    ax.axhspan(6.5, 7.5, color="#F3F5F7", zorder=-2)
    for spine in ("right", "top", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#9BA4AC")
    for target, offset, color, label in (("sbp", -.17, "#2878B5", "SBP model"),
                                          ("dbp", .17, "#E86F35", "DBP model")):
        indices = [i for i, row in enumerate(rows) if row[target]["present"]]
        means = np.array([rows[i][target]["mean_percent"] for i in indices])
        sds = np.array([rows[i][target]["sd_percent"] for i in indices])
        ys = np.array(indices) + offset
        ax.barh(ys, means, height=.28, color=color, label=label, zorder=2)
        ax.errorbar(means, ys, xerr=sds, fmt="none", ecolor="#333D47",
                    elinewidth=.65, capsize=1.8, capthick=.65, zorder=3)
        for y, mean, sd in zip(ys, means, sds):
            ax.text(mean + sd + .65, y, f"{mean:.1f}%", va="center", ha="left",
                    fontsize=8.2, color="#18212A")
    ax.text(.6, 7 - .17, "Not used", va="center", ha="left", fontsize=7.7,
            color="#68737D", style="italic")
    ax.legend(loc="lower right", bbox_to_anchor=(.995, .04), frameon=False,
              fontsize=8.6, handlelength=1.4, labelspacing=.55)
    ax.set_xlabel("Share of total split gain (%)", fontsize=9, labelpad=6)
    fig.text(.025, .967, "Feature-group importance in C09", ha="left", va="top",
             fontsize=11, weight="bold", color="#18212A")
    fig.text(.025, .914, "LightGBM fitted on the common development-training split", ha="left", va="top",
             fontsize=8.5, color="#53606B")
    fig.text(.025, .035,
             "Bars: mean over three seeds. Whiskers: ±1 SD across seeds.\n"
             "Metadata includes demographics, medication variables and recording round.\n"
             "Predicted SBP is an additional DBP input; its gain is shown separately.",
             ha="left", va="bottom", fontsize=7.3, color="#38434D", linespacing=1.35)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"classical_c09_group_gain.{extension}", dpi=400)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    if output == run or output.is_relative_to(run):
        raise ValueError("Save the figure outside the frozen experiment directory")
    data = extract(run)
    output.mkdir(parents=True, exist_ok=True)
    draw(data, output)
    (output / "figure_data.json").write_text(json.dumps(data, indent=2) + "\n")
    (output / "caption.txt").write_text(CAPTION + "\n")
    shares = {row["group"]: {target: row[target]["mean_percent"] for target in ("sbp", "dbp")}
              for row in data["groups"]}
    (output / "interpretation.txt").write_text(
        "The screenshot reports relative split-gain importance. This is a descriptive summary of "
        "the fitted trees, not a percentage improvement in validation MAE, WMAE or explained variance. "
        "Correlated features can share or exchange gain, and group sizes differ.\n\n"
        f"Metadata ({shares['metadata']['sbp']:.1f}%) and medication-related age/BMI interactions "
        f"({shares['medication_interactions']['sbp']:.1f}%) account for the largest combined share of "
        f"SBP split gain, whereas PPG features account for the largest share of DBP gain "
        f"({shares['ppg']['dbp']:.1f}%). ECG beat-shape features receive {shares['ecg_shape']['sbp']:.1f}% "
        f"and {shares['ecg_shape']['dbp']:.1f}% of SBP and DBP gain, respectively. "
        f"Predicted SBP accounts for {shares['predicted_sbp']['dbp']:.1f}% of DBP gain and carries "
        "information from the SBP regressor's "
        "inputs. These results complement the C01-C09 validation comparisons; they do not estimate "
        "how much validation error would increase if a group were removed.\n\n"
        "Comparison with the upstream figure: the upstream README describes five-seed models fitted "
        "on all 900 subjects, with DBP trained without SBP chaining. This figure uses the actual C09 "
        "three-seed models fitted on 720 development-training subjects, retaining DBP chaining. "
        "Its metadata group includes demographics, baseline medication variables and recording round; "
        "it is therefore named Metadata rather than Demographics.\n\n"
        "Reproduce from the repository root:\n"
        "MPLCONFIGDIR=/tmp/bp-report-matplotlib /home/hshi/anaconda3/envs/bp-monitor/bin/python "
        "scripts/plot_track1_classical_group_gain.py\n\n"
        "LightGBM definition: https://lightgbm.readthedocs.io/en/stable/pythonapi/"
        "lightgbm.Booster.html#lightgbm.Booster.feature_importance\n"
    )
    print(json.dumps({"output": str(output), "models": len(data["models"]),
                      "groups": len(data["groups"]), "new_fits": 0}, indent=2))


if __name__ == "__main__":
    main()
