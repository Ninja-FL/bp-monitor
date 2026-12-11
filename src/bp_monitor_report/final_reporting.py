"""Render aggregate Phase 4 tables and scientific figures from accepted arrays.

This module does not fit models or transformations, select checkpoints, or run
model inference. Patient-level source arrays are read for aggregate hexbin plots
and are never copied into the report directory.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from .classical_utils import ROOT, hash_file, read_json, write_json

METRICS = ("SBP_MAE", "DBP_MAE", "weighted_MAE")
TITLES = ("SBP MAE", "DBP MAE", "Weighted MAE")
ARMS = ("classical", "neural", "hybrid")
STAGES = ("raw", "subject_average", "round_corrected")
COLORS = {"classical": "#28649b", "neural": "#16816a", "hybrid": "#b25d22", "reference": "#7b8190"}
STAGE_LABELS = {"raw": "Raw", "subject_average": "Within-subject mean", "round_corrected": "+ round correction",
                "stretch_1p3": "+ high-BP stretch 1.3", "stretch_1p7": "+ high-BP stretch 1.7"}
CLASSICAL_LABELS = {
    "C00": "Training median reference", "C01": "Metadata", "C02": "Signals + round",
    "C03": "Metadata + PPG", "C04": "Metadata + ECG", "C05": "Metadata + accelerometry",
    "C06": "Metadata + PPG + ECG", "C07": "All original features", "C08": "+ ECG shape",
    "C09": "+ age gap, interactions, chain",
}
NEURAL_LABELS = {
    "N01": "Raw-signal CNN–BiLSTM", "N02": "Original four-branch FusionNet",
    "N03": "Global tokens, CLS + globals", "N04": "Temporal tokens, CLS + globals",
    "N05": "Global tokens, CLS only", "N06": "Temporal tokens, CLS only",
    "N07": "Average waveform", "N08": "Mean beat embeddings",
    "N09": "Unordered beat attention", "N10": "Timed beat attention",
}
CI_NOTE = ("95% descriptive intervals: 10,000 paired whole-subject bootstrap draws; "
           "fixed models and selection, no selection adjustment.")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hash_file(path)}


def check_reference(ref):
    path = Path(ref["path"])
    require(path.is_file() and hash_file(path) == ref["sha256"], "Source identity changed: " + str(path))
    return path


def check_complete(run):
    complete = read_json(run / "complete.json")
    require(complete["status"] == "analysis_complete", "Analysis is not complete")
    for relative, digest in complete["files"].items():
        require(hash_file(run / relative) == digest, "Analysis output identity changed: " + relative)
    return complete


def write_csv(path, rows):
    require(bool(rows), "Refusing empty table: " + str(path))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(headers, rows):
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(map(cell, headers)) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |"] +
                     ["| " + " | ".join(map(cell, row)) + " |" for row in rows])


def metric_table(row_ids, catalog, metrics):
    rows = []
    for row_id in row_ids:
        meta, score = catalog["rows"][row_id], metrics["rows"][row_id]
        row = {"row_id": row_id, "label": meta["label"], "kind": meta["kind"],
               "method_id": meta["method_id"], "policy": meta["policy"],
               "stage": meta["stage"], "exploratory": meta["exploratory"]}
        for metric in METRICS:
            row["train_" + metric] = score["train"][metric]
            row["validation_" + metric] = score["validation"][metric]
            row["validation_" + metric + "_ci95_low"] = score["validation_ci95"][metric][0]
            row["validation_" + metric + "_ci95_high"] = score["validation_ci95"][metric][1]
        rows.append(row)
    return rows


def compact_metric_table(rows):
    result = []
    for row in rows:
        values = [row["row_id"], row["label"], "exploratory" if row["exploratory"] else "standard"]
        for metric in METRICS:
            values.append(f'{row["train_" + metric]:.4f}')
            values.append(f'{row["validation_" + metric]:.4f} [{row["validation_" + metric + "_ci95_low"]:.4f}, '
                          f'{row["validation_" + metric + "_ci95_high"]:.4f}]')
        result.append(values)
    return markdown_table(["Row", "Method / stage", "Status", "Train SBP", "Validation SBP [95% CI]",
                           "Train DBP", "Validation DBP [95% CI]", "Train WMAE", "Validation WMAE [95% CI]"], result)


def configure_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 12, "axes.labelsize": 10,
                         "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "savefig.facecolor": "white", "figure.facecolor": "white"})


def style_axis(ax, grid="x"):
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color="#d8dde3", alpha=.65, linewidth=.6)


def save_figure(fig, output, name):
    fig.savefig(output / (name + ".png"), dpi=180, bbox_inches="tight")
    fig.savefig(output / (name + ".pdf"), bbox_inches="tight", metadata={"Creator": "bp-monitor aggregate report"})
    plt.close(fig)


def raw_figure(metrics, selection, output):
    ids = [f"raw_classical_C{i:02d}" for i in range(10)]
    ids += [f"raw_neural_{selection['best_by_architecture'][n]}_main" for n in sorted(selection["best_by_architecture"])]
    ids += ["selected_hybrid_raw"]
    labels = [f"C{i:02d}  {CLASSICAL_LABELS[f'C{i:02d}']}" for i in range(10)]
    labels += [selection["best_by_architecture"][n] + "  " + NEURAL_LABELS[n] for n in sorted(selection["best_by_architecture"])]
    labels += [f"Hybrid  {selection['classical']} + {selection['dnn']} (α={selection['alpha']:.1f})"]
    colors = [COLORS["reference"]] + [COLORS["classical"]] * 9 + [COLORS["neural"]] * 10 + [COLORS["hybrid"]]
    ys = np.arange(len(ids))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 9.2), sharey=True)
    for ax, metric, title in zip(axes, METRICS, TITLES):
        for y, rid, color in zip(ys, ids, colors):
            value = metrics["rows"][rid]["validation"][metric]
            lower, upper = metrics["rows"][rid]["validation_ci95"][metric]
            ax.plot([lower, upper], [y, y], color=color, lw=1.4)
            selected = rid in (f"raw_classical_{selection['classical']}", f"raw_neural_{selection['dnn']}_main", "selected_hybrid_raw")
            ax.plot(value, y, "D" if selected else "o", color=color, ms=5.4 if selected else 4.3)
        ax.axhline(10.5, color="#a6abb3", lw=.7)
        ax.axhline(.5, color="#a6abb3", lw=.7)
        ax.set_title(title)
        ax.set_xlabel("Validation error (mmHg)")
        style_axis(ax)
        ax.set_ylim(-.8, 20.8)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    axes[0].set_yticks(ys, labels)
    for tick, rid in zip(axes[0].get_yticklabels(), ids):
        if rid in (f"raw_classical_{selection['classical']}", f"raw_neural_{selection['dnn']}_main", "selected_hybrid_raw"):
            tick.set_fontweight("bold")
    fig.suptitle("Raw development comparison: classical, neural and hybrid pipelines", x=.53, y=.98, fontsize=14)
    fig.text(.02, .025, "All classical configurations; best eligible condition per neural architecture. Diamonds mark selected components / blend.\n"
             + CI_NOTE + "\n724 recordings from 180 validation subjects. WMAE = 0.6 × SBP MAE + 0.4 × DBP MAE.", fontsize=9)
    fig.subplots_adjust(left=.33, right=.985, top=.92, bottom=.13, wspace=.18)
    save_figure(fig, output, "raw_family_comparison")


def stage_figure(metrics, selection, output):
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.7), sharex=True)
    arm_names = {"classical": selection["classical"] + " classical", "neural": selection["dnn"] + " mean beats",
                 "hybrid": f"Hybrid (α={selection['alpha']:.1f})"}
    for row, partition in enumerate(("train", "validation")):
        for ax, metric, title in zip(axes[row], METRICS, TITLES):
            for arm in ARMS:
                records = [metrics["rows"][f"selected_{arm}_{stage}"] for stage in STAGES]
                values = [record[partition][metric] for record in records]
                ax.plot(range(3), values, "o-", ms=4, lw=1.5, color=COLORS[arm], label=arm_names[arm])
                if partition == "validation":
                    for x, record in enumerate(records):
                        lower, upper = record["validation_ci95"][metric]
                        ax.vlines(x, lower, upper, color=COLORS[arm], alpha=.45, linewidth=1.2)
            ax.set_title(title if row == 0 else "")
            ax.set_ylabel(("Clean train" if row == 0 else "Validation") + " error (mmHg)")
            ax.set_xticks(range(3), ["Raw", "Subject\nmean", "+ round\ncorrection"])
            style_axis(ax, "y")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(.53, .95), frameon=False)
    fig.suptitle("Selected pipelines: identical standard postprocessing stages", fontsize=14, y=.995)
    fig.text(.04, .025, "Train errors use fixed-checkpoint inference; the same validation-selected components and α are retained throughout.\n"
             "Subject averaging uses multiple recordings per participant; round offsets are fitted from training subjects only.\n" + CI_NOTE, fontsize=9)
    fig.subplots_adjust(left=.07, right=.985, top=.86, bottom=.18, hspace=.3, wspace=.3)
    save_figure(fig, output, "selected_pipeline_stages")


def load_learning_curves(raw_run, raw_metrics):
    raw_sources = read_json(raw_run / "source_manifest.json")
    refs, histories, points = {}, [], []
    for arm, candidate in (("baseline", "N01-01"), ("existing", "N08-01")):
        input_ref = raw_sources["inputs"][arm]
        check_reference(input_ref["complete"])
        source_run = Path(input_ref["run"])
        complete = read_json(source_run / "complete.json")
        require(hash_file(source_run / "source_manifest.json") == complete["files"]["source_manifest.json"], "Unbound learning-history source")
        source = read_json(source_run / "source_manifest.json")
        refs[arm + "_source_manifest"] = reference(source_run / "source_manifest.json")
        seed_sources = source["per_seed"] if arm == "baseline" else source["candidates"][candidate]["per_seed"]
        candidate_metrics = raw_metrics["candidates"][candidate]
        for seed in sorted(seed_sources, key=int):
            seed_source = seed_sources[seed]
            history_path = check_reference(seed_source["history"])
            refs[candidate + "_seed" + seed] = seed_source["history"]
            if arm == "baseline":
                with history_path.open(newline="") as stream:
                    history = list(csv.DictReader(stream))
                for row in history:
                    histories.append({"candidate": candidate, "seed": int(seed), "epoch": int(row["epoch"]),
                                      "optimizer_training_WMAE": float(row["train_weighted_mae"]),
                                      "clean_training_WMAE": "", "validation_WMAE": float(row["val_weighted_mae"])})
            else:
                for row in read_json(history_path)["epochs"]:
                    histories.append({"candidate": candidate, "seed": int(seed), "epoch": int(row["epoch"]),
                                      "optimizer_training_WMAE": row["augmented_training_weighted_mae_mmhg"],
                                      "clean_training_WMAE": row["train"]["weighted_mae"],
                                      "validation_WMAE": row["validation"]["weighted_mae"]})
            for policy in ("main", "final"):
                points.append({"candidate": candidate, "seed": int(seed), "policy": policy,
                               "epoch": candidate_metrics["epochs"][policy][seed],
                               "clean_training_WMAE": candidate_metrics[policy]["per_seed"][seed]["train"]["weighted_MAE"],
                               "validation_WMAE": candidate_metrics[policy]["per_seed"][seed]["validation"]["weighted_MAE"]})
    return histories, points, refs


def learning_figure(histories, points, output):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), sharey="row")
    c_opt, c_train, c_val = "#a3814e", "#28649b", "#16816a"
    for row_index, candidate in enumerate(("N01-01", "N08-01")):
        seeds = sorted({row["seed"] for row in histories if row["candidate"] == candidate})
        for ax, seed in zip(axes[row_index], seeds):
            rows = [row for row in histories if row["candidate"] == candidate and row["seed"] == seed]
            epochs = [row["epoch"] for row in rows]
            ax.plot(epochs, [row["optimizer_training_WMAE"] for row in rows], color=c_opt, ls=":", lw=1.7)
            ax.plot(epochs, [row["validation_WMAE"] for row in rows], color=c_val, lw=1.5)
            if candidate == "N08-01":
                ax.plot(epochs, [row["clean_training_WMAE"] for row in rows], color=c_train, lw=1.5)
            seed_points = [p for p in points if p["candidate"] == candidate and p["seed"] == seed]
            selected = next(p for p in seed_points if p["policy"] == "main")
            ax.axvline(selected["epoch"], color="#7d858f", lw=.8, ls="--")
            ax.plot(selected["epoch"], selected["validation_WMAE"], "D", color=c_val, ms=5)
            if candidate == "N01-01":
                for point in reversed(seed_points):
                    ax.plot(point["epoch"], point["clean_training_WMAE"], "s" if point["policy"] == "final" else "D",
                            ms=5, color=c_train, markerfacecolor="white" if point["policy"] == "final" else c_train)
            ax.set_title(f"{candidate} · seed {seed} · selected epoch {selected['epoch']}", fontsize=10)
            ax.set_xlabel("Epoch")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
            style_axis(ax, "y")
        axes[row_index, 0].set_ylabel(("CNN–BiLSTM" if row_index == 0 else "Mean beat embeddings") + "\nWMAE (mmHg)")
    legend = [Line2D([], [], color=c_opt, ls=":", lw=1.7, label="Optimizer-time training diagnostic"),
              Line2D([], [], color=c_train, lw=1.5, label="Clean training evaluation"),
              Line2D([], [], color=c_val, lw=1.5, label="Validation evaluation"),
              Line2D([], [], color="#7d858f", ls="--", marker="D", label="Selected checkpoint")]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.52, .95), ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Learning histories: per-seed diagnostics and checkpoint evaluation", fontsize=14, y=.995)
    fig.text(.04, .025, "Each panel is one seed, not the ensemble MAE. Optimizer-time curves accumulate changing-model / dropout or augmented predictions.\n"
             "CNN clean training points exist only at selected (filled diamond) and final (open square) checkpoints; no clean epoch curve is inferred.\n"
             "Mean Beats clean curves retain historical five-view evaluation. Selected epochs follow each engine's original tie rule.", fontsize=9)
    fig.subplots_adjust(left=.075, right=.985, top=.81, bottom=.18, hspace=.35, wspace=.18)
    save_figure(fig, output, "learning_curves")


def agreement_figure(predictions, selection, output):
    targets = predictions["validation_targets"]
    estimate = predictions["selected_hybrid_round_corrected__validation"]
    require(targets.shape == estimate.shape == (724, 2), "Unexpected agreement-plot population")
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 9.3))
    summary = []
    for j, target in enumerate(("SBP", "DBP")):
        y, p = targets[:, j], estimate[:, j]
        lower, upper = float(min(y.min(), p.min())), float(max(y.max(), p.max()))
        pad = .04 * (upper - lower)
        ax = axes[0, j]
        mesh = ax.hexbin(y, p, gridsize=27, mincnt=1, cmap="viridis", linewidths=.1)
        ax.plot([lower - pad, upper + pad], [lower - pad, upper + pad], color="#b14b45", ls="--", lw=1)
        ax.set(xlim=(lower - pad, upper + pad), ylim=(lower - pad, upper + pad), xlabel="Reference (mmHg)", ylabel="Prediction (mmHg)", title=target)
        fig.colorbar(mesh, ax=ax, label="Recordings per hexagon", shrink=.8)
        errors, means = p - y, (p + y) / 2
        bias, sd = float(errors.mean()), float(errors.std(ddof=1))
        band = (bias - 1.96 * sd, bias + 1.96 * sd)
        ax = axes[1, j]
        mesh = ax.hexbin(means, errors, gridsize=27, mincnt=1, cmap="viridis", linewidths=.1)
        ax.axhline(0, color="#9ca2aa", lw=.8)
        ax.axhline(bias, color="#b14b45", lw=1.2)
        for value in band:
            ax.axhline(value, color="#b14b45", ls="--", lw=.9)
        ax.set(xlabel="Mean of reference and prediction (mmHg)", ylabel="Prediction − reference (mmHg)",
               title=f"{target}: bias {bias:.2f}; descriptive band [{band[0]:.2f}, {band[1]:.2f}]",)
        fig.colorbar(mesh, ax=ax, label="Recordings per hexagon", shrink=.8)
        summary.append({"target": target, "stage": "round_corrected", "recordings": len(y), "subjects": 180,
                        "bias": bias, "record_error_sd_ddof1": sd, "descriptive_band_low": band[0], "descriptive_band_high": band[1]})
    fig.suptitle(f"Selected hybrid after subject averaging and round correction · α={selection['alpha']:.1f}", fontsize=13.5, y=.99)
    fig.text(.06, .025, "724 recordings from 180 validation subjects; hexagons aggregate records. Lower panels are descriptive Bland–Altman-style displays.\n"
             "Bands are bias ± 1.96 × record-error SD. Repeated records are dependent; these are not repeated-measure limits of agreement\n"
             "or evidence of clinical validation. Subject averaging is a multi-recording prediction setting.", fontsize=9)
    fig.subplots_adjust(left=.075, right=.97, top=.93, bottom=.15, hspace=.32, wspace=.28)
    save_figure(fig, output, "selected_hybrid_agreement")
    return summary


def contrast_label(row):
    def short(rid):
        if rid.startswith("raw_classical_"):
            return rid.removeprefix("raw_classical_")
        rest = rid.removeprefix("selected_")
        arm, stage = rest.split("_", 1)
        return f"{arm} / {STAGE_LABELS[stage]}"
    return short(row["left"]) + " − " + short(row["right"])


def contrast_figure(contrasts, output):
    rows = [row for row in contrasts["contrasts"].values() if not row["exploratory"]]
    fig, axes = plt.subplots(1, 3, figsize=(14.1, 7.6), sharey=True)
    ys = np.arange(len(rows))[::-1]
    for ax, metric, title in zip(axes, METRICS, TITLES):
        for y, row in zip(ys, rows):
            lo, hi = row["ci95"][metric]
            ax.plot([lo, hi], [y, y], color="#28649b", lw=1.4)
            ax.plot(row["point"][metric], y, "o", color="#28649b", ms=4)
        ax.axvline(0, color="#808793", ls="--", lw=.9)
        ax.set_title("Δ " + title)
        ax.set_xlabel("Left − right error (mmHg)")
        style_axis(ax)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    axes[0].set_yticks(ys, [contrast_label(row) for row in rows])
    fig.suptitle("Planned standard contrasts: paired development differences", fontsize=14, y=.99)
    fig.text(.025, .035, "Negative values favor the left pipeline. Comparisons at each processing stage retain the same components and α.\n"
             + CI_NOTE + "\nIntervals are pointwise and conditional; validation reuse prevents confirmatory superiority claims.", fontsize=9)
    fig.subplots_adjust(left=.365, right=.985, top=.92, bottom=.15, wspace=.2)
    save_figure(fig, output, "standard_paired_contrasts")


def protocol_rows():
    return [
        {"item": "Population", "specification": "720 training subjects / 2,896 recordings; 180 validation subjects / 724 recordings; fixed subject split seed 42"},
        {"item": "Primary endpoint", "specification": "Raw recording-weighted WMAE = 0.6 × SBP MAE + 0.4 × DBP MAE; mmHg"},
        {"item": "Classical pool", "specification": "C01–C09; three seeds 0/1/2; fixed 500-iteration LightGBM recipe. C00 training-median reference is not selectable"},
        {"item": "Classical metadata", "specification": "Age, sex, height, weight, BMI, medication history/today/type and recording round; signals-only C02 retains round"},
        {"item": "Neural pool", "specification": "16 conditions across ten architectures; N01 seeds 42/43/44, N02–N10 seeds 0/1/2"},
        {"item": "Checkpoints", "specification": "N01 best of 15 epochs (strict improvement); 32-epoch conditions historical best (>1e-9 improvement); N02-01/N03-01/N04-01 fixed epoch 8"},
        {"item": "Final supplements", "specification": "13 final-epoch neural rows, supplementary to this report; original fixed-final matched ablation conclusions remain primary in their own studies"},
        {"item": "Ensembles", "specification": "Equal float64 mean of three seeds' unrounded mmHg predictions; retain historical within-model/view arithmetic"},
        {"item": "Component and blend selection", "specification": "Minimum raw validation WMAE; ties within 1e-9 resolve by ID; alpha grid 0.0:0.1:1.0, lower alpha on ties"},
        {"item": "Standard stages", "specification": "Raw; within-subject averaging; averaging plus training-derived round correction. Same selected components and alpha throughout"},
        {"item": "Exploratory stages", "specification": "High-BP stretch factors 1.3 and 1.7 after correction; 1.7 has upstream public-leaderboard provenance; neither selects the main result"},
        {"item": "Uncertainty", "specification": "10,000 paired whole-subject bootstrap draws, seed 20261022; all records and sampled multiplicity retained; percentile linear 95% intervals"},
        {"item": "Interpretation", "specification": "Conditional pointwise development intervals; no selection/training uncertainty adjustment, independent test cohort, or clinical compliance claim"},
        {"item": "Train evaluation", "specification": "Fixed-checkpoint evaluation-mode predictions; C09 uses final age and SBP chain states; optimizer-time curves are separately labeled diagnostics"},
    ]


def input_rows(inventory):
    rows = []
    for method in inventory["classical"]["methods"]:
        mid = method["protocol_row_id"]
        counts = method.get("predictor_count", method.get("predictor_count_sbp"))
        rows.append({"method": mid, "name": CLASSICAL_LABELS[mid], "input_setting": "Constant training medians" if mid == "C00" else
                     ("Handcrafted PPG / ECG / accelerometry features and declared metadata subsets; signals-only C02 retains round" if mid != "C09" else
                      "C08 features + train-only vascular-age gap + medication interactions; predicted SBP is one extra DBP input"),
                     "predictors_or_parameters": str(counts) + (" SBP predictors; 176 DBP predictors" if mid == "C09" else " predictors"),
                     "recipe": "Deterministic reference" if mid == "C00" else "500 LightGBM iterations; seeds 0/1/2"})
    for method in inventory["dnn"]["architectures"]:
        mid = method["protocol_row_id"]
        if mid == "N01":
            setting = "17 raw signal channels (16 PPG + ECG) + four demographic inputs; no accelerometry input"
        elif mid == "N02":
            setting = "Tabular features + PPG16 template + joint ECG1/PPG4 template + accelerometry3/scalars; four branches"
        elif mid in ("N03", "N04", "N05", "N06"):
            setting = "Tabular, PPG16 template, joint ECG/PPG temporal features, accelerometry and scalar context; five context streams"
        else:
            setting = "Same five context streams plus individual joint ECG/PPG beats; waveform/embedding aggregation or beat attention varies"
        rows.append({"method": mid, "name": NEURAL_LABELS[mid], "input_setting": setting,
                     "predictors_or_parameters": str(method["parameters"]) + " parameters" if method["parameters"] is not None else "Not inventoried",
                     "recipe": "15 epochs, LR 0.001" if mid == "N01" else "8 epochs, LR 0.002" if mid == "N02" else
                     "8 or 32 epochs; LR 0.002/0.004/0.008" if mid in ("N03", "N04") else "32 epochs, LR 0.002"})
    return rows


def seed_tables(raw_metrics):
    """Seed summaries are descriptive errors, explicitly distinct from ensembles."""
    individual, spread = [], []
    sources = [(cid, "main", record["per_seed"]) for cid, record in raw_metrics["classical"].items() if record["per_seed"]]
    sources += [(cid, policy, record[policy]["per_seed"]) for cid, record in raw_metrics["candidates"].items()
                for policy in (("main", "final") if record["main_policy"] != "final" else ("main",))]
    for candidate, policy, per_seed in sources:
        for partition in ("train", "validation"):
            for seed in sorted(per_seed, key=int):
                individual.append({"method": candidate, "policy": policy, "partition": partition,
                                   "seed": int(seed), **per_seed[seed][partition]})
            row = {"method": candidate, "policy": policy, "partition": partition, "seed_count": len(per_seed)}
            for metric in METRICS:
                values = np.array([per_seed[s][partition][metric] for s in sorted(per_seed, key=int)])
                row[metric + "_mean_of_seed_errors"] = float(values.mean())
                row[metric + "_sample_sd"] = float(values.std(ddof=1))
                row[metric + "_minimum"] = float(values.min())
                row[metric + "_maximum"] = float(values.max())
            spread.append(row)
    return individual, spread


def render(analysis: Path, verification: Path, raw_run: Path, output: Path):
    analysis, verification, raw_run, output = [Path(p).resolve() for p in (analysis, verification, raw_run, output)]
    require(not output.exists(), "Report output must be fresh: " + str(output))
    check_complete(analysis)
    receipt = read_json(verification)
    require(receipt["status"] == "passed" and Path(receipt["run"]).resolve() == analysis and
            receipt["complete_sha256"] == hash_file(analysis / "complete.json"), "Independent acceptance does not bind analysis")
    check_complete(raw_run)
    source = read_json(analysis / "source_manifest.json")
    # The accepted raw analysis must be an explicit source of the final analysis.
    phase3_ref = source["inputs"]["phase3"]
    require(Path(phase3_ref["run"]).resolve() == raw_run and
            check_reference(phase3_ref["complete"]).resolve() == raw_run / "complete.json", "Raw source analysis is not bound by final analysis")
    catalog, metrics, contrasts = [read_json(analysis / f"{name}.json") for name in ("catalog", "metrics", "contrasts")]
    selection = metrics["selection"]
    raw_metrics = read_json(raw_run / "metrics.json")
    require(selection == read_json(raw_run / "selection.json"), "Raw selection changed")
    require(len(catalog["row_order"]) == 54 and len(set(catalog["row_order"])) == 54, "Expected 54 distinct analysis rows")
    require(len(contrasts["contrasts"]) == 24, "Expected 24 planned contrasts")
    inventory_path = check_reference(source["inventory"])
    inventory = read_json(inventory_path)
    histories, checkpoint_points, history_refs = load_learning_curves(raw_run, raw_metrics)
    rows = metric_table(catalog["row_order"], catalog, metrics)
    groups = {"all_methods": rows,
              "raw_all_methods": [row for row in rows if row["row_id"].startswith("raw_")],
              "neural_16_conditions": [row for row in rows if row["row_id"].startswith("raw_neural_") and row["row_id"].endswith("_main")],
              "neural_13_final_supplements": [row for row in rows if row["row_id"].startswith("raw_neural_") and row["row_id"].endswith("_final")],
              "selected_standard_stages": [row for row in rows if row["row_id"].startswith("selected_") and not row["exploratory"]],
              "selected_exploratory_stages": [row for row in rows if row["row_id"].startswith("selected_") and row["exploratory"]]}
    require([len(groups[name]) for name in groups] == [54, 39, 16, 13, 9, 6], "Unexpected table coverage")
    output.mkdir(parents=True)
    tables, figures = output / "tables", output / "figures"
    tables.mkdir()
    figures.mkdir()
    for name, records in groups.items():
        write_csv(tables / (name + ".csv"), records)
    contrast_rows = []
    for cid, record in contrasts["contrasts"].items():
        row = {"contrast_id": cid, "left": record["left"], "right": record["right"], "exploratory": record["exploratory"]}
        for metric in METRICS:
            row[metric + "_difference"] = record["point"][metric]
            row[metric + "_ci95_low"], row[metric + "_ci95_high"] = record["ci95"][metric]
        contrast_rows.append(row)
    write_csv(tables / "paired_contrasts.csv", contrast_rows)
    write_csv(tables / "learning_histories.csv", histories)
    write_csv(tables / "learning_checkpoint_evaluations.csv", checkpoint_points)
    write_csv(tables / "protocol_summary.csv", protocol_rows())
    inputs = input_rows(inventory)
    write_csv(tables / "method_inputs.csv", inputs)
    individual_seeds, seed_spread = seed_tables(raw_metrics)
    write_csv(tables / "per_seed_errors.csv", individual_seeds)
    write_csv(tables / "seed_spread.csv", seed_spread)
    alpha_rows = []
    for record in raw_metrics["hybrids"]:
        row = {"alpha": record["alpha"], "selected": record["alpha_index"] == selection["alpha_index"]}
        row.update({partition + "_" + metric: record[partition][metric]
                    for partition in ("train", "validation") for metric in METRICS})
        alpha_rows.append(row)
    write_csv(tables / "raw_alpha_grid.csv", alpha_rows)
    coverage = read_json(analysis / "coverage.json")
    coverage_rows = []
    for partition, record in coverage["partitions"].items():
        for target, summaries in record["target_summary_recording_weighted"].items():
            coverage_rows.append({"partition": partition, "recordings": record["recordings"],
                                  "subjects": record["subjects"], "target": target, **summaries})
    write_csv(tables / "population_summary.csv", coverage_rows)
    configure_style()
    raw_figure(metrics, selection, figures)
    stage_figure(metrics, selection, figures)
    learning_figure(histories, checkpoint_points, figures)
    with np.load(analysis / "predictions.npz", allow_pickle=False) as predictions:
        agreement = agreement_figure(predictions, selection, figures)
    write_csv(tables / "agreement_descriptive_summary.csv", agreement)
    contrast_figure(contrasts, figures)
    sections = ["# Aggregate report tables", "All errors are mmHg. Validation intervals are descriptive, pointwise, conditional 95% subject-bootstrap intervals; training columns are clean inference errors. No individual-record tables are exported.",
                "## Protocol", markdown_table(["Item", "Specification"], [[row["item"], row["specification"]] for row in protocol_rows()]),
                "## Population", markdown_table(list(coverage_rows[0]), [list(row.values()) for row in coverage_rows]),
                "## Inputs and recipes", "This compares available pipelines; differences in inputs, optimisation, duration and tuning budget prevent an isolated architecture-effect interpretation.",
                markdown_table(list(inputs[0]), [list(row.values()) for row in inputs])]
    for name in ("raw_all_methods", "neural_16_conditions", "neural_13_final_supplements", "selected_standard_stages", "selected_exploratory_stages"):
        sections += ["## " + name.replace("_", " ").capitalize(), compact_metric_table(groups[name])]
    contrast_display = []
    for row in contrast_rows:
        values = [row["left"] + " − " + row["right"], "exploratory" if row["exploratory"] else "standard"]
        values += [f'{row[m + "_difference"]:.4f} [{row[m + "_ci95_low"]:.4f}, {row[m + "_ci95_high"]:.4f}]' for m in METRICS]
        contrast_display.append(values)
    sections += ["## Paired contrasts", "Negative differences favor the left pipeline. These intervals do not account for selection or multiplicity.",
                 markdown_table(["Left − right", "Status", "Δ SBP [95% CI]", "Δ DBP [95% CI]", "Δ WMAE [95% CI]"], contrast_display),
                 "## Raw blend grid", markdown_table(list(alpha_rows[0]), [[f"{v:.4f}" if isinstance(v, float) else v for v in row.values()] for row in alpha_rows]),
                 "## Seed variability", "The accompanying [per-seed errors](tables/per_seed_errors.csv) and [seed spread](tables/seed_spread.csv) report each fixed checkpoint's errors and the descriptive mean, sample SD, minimum and maximum across seeds. The mean of seed errors is not the error of the ensemble; main tables average predictions before scoring.",
                 "## Figure interpretation", "Raw comparison: all ten classical rows and each architecture's best eligible condition; diamonds identify the selected components and blend. Final-epoch supplements do not replace the archived matched-study endpoints.",
                 "Stage comparison: subject averaging is a multi-recording setting; offsets use training subjects only. Stretch factors are exploratory and omitted from the standard-stage figure.",
                 "Learning curves: each panel is a seed. Optimizer-time training diagnostics use changing models, dropout and/or augmentation. CNN clean train evaluations exist only at selected/final checkpoints; Mean Beats retains clean per-epoch five-view monitoring. No mean of seed errors is called ensemble MAE.",
                 "Agreement figure: hexagons aggregate validation recordings. Bias ± 1.96 record-error SD is descriptive; the display is not a repeated-measure limits-of-agreement analysis or a clinical validation claim."]
    (output / "tables.md").write_text("\n\n".join(sections) + "\n")
    summary = {"schema_version": 1, "study": "report_comparison_v1", "phase": 4, "status": "rendered", "selection": selection,
               "table_rows": {name: len(records) for name, records in groups.items()}, "paired_contrasts": len(contrast_rows),
               "figure_count": 5, "pdf_count": 5, "learning_history_rows": len(histories), "individual_record_tables": 0,
               "agreement": agreement, "limitations": [CI_NOTE, "Unequal model inputs and training recipes", "Repeated development-validation reuse", "Multi-recording averaging is a separate setting", "No independent clinical validation"]}
    write_json(output / "summary.json", summary)
    manifest = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(), "study": "report_comparison_v1", "phase": 4,
                "analysis": str(analysis), "analysis_complete": reference(analysis / "complete.json"), "verification": reference(verification),
                "raw_complete": reference(raw_run / "complete.json"), "inventory": reference(inventory_path), "learning_history_sources": history_refs,
                "renderer_sources": {str(p.relative_to(ROOT)): hash_file(p) for p in (Path(__file__), ROOT / "scripts/report_track1_report_analysis.py")},
                "files": {str(p.relative_to(output)): hash_file(p) for p in sorted(output.rglob("*")) if p.is_file()}}
    write_json(output / "manifest.json", manifest)
    return summary
