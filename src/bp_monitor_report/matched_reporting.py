"""Render the additive matched-fusion report from independently accepted arrays.

The earlier report's pure table/plot utilities are reused without modification.
Candidate selection, stage labels and learning histories follow the new pool.
No models, calibration quantities or blend weights are fitted here.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import final_reporting as presentation
from . import neural_verify as audit
from .classical_utils import ROOT, hash_file, read_json, write_json


STUDY = "report_matched_fusion_v1"
CANDIDATES = ("N01-01", "N02-02", "N03-02", "N04-02", "N05-01", "N06-01", "N07-01", "N08-01", "N09-01", "N10-01")
METRICS = presentation.METRICS
ARMS = presentation.ARMS
STAGES = presentation.STAGES
require = audit.require
reference = presentation.reference
write_csv = presentation.write_csv
markdown_table = presentation.markdown_table


def protocol_rows():
    return [
        {"item": "Population", "specification": "Frozen split: 720 training subjects / 2,896 recordings; 180 validation subjects / 724 recordings"},
        {"item": "Endpoint", "specification": "Raw recording-weighted WMAE = 0.6 × SBP MAE + 0.4 × DBP MAE, mmHg"},
        {"item": "Classical pool", "specification": "Unchanged C01–C09 three-seed fixed-500-iteration LightGBM ensembles; C00 training-median reference is not selectable"},
        {"item": "Matched fusion pool", "specification": "Nine fusion architectures: N02-02, N03-02, N04-02 and N05-01–N10-01; 32 epochs, maximum LR 0.002, AdamW, batch 64, OneCycle; seeds 0/1/2"},
        {"item": "Official CNN exception", "specification": "N01-01 retains 15 epochs, Adam, LR 0.001, batch 16 and seeds 42/43/44; eligible in overall DNN selection, explicitly outside the matched fusion recipe"},
        {"item": "Checkpoint policy", "specification": "Per-seed validation-selected main checkpoint under each engine's original tie rule; all ten final-epoch ensembles retained as supplements"},
        {"item": "Ensembles", "specification": "Equal float64 averages of three unrounded seed predictions; means of seed errors are not ensemble errors"},
        {"item": "Selection", "specification": "Reselect classical/DNN by minimum raw validation WMAE; global-minimum ties within 1e-9 by ID; shared alpha grid 0.0:0.1:1.0, smaller alpha on ties"},
        {"item": "Standard stages", "specification": "Raw; within-subject averaging; averaging plus training-only round correction, with pair and alpha frozen"},
        {"item": "Exploratory stages", "specification": "Fixed above-median stretches 1.3/1.7 after correction; 1.7 has upstream public-leaderboard provenance; no stage-based reselection"},
        {"item": "Uncertainty", "specification": "10,000 paired whole-subject draws, seed 20261022; sampled recording multiplicities retained; linear percentile 95% intervals"},
        {"item": "Scope", "specification": "Conditional pointwise development evidence; repeated validation reuse, unequal representations and historical tuning remain; no independent clinical validation"},
        {"item": "Historical supplements", "specification": "Original sixteen-condition search and fixed-final primary ablation analyses remain preserved outside the revised main pool"},
    ]


def input_rows(inventory):
    rows = presentation.input_rows(inventory)
    for row in rows:
        if row["method"].startswith("N"):
            row["recipe"] = ("Official reference: 15 epochs, Adam, LR 0.001, batch 16; selected/final"
                             if row["method"] == "N01" else
                             "Matched fusion: 32 epochs, AdamW, max LR 0.002, batch 64, OneCycle; selected/final")
    return rows


def raw_figure(metrics, selection, output):
    ids = [f"raw_classical_C{index:02d}" for index in range(10)]
    ids += [f"raw_neural_{candidate}_main" for candidate in CANDIDATES]
    ids += ["selected_hybrid_raw"]
    labels = [f"C{index:02d}  {presentation.CLASSICAL_LABELS[f'C{index:02d}']}" for index in range(10)]
    labels += [candidate + "  " + ("Official CNN reference (15 epochs)" if candidate == "N01-01" else
               presentation.NEURAL_LABELS[candidate[:3]]) for candidate in CANDIDATES]
    labels += [f"Hybrid  {selection['classical']} + {selection['dnn']} (α={selection['alpha']:.1f})"]
    colors = [presentation.COLORS["reference"]] + [presentation.COLORS["classical"]] * 9
    colors += [presentation.COLORS["reference"]] + [presentation.COLORS["neural"]] * 9 + [presentation.COLORS["hybrid"]]
    selected = {f"raw_classical_{selection['classical']}", f"raw_neural_{selection['dnn']}_main", "selected_hybrid_raw"}
    ys = np.arange(len(ids))[::-1]
    fig, axes = presentation.plt.subplots(1, 3, figsize=(13.3, 9.2), sharey=True)
    for ax, metric, title in zip(axes, METRICS, presentation.TITLES):
        for y, row_id, color in zip(ys, ids, colors):
            record = metrics["rows"][row_id]
            ax.plot(record["validation_ci95"][metric], [y, y], color=color, lw=1.4)
            ax.plot(record["validation"][metric], y, "D" if row_id in selected else "o", color=color,
                    ms=5.4 if row_id in selected else 4.3)
        for line in (10.5, .5):
            ax.axhline(line, color="#a6abb3", lw=.7)
        ax.set_title(title)
        ax.set_xlabel("Validation error (mmHg)")
        ax.set_ylim(-.8, 20.8)
        ax.xaxis.set_major_locator(presentation.MaxNLocator(5))
        presentation.style_axis(ax)
    axes[0].set_yticks(ys, labels)
    for tick, row_id in zip(axes[0].get_yticklabels(), ids):
        if row_id in selected:
            tick.set_fontweight("bold")
    fig.suptitle("Raw comparison: common fusion training budget and official CNN reference", x=.53, y=.98, fontsize=13.5)
    fig.text(.02, .025, "Nine fusion models: 32 epochs, max LR 0.002, AdamW, batch 64. N01 retains its official 15-epoch recipe.\n"
             "Diamonds mark selected components / blend; all learned rows average three seeds. "
             "724 recordings from 180 validation subjects.\n" + presentation.CI_NOTE, fontsize=9)
    fig.subplots_adjust(left=.33, right=.985, top=.92, bottom=.13, wspace=.18)
    presentation.save_figure(fig, output, "raw_family_comparison")


def stage_figure(metrics, selection, output):
    plt = presentation.plt
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.7), sharex=True)
    names = {"classical": selection["classical"] + " classical", "neural": selection["dnn"] + " neural",
             "hybrid": f"Hybrid (α={selection['alpha']:.1f})"}
    for row_index, partition in enumerate(("train", "validation")):
        for ax, metric, title in zip(axes[row_index], METRICS, presentation.TITLES):
            for arm in ARMS:
                records = [metrics["rows"][f"selected_{arm}_{stage}"] for stage in STAGES]
                ax.plot(range(3), [record[partition][metric] for record in records], "o-", ms=4, lw=1.5,
                        color=presentation.COLORS[arm], label=names[arm])
                if partition == "validation":
                    for x, record in enumerate(records):
                        ax.vlines(x, *record["validation_ci95"][metric], color=presentation.COLORS[arm], alpha=.45, linewidth=1.2)
            ax.set_title(title if row_index == 0 else "")
            ax.set_ylabel(("Clean train" if row_index == 0 else "Validation") + " error (mmHg)")
            ax.set_xticks(range(3), ["Raw", "Subject\nmean", "+ round\ncorrection"])
            presentation.style_axis(ax, "y")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(.53, .95), frameon=False)
    fig.suptitle("Selected matched-comparison pipelines: identical standard stages", fontsize=14, y=.995)
    fig.text(.04, .025, "Components and raw-selected α remain fixed. Train errors use fixed-checkpoint inference.\n"
             "Subject averaging requires multiple recordings; round offsets use training subjects only.\n" + presentation.CI_NOTE, fontsize=9)
    fig.subplots_adjust(left=.07, right=.985, top=.86, bottom=.18, hspace=.3, wspace=.3)
    presentation.save_figure(fig, output, "selected_pipeline_stages")


def source_manifest(reference_value, label):
    run, complete, _ = audit.accepted_input(reference_value, label)
    require("source_manifest.json" in complete["files"], "Learning source manifest is not bound: " + label)
    return run, read_json(run / "source_manifest.json")


def load_learning_curves(raw_run, raw_metrics, selection):
    """Load bound CNN, new upstream32 and selected-DNN histories once each."""
    raw_sources = read_json(raw_run / "source_manifest.json")
    old_run, old_sources = source_manifest(raw_sources["inputs"]["historical"], "Historical raw comparison")
    refs = {"historical_raw_manifest": reference(old_run / "source_manifest.json")}
    histories, points = [], []
    for candidate in dict.fromkeys(("N01-01", "N02-02", selection["dnn"])):
        if candidate == "N02-02":
            source_run, source = source_manifest(raw_sources["inputs"]["upstream"], "New upstream32")
            seed_sources = source["per_seed"]
        else:
            role = "baseline" if candidate == "N01-01" else "existing"
            source_run, source = source_manifest(old_sources["inputs"][role], "Accepted " + role)
            seed_sources = source["per_seed"] if role == "baseline" else source["candidates"][candidate]["per_seed"]
        refs[candidate + "_source_manifest"] = reference(source_run / "source_manifest.json")
        entry = raw_metrics["candidates"][candidate]
        require(set(seed_sources) == set(map(str, entry["seeds"])), "Learning-history seed coverage differs")
        for seed in sorted(seed_sources, key=int):
            history_ref = seed_sources[seed]["history"]
            history_path = audit.pinned_source(history_ref, candidate + " history seed " + seed)
            refs[candidate + "_seed" + seed] = history_ref
            if candidate == "N01-01":
                with history_path.open(newline="") as stream:
                    records = list(csv.DictReader(stream))
                for record in records:
                    histories.append({"candidate": candidate, "seed": int(seed), "epoch": int(record["epoch"]),
                        "optimizer_training_WMAE": float(record["train_weighted_mae"]),
                        "clean_training_WMAE": "", "validation_WMAE": float(record["val_weighted_mae"])})
            else:
                metric_key = "weighted_MAE" if candidate == "N02-02" else "weighted_mae"
                for record in read_json(history_path)["epochs"]:
                    histories.append({"candidate": candidate, "seed": int(seed), "epoch": int(record["epoch"]),
                        "optimizer_training_WMAE": record["augmented_training_weighted_mae_mmhg"],
                        "clean_training_WMAE": record["train"][metric_key],
                        "validation_WMAE": record["validation"][metric_key]})
            expected_epochs = 15 if candidate == "N01-01" else 32
            require([row["epoch"] for row in histories if row["candidate"] == candidate and row["seed"] == int(seed)]
                    == list(range(1, expected_epochs + 1)), "Learning-history epoch coverage differs")
            for policy in ("main", "final"):
                points.append({"candidate": candidate, "seed": int(seed), "policy": policy,
                    "epoch": entry["epochs"][policy][seed],
                    "clean_training_WMAE": entry[policy]["per_seed"][seed]["train"]["weighted_MAE"],
                    "validation_WMAE": entry[policy]["per_seed"][seed]["validation"]["weighted_MAE"]})
    return histories, points, refs


def learning_figure(histories, points, selection, output):
    plt = presentation.plt
    candidates = list(dict.fromkeys(("N01-01", "N02-02", selection["dnn"])))
    fig, axes = plt.subplots(len(candidates), 3, figsize=(13, 4.1 * len(candidates)), sharey="row", squeeze=False)
    colors = ("#a3814e", "#28649b", "#16816a")
    for row_index, candidate in enumerate(candidates):
        seeds = sorted({row["seed"] for row in histories if row["candidate"] == candidate})
        for ax, seed in zip(axes[row_index], seeds):
            records = [row for row in histories if row["candidate"] == candidate and row["seed"] == seed]
            epochs = [row["epoch"] for row in records]
            ax.plot(epochs, [row["optimizer_training_WMAE"] for row in records], color=colors[0], ls=":", lw=1.7)
            ax.plot(epochs, [row["validation_WMAE"] for row in records], color=colors[2], lw=1.5)
            if candidate != "N01-01":
                ax.plot(epochs, [row["clean_training_WMAE"] for row in records], color=colors[1], lw=1.5)
            seed_points = [point for point in points if point["candidate"] == candidate and point["seed"] == seed]
            selected = next(point for point in seed_points if point["policy"] == "main")
            ax.axvline(selected["epoch"], color="#7d858f", lw=.8, ls="--")
            ax.plot(selected["epoch"], selected["validation_WMAE"], "D", color=colors[2], ms=5)
            if candidate == "N01-01":
                for point in reversed(seed_points):
                    ax.plot(point["epoch"], point["clean_training_WMAE"], "s" if point["policy"] == "final" else "D",
                            ms=5, color=colors[1], markerfacecolor="white" if point["policy"] == "final" else colors[1])
            ax.set_title(f"{candidate} · seed {seed} · selected epoch {selected['epoch']}", fontsize=10)
            ax.set_xlabel("Epoch")
            ax.xaxis.set_major_locator(presentation.MaxNLocator(integer=True, nbins=6))
            presentation.style_axis(ax, "y")
        axes[row_index, 0].set_ylabel(candidate + "\nWMAE (mmHg)")
    legend = [presentation.Line2D([], [], color=colors[0], ls=":", label="Optimizer-time training diagnostic"),
              presentation.Line2D([], [], color=colors[1], label="Clean training evaluation"),
              presentation.Line2D([], [], color=colors[2], label="Validation evaluation"),
              presentation.Line2D([], [], color="#7d858f", ls="--", marker="D", label="Selected checkpoint")]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.52, .95), ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Learning histories: official CNN, new upstream32 and selected DNN", fontsize=14, y=.995)
    fig.text(.04, .025, "Each panel is one seed, not ensemble MAE. Optimizer-time diagnostics use changing models and dropout / augmentation.\n"
             "CNN clean training points are available only at selected/final checkpoints; no clean per-epoch curve is inferred.\n"
             "Fusion curves retain their recorded clean evaluation; checkpoint markers follow the original engine's tie rule.", fontsize=9)
    fig.subplots_adjust(left=.075, right=.985, top=.88 if len(candidates) == 3 else .81,
                        bottom=.12 if len(candidates) == 3 else .18, hspace=.35, wspace=.18)
    presentation.save_figure(fig, output, "learning_curves")


def render(analysis, verification, raw_run, output):
    analysis, verification, raw_run, output = [Path(path).resolve() for path in (analysis, verification, raw_run, output)]
    require(not output.exists() and not output.is_relative_to(analysis) and not output.is_relative_to(raw_run),
            "Report output must be a fresh separate directory")
    final_ref = {"run": str(analysis), "complete": reference(analysis / "complete.json"), "verification": reference(verification)}
    _, final_complete, _ = audit.accepted_input(final_ref, "Matched final analysis")
    require(final_complete["study"] == STUDY and final_complete["status"] == "analysis_complete", "Unexpected final study")
    source = read_json(analysis / "source_manifest.json")
    bound_raw, raw_complete, _ = audit.accepted_input(source["inputs"]["raw"], "Matched raw comparison")
    require(bound_raw == raw_run and raw_complete["study"] == STUDY, "Raw source run differs")
    catalog, metrics, contrasts = [read_json(analysis / f"{name}.json") for name in ("catalog", "metrics", "contrasts")]
    raw_metrics = read_json(raw_run / "metrics.json")
    selection = read_json(raw_run / "selection.json")
    require(metrics["selection"] == selection and set(raw_metrics["candidates"]) == set(CANDIDATES)
            and selection["dnn"] in CANDIDATES, "Matched candidate pool or selection differs")
    require(len(catalog["row_order"]) == len(set(catalog["row_order"])) == 45
            and len(contrasts["contrasts"]) == 24, "Matched report row coverage differs")
    matched_raw_sources = read_json(raw_run / "source_manifest.json")
    _, historical_sources = source_manifest(matched_raw_sources["inputs"]["historical"], "Historical inventory source")
    inventory_ref = historical_sources["pins"]["inventory"]
    inventory_path = audit.pinned_source(inventory_ref, "Historical method inventory")
    inventory = read_json(inventory_path)
    histories, points, history_refs = load_learning_curves(raw_run, raw_metrics, selection)
    rows = presentation.metric_table(catalog["row_order"], catalog, metrics)
    groups = {"all_methods": rows, "raw_all_methods": [row for row in rows if row["row_id"].startswith("raw_")],
              "neural_10_main_conditions": [row for row in rows if row["row_id"].startswith("raw_neural_") and row["policy"] == "main"],
              "neural_10_final_supplements": [row for row in rows if row["row_id"].startswith("raw_neural_") and row["policy"] == "final"],
              "selected_standard_stages": [row for row in rows if row["row_id"].startswith("selected_") and not row["exploratory"]],
              "selected_exploratory_stages": [row for row in rows if row["row_id"].startswith("selected_") and row["exploratory"]]}
    require([len(group) for group in groups.values()] == [45, 30, 10, 10, 9, 6], "Report table counts differ")
    for row in rows:
        if row["row_id"].startswith("raw_neural_"):
            row["label"] += " (official recipe reference)" if row["method_id"] == "N01-01" else " (matched fusion recipe)"
    contrast_rows = []
    for cid, entry in contrasts["contrasts"].items():
        row = {"contrast_id": cid, "left": entry["left"], "right": entry["right"], "exploratory": entry["exploratory"]}
        for metric in METRICS:
            row[metric + "_difference"] = entry["point"][metric]
            row[metric + "_ci95_low"], row[metric + "_ci95_high"] = entry["ci95"][metric]
        contrast_rows.append(row)
    coverage = read_json(analysis / "coverage.json")
    coverage_rows = [{"partition": part, "recordings": item["recordings"], "subjects": item["subjects"], "target": target, **values}
                     for part, item in coverage["partitions"].items() for target, values in item["target_summary_recording_weighted"].items()]
    alpha_rows = [{"alpha": row["alpha"], "selected": row["alpha_index"] == selection["alpha_index"],
                   **{part + "_" + metric: row[part][metric] for part in ("train", "validation") for metric in METRICS}}
                  for row in raw_metrics["hybrids"]]
    inputs = input_rows(inventory)
    individual, spread = presentation.seed_tables(raw_metrics)
    output.mkdir(parents=True)
    tables, figures = output / "tables", output / "figures"
    tables.mkdir()
    figures.mkdir()
    for name, group in groups.items():
        write_csv(tables / (name + ".csv"), group)
    for name, records in (("paired_contrasts", contrast_rows), ("learning_histories", histories),
                           ("learning_checkpoint_evaluations", points), ("protocol_summary", protocol_rows()),
                           ("method_inputs", inputs), ("per_seed_errors", individual), ("seed_spread", spread),
                           ("raw_alpha_grid", alpha_rows), ("population_summary", coverage_rows)):
        write_csv(tables / (name + ".csv"), records)
    presentation.configure_style()
    raw_figure(metrics, selection, figures)
    stage_figure(metrics, selection, figures)
    learning_figure(histories, points, selection, figures)
    with np.load(analysis / "predictions.npz", allow_pickle=False) as predictions:
        agreement = presentation.agreement_figure(predictions, selection, figures)
    write_csv(tables / "agreement_descriptive_summary.csv", agreement)
    presentation.contrast_figure(contrasts, figures)
    sections = ["# Matched-fusion comparison: aggregate tables", "All errors are mmHg. Intervals are conditional, pointwise 95% subject-bootstrap intervals. Individual-record tables are not exported.",
                "## Protocol", markdown_table(["Item", "Specification"], [[row["item"], row["specification"]] for row in protocol_rows()]),
                "## Population", markdown_table(list(coverage_rows[0]), [list(row.values()) for row in coverage_rows]),
                "## Inputs and recipes", "Nine fusion architectures share the declared training budget. N01 is the eligible official CNN reference with a different recipe. Representations, parameter counts and historical tuning still differ.",
                markdown_table(list(inputs[0]), [list(row.values()) for row in inputs])]
    for name in ("raw_all_methods", "neural_10_main_conditions", "neural_10_final_supplements", "selected_standard_stages", "selected_exploratory_stages"):
        sections += ["## " + name.replace("_", " ").capitalize(), presentation.compact_metric_table(groups[name])]
    contrast_display = [[row["left"] + " − " + row["right"], "exploratory" if row["exploratory"] else "standard",
                         *[f'{row[metric + "_difference"]:.4f} [{row[metric + "_ci95_low"]:.4f}, {row[metric + "_ci95_high"]:.4f}]' for metric in METRICS]]
                        for row in contrast_rows]
    sections += ["## Paired contrasts", "Negative differences favour the left method/stage. No selection or multiplicity adjustment is applied.",
                 markdown_table(["Left − right", "Status", "Δ SBP [95% CI]", "Δ DBP [95% CI]", "Δ WMAE [95% CI]"], contrast_display),
                 "## Raw blend grid", markdown_table(list(alpha_rows[0]), [[f"{value:.4f}" if isinstance(value, float) else value for value in row.values()] for row in alpha_rows]),
                 "## Seed variability and learning curves", "Per-seed tables contain clean checkpoint errors. Seed spread is descriptive training variation, not a confidence interval or ensemble error. Learning plots show the official CNN, newly trained upstream32 and selected DNN; duplicate candidates appear once. CNN clean training values exist only at selected/final checkpoints. Fusion histories retain their recorded clean evaluation.",
                 "## Historical supplements", "The earlier sixteen-condition pool, eight-epoch upstream result, higher-LR conditions and fixed-final matched-ablation primary conclusions remain in the preserved initial report. They are not extra candidates in this matched-recipe selection.",
                 "## Figure interpretation", "The raw comparison has ten classical/reference rows, ten main DNN rows and the selected hybrid. N01 retains the official baseline recipe. Standard-stage plots hold the selected pair and α fixed; subject averaging changes the prediction-time information setting. Stretch results remain exploratory. Agreement panels aggregate repeated recordings and show descriptive error bands, not clinical limits of agreement."]
    (output / "tables.md").write_text("\n\n".join(sections) + "\n")
    (output / "README.md").write_text("# Matched-fusion development report\n\n"
        f"Selected classical **{selection['classical']}**, DNN **{selection['dnn']}**, DNN blend weight **{selection['alpha']:.1f}**.\n\n"
        "Nine fusion architectures use the common 32-epoch recipe; the eligible official CNN retains its distinct 15-epoch recipe.\n\n"
        "See [aggregate tables and captions](tables.md), [raw comparison](figures/raw_family_comparison.png), "
        "[standard stages](figures/selected_pipeline_stages.png), [learning curves](figures/learning_curves.png), "
        "[agreement display](figures/selected_hybrid_agreement.png) and [paired contrasts](figures/standard_paired_contrasts.png). "
        "Each figure has a PDF companion. All results are development-selection evidence.\n")
    summary = {"schema_version": 1, "study": STUDY, "phase": 4, "status": "rendered", "selection": selection,
               "table_rows": {name: len(group) for name, group in groups.items()}, "paired_contrasts": len(contrast_rows),
               "figure_count": 5, "pdf_count": 5, "learning_history_rows": len(histories),
               "per_seed_error_rows": len(individual), "seed_spread_rows": len(spread), "alpha_grid_rows": len(alpha_rows),
               "learning_candidates": list(dict.fromkeys(row["candidate"] for row in histories)), "individual_record_tables": 0,
               "agreement": agreement, "limitations": [presentation.CI_NOTE, "Official CNN uses a different recipe",
                   "Unequal representations and historical tuning", "Repeated development-validation reuse", "Multi-recording stages are a separate setting"]}
    write_json(output / "summary.json", summary)
    paths = (Path(__file__), Path(presentation.__file__), Path(audit.__file__),
             ROOT / "src/bp_monitor_report/classical_utils.py", ROOT / "scripts/report_track1_matched_analysis.py")
    manifest = {"schema_version": 1, "study": STUDY, "phase": 4, "created_utc": datetime.now(timezone.utc).isoformat(),
                "analysis": str(analysis), "analysis_complete": reference(analysis / "complete.json"), "verification": reference(verification),
                "raw_complete": reference(raw_run / "complete.json"), "inventory": reference(inventory_path),
                "learning_history_sources": history_refs, "renderer_sources": {str(path.relative_to(ROOT)): hash_file(path) for path in paths},
                "files": {str(path.relative_to(output)): hash_file(path) for path in sorted(output.rglob("*")) if path.is_file()}}
    write_json(output / "manifest.json", manifest)
    return summary
