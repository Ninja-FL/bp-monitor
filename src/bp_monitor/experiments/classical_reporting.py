"""Reports for the subject-held-out classical feature-to-label study.

Validation scores here select hyperparameters and the final method. They are
not an untouched final test estimate. This module never refits any model.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GROUP_LABELS = {
    "ppg": "PPG", "ppg_ecg": "PPG + ECG", "ppg_ecg_pat": "PPG + ECG + PAT",
    "ppg_ecg_pat_demo": "PPG + ECG + PAT + demographics", "all": "All (+ motion)",
    "demo": "Demographics only", "ppg_demo": "PPG + demographics",
}
MODEL_LABELS = {"ridge": "Ridge", "lgbm": "LightGBM", "svr": "RBF SVR"}
DEFAULT_GROUPS = tuple(GROUP_LABELS)
DEFAULT_MODELS = tuple(MODEL_LABELS)
ADDITIVE_PAIRS = tuple(zip(DEFAULT_GROUPS[:4], DEFAULT_GROUPS[1:5]))
METRICS = ("sbp_mae", "dbp_mae", "weighted_mae")


def _number(value):
    if value is None or value == "":
        return None
    value = float(value)
    if not np.isfinite(value):
        return None
    return value


def _metrics(row, partition):
    values = row.get(f"{partition}_metrics", {})
    return {name: _number(values.get(name)) for name in METRICS}


def _score(row, partition="validation"):
    return _metrics(row, partition)["weighted_mae"]


def _format(value, digits=4):
    return f"{float(value):.{digits}f}" if value is not None else "—"


def _group_label(group):
    return GROUP_LABELS.get(group, group)


def _model_label(model):
    return MODEL_LABELS.get(model, model)


def _write_csv(path, rows, fieldnames):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                             for name, value in row.items()})


def _flat_trial(row):
    flat = {name: row.get(name) for name in ("trial_id", "feature_group", "model", "status", "feature_count", "retained_feature_count", "elapsed_seconds", "params", "best_iterations")}
    for partition in ("train", "validation"):
        flat.update({f"{partition}_{key}": value for key, value in _metrics(row, partition).items()})
    train, val = _score(row, "train"), _score(row)
    flat["validation_minus_train_weighted_mae"] = val - train if train is not None and val is not None else None
    if row.get("error"):
        flat["error"] = row["error"]
    return flat


def _plot_heatmap(best, groups, models, path):
    by_key = {(row["feature_group"], row["model"]): row for row in best}
    scores = np.full((len(groups), len(models)), np.nan)
    for i, group in enumerate(groups):
        for j, model in enumerate(models):
            row = by_key.get((group, model))
            if row is not None and _score(row) is not None:
                scores[i, j] = _score(row)
    fig, axis = plt.subplots(figsize=(8.5, max(3.5, .65 * len(groups) + 1.5)))
    display = np.ma.masked_invalid(scores)
    color = plt.get_cmap("YlGnBu").with_extremes(bad="#eeeeee")
    im = axis.imshow(display, cmap=color, aspect="auto")
    for i in range(len(groups)):
        for j in range(len(models)):
            axis.text(j, i, "—" if not np.isfinite(scores[i, j]) else f"{scores[i, j]:.3f}",
                      ha="center", va="center", fontsize=10,
                      bbox={"facecolor": "white", "edgecolor": "none", "alpha": .65, "pad": 2})
    axis.set_xticks(range(len(models)), [_model_label(model) for model in models])
    axis.set_yticks(range(len(groups)), [_group_label(group) for group in groups])
    axis.set_title("Best development-validation weighted MAE by comparison\nmmHg; lower is better; used for model selection")
    fig.colorbar(im, ax=axis, label="0.6 × SBP MAE + 0.4 × DBP MAE (mmHg)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _plot_gaps(best, path):
    rows = [row for row in best if _score(row) is not None and _score(row, "train") is not None]
    if not rows:
        return False
    labels = [f"{_group_label(row['feature_group'])} / {_model_label(row['model'])}" for row in rows]
    train = [_score(row, "train") for row in rows]
    val = [_score(row) for row in rows]
    y = np.arange(len(rows))
    fig, axis = plt.subplots(figsize=(11, max(4, .33 * len(rows) + 1.5)))
    axis.barh(y - .18, train, height=.34, label="Development training", color="#6a99b5")
    axis.barh(y + .18, val, height=.34, label="Development validation", color="#dd9a56")
    axis.set_yticks(y, labels, fontsize=8)
    axis.invert_yaxis()
    axis.set_xlabel("Record-weighted BP MAE (mmHg)")
    axis.set_title("Selected candidate in each comparison: training and validation error")
    axis.grid(axis="x", alpha=.2)
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return True


def _comparison_deltas(best, groups, models):
    by_key = {(row["feature_group"], row["model"]): row for row in best}
    rows = []
    for before, after in ADDITIVE_PAIRS:
        if before not in groups or after not in groups:
            continue
        for model in models:
            left, right = by_key.get((before, model)), by_key.get((after, model))
            if left is None or right is None or _score(left) is None or _score(right) is None:
                continue
            rows.append({"model": model, "from_group": before, "to_group": after,
                         "before_weighted_mae": _score(left), "after_weighted_mae": _score(right),
                         "improvement_mmHg": _score(left) - _score(right)})
    return rows


def _plot_deltas(rows, models, path):
    if not rows:
        return False
    pairs = list(dict.fromkeys((row["from_group"], row["to_group"]) for row in rows))
    lookup = {(row["from_group"], row["to_group"], row["model"]): row["improvement_mmHg"] for row in rows}
    fig, axis = plt.subplots(figsize=(10, 4.7))
    x, width = np.arange(len(pairs)), .8 / max(1, len(models))
    for index, model in enumerate(models):
        heights = [lookup.get((before, after, model), np.nan) for before, after in pairs]
        axis.bar(x + (index - (len(models) - 1) / 2) * width, heights, width, label=_model_label(model))
    axis.axhline(0, color="black", linewidth=.7)
    axis.set_xticks(x, [f"{_group_label(before)}\n→ {_group_label(after)}" for before, after in pairs], fontsize=8)
    axis.set_ylabel("Before − after weighted MAE (mmHg)")
    axis.set_title("Incremental feature-group comparisons\nPositive values indicate lower development-validation error")
    axis.grid(axis="y", alpha=.2)
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return True


def _prediction_diagnostics(predictions, path):
    if not predictions:
        return None
    ids = [str(row["ID"]) for row in predictions]
    if len(ids) != len(set(ids)):
        raise ValueError("Winner validation prediction IDs are not unique")
    actual = np.asarray([[row["SBP"], row["DBP"]] for row in predictions], dtype=np.float64)
    predicted = np.asarray([[row["Predicted_SBP"], row["Predicted_DBP"]] for row in predictions], dtype=np.float64)
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Winner validation predictions or targets are nonfinite")
    residual = predicted - actual
    mae = np.abs(residual).mean(axis=0)
    result = {"records": len(predictions), "sbp_mae": float(mae[0]), "dbp_mae": float(mae[1]),
              "weighted_mae": float(.6 * mae[0] + .4 * mae[1]),
              "sbp_mean_signed_error": float(residual[:, 0].mean()),
              "dbp_mean_signed_error": float(residual[:, 1].mean()),
              "residual_definition": "prediction minus target, mmHg"}
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8))
    for column, label in enumerate(("SBP", "DBP")):
        axis = axes[0, column]
        lo = float(min(actual[:, column].min(), predicted[:, column].min()))
        hi = float(max(actual[:, column].max(), predicted[:, column].max()))
        padding = max((hi - lo) * .04, 1.)
        bounds = (lo - padding, hi + padding)
        axis.scatter(actual[:, column], predicted[:, column], s=12, alpha=.5, edgecolors="none")
        axis.plot(bounds, bounds, color="black", linestyle="--", linewidth=.8)
        axis.set(xlabel=f"Target {label} (mmHg)", ylabel=f"Predicted {label} (mmHg)", xlim=bounds, ylim=bounds,
                 title=f"{label}: MAE {mae[column]:.3f} mmHg")
        axis = axes[1, column]
        axis.scatter(actual[:, column], residual[:, column], s=12, alpha=.5, edgecolors="none")
        axis.axhline(0, color="black", linestyle="--", linewidth=.8)
        axis.set(xlabel=f"Target {label} (mmHg)", ylabel="Prediction − target (mmHg)",
                 title=f"Mean signed error {residual[:, column].mean():.3f} mmHg")
    for axis in axes.ravel():
        axis.grid(alpha=.2)
    fig.suptitle(f"Winner's development-validation predictions ({len(predictions)} recordings)\nUsed in selection; these are not competition-test predictions", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return result


def _control_comparisons(best, models):
    by_key = {(row["feature_group"], row["model"]): row for row in best}
    rows = []
    for model in models:
        for before, after, purpose in (("demo", "ppg_demo", "Add PPG to demographics"),
                                       ("ppg", "ppg_demo", "Add demographics to PPG"),
                                       ("ppg_demo", "ppg_ecg_pat_demo", "Add ECG and PAT beyond PPG + demographics"),
                                       ("ppg_demo", "all", "Add ECG, PAT and motion beyond PPG + demographics")):
            left, right = by_key.get((before, model)), by_key.get((after, model))
            if left is not None and right is not None and _score(left) is not None and _score(right) is not None:
                rows.append({"model": model, "from_group": before, "to_group": after, "purpose": purpose,
                             "before_weighted_mae": _score(left), "after_weighted_mae": _score(right),
                             "improvement_mmHg": _score(left) - _score(right)})
    return rows


def build_classical_report(report_dir, trials, best, winner_predictions, metadata):
    """Save tables, figures, JSON summary and Markdown for one study execution.

    Trial and best rows contain ``trial_id``, ``feature_group``, ``model``,
    ``params``, ``feature_count``, ``elapsed_seconds``, ``status``, and nested
    ``train_metrics`` / ``validation_metrics`` (sbp_mae, dbp_mae, weighted_mae).
    ``best`` contains one selected candidate per completed comparison. Winner
    rows contain ID, subject_id, SBP, DBP, Predicted_SBP, Predicted_DBP.
    Metadata provides run/split/provenance/refit information; see method docs.
    Existing report files may be regenerated during resume.
    """
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    trials, best, winner_predictions = list(trials), list(best), list(winner_predictions)
    groups = list(metadata.get("feature_groups", DEFAULT_GROUPS))
    models = list(metadata.get("models", DEFAULT_MODELS))
    by_key = {(row["feature_group"], row["model"]): row for row in best}
    if len(by_key) != len(best):
        raise ValueError("More than one selected candidate in a feature-group/model comparison")
    if len({row["trial_id"] for row in trials}) != len(trials):
        raise ValueError("Trial IDs must be unique")
    for group, model in by_key:
        if group not in groups or model not in models:
            raise ValueError("Selected comparison is outside declared feature groups/models")
    best = sorted(best, key=lambda row: (groups.index(row["feature_group"]), models.index(row["model"])))
    flat_trials, flat_best = [_flat_trial(row) for row in trials], [_flat_trial(row) for row in best]
    fields = ["trial_id", "feature_group", "model", "status", "feature_count", "retained_feature_count", "elapsed_seconds", "params", "best_iterations",
              *[f"{partition}_{metric}" for partition in ("train", "validation") for metric in METRICS],
              "validation_minus_train_weighted_mae", "error"]
    _write_csv(report_dir / "all_trials.csv", flat_trials, fields)
    _write_csv(report_dir / "comparison.csv", flat_best, fields)
    deltas = _comparison_deltas(best, groups, models)
    controls = _control_comparisons(best, models)
    _write_csv(report_dir / "additive_deltas.csv", deltas,
               ["model", "from_group", "to_group", "before_weighted_mae", "after_weighted_mae", "improvement_mmHg"])
    _write_csv(report_dir / "control_comparisons.csv", controls,
               ["model", "from_group", "to_group", "purpose", "before_weighted_mae", "after_weighted_mae", "improvement_mmHg"])
    _plot_heatmap(best, groups, models, report_dir / "weighted_mae_heatmap.png")
    gap_plot = _plot_gaps(best, report_dir / "train_validation_gap.png")
    delta_plot = _plot_deltas(deltas, models, report_dir / "additive_deltas.png")
    prediction_metrics = _prediction_diagnostics(winner_predictions, report_dir / "winner_validation_predictions.png")
    if winner_predictions:
        _write_csv(report_dir / "winner_validation_predictions.csv", winner_predictions,
                   ["ID", "subject_id", "SBP", "DBP", "Predicted_SBP", "Predicted_DBP"])
    successful = [row for row in trials if _score(row) is not None]
    eligible = [row for row in best if _score(row) is not None]
    winner_id = metadata.get("winner_trial_id")
    if winner_id is not None:
        winner = next((row for row in best if row["trial_id"] == winner_id), None)
        if winner is None:
            raise ValueError("Declared winner is absent from selected comparisons")
    else:
        winner = min(eligible, key=lambda row: (_score(row), row["trial_id"])) if eligible else None
    if winner is not None and prediction_metrics is not None:
        expected = _metrics(winner, "validation")
        for metric in METRICS:
            if expected[metric] is not None and not np.isclose(expected[metric], prediction_metrics[metric], rtol=1e-7, atol=1e-7):
                raise ValueError(f"Winner predictions do not reproduce stored {metric}")
    summary = {
        "run_id": metadata.get("run_id"), "pilot": bool(metadata.get("pilot", False)),
        "feature_fingerprint": metadata.get("feature_fingerprint"),
        "trial_count": len(trials), "expected_trial_count": metadata.get("trial_count_expected"),
        "successful_trial_count": len(successful), "failed_or_incomplete_trial_count": len(trials) - len(successful),
        "comparison_count": len(best), "expected_comparison_count": len(groups) * len(models),
        "winner": _flat_trial(winner) if winner else None,
        "winner_prediction_metrics": prediction_metrics, "additive_deltas": deltas, "control_comparisons": controls,
        "reference_metrics": metadata.get("reference_metrics"), "refit": metadata.get("refit"),
        "elapsed_seconds": metadata.get("elapsed_seconds"),
        "evaluation_scope": "Subject-held-out development validation reused for hyperparameter and method selection; not an untouched final test estimate.",
        "split": {name: metadata.get(name) for name in ("development_train_subjects", "development_train_records",
                                                        "development_validation_subjects", "development_validation_records")},
    }
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    lines = ["# Track 1 classical feature-to-label study", "",
             f"Run: `{metadata.get('run_id', report_dir.name)}`. Feature fingerprint: `{metadata.get('feature_fingerprint', 'unspecified')}`.", "",
             "**These are development-validation scores used to select hyperparameters and the winning method. They are not an untouched test estimate or a Kaggle score.**", ""]
    if metadata.get("pilot"):
        lines += ["This is a pilot execution. Its restricted candidate/model comparisons validate the workflow; it does not establish the full study winner or produce a full-data refit.", ""]
    lines += [f"Evaluated {len(trials)} candidate trials ({len(successful)} with finite validation scores) across {len(best)} completed model/feature-group comparisons.", "",
              "The split is disjoint by subject. All recordings from each subject stay together. Metrics weight recordings equally and use mmHg: weighted MAE = 0.6 × SBP MAE + 0.4 × DBP MAE.", "",
              "| Development partition | Subjects | Recordings |", "|---|---:|---:|",
              f"| Training | {metadata.get('development_train_subjects', '—')} | {metadata.get('development_train_records', '—')} |",
              f"| Validation | {metadata.get('development_validation_subjects', '—')} | {metadata.get('development_validation_records', '—')} |", ""]
    if winner:
        val = _metrics(winner, "validation")
        lines += [f"Selected development candidate: **{_model_label(winner['model'])} with {_group_label(winner['feature_group'])}** (`{winner['trial_id']}`). Weighted MAE **{_format(val['weighted_mae'])} mmHg**, SBP MAE {_format(val['sbp_mae'])}, DBP MAE {_format(val['dbp_mae'])}.", "",
                  "The score may be optimistic because the same validation set is searched repeatedly. A later independent evaluation is needed to estimate performance after selection.", ""]
    reference = metadata.get("reference_metrics")
    if reference:
        val_reference = reference.get("validation_metrics", reference.get("validation", reference))
        if isinstance(val_reference, dict) and val_reference.get("weighted_mae") is not None:
            lines += [f"The development-training median reference has validation weighted MAE **{_format(val_reference['weighted_mae'])} mmHg**. It predicts each target's training-partition median for every validation recording.", ""]
    lines += ["## Selected candidates for each comparison", "",
              "Each row selects the lowest development-validation weighted MAE within that model and feature group. Feature counts are registry columns before training-only filtering; retained columns can differ after preprocessing.", "",
              "| Feature group | Model | Input features | Train weighted MAE | Validation SBP MAE | Validation DBP MAE | Validation weighted MAE | Validation − train |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in best:
        val, train = _metrics(row, "validation"), _score(row, "train")
        gap = val["weighted_mae"] - train if val["weighted_mae"] is not None and train is not None else None
        lines.append(f"| {_group_label(row['feature_group'])} | {_model_label(row['model'])} | {row.get('feature_count', '—')} | {_format(train)} | {_format(val['sbp_mae'])} | {_format(val['dbp_mae'])} | {_format(val['weighted_mae'])} | {_format(gap)} |")
    lines += ["", "![Weighted MAE comparisons](weighted_mae_heatmap.png)", "",
              "[All candidate trials](all_trials.csv) · [Comparison table](comparison.csv)", "",
              "## Additive feature groups and controls", "",
              "The first five groups add ECG, PAT, demographics, then motion to PPG. The demographics-only and PPG-plus-demographics groups are controls: they show how far demographic information goes and whether ECG/PAT/motion improve beyond that simpler combination.", "",
              "Delta = earlier-group MAE minus later-group MAE; positive values indicate lower error. Each comparison independently retunes its model, so these are practical pipeline comparisons, not causal or isolated feature-importance estimates.", ""]
    if delta_plot:
        lines += ["![Additive feature comparisons](additive_deltas.png)", ""]
    lines += ["[Additive deltas](additive_deltas.csv) · [Control comparisons](control_comparisons.csv)", ""]
    if controls:
        lines += ["| Model | Control comparison | Improvement (mmHg) |", "|---|---|---:|"]
        lines += [f"| {_model_label(row['model'])} | {row['purpose']} | {_format(row['improvement_mmHg'])} |" for row in controls]
        lines.append("")
    lines += ["## Training gap and prediction diagnostics", "",
              "Training error is measured on the development-training partition with the selected fitted model. The validation-minus-training gap describes generalization on this split; a small gap alone does not establish useful predictive accuracy.", ""]
    if gap_plot:
        lines += ["![Training and validation errors](train_validation_gap.png)", ""]
    if prediction_metrics:
        lines += ["![Winner prediction and residual diagnostics](winner_validation_predictions.png)", "",
                  "Residuals are prediction minus target. These plots use the development winner before the final full-data refit.", ""]
    refit = metadata.get("refit") or {}
    lines += ["## Full-data refit and submission", ""]
    if metadata.get("pilot"):
        lines += ["No full-data refit is part of this pilot.", ""]
    elif refit.get("status") in ("complete", "completed", "ok", "success"):
        training_records = refit.get("training_records")
        if training_records is None and metadata.get("development_train_records") is not None and metadata.get("development_validation_records") is not None:
            training_records = metadata["development_train_records"] + metadata["development_validation_records"]
        count_description = f" ({training_records} recordings)" if training_records is not None else ""
        lines += [f"The selected configuration was refitted on all labeled training records{count_description}. Its preprocessing is fitted again on those training records; hyperparameters are not retuned on competition-test data.", "",
                  "The final refitted model differs from the development model. Its competition-test predictions have no locally available labels and no locally measured test MAE. The development score above belongs to the earlier development model.", ""]
        for key, label in (("model_path", "Final model"), ("submission_path", "Submission CSV")):
            if refit.get(key):
                lines += [f"{label}: [{Path(refit[key]).name}]({refit[key]}).", ""]
    else:
        lines += [f"Full-data refit status: **{refit.get('status', 'not recorded')}**. No final competition-test performance is claimed.", ""]
    lines += ["## Reproducibility", "",
              "The execution directory records resolved configuration, fixed subject split, environment, source provenance, all trial metrics, selected candidates, and persisted models. Resume must verify matching provenance. The report tables retain unsuccessful trial rows so failures cannot silently disappear from the study.", "",
              "BP targets and model outputs remain in mmHg. No baseline z-score conversion, output clipping, post-hoc calibration, or test-label-based selection is applied.", ""]
    (report_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary
