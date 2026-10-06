"""Descriptive quality reporting; no test-driven parameter selection."""

from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bp_monitor.data.track1 import PPG_CHANNELS, load_subject
from bp_monitor.features.pipeline import extract_record
from bp_monitor.experiments.provenance import atomic_json, file_hash, open_text


def _fraction(value):
    """Unavailable channels contribute zero to record-level detection coverage."""
    return float(value) if value is not None and np.isfinite(value) else 0.0


def missingness(cache, report_dir, split, schema):
    names = [entry["name"] for entry in schema["features"]]
    missing = np.zeros(len(names), dtype=np.int64)
    total = 0
    with open_text(cache / f"features_{split}.csv.gz") as stream:
        for row in csv.DictReader(stream):
            total += 1
            missing += np.array([not row[name] for name in names])
    with (report_dir / f"missingness_{split}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["feature", "missing_count", "record_count", "missing_fraction"])
        writer.writerows((name, int(count), total, count / total if total else "") for name, count in zip(names, missing))
    return {"records": total, "missing_feature_fraction": float(missing.sum() / (total * len(names))) if total else None,
            "entirely_missing_features": [name for name, count in zip(names, missing) if count == total] if total else []}


def _coverage(record, key):
    channels = record["channels"].values()
    if key == "pat":
        return float(np.mean([channel["pat"]["match_coverage"] for channel in channels]))
    return float(np.mean([_fraction(channel.get("valid_fraction")) for channel in channels]))


def choose_examples(diagnostics, seed):
    train = sorted((row for row in diagnostics if row["split"] == "train"), key=lambda row: row["ID"])
    chosen, used = [], set()
    rng = np.random.default_rng(seed)
    groups = [("seeded", [train[index] for index in rng.permutation(len(train))]),
              ("weakest_ppg_coverage", sorted(train, key=lambda row: (_coverage(row, "ppg"), row["ID"]))),
              ("weakest_pat_coverage", sorted(train, key=lambda row: (_coverage(row, "pat"), row["ID"])))]
    for group, records in groups:
        count = 0
        for row in records:
            if row["ID"] in used:
                continue
            chosen.append({"ID": row["ID"], "subject_id": row["subject_id"], "selection": group,
                           "mean_ppg_valid_fraction": _coverage(row, "ppg"), "mean_pat_match_coverage": _coverage(row, "pat")})
            used.add(row["ID"])
            count += 1
            if count == 4:
                break
    return chosen


def plot_example(record, scientific, destination, selection):
    _, quality, debug = extract_record(record, scientific, return_debug=True)
    fs = scientific["sampling_rates"]["ppg_ecg_hz"]
    channels = ["PPG_IR_1", "PPG_R_1", "PPG_G_1", "PPG_B_1"]
    fig, axes = plt.subplots(6, 1, figsize=(15, 12), sharex=True)
    start, stop = 10.0, 18.0
    ecg = debug["ecg"].get("filtered", [])
    r_peaks = np.asarray(debug["r_peaks"], dtype=int)
    visible_r_peaks = r_peaks[(r_peaks / fs >= start) & (r_peaks / fs <= stop)]
    if len(ecg):
        time = np.arange(len(ecg)) / fs
        visible = (time >= start) & (time <= stop)
        axes[0].plot(time[visible], np.asarray(ecg)[visible], lw=0.8)
        axes[0].scatter(visible_r_peaks / fs, np.asarray(ecg)[visible_r_peaks], s=18, color="crimson", label="R peak")
    else:
        axes[0].text(0.01, 0.5, str(quality["ecg"].get("reason")), transform=axes[0].transAxes)
    axes[0].set_ylabel("ECG\nfiltered")
    envelope = debug["ecg"].get("envelope", [])
    if len(envelope):
        time = np.arange(len(envelope)) / fs
        visible = (time >= start) & (time <= stop)
        axes[1].plot(time[visible], np.asarray(envelope)[visible], lw=0.8, label="QRS energy")
        axes[1].axhline(debug["ecg"]["threshold"], color="gray", ls="--", label="threshold")
    axes[1].set_ylabel("QRS energy")
    for axis, channel in zip(axes[2:], channels):
        detail = debug["ppg"][channel]
        filtered = np.asarray(detail.get("filtered", []))
        if filtered.size:
            time = np.arange(filtered.size) / fs
            visible = (time >= start) & (time <= stop)
            axis.plot(time[visible], filtered[visible], color="#264c73", lw=0.9)
            for name, color, marker in (("onset", "#dd8800", "v"), ("upslope", "#1d9958", "+"),
                                        ("peak", "#bd2548", "o"), ("notch", "#844caa", "x")):
                indices = [pulse[name] for pulse in detail["pulses"] if pulse.get(name) is not None]
                indices = np.asarray(indices, dtype=int)
                indices = indices[(indices / fs >= start) & (indices / fs <= stop)]
                if indices.size:
                    axis.scatter(indices / fs, filtered[indices], c=color, marker=marker, s=22, label=name)
            for r_peak in r_peaks:
                if start <= r_peak / fs <= stop:
                    axis.axvline(r_peak / fs, color="crimson", lw=0.6, alpha=0.3)
        else:
            axis.text(0.01, 0.5, str(quality["channels"][channel].get("reason")), transform=axis.transAxes)
        axis.set_ylabel(channel + "\nfiltered")
        axis.set_title(f"PPG valid fraction={_fraction(quality['channels'][channel].get('valid_fraction')):.2f}; PAT match coverage={quality['channels'][channel]['pat']['match_coverage']:.2f}", fontsize=9, loc="left")
    for axis in axes:
        axis.set_xlim(start, stop)
        axis.grid(alpha=0.15)
        handles, _ = axis.get_legend_handles_labels()
        if handles:
            axis.legend(loc="upper right", fontsize=8, ncols=4)
    axes[-1].set_xlabel("Time from supplied recording start (s); red guide lines mark ECG R peaks")
    fig.suptitle(f"{record['id']} — {selection}\nNative alignment; first detector of each wavelength shown; PPG polarity selected per channel", fontsize=13)
    fig.tight_layout()
    fig.savefig(destination, dpi=140)
    plt.close(fig)


def build_report(cache, report_dir, cfg, scientific, elapsed_seconds):
    cache, report_dir = Path(cache), Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=False)
    schema = json.loads((cache / "feature_schema.json").read_text())
    with open_text(cache / "quality_diagnostics.jsonl.gz") as stream:
        diagnostics = [json.loads(line) for line in stream]
    summary = {"fingerprint": cache.name, "feature_count": schema["feature_count"],
               "execution_seconds_before_reporting": elapsed_seconds, "splits": {}}
    for split in ("train", "test"):
        rows = [row for row in diagnostics if row["split"] == split]
        stats = missingness(cache, report_dir, split, schema)
        channels = [channel for row in rows for channel in row["channels"].values()]
        stats.update({"mean_ppg_valid_fraction": float(np.mean([_coverage(row, "ppg") for row in rows])) if rows else None,
                      "mean_pat_match_coverage": float(np.mean([_coverage(row, "pat") for row in rows])) if rows else None,
                      "motion_unavailable_records": sum(not row["motion"]["available"] for row in rows),
                      "polarity_counts": dict(Counter(str(channel.get("polarity")) for channel in channels)),
                      "channel_failure_reasons": dict(Counter(channel.get("reason") for channel in channels if channel.get("reason") not in (None, "ok"))),
                      "mean_notch_coverage": float(np.mean([_fraction(channel.get("notch_coverage")) for channel in channels])) if channels else None,
                      "mean_complete_apg_coverage": float(np.mean([_fraction(channel.get("apg_coverage")) for channel in channels])) if channels else None,
                      "ecg_failure_reasons": dict(Counter(row["ecg"].get("reason") for row in rows if row["ecg"].get("reason"))),
                      "motion_failure_reasons": dict(Counter(row["motion"].get("reason") for row in rows if row["motion"].get("reason"))),
                      "extraction_seconds_summed_records": sum(row["elapsed_seconds"] for row in rows)})
        summary["splits"][split] = stats
        with (report_dir / f"channel_quality_{split}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["channel", "records", "mean_valid_fraction", "mean_pat_match_coverage", "mean_notch_coverage", "mean_complete_apg_coverage", "failed_records"])
            for name in PPG_CHANNELS:
                items = [row["channels"][name] for row in rows]
                if items:
                    writer.writerow([name, len(items), np.mean([_fraction(item.get("valid_fraction")) for item in items]),
                                     np.mean([item["pat"]["match_coverage"] for item in items]),
                                     np.mean([_fraction(item.get("notch_coverage")) for item in items]),
                                     np.mean([_fraction(item.get("apg_coverage")) for item in items]),
                                     sum(item.get("reason") not in (None, "ok") for item in items)])
    selected = choose_examples(diagnostics, cfg["execution"]["seed"])
    atomic_json(report_dir / "selected_examples.json", selected)
    examples = report_dir / "annotated_examples"
    examples.mkdir()
    subjects = {}
    input_hashes = {item["subject_id"]: item["sha256"] for item in json.loads((cache / "input_manifest.json").read_text()) if item["split"] == "train"}
    for example in selected:
        subject = example["subject_id"]
        if subject not in subjects:
            path = Path(cfg["data_root"]) / "train" / (subject + ".mat")
            if file_hash(path) != input_hashes[subject]:
                raise ValueError(f"Input changed before plotting: {path}")
            subjects[subject] = {row["id"]: row for row in load_subject(path)}
        plot_example(subjects[subject][example["ID"]], scientific, examples / (example["ID"] + ".png"), example["selection"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for split, color in (("train", "#24568c"), ("test", "#d9822b")):
        rows = [row for row in diagnostics if row["split"] == split]
        if rows:
            for axis, key in zip(axes, ("ppg", "pat")):
                axis.hist([_coverage(row, key) for row in rows], bins=np.linspace(0, 1, 21), density=True, histtype="step", color=color, label=split)
    for axis, title in zip(axes, ("Mean PPG valid fraction across 16 channels", "Mean PAT match coverage across 16 channels")):
        axis.set_title(title)
        axis.set_xlabel("Fraction")
        axis.set_ylabel("Density")
        axis.legend()
    fig.tight_layout()
    fig.savefig(report_dir / "coverage.png", dpi=140)
    plt.close(fig)
    atomic_json(report_dir / "summary.json", summary)
    lines = ["# Track 1 core feature extraction quality report", "",
             f"Feature set: `{scientific['feature_set']}`. Fingerprint: `{cache.name}`.", "",
             f"**{schema['feature_count']} numeric features per recording.** IDs, subject IDs, and round ordinals are bookkeeping columns excluded from the feature registry. Targets are stored separately.", "",
             f"Artifacts: [{cache.name}]({cache}). Configuration and input/source hashes are stored there and in the linked execution directory.", "",
             "| Split | Records | Missing feature values | Mean PPG valid fraction | Mean PAT match coverage | Motion unavailable |",
             "|---|---:|---:|---:|---:|---:|"]
    for split, stats in summary["splits"].items():
        if stats["records"]:
            lines.append(f"| {split} | {stats['records']} | {stats['missing_feature_fraction']:.2%} | {stats['mean_ppg_valid_fraction']:.3f} | {stats['mean_pat_match_coverage']:.3f} | {stats['motion_unavailable_records']} |")
    lines += ["", "PPG valid fraction is accepted bounded pulses divided by peak candidates. PAT coverage is matched pulses divided by valid PPG pulses. Unavailable channels contribute zero to the aggregate coverage summaries. These are algorithm diagnostics, not manually established detection accuracy. Missing morphology is retained without imputation.", "",
              "Test summaries are descriptive only. All annotated examples come from training data; extraction settings were not selected using test examples.", "",
              "![Coverage distributions](coverage.png)", "", "## Runtime and missingness", "",
              f"This execution spent {elapsed_seconds:.1f} seconds before report generation (including hashing and any cache verification). Summed per-record extraction times are in [summary.json](summary.json); parallel CPU time differs from wall time.", "",
              "Full feature missingness: [training](missingness_train.csv), [test](missingness_test.csv). Polarity choices and aggregated failure reasons are in [summary.json](summary.json). Per-record/channel diagnostics are in the artifact's `quality_diagnostics.jsonl.gz`.", "",
              "Optional notch and APG landmarks are heuristic detections. High missingness or apparently plausible timing does not establish physiological correctness. The supplied clock alignment is retained; PAT includes pre-ejection time and is not interchangeable with PTT. No predictive model or BP performance assessment is included.", "", "## Annotated training examples", "",
              "Four seeded examples, then four with weakest PPG coverage and four with weakest PAT coverage, without duplicate records. Selection uses mean coverage across all sixteen channels. Plots display the first detector of each wavelength and eight seconds of the minute; they are a review aid, not a substitute for full-record diagnostics.", ""]
    for example in selected:
        lines += [f"### {example['ID']} ({example['selection']})", "",
                  f"![{example['ID']}](annotated_examples/{example['ID']}.png)", ""]
    (report_dir / "report.md").write_text("\n".join(lines))
    return summary
