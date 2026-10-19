#!/usr/bin/env python3
"""Analyze and render the completed frozen BS4 study, without fitting/inference."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bp_monitor_att_fusion import beat_analysis as analysis
from bp_monitor_att_fusion.runtime import atomic_json, hash_file, hash_json, read_json

LABELS = dict(zip(analysis.VARIANTS, ("A · Average waveform", "B · Mean beat embeddings", "C · Unordered attention", "D · Timed attention")))
COLORS = dict(zip(analysis.VARIANTS, ("#2464a8", "#009e73", "#d97b00", "#8a529d")))
CONTRAST_LABELS = dict(zip(analysis.CONTRASTS, ("B − A: beat retention", "D − C: timestamps", "C − B: attention", "D − A: full intervention")))
METRIC_LABELS = dict(zip(analysis.METRICS, ("SBP MAE", "DBP MAE", "Weighted MAE")))
ANCHOR = ROOT / "results/track1/att_fusion/m4_extra_lr32_v1/20261015_gpu"


def _sealed(path):
    value = read_json(path)
    key = "manifest_sha256" if "manifest_sha256" in value else "sha256"
    if value.get(key) != hash_json({name: item for name, item in value.items() if name != key}):
        raise ValueError(f"Invalid manifest seal: {path}")
    return value


def _verify_files(directory, manifest, manifest_name, *, exact=True):
    expected = set(manifest["files"]) | {manifest_name}
    if directory.is_symlink() or any(path.is_symlink() for path in directory.rglob("*")):
        raise ValueError("Artifact symlinks are not permitted")
    actual = {str(path.relative_to(directory)) for path in directory.rglob("*") if path.is_file()
              and (path.name != ".fit.lock" or str(path.relative_to(directory)) in manifest["files"])}
    if exact and actual != expected:
        raise ValueError(f"Artifact file inventory differs: {directory}")
    for name, digest in manifest["files"].items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or not path.is_file() or hash_file(path) != digest:
            raise ValueError(f"Artifact checksum differs: {directory}/{name}")


def load_study(study):
    """Read only completed, checksum-bound inputs and the twelve verified fits."""
    from bp_monitor_att_fusion import beat_engine
    study = Path(study).resolve()
    manifest = _sealed(study / "study_manifest.json")
    if (manifest.get("status") != "complete" or manifest.get("kind") != "att_fusion_bs4_fit_stage"
            or manifest.get("fit_count") != 12 or manifest.get("optimizer_updates") != 17664):
        raise ValueError("BS4 study is incomplete")
    _verify_files(study, manifest, "study_manifest.json")
    specification = _sealed(study / "study.json")
    input_manifest = _sealed(study / "inputs_manifest.json")
    if (hash_file(study / "study.json") != manifest["study_sha256"]
            or specification["identity"] != manifest["identity"]
            or input_manifest["sha256_inputs"] != hash_file(study / "inputs.npz")
            or input_manifest["context_identity_sha256"] != hash_json(manifest["identity"]["context"])):
        raise ValueError("Study/input provenance binding differs")
    with np.load(study / "inputs.npz", allow_pickle=False) as archive:
        inputs = {name: archive[name].copy() for name in archive.files}
    for part, rows, subjects in (("train", 2896, 720), ("validation", 724, 180)):
        ids, pids, target = (inputs[f"{part}_{key}"] for key in ("ids", "subjects", "targets"))
        if (ids.shape != (rows,) or len(set(ids.tolist())) != rows or pids.shape != (rows,)
                or len(set(pids.tolist())) != subjects or target.shape != (rows, 2)
                or target.dtype != np.float64 or not np.isfinite(target).all()):
            raise ValueError("Frozen partition inputs differ")
    if set(inputs["train_subjects"]) & set(inputs["validation_subjects"]):
        raise ValueError("Training and validation subjects overlap")
    predictions, histories, fits = {}, {}, {}
    for variant in analysis.VARIANTS:
        predictions[variant] = {}
        for seed in analysis.SEEDS:
            key = f"{variant}/seed{seed}"
            directory = study / "fits" / key
            fit = beat_engine.verify_run(directory)
            if (fit["variant"] != variant or fit["seed"] != seed or fit["epochs"] != 32
                    or fit["max_lr"] != .002 or fit["qa_training_only"]
                    or fit["completed_steps"] != 1472 or fit["backend"]["device_type"] != "cuda"):
                raise ValueError(f"Fit differs from frozen BS4 protocol: {key}")
            if fit["identity"]["study_identity_sha256"] != hash_json(manifest["identity"]):
                raise ValueError("Fit study identity differs")
            for part in analysis.PARTITIONS:
                if (fit["partitions"][part]["ids"] != inputs[f"{part}_ids"].tolist()
                        or fit["partitions"][part]["subjects"] != inputs[f"{part}_subjects"].tolist()):
                    raise ValueError("Fit recording/subject order differs")
            with np.load(directory / "predictions.npz", allow_pickle=False) as archive:
                predictions[variant][seed] = {part: archive[part].copy() for part in analysis.PARTITIONS}
            if any(value.dtype != np.float32 for value in predictions[variant][seed].values()):
                raise ValueError("Stored neural predictions must be float32 mmHg")
            histories[key] = read_json(directory / "history.json")
            fits[key] = fit
    return manifest, inputs, predictions, histories, fits


def _anchor(inputs):
    """Verified descriptive historical reference, outside the matched contrasts."""
    manifest = _sealed(ANCHOR / "manifest.json")
    if manifest.get("status") != "complete" or manifest.get("kind") != "att_fusion_m4_extra_study":
        raise ValueError("Historical M4 reference is not complete")
    _verify_files(ANCHOR, manifest, "manifest.json")
    final, best, best_epochs = [], [], {}
    refs = {}
    for seed in analysis.SEEDS:
        directory = ANCHOR / f"fits/lr_0p002/matched_global_v1/seed{seed}"
        fit = _sealed(directory / "manifest.json")
        started = _sealed(directory / "started.json")
        if (started["partitions"]["validation"]["ids"] != inputs["validation_ids"].tolist()
                or started["partitions"]["validation"]["subjects"] != inputs["validation_subjects"].tolist()):
            raise ValueError("Historical reference IDs differ from BS4")
        with np.load(directory / "predictions.npz", allow_pickle=False) as archive:
            prediction = archive["validation"].astype(np.float64)
        epoch = analysis.best_epoch([analysis.metrics(row, inputs["validation_targets"]) for row in prediction])
        if epoch != fit["best_epoch"]:
            raise ValueError("Historical reference checkpoint selection differs")
        final.append(prediction[-1]); best.append(prediction[epoch-1]); best_epochs[str(seed)] = epoch
        refs[str(seed)] = {"manifest_sha256": hash_file(directory / "manifest.json"),
                          "predictions_sha256": hash_file(directory / "predictions.npz")}
    if not np.array_equal(np.load(ANCHOR / "targets_validation.npy", allow_pickle=False), inputs["validation_targets"]):
        raise ValueError("Historical reference original targets differ")
    return {"role": "descriptive_reference_only_not_a_matched_beat_control", "study": str(ANCHOR.relative_to(ROOT)),
            "manifest_sha256": hash_file(ANCHOR / "manifest.json"), "seeds": refs,
            "final": analysis.metrics(np.stack(final).mean(axis=0), inputs["validation_targets"]),
            "best_validation_selected": analysis.metrics(np.stack(best).mean(axis=0), inputs["validation_targets"]),
            "best_epochs": best_epochs}


def _save(fig, output, name):
    for suffix in ("png", "svg"):
        fig.savefig(output / f"{name}.{suffix}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def _style(axis, *, epochs=True):
    axis.grid(alpha=.2)
    axis.spines[["top", "right"]].set_visible(False)
    if epochs:
        axis.set(xlabel="Epoch", xlim=(1, 32))


def _curves(summary, histories, output):
    epochs = np.arange(1, 33)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for axis, variant in zip(axes.flat, analysis.VARIANTS):
        cell = summary["variants"][variant]
        for part, color in (("train", "#2464a8"), ("validation", "#ce6100")):
            for seed in analysis.SEEDS:
                axis.plot(epochs, [row[part]["weighted_mae"] for row in cell["per_seed"][str(seed)]["epochs"]],
                          color=color, alpha=.22, linewidth=.8)
            axis.plot(epochs, [row[part]["weighted_mae"] for row in cell["ensemble"]["epochs"]],
                      color=color, label=f"{part.title()} ensemble", linewidth=2)
        axis.set(title=LABELS[variant], ylabel="Weighted MAE (mmHg)")
        _style(axis)
        axis.legend(fontsize=9)
    fig.suptitle("Clean training and validation errors\nBold: three-seed prediction ensembles; faint: individual seeds", fontsize=13)
    _save(fig, output, "weighted_learning_curves")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    for row, part in enumerate(analysis.PARTITIONS):
        for col, metric in enumerate(analysis.METRICS[:2]):
            axis = axes[row, col]
            for variant in analysis.VARIANTS:
                axis.plot(epochs, [value[part][metric] for value in summary["variants"][variant]["ensemble"]["epochs"]],
                          label=LABELS[variant], color=COLORS[variant])
            axis.set(title=f"{part.title()} · {METRIC_LABELS[metric]}", ylabel="MAE (mmHg)")
            _style(axis)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("SBP and DBP learning curves · prediction ensembles", fontsize=13)
    _save(fig, output, "target_learning_curves")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
    for axis, variant in zip(axes.flat, analysis.VARIANTS):
        for seed, style in enumerate(("-", "--", ":")):
            history = histories[f"{variant}/seed{seed}"]
            axis.plot(epochs, [row["augmented_training_weighted_mae_mmhg"] for row in history["epochs"]],
                      color=COLORS[variant], linestyle=style, label=f"Seed {seed}")
        axis.set(title=LABELS[variant], ylabel="Augmented training MAE (mmHg)")
        _style(axis)
        axis.legend(fontsize=8)
    fig.suptitle("Optimization losses · augmentation and dropout enabled", fontsize=13)
    _save(fig, output, "optimization_curves")
    rates = [np.asarray([step["learning_rate_used"] for step in h["steps"]]) for h in histories.values()]
    if any(not np.array_equal(value, rates[0]) for value in rates):
        raise ValueError("Actual update-wise learning rates differ across fits")
    fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    axis.plot(np.arange(1, 1473)/46, rates[0], color="#2464a8")
    axis.set(title="Shared actual learning-rate schedule", ylabel="Learning rate used", xlabel="Epoch progress")
    _style(axis)
    axis.set_xlim(0, 32)
    axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    _save(fig, output, "learning_rates")


def _comparisons(summary, anchor, output):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout="constrained")
    positions = np.arange(4)
    for axis, metric in zip(axes, analysis.METRICS):
        for offset, policy, label, alpha in ((-.18, "final", "Final epoch 32 · primary", 1), (.18, "best_validation_selected", "Best per seed · secondary", .5)):
            values = [summary["variants"][variant]["ensemble"][policy]["validation"][metric] for variant in analysis.VARIANTS]
            axis.bar(positions+offset, values, width=.34, color=[COLORS[v] for v in analysis.VARIANTS], alpha=alpha, label=label)
        axis.axhline(anchor["final"][metric], color="#444444", linestyle="--", linewidth=1, label="Historical M4 global · final")
        axis.set(xticks=positions, xticklabels=["A", "B", "C", "D"], ylabel="MAE (mmHg)", title=METRIC_LABELS[metric])
        _style(axis, epochs=False)
    axes[0].legend(fontsize=7)
    fig.suptitle("Validation ensembles by checkpoint policy\nHistorical global reference is descriptive, outside the matched beat contrasts", fontsize=12)
    _save(fig, output, "checkpoint_comparison")
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), layout="constrained")
    names = list(analysis.CONTRASTS)
    for row, metric in enumerate(analysis.METRICS):
        for col, policy in enumerate(analysis.POLICIES):
            axis = axes[row, col]
            for index, name in enumerate(names):
                value = summary["contrasts"][policy][name]
                lo, hi = value["interval95"][metric]
                color = "#2464a8" if name in analysis.PRIMARY_CONTRASTS else "#888888"
                axis.hlines(3-index, lo, hi, color=color, linewidth=2)
                axis.plot(value["difference"][metric], 3-index, "o", color=color)
            axis.axvline(0, color="#555555", linestyle="--", linewidth=.8)
            axis.set(yticks=np.arange(4)[::-1], yticklabels=[CONTRAST_LABELS[name] for name in names],
                     xlabel=f"Difference in {METRIC_LABELS[metric]} (mmHg)",
                     title="Final epoch 32" if policy == "final" else "Best validation per seed")
            axis.tick_params(axis="y", labelsize=8)
            _style(axis, epochs=False)
    fig.suptitle("Paired differences and pointwise 95% subject-bootstrap intervals\nNegative favors the first model; 10,000 shared whole-subject draws", fontsize=12)
    _save(fig, output, "contrasts")


def _csv(path, fields, rows):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(rows)


def _tables(summary, arrays, inputs, output):
    rows = []
    for variant in analysis.VARIANTS:
        cell = summary["variants"][variant]
        for seed in (*analysis.SEEDS, "ensemble"):
            epochs = cell["ensemble"]["epochs"] if seed == "ensemble" else cell["per_seed"][str(seed)]["epochs"]
            for value in epochs:
                for part in analysis.PARTITIONS:
                    rows.append([variant, seed, value["epoch"], part, *[value[part][key] for key in analysis.METRICS]])
    _csv(output / "epoch_metrics.csv", ["variant", "seed", "epoch", "partition", *analysis.METRICS], rows)
    rows = []
    for policy in analysis.POLICIES:
        for name, value in summary["contrasts"][policy].items():
            for metric in analysis.METRICS:
                rows.append([policy, name, metric, value["difference"][metric], *value["interval95"][metric],
                             value["classification"]["outcome"] if value["classification"] else "descriptive"])
    _csv(output / "contrasts.csv", ["policy", "contrast", "metric", "difference", "low95", "high95", "outcome"], rows)
    for part in analysis.PARTITIONS:
        _csv(output / f"{part}_recordings.csv", ["ID", "subject", "usable_beats", "sbp_target", "dbp_target"],
             zip(inputs[f"{part}_ids"], inputs[f"{part}_subjects"], inputs[f"{part}_beat_counts"], *inputs[f"{part}_targets"].T))
        for variant in analysis.VARIANTS:
            cell = summary["variants"][variant]
            for seed in (*analysis.SEEDS, "ensemble"):
                for policy in analysis.POLICIES:
                    if seed == "ensemble":
                        key = f"ensembles/{variant}/{'best_' if policy != 'final' else ''}{part}.npy"
                        values = arrays[key] if policy != "final" else arrays[key][-1]
                    else:
                        epoch = 32 if policy == "final" else cell["per_seed"][str(seed)]["best_validation_epoch"]
                        values = arrays[f"predictions/{variant}/seed{seed}/{part}.npy"][epoch-1]
                    directory = output / "csv" / variant / str(seed)
                    directory.mkdir(parents=True, exist_ok=True)
                    _csv(directory / f"{policy}_{part}.csv", ["ID", "subject", "sbp", "dbp"],
                         zip(inputs[f"{part}_ids"], inputs[f"{part}_subjects"], *values.T))


def _artifact_repair(study, reference):
    """Verify an exact artifact restoration independently of model fitting."""
    path = Path(reference["path"])
    if hash_file(path) != reference["sha256"]:
        raise ValueError("Artifact repair receipt checksum differs")
    repair = _sealed(path)
    if (repair.get("kind") != "att_fusion_bs4_exact_artifact_restoration"
            or repair.get("status") != "exact_bytes_restored" or repair.get("optimizer_updates") != 0
            or repair.get("discarded_updates") != 0 or repair.get("root_cause_resolved") is not False
            or repair.get("all_other_bound_files_unchanged") is not True
            or Path(repair.get("study_path", "")).resolve() != study.resolve()):
        raise ValueError("Artifact repair scope differs")
    original_reference = repair["original_incident"]
    original_path = Path(original_reference["path"])
    if hash_file(original_path) != original_reference["sha256"]:
        raise ValueError("Original corruption incident checksum differs")
    original = _sealed(original_path)
    archive_reference = repair["damaged_archive"]
    archive_path = Path(archive_reference["path"])
    if hash_file(archive_path / "manifest.json") != archive_reference["manifest_sha256"]:
        raise ValueError("Damaged artifact archive manifest differs")
    archive = _sealed(archive_path / "manifest.json")
    if (archive.get("kind") != "att_fusion_bs4_incident_archive" or archive.get("status") != "preserved"
            or archive.get("incident_sha256") != original_reference["sha256"]
            or Path(archive.get("study", "")).resolve() != study.resolve()):
        raise ValueError("Damaged artifact archive identity differs")
    _verify_files(archive_path, archive, "manifest.json")
    if any(archive["files"].get(name) != digest for name, digest in original["files"].items()):
        raise ValueError("Original corruption incident bytes are absent from the archive")
    relative = repair["restored_file"]
    restored = (study / relative).resolve()
    if (not restored.is_relative_to(study.resolve()) or hash_file(restored) != repair["expected_sha256"]
            or archive["files"].get(relative) != repair["damaged_sha256"]
            or repair["damaged_sha256"] == repair["expected_sha256"]):
        raise ValueError("Restored or preserved damaged artifact checksum differs")
    for label in ("source_backup", "supporting_backup"):
        source = repair[label]
        source_path = Path(source["path"])
        source_manifest_path = Path(source["archive_manifest"]["path"])
        if (hash_file(source_path) != source["sha256"] or source["sha256"] != repair["expected_sha256"]
                or hash_file(source_manifest_path) != source["archive_manifest"]["sha256"]):
            raise ValueError("Exact restoration source checksum differs")
        source_manifest = _sealed(source_manifest_path)
        if (not source_path.is_relative_to(source_manifest_path.parent)
                or source_manifest["files"].get(str(source_path.relative_to(source_manifest_path.parent))) != source["sha256"]):
            raise ValueError("Exact restoration source archive binding differs")
    expected_bytes, damaged_bytes = restored.read_bytes(), (archive_path / relative).read_bytes()
    if len(expected_bytes) != repair["bytes"] or len(damaged_bytes) != repair["bytes"]:
        raise ValueError("Artifact restoration byte count differs")
    offsets = np.flatnonzero(np.frombuffer(expected_bytes, dtype=np.uint8) != np.frombuffer(damaged_bytes, dtype=np.uint8))
    differences = [{"offset": int(i), "expected_byte": expected_bytes[i], "observed_byte": damaged_bytes[i],
                    "xor": expected_bytes[i] ^ damaged_bytes[i],
                    "changed_bits": (expected_bytes[i] ^ damaged_bytes[i]).bit_count()} for i in offsets]
    if differences != repair["byte_differences"]:
        raise ValueError("Artifact restoration byte-difference evidence differs")
    if "audit" in repair and hash_file(Path(repair["audit"]["path"])) != repair["audit"]["sha256"]:
        raise ValueError("Artifact repair audit checksum differs")
    return {"receipt": reference, "status": repair["status"], "original_incident": original_reference,
        "damaged_archive": archive_reference, "damaged_archive_bytes": sum(p.stat().st_size for p in archive_path.rglob("*") if p.is_file()),
        "restored_file": relative, "expected_sha256": repair["expected_sha256"], "damaged_sha256": repair["damaged_sha256"],
        "source_backup": repair["source_backup"], "supporting_backup": repair["supporting_backup"],
        "optimizer_updates": 0, "discarded_updates": 0, "bytes": repair["bytes"], "byte_differences": differences,
        "zip_bad_member_before": repair["zip_bad_member_before"], "zip_bad_member_after": repair["zip_bad_member_after"],
        "interpretation": "Exact restoration of a checksum-bound artifact; no new scientific fit or optimizer update; cause unresolved."}


def _archive_copy_rejection(study, reference):
    """Retain a rejected evidence copy without treating it as a valid archive."""
    receipt_path = Path(reference["path"])
    if hash_file(receipt_path) != reference["sha256"]:
        raise ValueError("Rejected archive-copy receipt checksum differs")
    value = _sealed(receipt_path)
    if (value.get("kind") != "att_fusion_bs4_archive_copy_rejection" or value.get("status") != "rejected"
            or value.get("optimizer_updates") != 0 or value.get("root_cause_resolved") is not False
            or value.get("source_unchanged_and_matches_fit_manifest") is not True):
        raise ValueError("Rejected archive-copy receipt scope differs")
    incident_ref = value["source_incident"]
    if hash_file(Path(incident_ref["path"])) != incident_ref["sha256"]:
        raise ValueError("Rejected archive-copy source incident differs")
    incident = _sealed(Path(incident_ref["path"]))
    partial = Path(value["partial_archive_path"])
    _verify_files(partial, value, "unused", exact=False)
    if {str(p.relative_to(partial)) for p in partial.rglob("*") if p.is_file()} != set(value["files"]):
        raise ValueError("Rejected partial archive inventory differs")
    relative = value["relative_file"]
    source = Path(value["source_file"]).resolve()
    if (source != (study / relative).resolve() or not source.is_relative_to(study.resolve())
            or hash_file(source) != value["expected_sha256"]
            or incident["files"].get(relative) != value["expected_sha256"]
            or value["files"].get(relative) != value["observed_copy_sha256"]
            or value["expected_sha256"] == value["observed_copy_sha256"]
            or any(digest != incident["files"].get(name) for name, digest in value["files"].items() if name != relative)):
        raise ValueError("Rejected archive-copy source/copy binding differs")
    expected, observed = source.read_bytes(), (partial / relative).read_bytes()
    if len(expected) != value["bytes"] or len(observed) != value["bytes"]:
        raise ValueError("Rejected archive-copy byte count differs")
    offsets = np.flatnonzero(np.frombuffer(expected, dtype=np.uint8) != np.frombuffer(observed, dtype=np.uint8))
    differences = [{"offset": int(i), "expected_byte": expected[i], "observed_byte": observed[i], "xor": expected[i] ^ observed[i]}
                   for i in offsets[:len(value["first_differences"])]]
    if len(offsets) != value["different_bytes"] or differences != value["first_differences"]:
        raise ValueError("Rejected archive-copy byte-difference evidence differs")
    return {"receipt": reference, "status": "rejected", "source_incident": incident_ref,
        "partial_archive_path": str(partial), "partial_archive_bytes": sum(p.stat().st_size for p in partial.rglob("*") if p.is_file()),
        "archived_files": len(value["files"]), "relative_file": relative, "expected_sha256": value["expected_sha256"],
        "observed_copy_sha256": value["observed_copy_sha256"], "bytes": value["bytes"],
        "different_bytes": value["different_bytes"], "first_differences": value["first_differences"],
        "copy_zip_first_bad_crc_member": value["copy_zip_first_bad_crc_member"], "optimizer_updates": 0,
        "interpretation": "Rejected partial evidence copy; intact source retained; no model fitting or optimizer updates; cause unresolved."}


def _recovery_lineage(study):
    """Bind separately preserved pre-recovery evidence to recorded resumption."""
    recoveries = []
    for path in sorted((study / "attempts").glob("attempt_*_started.json")):
        started = _sealed(path)
        reference = started.get("review")
        if not started.get("resume"):
            if reference is not None:
                raise ValueError("A fresh study attempt cannot reference recovery approval")
            continue
        if not isinstance(reference, dict):
            raise ValueError("Resumed study is missing its retained review reference")
        review_path, incident_path = Path(reference["path"]), Path(reference["incident_path"])
        if (hash_file(review_path) != reference["sha256"]
                or hash_file(incident_path) != reference["incident_sha256"]):
            raise ValueError("Recovery review or incident reference checksum differs")
        review, incident = _sealed(review_path), _sealed(incident_path)
        if (review.get("action") != "resume_bs4" or review.get("reviewed") is not True
                or review.get("incident_sha256") != reference["incident_sha256"]
                or Path(review.get("study_path", "")).resolve() != study.resolve()):
            raise ValueError("Recovery review does not bind this study/incident")
        archive_reference = review["incident_archive"]
        archive_path = Path(archive_reference["path"])
        if hash_file(archive_path / "manifest.json") != archive_reference["manifest_sha256"]:
            raise ValueError("Preserved incident archive manifest differs")
        archive = _sealed(archive_path / "manifest.json")
        if (archive.get("kind") != "att_fusion_bs4_incident_archive" or archive.get("status") != "preserved"
                or archive.get("incident_sha256") != reference["incident_sha256"]
                or Path(archive.get("study", "")).resolve() != study.resolve()):
            raise ValueError("Incident archive identity differs")
        _verify_files(archive_path, archive, "manifest.json")
        for name, digest in incident["files"].items():
            if archive["files"].get(name) != digest:
                raise ValueError("Incident-bound pre-recovery file is absent from the archive")
        audit = review["audit"]
        if hash_file(Path(audit["path"])) != audit["sha256"]:
            raise ValueError("Recovery audit checksum differs")
        item = {"study_attempt": started["attempt"],
            "started_path": str(path.relative_to(study)), "started_sha256": hash_file(path),
            "review": reference, "decision": review.get("decision"), "incident_archive": archive_reference,
            "audit": audit, "archived_files": len(archive["files"]),
            "archive_bytes": sum(p.stat().st_size for p in archive_path.rglob("*") if p.is_file()),
            "discarded_successful_updates": review["discarded_successful_updates"],
            "sources_and_tolerances_unchanged": review["sources_and_tolerances_unchanged"],
            "reason": review["reason"]}
        if "artifact_repair" in review:
            item["artifact_repair"] = _artifact_repair(study, review["artifact_repair"])
        if "artifact_archive_copy_rejection" in review:
            item["artifact_archive_copy_rejection"] = _archive_copy_rejection(study, review["artifact_archive_copy_rejection"])
        recoveries.append(item)
    return recoveries


def _resources(study, fits, histories):
    result = {"fits": {}, "planned_fits": 12, "accepted_updates": 0, "checkpoint_count": 0,
              "checkpoint_bytes": 0, "recorded_attempts": 0, "interruptions": [],
              "diagnostic_count": 0, "diagnostic_bytes": 0, "diagnostics": [],
              "identified_discarded_successful_updates": 0, "interruptions_unknown_discarded_updates": 0,
              "study_bytes": sum(p.stat().st_size for p in study.rglob("*") if p.is_file())}
    for key, fit in fits.items():
        directory = study / "fits" / key
        checkpoints = ["best.pt", "final.pt", "latest.pt"]
        pt_files = {p.name for p in directory.glob("*.pt")}
        if not set(checkpoints) <= pt_files:
            raise ValueError("Exactly final, best and rolling latest checkpoints are required")
        diagnostics = {}
        for name in sorted(pt_files - set(checkpoints)):
            match = re.fullmatch(r"mismatch_attempt([1-9]\d*)_step([1-9]\d*)\.pt", name)
            if not match:
                raise ValueError(f"Unexpected retained tensor artifact: {key}/{name}")
            attempt_number, step = map(int, match.groups())
            diagnostics[(attempt_number, step)] = {"fit": key, "attempt": attempt_number, "step": step,
                "path": str((directory / name).relative_to(study)), "bytes": (directory / name).stat().st_size,
                "sha256": hash_file(directory / name), "role": "retained_preupdate_batch_rng_diagnostic_not_model_checkpoint"}
        result["checkpoint_count"] += 3
        size = sum((directory / name).stat().st_size for name in checkpoints)
        result["checkpoint_bytes"] += size
        result["fits"][key] = dict(fit["resources"], checkpoint_bytes=size, parameters=fit["parameter_count"])
        result["accepted_updates"] += len(histories[key]["steps"])
        attempts = read_json(directory / "attempts.json")
        result["recorded_attempts"] += len(attempts)
        for attempt in attempts:
            if attempt["status"] == "interrupted":
                item = dict(fit=key, **attempt, discarded_successful_updates=None)
                match = re.fullmatch(r"ValueError: Canonical sampled training input mismatch at step (\d+); batch and RNG saved",
                                     attempt.get("error", ""))
                if match:
                    step = int(match.group(1))
                    reference = (attempt["attempt"], step)
                    if reference not in diagnostics:
                        raise ValueError("Canonical mismatch diagnostic evidence is missing")
                    committed = sum(epoch["optimizer_steps"] for epoch in histories[key]["epochs"]
                                    if epoch["epoch"] <= attempt["last_committed_epoch"])
                    discarded = step - 1 - committed
                    if discarded < 0:
                        raise ValueError("Discarded-update accounting precedes committed epoch")
                    item["discarded_successful_updates"] = discarded
                    item["diagnostic"] = diagnostics.pop(reference)
                    result["diagnostics"].append(item["diagnostic"])
                    result["identified_discarded_successful_updates"] += discarded
                else:
                    result["interruptions_unknown_discarded_updates"] += 1
                result["interruptions"].append(item)
        if diagnostics:
            raise ValueError("Unmatched retained canonical-input diagnostic")
    if result["accepted_updates"] != 17664 or result["checkpoint_count"] != 36:
        raise ValueError("Study update or retained-checkpoint budget differs")
    result["diagnostic_count"] = len(result["diagnostics"])
    result["diagnostic_bytes"] = sum(item["bytes"] for item in result["diagnostics"])
    result["total_successful_updates_lower_bound"] = (result["accepted_updates"]
        + result["identified_discarded_successful_updates"])
    result["reviewed_recoveries"] = _recovery_lineage(study)
    # A recovery can reference an earlier damaged archive as well as its own
    # post-restoration snapshot. Count each preserved directory only once.
    archives = {str(Path(item["incident_archive"]["path"]).resolve()): item["archive_bytes"]
                for item in result["reviewed_recoveries"]}
    repairs = {item["artifact_repair"]["receipt"]["sha256"]: item["artifact_repair"]
               for item in result["reviewed_recoveries"] if "artifact_repair" in item}
    damaged_archives = {str(Path(item["damaged_archive"]["path"]).resolve()): item["damaged_archive_bytes"]
                        for item in repairs.values()}
    archives.update(damaged_archives)
    rejections = {item["artifact_archive_copy_rejection"]["receipt"]["sha256"]: item["artifact_archive_copy_rejection"]
                  for item in result["reviewed_recoveries"] if "artifact_archive_copy_rejection" in item}
    rejected_archives = {str(Path(item["partial_archive_path"]).resolve()): item["partial_archive_bytes"] for item in rejections.values()}
    archives.update(rejected_archives)
    result["artifact_repairs"] = list(repairs.values())
    result["artifact_repair_count"] = len(repairs)
    result["artifact_repair_optimizer_updates"] = sum(item["optimizer_updates"] for item in repairs.values())
    result["damaged_artifact_archive_bytes"] = sum(damaged_archives.values())
    result["archive_copy_rejections"] = list(rejections.values())
    result["archive_copy_rejection_count"] = len(rejections)
    result["archive_copy_rejection_optimizer_updates"] = sum(item["optimizer_updates"] for item in rejections.values())
    result["rejected_archive_bytes"] = sum(rejected_archives.values())
    result["incident_archive_count"] = len(archives)
    result["incident_archive_bytes"] = sum(archives.values())
    return result


def _metric_text(value):
    return " | ".join(f"{value[key]:.4f}" for key in analysis.METRICS)


def _readme(study, summary, anchor, coverage, resources, output):
    lines = ["# BS4: Individual-beat development comparison", "",
        "Exploratory development-selection results on the frozen 720-subject / 2,896-recording training and 180-subject / 724-recording validation split. Twelve GPU fits use seeds 0, 1 and 2, 32 fixed epochs and maximum learning rate 0.002. All encoders, attention layers and the regression head train jointly from fresh initialization.", "",
        "A averages normalized beat waveforms before the CNN. B encodes beats individually and averages their embeddings. C adds unordered across-beat attention. D adds physical timestamps to C. All models retain the original five context branches, a compact beat-summary fusion token and the CLS-plus-global-summary regression head.", "",
        "## Primary outcomes", "",
        "| Frozen primary contrast | Weighted MAE difference | Pointwise 95% interval | Improving paired seeds | Outcome |",
        "|---|---:|---|---:|---|"]
    for name in analysis.PRIMARY_CONTRASTS:
        value = summary["contrasts"]["final"][name]
        lo, hi = value["interval95"]["weighted_mae"]
        rule = value["classification"]
        lines.append(f"| {CONTRAST_LABELS[name]} | {value['difference']['weighted_mae']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {rule['improving_seeds']}/3 | **{rule['outcome']}** |")
    lines += ["", "Negative differences favor the first model. The frozen rule requires a wholly negative weighted interval, at least two improving seed pairs and neither ensemble target worsening for a promising result. A wholly positive weighted interval is negative; other outcomes are inconclusive. Only these final-epoch primary contrasts receive this classification. No outcome automatically promotes a model or starts M6.", "",
        "## Learning curves", "", "![Clean training and validation weighted errors](weighted_learning_curves.png)", "",
        "Deterministic evaluation averages five context views with the same selected beat sequence, without augmentation or dropout. Bold curves score the mean of three predictions, not the mean of three MAEs; faint curves show seeds. Every validation recording remains included, including unavailable beat sequences.", "",
        "![Clean SBP and DBP errors](target_learning_curves.png)", "", "## Checkpoint policies", "",
        "Final epoch 32 is primary. Each seed's best-validation checkpoint is secondary, uses the earliest incumbent unless weighted MAE improves by more than 1e-9, and applies to both partitions. There is no ensemble-epoch search or early stopping. Best-validation results are selection-optimistic and cannot replace an unfavorable primary result.", "",
        "![Final and best-validation ensemble comparisons](checkpoint_comparison.png)", "",
        "| Model | Policy | Epochs by seed 0, 1, 2 | SBP MAE | DBP MAE | Weighted MAE |", "|---|---|---|---:|---:|---:|"]
    for policy in analysis.POLICIES:
        for variant in analysis.VARIANTS:
            value = summary["variants"][variant]["ensemble"][policy]
            epochs = "32, 32, 32" if policy == "final" else ", ".join(str(value["epochs_by_seed"][str(seed)]) for seed in analysis.SEEDS)
            lines.append(f"| {LABELS[variant]} | {policy} | {epochs} | {_metric_text(value['validation'])} |")
    lines += ["", "Historical M4 LR 0.002 matched-global results are a descriptive reference, not a matched fifth beat arm: "
              f"final weighted MAE **{anchor['final']['weighted_mae']:.4f}**, best-validation weighted MAE **{anchor['best_validation_selected']['weighted_mae']:.4f}**. Source predictions, targets and exact validation IDs were checksum-verified. The architecture and parameter count differ, so this reference does not isolate beat retention or timing.", "",
        "## Paired uncertainty", "", "![Paired contrasts and confidence intervals](contrasts.png)", "",
        "All eight policy/contrast pairs reuse 10,000 whole-subject bootstrap draws from sorted subject IDs with default_rng(20261012). Each draw retains every selected subject's recordings with multiplicity; metrics are recording-weighted, not averages of subject MAEs. Intervals use linear 2.5th/97.5th percentiles and condition on the fitted models and selected checkpoints.", "",
        "| Policy | Contrast | SBP difference [95% interval] | DBP difference [95% interval] | Weighted difference [95% interval] |", "|---|---|---|---|---|"]
    for policy in analysis.POLICIES:
        for name, value in summary["contrasts"][policy].items():
            parts = [f"{value['difference'][metric]:+.4f} [{value['interval95'][metric][0]:+.4f}, {value['interval95'][metric][1]:+.4f}]" for metric in analysis.METRICS]
            lines.append(f"| {policy} | {CONTRAST_LABELS[name]} | " + " | ".join(parts) + " |")
    lines += ["", "Intervals are exploratory and pointwise, with no adjustment for multiple comparisons or uncertainty from training seeds, learning-rate selection and checkpoint selection. Crossing zero does not establish equivalence. The validation split has supported earlier development, including selection of LR 0.002.", "",
        "## Individual seeds", "", "| Model | Seed | Final SBP MAE | Final DBP MAE | Final weighted MAE | Best epoch | Best SBP MAE | Best DBP MAE | Best weighted MAE |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for variant in analysis.VARIANTS:
        for seed in analysis.SEEDS:
            value = summary["variants"][variant]["per_seed"][str(seed)]
            lines.append(f"| {LABELS[variant]} | {seed} | {_metric_text(value['final']['validation'])} | {value['best_validation_epoch']} | {_metric_text(value['best_validation']['validation'])} |")
    lines += ["", "## Coverage", "", "| Partition | Full: at least 32 beats | Short: 1–31 beats | Unavailable: 0 beats |", "|---|---:|---:|---:|"]
    for part in analysis.PARTITIONS:
        lines.append(f"| {part} | " + " | ".join(str(value["recordings"]) for value in coverage[part].values()) + " |")
    lines += ["", "All groups remain in the primary cohort. Padding/masks and a learned missing-sequence representation handle short and unavailable sequences. Group-specific final/best ensemble errors are saved in `coverage_metrics.json` as descriptive diagnostics; they do not select a subset or replace the 724-recording endpoint.", "",
        "## Training and resources", "", "![Actual learning rates](learning_rates.png)", "", "![Augmented optimization losses](optimization_curves.png)", "",
        "Optimization losses include augmentation and dropout and are separate from clean evaluation. The actual update-wise learning-rate sequence is identical across all twelve fits. A/B have 495,554 trainable parameters and C/D have 529,026; comparisons involving attention are not equal-capacity interventions.", "",
        "| Model | Seed | Training seconds | Monitoring seconds | Recorded attempt seconds | Peak allocated GPU MiB | Checkpoint MiB |", "|---|---:|---:|---:|---:|---:|---:|"]
    for variant in analysis.VARIANTS:
        for seed in analysis.SEEDS:
            value = resources["fits"][f"{variant}/seed{seed}"]
            lines.append(f"| {LABELS[variant]} | {seed} | {value['committed_training_seconds']:.2f} | {value['committed_monitoring_seconds']:.2f} | {value['recorded_attempt_seconds']:.2f} | {value['peak_cuda_allocated_bytes']/2**20:.2f} | {value['checkpoint_bytes']/2**20:.2f} |")
    lines += ["", f"The twelve accepted fits contain **{resources['accepted_updates']:,} optimizer updates**, **{resources['checkpoint_count']} checkpoints** (final, best and rolling recovery per fit), using **{resources['checkpoint_bytes']/2**20:.2f} MiB** for checkpoints. The completed source study occupies **{resources['study_bytes']/2**20:.2f} MiB**. Recorded fit attempts: **{resources['recorded_attempts']}**; caught interruptions: **{len(resources['interruptions'])}**. Exact attempt evidence is retained in `resources.json` and original fit artifacts.", "",
        f"Retained failure diagnostics are separate from those model checkpoints: **{resources['diagnostic_count']} batch/RNG tensor files**, **{resources['diagnostic_bytes']/2**20:.2f} MiB**, each bound by its file hash. Identifiable successful updates discarded after the last committed epoch: **{resources['identified_discarded_successful_updates']}**. Interruptions with unknown discarded-update counts: **{resources['interruptions_unknown_discarded_updates']}**. Accepted plus identifiable discarded updates total at least **{resources['total_successful_updates_lower_bound']:,}**. A canonical-input rejection happens before its failed optimizer update, so that update is excluded from this count.", "",
        f"Reviewed study recoveries: **{len(resources['reviewed_recoveries'])}**. Their **{resources['incident_archive_count']} unique incident/evidence archive directories**, including separately retained damaged-artifact and rejected partial archives, occupy **{resources['incident_archive_bytes']/2**20:.2f} MiB**, in addition to the completed-study storage above. These archives retain superseded recovery checkpoints and diagnostic evidence and are not additional selected scientific models. Review, audit, incident and archive checksums are bound in `resources.json` and verified when this report is generated.", "",
        f"Exact artifact restorations: **{resources['artifact_repair_count']}**, involving **{resources['artifact_repair_optimizer_updates']} optimizer updates**. These are separate from the caught training interruptions. Preserved damaged-artifact archives occupy **{resources['damaged_artifact_archive_bytes']/2**20:.2f} MiB**, already included in the unique archive total. A restoration copies the exact original checksum-bound bytes from a verified earlier archive and retains the damaged bytes; it does not retrain, select another model or establish the cause of corruption.", "",
        f"Rejected evidence-copy operations: **{resources['archive_copy_rejection_count']}**, involving **{resources['archive_copy_rejection_optimizer_updates']} optimizer updates**. Their partial archives occupy **{resources['rejected_archive_bytes']/2**20:.2f} MiB**, already included in the unique archive total. Rejected copies are retained as failure evidence, with intact source checksums verified separately; they are not accepted recovery artifacts or model-training attempts.", "",
        "Committed epoch timings exclude discarded partial epochs; recorded attempt durations include caught interruptions. CUDA allocated memory is not total occupied device memory. BS3 correctness checks are outside the BS4 twelve-fit budget. Any unresolved historical runtime incidents remain documented in the development records; successful checks do not establish their root cause.", "",
        "## Artifacts and provenance", "",
        "`metrics.json` and `epoch_metrics.csv` retain every seed/ensemble/epoch metric. `predictions/`, `ensembles/` and `bootstrap/` retain unrounded float64 arrays; `csv/` contains final/best seed and ensemble predictions with recording IDs. Original float32 model predictions remain in the study. Recording manifests include original targets, subjects and beat coverage. All output files are bound by `manifest.json`.", "",
        f"Source study: `{study.relative_to(ROOT)}`. Study manifest SHA256: `{hash_file(study/'study_manifest.json')}`.", "",
        "Independent saved-checkpoint replay, metric/bootstrap verification and historical preservation evidence are recorded separately in the BS4 milestone delivery. This report performs no fitting or inference. There is no LightGBM blend, subject averaging, round correction, final refit or competition-test prediction. Accuracy cannot establish that attention learned a physiological mechanism.", ""]
    if resources["interruptions"]:
        lines += ["## Retained training interruptions", "",
            "| Fit | Attempt | Last committed epoch | Identified discarded successful updates | Error |",
            "|---|---:|---:|---:|---|"]
        for item in resources["interruptions"]:
            discarded = item["discarded_successful_updates"]
            lines.append(f"| {item['fit']} | {item['attempt']} | {item['last_committed_epoch']} | "
                         f"{'Unknown' if discarded is None else discarded} | {item.get('error', 'Unknown')} |")
        lines += ["", "Interrupted attempts and diagnostics remain evidence; they are not separate scientific fits or alternative model results. Recovery authorization and independent checks are recorded in the milestone incident records.", ""]
    (output / "README.md").write_text("\n".join(lines))


def render(study, output):
    study, output = Path(study).resolve(), Path(output).resolve()
    report_root = ROOT / "reports/track1/att_fusion/beat_sequence_v1"
    if not output.is_relative_to(report_root) or output == report_root or output.exists():
        raise ValueError("Use a fresh child of reports/track1/att_fusion/beat_sequence_v1")
    manifest, inputs, predictions, histories, fits = load_study(study)
    source_hash = hash_file(study / "study_manifest.json")
    summary, arrays = analysis.analyze(predictions, {part: inputs[f"{part}_targets"] for part in analysis.PARTITIONS},
                                       inputs["validation_subjects"].tolist())
    for variant in analysis.VARIANTS:
        for seed in analysis.SEEDS:
            if summary["variants"][variant]["per_seed"][str(seed)]["best_validation_epoch"] != fits[f"{variant}/seed{seed}"]["best_epoch"]:
                raise ValueError("Recomputed best epoch differs from saved checkpoint")
    coverage = analysis.coverage_metrics(arrays, {part: inputs[f"{part}_targets"] for part in analysis.PARTITIONS},
                                          {part: inputs[f"{part}_beat_counts"] for part in analysis.PARTITIONS})
    anchor, resources = _anchor(inputs), _resources(study, fits, histories)
    output.mkdir(parents=True, exist_ok=False)
    for name, value in arrays.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, value, allow_pickle=False)
    for name, value in (("metrics", summary), ("coverage_metrics", coverage), ("historical_reference", anchor), ("resources", resources)):
        atomic_json(output / f"{name}.json", value)
    _tables(summary, arrays, inputs, output)
    _curves(summary, histories, output)
    _comparisons(summary, anchor, output)
    _readme(study, summary, anchor, coverage, resources, output)
    if hash_file(study / "study_manifest.json") != source_hash:
        raise ValueError("Source study changed while reporting")
    receipt = {"schema_version": 1, "kind": "att_fusion_bs4_analysis_report", "status": "complete",
        "study": str(study), "study_manifest_sha256": source_hash,
        "source_hashes": {str(path.relative_to(ROOT)): hash_file(path) for path in (Path(__file__), Path(analysis.__file__))},
        "training_performed": False, "inference_performed": False,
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
    print(f"BS4 analysis and report written: {args.output}")
