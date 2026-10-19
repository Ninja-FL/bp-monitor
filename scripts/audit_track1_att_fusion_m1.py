#!/usr/bin/env python3
"""Read-only M1 input audit; creates evidence, never fits or implements a model.

Run in bp-monitor. Participant examples and identifiers stay in ignored local
results/reports; --aggregate writes only portable counts, checks and hashes.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from bp_monitor_hybrid.extraction import load_cache
from bp_monitor_hybrid.runtime import atomic_json, environment, hash_file, hash_json, load_upstream, read_json

ACCEPTED_SPLIT_SHA256 = "57a84f3927aee0e4c241b004d5d0c4a0204844b65714d0c1ee81b498560d267a"
ACCEPTED_PARENT_MANIFEST_SHA256 = "00a2305228d80694d6ed019be1c1f03059e5a66a19370db404178e66ae4f6675"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def packages():
    return {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}


def protected_inventory(cache):
    roots = [ROOT / "src/bp_monitor", ROOT / "src/bp_monitor_hybrid",
             ROOT / "reproducibility", ROOT / "runs",
             ROOT / "results", cache, ROOT / "configs"]
    paths = {p for root in roots if root.exists() for p in root.rglob("*")
             if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
             and (not p.is_relative_to(ROOT) or "att_fusion" not in p.relative_to(ROOT).parts)}
    paths.update(ROOT.glob("requirements*.lock.txt"))
    for name in ("README.md", "THIRD_PARTY_NOTICES.md", "scripts/run_track1_hybrid.py",
                 "requirements.bp-monitor.lock.txt", "requirements.bp-monitor.hybrid.lock.txt",
                 "docs/methods/hybrid_upstream_holdout_v1.md",
                 "docs/methods/hybrid_upstream_holdout_v1.results.json"):
        if (ROOT / name).is_file():
            paths.add(ROOT / name)
    return {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): hash_file(p)
            for p in sorted(paths)}


def verify_pinned_inputs(cache, split_path):
    require(hash_file(split_path) == ACCEPTED_SPLIT_SHA256, "Frozen split bytes differ from the accepted M1 split")
    require(hash_file(cache / "manifest.json") == ACCEPTED_PARENT_MANIFEST_SHA256,
            "Parent cache manifest differs from the accepted M1 parent")


def operational_checks(args):
    """Negative checks use new temporary paths and cannot replace audit evidence."""
    with tempfile.TemporaryDirectory(prefix="att_fusion_m1_operational_") as temp:
        root = Path(temp)
        split_copy = root / "split.json"
        split_copy.write_bytes(args.split.read_bytes())
        manifest_copy = root / "relocated_cache" / "manifest.json"
        manifest_copy.parent.mkdir()
        manifest_copy.write_bytes((args.cache / "manifest.json").read_bytes())
        verify_pinned_inputs(manifest_copy.parent, split_copy)
        relocated_inventory = protected_inventory(manifest_copy.parent)
        require(str(manifest_copy) in relocated_inventory, "Relocated cache omitted from preservation inventory")
        # A whitespace-only mutation keeps JSON and membership valid, but must
        # still be refused because the accepted source identity is byte-exact.
        split_copy.write_bytes(split_copy.read_bytes() + b"\n")
        bad = argparse.Namespace(**vars(args))
        bad.split, bad.output = split_copy, root / "should_not_exist_results"
        bad.report_dir, bad.aggregate = root / "should_not_exist_reports", root / "should_not_exist_aggregate.json"
        try:
            run(bad)
        except AssertionError as exc:
            require("accepted M1 split" in str(exc), "Modified split failed for an unrelated reason")
        else:
            raise AssertionError("Modified split unexpectedly accepted")
        require(not any(p.exists() for p in (bad.output, bad.report_dir, bad.aggregate)),
                "Modified split rejection wrote output")
    try:
        run(args)
    except ValueError as exc:
        require("Refusing to overwrite" in str(exc), "Existing output failed for an unrelated reason")
    else:
        raise AssertionError("Existing output unexpectedly accepted")
    return {"modified_split_rejected_before_output_creation": True,
            "identical_pinned_bytes_accepted_at_relocated_paths": True,
            "relocated_cache_included_in_preservation_inventory": True,
            "nonempty_output_overwrite_rejected": True}


def paired_trace(extract, signal_map):
    """Observe unchanged _stack outputs; independently reconstruct all R views."""
    original = extract._stack
    captured = []

    def observing_stack(signal, centres, pre, post, fs):
        result = original(signal, centres, pre, post, fs)
        if signal.shape[0] == 5 and fs == 500 and pre == 0.2:
            captured.append((signal.copy(), centres.copy(), result))
        return result

    extract._stack = observing_stack
    try:
        f, ppg, ecg, acc = extract.process_round(signal_map)
    finally:
        extract._stack = original
    trace = {"r_stack_calls": len(captured), "ecg_ok": int(f["ecg_ok"]),
             "ecg_guided": int(f["ecg_guided"])}
    if not f["ecg_ok"]:
        require(not captured and not np.any(ecg) and not np.any(acc), "Unusable R reference must zero both R-aligned inputs")
        trace["status"] = "unavailable; paired templates remain zero"
        return f, (ppg, ecg, acc), trace
    require(len(captured) == 1 and isinstance(captured[0][2], tuple), "Expected one nonempty five-channel R stack")
    signal, candidates, (beats, centres) = captured[0]
    expected_centres = candidates[(candidates >= 100) & (candidates + 500 <= signal.shape[-1])]
    require(np.array_equal(centres, expected_centres), "R boundary selection differs")
    expected_beats = np.stack([signal[:, c - 100:c + 500] for c in centres])
    require(np.array_equal(beats, expected_beats), "Channels do not share the exact R-centred crop")
    med = np.median(beats[:, 1], axis=0)
    keep = np.array([np.corrcoef(b, med)[0, 1] for b in beats[:, 1]]) > 0.7
    scale = np.array([1., 1000., 1000., 1000., 1000.])[:, None]

    def independent_average(selected_beats, selected_keep):
        selected = selected_beats[selected_keep] if selected_keep.sum() >= 3 else selected_beats
        return (selected.mean(axis=0).reshape(5, 120, 5).mean(axis=-1) * scale).astype(np.float32)

    expected = np.zeros_like(ecg)
    expected[0] = independent_average(beats, keep)
    quarters = []
    for q in range(4):
        in_quarter = (centres >= q * 7500) & (centres < (q + 1) * 7500)
        whole_fallback = int(in_quarter.sum()) < 3
        expected[q + 1] = expected[0] if whole_fallback else independent_average(beats[in_quarter], keep[in_quarter])
        quarters.append({"view": q + 1, "in_bounds_beats": int(in_quarter.sum()),
                         "quality_kept_beats": int(keep[in_quarter].sum()),
                         "whole_minute_fallback": whole_fallback,
                         "quality_fallback_to_all_quarter_beats": bool(not whole_fallback and keep[in_quarter].sum() < 3)})
    require(np.array_equal(ecg, expected), "Independent joint R-template reconstruction differs")
    trace.update({"in_bounds_beats": len(centres), "quality_kept_beats": int(keep.sum()),
                  "full_quality_fallback_to_all_beats": bool(keep.sum() < 3),
                  "quarters": quarters, "all_five_channels_shared_crops_keep_and_fallback": True,
                  "independent_reconstruction_max_abs_difference": 0.0})
    return f, (ppg, ecg, acc), trace


def synthetic_checks(upstream, example_segment, output):
    import torch
    e, f = upstream.extract, upstream.fusion
    centres = np.array([500, 1300, 2100, 2900, 3700])
    delays = [0, 50, 100, 150, 200]
    signal = np.zeros((5, 5000))
    for c in centres:
        for ch, delay in enumerate(delays):
            signal[ch, c + delay] = 1.0
    boundary_candidates = np.r_[0, centres, 4900]
    beats, kept = e._stack(signal, boundary_candidates, .2, 1., 500)
    require(np.array_equal(kept, centres), "Synthetic boundary rejection failed")
    template = e._resample(e._template(beats, np.array([True, False, True, False, True])))
    peak_samples = template.argmax(axis=-1)
    require(np.array_equal(peak_samples, [20, 30, 40, 50, 60]), "Shared R alignment lost known delay")
    normalized = template.copy()
    normalized[1:] = f._norm_wave(normalized[1:])
    normalized[:1] /= np.abs(normalized[:1]).max(axis=-1, keepdims=True) + 1e-6
    require(np.array_equal(normalized.argmax(axis=-1), peak_samples), "Amplitude normalization moved time positions")
    require(np.array_equal(e._template(beats, np.zeros(len(beats), bool)), beats.mean(axis=0)), "Too-few-quality-beats fallback failed")
    empty = e._stack(signal, np.array([0, 4999]), .2, 1., 500)
    require(not isinstance(empty, tuple) and empty.shape == (0, 5, 600), "Empty crop upstream sentinel changed")
    # Exercise the upstream five-view sampler itself with channel/view sentinels.
    n = 64
    combined = torch.arange(5).view(1, 5, 1, 1).expand(n, 5, 5, 120).float()
    combined = combined + torch.arange(5).view(1, 1, 5, 1).float() * 10
    torch.manual_seed(2718)
    selected = f.take({"ecg": combined}, torch.arange(n))["ecg"]
    require(torch.equal(selected[:, :1], selected[:, 1:2] - 10), "Combined selection did not preserve view")
    torch.manual_seed(2718)
    separate = f.take({"ecg": combined[:, :, :1], "paired_ppg": combined[:, :, 1:]}, torch.arange(n))
    mismatch = int((separate["ecg"][:, 0, 0] != separate["paired_ppg"][:, 0, 0] - 10).sum())
    require(mismatch > 0, "Negative control failed to expose independent-window sampling")
    z = np.zeros((2, 5, 5, 120), np.float32)
    require(np.array_equal(f._norm_wave(z), z), "Missing all-zero input normalization changed")
    # Missing acceleration is independent of R availability and must not erase ECG/PPG.
    signal_no_acc = dict(example_segment["signal_map"])
    for channel in e.ACC_CHANNELS:
        signal_no_acc[channel] = np.zeros_like(signal_no_acc[channel])
    _, _, original_pair, _ = e.process_round(example_segment["signal_map"])
    _, _, missing_acc_pair, missing_acc = e.process_round(signal_no_acc)
    require(np.array_equal(original_pair, missing_acc_pair) and not np.any(missing_acc), "Missing ACC altered paired ECG/PPG")
    # Exercise upstream failure preservation through process_subject, into a
    # temporary audit-owned directory; never alter an old cache or raw file.
    original_process, original_loader, original_cache = e.process_round, e.load_subject_segments, e.CACHE
    try:
        def fail(_):
            raise ValueError("M1 intentional synthetic extraction failure")
        e.process_round = fail
        e.load_subject_segments = lambda *args, **kwargs: [example_segment]
        with tempfile.TemporaryDirectory(prefix="failure_fixture_", dir=output) as temp:
            e.CACHE = Path(temp)
            path = e.process_subject(("0001.mat", "train", temp))
            with np.load(path, allow_pickle=False) as shard:
                row = json.loads(str(shard["rows"][0]))
                require(row["ID"] == example_segment["file_id"] and row["failed"] == 1,
                        "Extraction failure did not retain recording identity")
                require(row["sbp"] == example_segment["sbp"] and row["dbp"] == example_segment["dbp"],
                        "Extraction failure changed targets")
                require(all(not np.any(shard[key]) for key in ("ppg", "ecg", "acc")), "Failure fallback is not zero")
    finally:
        e.process_round, e.load_subject_segments, e.CACHE = original_process, original_loader, original_cache
    return {"known_delays_ms": [100, 200, 300, 400], "recovered_delays_ms": ((peak_samples[1:] - peak_samples[0]) * 10).tolist(),
            "normalization_preserves_positions": True, "shared_crop_boundary_rejection": True,
            "empty_crop_sentinel": True, "quality_fallback": True, "paired_view_sampler": True,
            "independent_view_negative_control_mismatched_rows_of_64": mismatch,
            "zero_input_normalization": True, "missing_acc_preserves_pair": True,
            "extraction_failure_retains_identity_targets_and_zero_templates": True}


def plot_examples(examples, report_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#333333", "#a33b32", "#cb5959", "#398851", "#3871ba"]
    time = np.arange(120) / 100 - .2
    fig, axes = plt.subplots(len(examples), 2, figsize=(12, 3.2 * len(examples)), squeeze=False, constrained_layout=True)
    for row, example in enumerate(examples):
        data = example["ecg"]
        for col, view in enumerate((0, example["display_quarter"])):
            ax = axes[row, col]
            for ch, name in enumerate(("ECG", "PPG IR", "PPG red", "PPG green", "PPG blue")):
                trace = data[view, ch].astype(float)
                trace = (trace - trace.mean()) / (trace.std() + 1e-6)
                ax.plot(time, trace + (4 - ch) * 4, color=colors[ch], linewidth=1, label=name)
            ax.axvline(0, color="black", linestyle="--", linewidth=.8)
            ax.set_title(f"{example['category']} | {example['ID']} | " + ("whole minute" if view == 0 else f"quarter {view}"))
            ax.set_yticks([16, 12, 8, 4, 0], ["ECG", "IR", "red", "green", "blue"])
            ax.set_xlabel("Seconds relative to the shared R reference")
            ax.grid(alpha=.15)
    fig.suptitle("Training examples: shared R-aligned ECG and PPG templates\nEach trace standardized for display only; vertical offsets separate channels", fontsize=13)
    png = report_dir / "paired_training_examples.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return png


def run(args):
    cache, data_root, split_path = args.cache.resolve(), args.data_root.resolve(), args.split.resolve()
    output, report_dir, aggregate = args.output.resolve(), args.report_dir.resolve(), args.aggregate.resolve()
    # Validate the already-agreed scientific identities before creating anything.
    # Paths can move; the exact accepted bytes cannot silently change.
    verify_pinned_inputs(cache, split_path)
    for path in (output, report_dir):
        if path.exists() and any(path.iterdir()):
            raise ValueError(f"Refusing to overwrite nonempty audit output: {path}")
    if aggregate.exists():
        raise ValueError(f"Refusing to overwrite aggregate: {aggregate}")
    output.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    before_packages = packages()
    before_files = protected_inventory(cache)
    atomic_json(output / "preservation_before.json", {"files": before_files, "packages": before_packages})
    operational = operational_checks(args)
    print("Verifying complete existing cache and raw-input identities...", flush=True)
    df, templates, manifest = load_cache(cache, data_root=data_root)
    frozen = read_json(split_path)
    train_ids, validation_ids = frozen["train_ids"], frozen["validation_ids"]
    require(len(set(train_ids)) == 2896 and len(set(validation_ids)) == 724, "Frozen recording counts differ")
    require(not set(train_ids) & set(validation_ids), "Recording overlap")
    train_subjects, validation_subjects = set(frozen["train_subjects"]), set(frozen["validation_subjects"])
    require(len(train_subjects) == 720 and len(validation_subjects) == 180 and not train_subjects & validation_subjects, "Subject overlap or wrong count")
    require(set(df.loc[df.split == "train", "ID"]) == set(train_ids) | set(validation_ids), "Labelled inventory mismatch")
    require(set(df.loc[df.ID.isin(train_ids), "pid"]) == train_subjects, "Training subject membership mismatch")
    require(set(df.loc[df.ID.isin(validation_ids), "pid"]) == validation_subjects, "Validation subject membership mismatch")
    require(len(df.loc[df.split == "test"]) == 401 and df.loc[df.split == "test", ["sbp", "dbp"]].isna().all().all(), "Test inventory/labels mismatch")
    indexed = df.set_index("ID", drop=False)
    train = indexed.loc[train_ids]
    train_rows = np.array([df.index[df.ID == rid][0] for rid in train_ids])
    usable = train.ecg_ok.fillna(0).to_numpy() == 1
    counts = {"recordings": len(train), "subjects": train.pid.nunique(),
              "direct_usable_r": int(((train.ecg_ok == 1) & (train.ecg_guided == 0)).sum()),
              "guided_usable_r": int(((train.ecg_ok == 1) & (train.ecg_guided == 1)).sum()),
              "unusable_r": int((train.ecg_ok == 0).sum()), "extraction_failures": int(train.failed.sum())}
    repeat_candidates = []
    for modality in ("ppg", "ecg", "acc"):
        t = templates[modality][train_rows]
        zero = (t == 0).all(axis=(1, 2, 3))
        repeat = (t[:, 1:] == t[:, :1]).all(axis=(2, 3)) & ~zero[:, None]
        counts[modality + "_all_zero_recordings"] = int(zero.sum())
        counts[modality + "_nonzero_quarters_identical_to_full"] = int(repeat.sum())
        if modality == "ecg":
            require(np.array_equal(zero, ~usable), "Paired zero-template status differs from ecg_ok")
            repeat_candidates = [train_ids[i] for i in np.flatnonzero(repeat.any(axis=1))]
        if modality == "acc":
            counts["acc_all_zero_despite_usable_r"] = int((zero & usable).sum())
    categories = [("direct", (train.ecg_ok == 1) & (train.ecg_guided == 0)),
                  ("guided", (train.ecg_ok == 1) & (train.ecg_guided == 1)),
                  ("unusable", train.ecg_ok == 0)]
    selected = [(name, sorted(train.loc[mask, "ID"])[0]) for name, mask in categories]
    selected += [("possible_quarter_fallback", rid) for rid in sorted(repeat_candidates)]
    acczero = (templates["acc"][train_rows] == 0).all(axis=(1, 2, 3))
    missing_acc_ids = sorted(train.loc[acczero & usable, "ID"])
    if missing_acc_ids:
        selected.append(("zero_acc_with_usable_r", missing_acc_ids[0]))
    upstream = load_upstream(data_root)
    # Exercise the real upstream preprocessing with population statistics fitted
    # on exactly the frozen development-training rows. The upstream y field is
    # discarded: M1 neither adopts its hard-coded target means nor fits a model.
    training_templates = {key: value[train_rows] for key, value in templates.items()}
    arrays, stats = upstream.fusion.make_arrays(train.reset_index(drop=True), training_templates)
    require(tuple(arrays["tab"].shape) == (2896, 309), "Neural tabular width changed")
    expected_pair = training_templates["ecg"].copy()
    expected_pair[:, :, 1:] = upstream.fusion._norm_wave(expected_pair[:, :, 1:])
    expected_pair[:, :, :1] /= np.abs(expected_pair[:, :, :1]).max(axis=-1, keepdims=True) + 1e-6
    require(np.array_equal(arrays["ecg"].numpy(), expected_pair), "Actual preprocessing differs from pair contract")
    require(np.array_equal(expected_pair.argmax(axis=-1), training_templates["ecg"].argmax(axis=-1)),
            "Actual normalization changed peak sample locations")
    require(np.array_equal(arrays["ecg"].numpy()[~usable], np.zeros_like(expected_pair[~usable])),
            "Actual preprocessing changed unavailable pairs")
    stats_serialized = {key: {"columns": value[0].index.tolist(), "mean": value[0].tolist(), "std": value[1].tolist()}
                        for key, value in stats.items()}
    atomic_json(output / "training_preprocessing_stats.json", stats_serialized)
    preprocessing = {"real_upstream_make_arrays": True, "fitted_rows": 2896, "fitted_subjects": 720,
                     "tabular_width": 309, "actual_ecg_ppg_normalization_exact": True,
                     "peak_sample_positions_preserved": True, "unavailable_pairs_stay_zero": True,
                     "fitted_stats_sha256": hash_file(output / "training_preprocessing_stats.json"),
                     "upstream_hard_coded_target_transform_used_for_training": False}
    del arrays, training_templates, expected_pair
    examples, records, raw_subjects = [], [], {}
    synthetic_example = None
    for category, rid in selected:
        print(f"Re-extracting training example: {category} {rid}", flush=True)
        sid = rid.split("_")[1]
        if sid not in raw_subjects:
            raw_subjects[sid] = upstream.loader.load_subject_segments(str(data_root / "train" / f"{sid}.mat"), channels=upstream.extract.CHANNELS, with_target=True)
        segment = next(s for s in raw_subjects[sid] if s["file_id"] == rid)
        require(segment["sbp"] == indexed.loc[rid, "sbp"] and segment["dbp"] == indexed.loc[rid, "dbp"], "Representative target alignment mismatch")
        if category == "direct":
            synthetic_example = segment
        features, arrays, trace = paired_trace(upstream.extract, segment["signal_map"])
        row_index = int(df.index[df.ID == rid][0])
        with np.load(cache / "parts" / f"train_{sid}.npz", allow_pickle=False) as shard:
            shard_rows = [json.loads(str(v)) for v in shard["rows"]]
            shard_index = next(i for i, row in enumerate(shard_rows) if row["ID"] == rid)
            for key, value in features.items():
                stored = shard_rows[shard_index][key]
                require((np.isnan(value) and np.isnan(stored)) or value == stored, f"Feature parity failed: {rid}/{key}")
            for modality, array in zip(("ppg", "ecg", "acc"), arrays):
                require(np.array_equal(array, shard[modality][shard_index]), f"Float32 shard parity failed: {rid}/{modality}")
                require(np.array_equal(array.astype(np.float16).astype(np.float32), templates[modality][row_index]), f"Float16 merge parity failed: {rid}/{modality}")
        full_fallbacks = [q["view"] for q in trace.get("quarters", []) if q["whole_minute_fallback"]]
        if category == "possible_quarter_fallback":
            require(full_fallbacks, "Identical quarter candidate was not an actual fallback")
            category = "confirmed_quarter_fallback"
        records.append({"category": category, "ID": rid, "source_sha256": hash_file(data_root / "train" / f"{sid}.mat"),
                        "features_exact": True, "float32_shards_exact": True, "float16_merged_exact": True, "trace": trace})
        if category in ("direct", "guided", "unusable") or (category == "confirmed_quarter_fallback" and not any(x["category"] == category for x in examples)):
            examples.append({"category": category, "ID": rid, "ecg": templates["ecg"][row_index], "display_quarter": full_fallbacks[0] if full_fallbacks else 1})
    synthetic = synthetic_checks(upstream, synthetic_example, output)
    fig = plot_examples(examples, report_dir)
    after_files, after_packages = protected_inventory(cache), packages()
    require(before_files == after_files, "Existing protected files changed during audit")
    require(before_packages == after_packages, "Installed package versions changed during audit")
    preservation = {"protected_file_count": len(before_files), "all_file_hashes_unchanged": True,
                    "file_manifest_sha256": hash_json(before_files), "installed_distribution_count": len(before_packages),
                    "all_installed_versions_unchanged": True, "package_snapshot_sha256": hash_json(before_packages)}
    provenance = {"audit_script_sha256": hash_file(Path(__file__)), "upstream_commit": "f6b0c58c47bd7a958dab013472b2908128d65020",
                  "cache_fingerprint": manifest["fingerprint"], "cache_manifest_sha256": hash_file(cache / "manifest.json"),
                  "split_sha256": hash_file(split_path), "upstream_source_manifest_sha256": hash_file(ROOT / "src/bp_monitor_hybrid/upstream/manifest.json"),
                  "environment": environment(), "partition_selection": "exact original frozen IDs, no new split"}
    portable = {"schema_version": 1, "status": "passed", "milestone": "M1", "created_utc": datetime.now(timezone.utc).isoformat(),
                "provenance": provenance, "partition_counts": {"train_subjects": 720, "train_recordings": 2896, "validation_subjects": 180, "validation_recordings": 724, "test_recordings": 401},
                "analysis_population": "development training only; validation/test used only for identity and integrity checks",
                "training_input_counts": counts, "representative_reextraction_count": len(records),
                "representative_categories": [r["category"] for r in records],
                "all_reextracted_features_and_templates_exact": True,
                "confirmed_joint_whole_minute_fallbacks": sum(q["whole_minute_fallback"] for r in records for q in r["trace"].get("quarters", [])),
                "synthetic_checks": synthetic, "preprocessing_checks": preprocessing,
                "operational_checks": operational, "preservation": preservation,
                "limitations": ["Cache parity and a shared software time reference do not independently establish hardware clock synchronization.",
                                "Guided R detection uses PPG and is not an independent ECG timing measurement.",
                                "Whole-minute fallback counts are confirmed for all nonzero identical-quarter candidates; equality alone is not treated as proof.",
                                "A zero acceleration template is an observed zero signal; upstream provides no dedicated missing-accelerometer flag.",
                                "Templates average beats; these checks do not demonstrate predictive benefit or recover beat-to-beat temporal variation."],
                "training_or_selection_performed": False}
    atomic_json(output / "audit.json", {**portable, "representatives": records})
    atomic_json(output / "provenance.json", provenance)
    atomic_json(output / "preservation_after.json", preservation)
    atomic_json(aggregate, portable)
    (report_dir / "README.md").write_text("# M1 paired-input audit\n\nStatus: passed. No model was implemented, fitted or selected.\n\n"
        "The training-only examples below verify the cached shared R reference, including direct and PPG-guided detection, unavailable R inputs, and joint whole-minute fallback. "
        "Displayed traces are standardized for visibility, not an alternative model preprocessing. Participant identifiers and waveforms remain in this ignored local directory.\n\n"
        f"![Paired training examples]({fig.name})\n\n"
        f"Detailed machine-readable evidence: `{output / 'audit.json'}`.\n\n"
        "The public aggregate contains no participant IDs, BP targets or waveforms. Hardware clock synchronization is not independently established by this audit.\n")
    atomic_json(output / "complete.json", {"status": "complete", "audit_sha256": hash_file(output / "audit.json"),
                "aggregate_sha256": hash_file(aggregate), "figure_sha256": hash_file(fig),
                "provenance_sha256": hash_file(output / "provenance.json")})
    print(json.dumps({"status": "passed", "counts": counts, "reextractions": len(records), "preservation": preservation}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/bhi-2026-data-challenge-competition-track1")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/processed/track1/hybrid_upstream/f746ab28e8401e7d538bb82906e7c9b96823f74d1fba91f52c5233b0379d5d72")
    parser.add_argument("--split", type=Path, default=ROOT / "reproducibility/track1/subject_holdout_80_20_seed42.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/track1/att_fusion/temporal_patch_v1/m1_20261012_accepted")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports/track1/att_fusion/temporal_patch_v1/m1_20261012_accepted")
    parser.add_argument("--aggregate", type=Path, default=ROOT / "docs/methods/att_fusion/m1_input_audit_accepted.json")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
