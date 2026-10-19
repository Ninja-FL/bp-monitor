#!/usr/bin/env python3
"""BS1 training-only individual-beat audit; not a production beat cache.

Observes unchanged upstream extraction before heartbeat averaging. Raw participant
signals and identifiers remain in ignored local outputs; the portable aggregate
contains counts, numerical summaries and identities only. No model is fitted.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/bp_monitor_bs1_matplotlib")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from bp_monitor_hybrid.extraction import _check_input, _validate_rows
from bp_monitor_hybrid.runtime import atomic_json, environment, hash_file, hash_json, load_upstream, read_json

SPLIT_SHA = "57a84f3927aee0e4c241b004d5d0c4a0204844b65714d0c1ee81b498560d267a"
PARENT_SHA = "00a2305228d80694d6ed019be1c1f03059e5a66a19370db404178e66ae4f6675"
CHANNELS = ["ECG", "IR", "red", "green", "blue"]
KS = (8, 16, 32, 64)
FEATURE_RTOL, FEATURE_ATOL = 1e-10, 1e-12
_WORKER = None


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def feature_parity(features, stored, recording_id):
    """Record bounded scalar arithmetic differences; never weaken identities."""
    differences = []
    for key, value in features.items():
        reference = stored[key]
        if (np.isnan(value) and np.isnan(reference)) or value == reference:
            continue
        require(np.isfinite(value) and np.isfinite(reference)
                and np.isclose(value, reference, rtol=FEATURE_RTOL, atol=FEATURE_ATOL),
                f"Parent feature parity failed: {recording_id}/{key}; actual={value!r}; stored={reference!r}; difference={value-reference!r}")
        absolute = float(abs(value-reference))
        differences.append({"feature": key, "actual": float(value), "stored": float(reference),
                            "absolute_difference": absolute,
                            "relative_difference": absolute / max(abs(float(reference)), 1e-300)})
    return differences


def distribution(values):
    x = np.asarray(values, dtype=float).ravel()
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    return {"n": len(x), "min": float(x.min()), "p05": float(np.percentile(x, 5)),
            "p25": float(np.percentile(x, 25)), "median": float(np.median(x)),
            "p75": float(np.percentile(x, 75)), "p95": float(np.percentile(x, 95)), "max": float(x.max())}


def common_normalize(beats):
    """Audit proposed protocol: ECG max-abs; PPG common recording mean/SD."""
    if not len(beats):
        return beats.copy(), np.zeros((1, 5, 1)), np.ones((1, 5, 1))
    mean = beats.mean(axis=(0, 2), keepdims=True)
    scale = beats.std(axis=(0, 2), keepdims=True)
    mean[:, 0] = 0.
    scale[:, 0] = np.abs(beats[:, 0]).max()
    return (beats - mean) / (scale + 1e-6), mean, scale


def observe(extract, signal_map):
    """Temporary instrumentation; finally restores the exact original function."""
    original = extract._stack
    captured = []

    def observer(signal, centres, pre, post, fs):
        result = original(signal, centres, pre, post, fs)
        if signal.shape[0] == 5 and fs == 500 and pre == .2 and post == 1.:
            captured.append((signal, centres.copy(), result))
        return result

    extract._stack = observer
    try:
        output = extract.process_round(signal_map)
    finally:
        extract._stack = original
    feature, ppg, ecg, acc = output
    if not feature["ecg_ok"]:
        require(not captured and not ecg.any(), "Unavailable R input unexpectedly has joint beats")
        return output, {"beats": np.zeros((0, 5, 120)), "centres": np.array([], dtype=int),
                        "candidate_centres": np.array([], dtype=int), "correlation": np.array([]),
                        "keep": np.array([], dtype=bool), "reference": "unavailable"}
    require(len(captured) == 1, "Expected exactly one joint R stack")
    signal, candidates, result = captured[0]
    if not isinstance(result, tuple):
        return output, {"beats": np.zeros((0, 5, 120)), "centres": np.array([], dtype=int),
                        "candidate_centres": candidates, "correlation": np.array([]),
                        "keep": np.array([], dtype=bool), "reference": "guided" if feature["ecg_guided"] else "direct"}
    beats, centres = result
    expected = candidates[(candidates >= 100) & (candidates + 500 <= signal.shape[-1])]
    require(np.array_equal(centres, expected), "R boundary selection changed")
    require(np.array_equal(beats, np.stack([signal[:, c-100:c+500] for c in centres])), "Unpaired ECG/PPG crop")
    median = np.median(beats[:, 1], axis=0)
    correlation = np.asarray([np.corrcoef(b, median)[0, 1] for b in beats[:, 1]])
    keep = correlation > .7
    scale = np.asarray([1., 1000., 1000., 1000., 1000.])[None, :, None]
    resampled = extract._resample(beats) * scale
    # Reconstruct untouched upstream averaging, including its too-few fallback.
    reconstructed = np.zeros_like(ecg)
    for view in range(5):
        indices = np.ones(len(centres), dtype=bool) if view == 0 else ((centres >= (view-1)*7500) & (centres < view*7500))
        if view and indices.sum() < 3:
            reconstructed[view] = reconstructed[0]
        else:
            reconstructed[view] = extract._resample(extract._template(beats[indices], keep[indices])) * scale[0]
    require(np.array_equal(reconstructed, ecg), "Pre-average observation changed upstream templates")
    effective = keep if keep.sum() >= 3 else np.ones(len(keep), dtype=bool)
    quantized_mean_difference = float(np.max(np.abs(resampled[effective].astype(np.float16).astype(np.float32).mean(axis=0)
                                                   - ecg[0].astype(np.float16).astype(np.float32))))
    return output, {"beats": resampled, "centres": centres, "candidate_centres": candidates,
                    "correlation": correlation, "keep": keep,
                    "mean_quantized_beats_vs_quantized_template_max_abs": quantized_mean_difference,
                    "reference": "guided" if feature["ecg_guided"] else "direct"}


def describe(trace):
    centres, keep, beats = trace["centres"], trace["keep"], trace["beats"]
    retained = centres[keep]
    good_beats = beats[keep]
    finite = np.isfinite(beats).all(axis=(1, 2)) if len(beats) else np.array([], dtype=bool)
    require(finite.all(), "Nonfinite individual beat must be explicitly handled before protocol freeze")
    amplitude = np.ptp(good_beats, axis=-1)
    amp_cv = amplitude.std(axis=0) / (amplitude.mean(axis=0) + 1e-12) if len(amplitude) else np.full(5, np.nan)
    normalized, mean, scale = common_normalize(good_beats)
    norm_amp = np.ptp(normalized, axis=-1)
    ratio_error = float(np.max(np.abs(norm_amp * (scale[0, :, 0]+1e-6) - amplitude))) if len(amplitude) else 0.
    normalized_cv = norm_amp.std(axis=0) / (norm_amp.mean(axis=0) + 1e-12) if len(amplitude) else np.full(5, np.nan)
    independent = good_beats / np.maximum(amplitude[..., None], 1e-6) if len(amplitude) else good_beats
    ind_amp = np.ptp(independent, axis=-1)
    ind_cv = ind_amp.std(axis=0) / (ind_amp.mean(axis=0) + 1e-12) if len(amplitude) else np.full(5, np.nan)
    views = []
    for view in range(5):
        selected = np.ones(len(centres), bool) if view == 0 else ((centres >= (view-1)*7500) & (centres < view*7500))
        r = centres[selected & keep]
        views.append({"view": view, "in_bounds": int(selected.sum()), "quality_retained": len(r),
                      "time_span_seconds": float((r[-1] - r[0]) / 500) if len(r) > 1 else 0.,
                      "max_gap_seconds": float(np.diff(r).max() / 500) if len(r) > 1 else None,
                      "upstream_whole_minute_fallback": bool(view and selected.sum() < 3),
                      "upstream_quality_fallback": bool(selected.sum() and (selected & keep).sum() < 3)})
    if len(good_beats):
        cast = good_beats.astype(np.float16).astype(np.float32)
        require(np.isfinite(cast).all(), "Float16 storage overflows")
        roundtrip = np.abs(cast - good_beats)
        quant_error = float(roundtrip.max())
        normalized_quant_error = float(np.max(roundtrip / (scale+1e-6)))
    else:
        quant_error = normalized_quant_error = 0.
    effective_mask = keep if keep.sum() >= 3 else np.ones(len(keep), dtype=bool)
    effective_centres, effective_beats = centres[effective_mask], beats[effective_mask]
    quantized_all = beats.astype(np.float16).astype(np.float32)
    require(np.isfinite(quantized_all).all(), "Float16 storage overflows any inbounds beat, including fallback")
    # Exactly the proposed numerical path: cache float16, load float32, compute
    # recording-level moments in float64 before returning model float32 arrays.
    effective_norm, _, effective_scale = common_normalize(quantized_all[effective_mask].astype(np.float64))
    sampled = {}
    for k in KS:
        n = len(effective_centres)
        left = np.arange(k)*n//k
        right = (np.arange(k)+1)*n//k
        indices = (left+right-1)//2 if n > k else np.arange(n)
        chosen = effective_centres[indices]
        sampled[str(k)] = {"valid": len(chosen), "padding": k-len(chosen),
                           "span_seconds": float((chosen[-1]-chosen[0])/500) if len(chosen)>1 else 0.,
                           "max_gap_seconds": float(np.diff(chosen).max()/500) if len(chosen)>1 else None}
    return {"reference": trace["reference"], "candidates": len(trace["candidate_centres"]),
            "in_bounds": len(centres), "boundary_rejected": len(trace["candidate_centres"]) - len(centres),
            "quality_retained": int(keep.sum()), "quality_rejected": int((~keep).sum()),
            "nonfinite_correlations": int((~np.isfinite(trace["correlation"])).sum()),
            "duplicate_candidate_centres": len(trace["candidate_centres"])-len(np.unique(trace["candidate_centres"])),
            "decreasing_candidate_steps": int((np.diff(trace["candidate_centres"]) < 0).sum()),
            "duplicate_in_bounds_centres": len(centres)-len(np.unique(centres)),
            "decreasing_in_bounds_steps": int((np.diff(centres) < 0).sum()),
            "effective_upstream_pool_count": len(effective_centres),
            "effective_pool_uses_all_beat_fallback": bool(len(centres) and keep.sum()<3),
            "effective_pool_original_indices": np.flatnonzero(effective_mask).tolist(),
            "effective_pool_common_scale": effective_scale.reshape(-1).tolist(),
            "effective_pool_normalized_max_abs": float(np.abs(effective_norm).max()) if len(effective_norm) else 0.,
            "effective_pool_near_zero_scale_channels": int((effective_scale < 1e-6).sum()) if len(effective_norm) else 0,
            "effective_pool_k_sampling": sampled,
            "mean_quantized_beats_vs_quantized_template_max_abs": trace.get("mean_quantized_beats_vs_quantized_template_max_abs", 0.),
            "original_r_samples": centres.tolist(), "retained_original_indices": np.flatnonzero(keep).tolist(),
            "retained_r_samples": retained.tolist(), "views": views,
            "adjacent_retained_gaps_seconds": (np.diff(retained)/500).tolist(),
            "all_candidate_gaps_seconds": (np.diff(trace["candidate_centres"])/500).tolist(),
            "amplitude_cv": amp_cv.tolist(), "common_normalized_amplitude_cv": normalized_cv.tolist(),
            "independent_peak_normalized_amplitude_cv": ind_cv.tolist(),
            "common_channel_std": scale.reshape(-1).tolist(),
            "common_normalization_max_amplitude_reconstruction_error": ratio_error,
            "float16_max_absolute_error": quant_error,
            "float16_max_error_in_common_std_units": normalized_quant_error,
            "all_beats_finite": bool(finite.all())}


def init_worker(data_root):
    global _WORKER
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    _WORKER = load_upstream(data_root)


def audit_subject(job):
    entry, data_root, cache, shard_expected, fingerprint, parts = job
    start = time.monotonic()
    data_root, cache, parts = Path(data_root), Path(cache), Path(parts)
    source = _check_input(entry, data_root)
    parent_path = cache / "parts" / f"train_{entry['subject_id']}.npz"
    require(hash_file(parent_path) == shard_expected["sha256"], "Parent extraction shard hash mismatch")
    upstream = _WORKER or load_upstream(data_root)
    segments = upstream.loader.load_subject_segments(str(source), channels=upstream.extract.CHANNELS, with_target=True)
    require([s["file_id"] for s in segments] == entry["record_ids"], "Official recording IDs/order changed")
    summaries = []
    with np.load(parent_path, allow_pickle=False) as parent:
        rows = [json.loads(str(r)) for r in parent["rows"]]
        _validate_rows(rows, entry, data_root, check_targets=True)
        for i, segment in enumerate(segments):
            require([segment["sbp"], segment["dbp"]] == [rows[i]["sbp"], rows[i]["dbp"]], "Official target alignment mismatch")
            try:
                output, trace = observe(upstream.extract, segment["signal_map"])
            except (ValueError, IndexError, FloatingPointError) as exc:
                require(rows[i].get("failed") == 1, f"New extraction failure versus parent: {type(exc).__name__}")
                summaries.append({"ID": segment["file_id"], "status": "extraction_failure", "exception_type": type(exc).__name__})
                continue
            features, *arrays = output
            differences = feature_parity(features, rows[i], segment["file_id"])
            for name, array in zip(("ppg", "ecg", "acc"), arrays):
                require(np.array_equal(array, parent[name][i]), f"Parent {name} template parity failed")
            summaries.append({"ID": segment["file_id"], "status": "ok", **describe(trace),
                              "acc_all_zero": not bool(arrays[2].any()), "all_parent_templates_exact": True,
                              "all_parent_features_exact": not differences,
                              "all_parent_features_within_declared_tolerance": True,
                              "nonexact_scalar_features": differences})
    result = {"subject_id": entry["subject_id"], "input_sha256": entry["sha256"],
              "record_ids": entry["record_ids"], "records": summaries, "seconds": time.monotonic()-start}
    path = parts / f"train_{entry['subject_id']}.json"
    require(not path.exists() and not path.with_suffix(".sha256.json").exists(), "Refusing to overwrite audit shard")
    atomic_json(path, result)
    atomic_json(path.with_suffix(".sha256.json"), {"fingerprint": fingerprint, "input_sha256": entry["sha256"],
                "record_ids": entry["record_ids"], "sha256": hash_file(path)})
    return result


def resume_shard(parts, entry, fingerprint):
    path = parts / f"train_{entry['subject_id']}.json"
    marker = path.with_suffix(".sha256.json")
    if not path.exists() and not marker.exists():
        return None
    require(path.is_file() and marker.is_file(), "Incomplete audit shard: remove only its uncommitted audit files to restart")
    expected = {"fingerprint": fingerprint, "input_sha256": entry["sha256"],
                "record_ids": entry["record_ids"], "sha256": hash_file(path)}
    require(read_json(marker) == expected, "Corrupt/incompatible audit resume shard")
    result = read_json(path)
    require(result["subject_id"] == entry["subject_id"] and result["input_sha256"] == entry["sha256"]
            and result["record_ids"] == entry["record_ids"]
            and [r["ID"] for r in result["records"]] == entry["record_ids"], "Audit shard recording identity mismatch")
    return result


def synthetic_checks(upstream):
    e = upstream.extract
    centres = np.array([500, 1000, 2000, 3500])
    signal = np.zeros((5, 4500))
    for i, centre in enumerate(centres):
        for ch, delay in enumerate((0, 50, 100, 150, 200)):
            signal[ch, centre + delay] = (i+1)*(ch+1)
    beats, actual = e._stack(signal, np.r_[0, centres, 4499], .2, 1., 500)
    require(np.array_equal(actual, centres), "Known boundary crop selection failed")
    small = e._resample(beats)
    # Crops may overlap neighboring beats; use first three channels' own expected
    # landmark values at the known local sample, not an overlapping max peak.
    for i in range(len(centres)):
        for ch in range(5):
            require(small[i, ch, 20+ch*10] == (i+1)*(ch+1)/5, "Known joint delay moved")
    retained = np.array([True, False, True, True])
    t = actual[retained] / 500
    require(np.array_equal(t, [1., 4., 7.]), "Removed beat changed original timestamp")
    require(np.array_equal(np.diff(t), [3., 3.]), "Retained gaps were replaced by beat indices")
    isolated = np.zeros((3, 5, 120))
    isolated[:, :, 20] = np.array([1., 2., 4.])[:, None]
    norm, _, scale = common_normalize(isolated)
    require(np.allclose(np.ptp(norm, axis=-1)[1] / np.ptp(norm, axis=-1)[0], 2.), "Common normalization removed amplitude ratio")
    require(np.allclose(np.ptp(norm, axis=-1)[2] / np.ptp(norm, axis=-1)[0], 4.), "Common normalization removed amplitude ratio")
    padded = np.full((8, 5, 120), 1e6)
    mask = np.arange(8) < 3
    padded[mask] = isolated
    valid, valid_mean, valid_scale = common_normalize(padded[mask])
    require(np.array_equal(valid, norm), "Padding contaminated normalization")
    tokens = np.arange(24, dtype=float).reshape(8, 3)
    masked_pool = tokens[mask].mean(axis=0)
    tokens[~mask] = -1e9
    require(np.array_equal(masked_pool, tokens[mask].mean(axis=0)), "Padding contaminated pooling")
    require(np.array_equal(small.astype(np.float16).astype(np.float32).argmax(-1), small.argmax(-1)), "Quantization moved synthetic peaks")
    return {"shared_crop_boundary_rejection": True, "known_channel_delays_ms": [0, 100, 200, 300, 400],
            "known_delays_preserved": True, "removed_beat_retains_original_seconds_and_gaps": True,
            "common_normalization_retains_amplitude_ratios": [1, 2, 4],
            "padding_excluded_from_normalization_and_pooling": True,
            "float16_synthetic_peak_positions_preserved": True,
            "scope": "Input arithmetic only; BS2/BS3 must test production adapter and attention key masks."}


def summarize(results):
    rows = [r for subject in results for r in subject["records"]]
    good = [r for r in rows if r["status"] == "ok"]
    counts = {"subjects": len(results), "recordings": len(rows), "extraction_failures": len(rows)-len(good),
              **{name+"_r_recordings": sum(r["reference"] == name for r in good) for name in ("direct", "guided", "unavailable")},
              "in_bounds_beats": sum(r["in_bounds"] for r in good),
              "quality_retained_beats": sum(r["quality_retained"] for r in good),
              "quality_rejected_beats": sum(r["quality_rejected"] for r in good),
              "boundary_rejected_beats": sum(r["boundary_rejected"] for r in good),
              "usable_r_but_zero_retained_beats": sum(r["reference"] != "unavailable" and not r["quality_retained"] for r in good),
              "nonfinite_correlations": sum(r["nonfinite_correlations"] for r in good),
              "duplicate_candidate_centres": sum(r["duplicate_candidate_centres"] for r in good),
              "decreasing_candidate_steps": sum(r["decreasing_candidate_steps"] for r in good),
              "duplicate_in_bounds_centres": sum(r["duplicate_in_bounds_centres"] for r in good),
              "decreasing_in_bounds_steps": sum(r["decreasing_in_bounds_steps"] for r in good),
              "effective_upstream_pool_beats": sum(r["effective_upstream_pool_count"] for r in good),
              "effective_upstream_all_beat_fallback_recordings": sum(r["effective_pool_uses_all_beat_fallback"] for r in good),
              "effective_pool_near_zero_scale_channels": sum(r["effective_pool_near_zero_scale_channels"] for r in good),
              "zero_acc_with_usable_r": sum(r["acc_all_zero"] and r["reference"] != "unavailable" for r in good)}
    views = {}
    for label, indices in (("whole_minute", [0]), ("all_quarters", [1, 2, 3, 4])):
        v = [r["views"][i] for r in good for i in indices]
        views[label] = {"views": len(v), "in_bounds_count": distribution([x["in_bounds"] for x in v]),
                       "retained_count": distribution([x["quality_retained"] for x in v]),
                       "retained_span_seconds": distribution([x["time_span_seconds"] for x in v if x["quality_retained"]]),
                       "zero_retained_views": sum(not x["quality_retained"] for x in v),
                       "upstream_whole_minute_fallback_views": sum(x["upstream_whole_minute_fallback"] for x in v),
                       "upstream_quality_fallback_views": sum(x["upstream_quality_fallback"] for x in v),
                       "coverage_at_least_K": {str(k): {"views": sum(x["quality_retained"] >= k for x in v),
                             "fraction_all_views": sum(x["quality_retained"] >= k for x in v)/len(v)} for k in KS}}
    amplitude = {name: {"raw_amplitude_cv": distribution([r["amplitude_cv"][i] for r in good if r["quality_retained"]]),
                        "common_normalized_cv": distribution([r["common_normalized_amplitude_cv"][i] for r in good if r["quality_retained"]]),
                        "per_beat_peak_normalized_cv": distribution([r["independent_peak_normalized_amplitude_cv"][i] for r in good if r["quality_retained"]]),
                        "common_channel_std": distribution([r["common_channel_std"][i] for r in good if r["quality_retained"]])}
                 for i, name in enumerate(CHANNELS)}
    group = {ref: {"recordings": sum(r["reference"] == ref for r in good),
                  "retained_count": distribution([r["quality_retained"] for r in good if r["reference"] == ref]),
                  "retained_gap_seconds": distribution([g for r in good if r["reference"] == ref for g in r["adjacent_retained_gaps_seconds"]])}
             for ref in ("direct", "guided", "unavailable")}
    feature_differences = [d for r in good for d in r["nonexact_scalar_features"]]
    return {"counts": counts, "views": views, "reference_groups": group,
            "effective_upstream_whole_minute_pool": {
                "count": distribution([r["effective_upstream_pool_count"] for r in good]),
                "normalized_max_abs_per_recording": distribution([r["effective_pool_normalized_max_abs"] for r in good if r["effective_upstream_pool_count"]]),
                "channel_scale": {name: distribution([r["effective_pool_common_scale"][i] for r in good if r["effective_upstream_pool_count"]]) for i,name in enumerate(CHANNELS)},
                "deterministic_integer_bin_midpoint_sampling": {str(k): {
                    "recordings_at_least_K": sum(r["effective_upstream_pool_count"] >= k for r in good),
                    "recordings_with_padding": sum(r["effective_upstream_pool_count"] < k for r in good),
                    "available_recordings_with_padding": sum(0 < r["effective_upstream_pool_count"] < k for r in good),
                    "valid_selected_count": distribution([r["effective_pool_k_sampling"][str(k)]["valid"] for r in good]),
                    "span_seconds_when_available": distribution([r["effective_pool_k_sampling"][str(k)]["span_seconds"] for r in good if r["effective_upstream_pool_count"]]),
                    "max_gap_seconds_when_available": distribution([r["effective_pool_k_sampling"][str(k)]["max_gap_seconds"] for r in good if r["effective_pool_k_sampling"][str(k)]["max_gap_seconds"] is not None])} for k in KS}},
            "retained_gap_seconds": distribution([g for r in good for g in r["adjacent_retained_gaps_seconds"]]),
            "candidate_gap_seconds": distribution([g for r in good for g in r["all_candidate_gaps_seconds"]]),
            "amplitude": amplitude,
            "normalization_amplitude_reconstruction_max_error": max(r["common_normalization_max_amplitude_reconstruction_error"] for r in good),
            "float16_max_absolute_error": max(r["float16_max_absolute_error"] for r in good),
            "float16_max_error_in_common_std_units": max(r["float16_max_error_in_common_std_units"] for r in good),
            "mean_quantized_beats_vs_quantized_template_max_abs": max(r["mean_quantized_beats_vs_quantized_template_max_abs"] for r in good),
            "all_parent_templates_exact": all(r["all_parent_templates_exact"] for r in good),
            "all_parent_scalar_features_exact": all(r["all_parent_features_exact"] for r in good),
            "all_parent_scalar_features_within_declared_tolerance": all(r["all_parent_features_within_declared_tolerance"] for r in good),
            "scalar_feature_parity": {"relative_tolerance": FEATURE_RTOL, "absolute_tolerance": FEATURE_ATOL,
                 "nonexact_values": len(feature_differences), "recordings_with_nonexact_values": sum(bool(r["nonexact_scalar_features"]) for r in good),
                 "nonexact_keys": sorted({d["feature"] for d in feature_differences}),
                 "max_absolute_difference": max((d["absolute_difference"] for d in feature_differences), default=0.),
                 "max_relative_difference": max((d["relative_difference"] for d in feature_differences), default=0.),
                 "all_nonexact_values_recorded_in_local_shards": True,
                 "scope": "Scalar feature comparison only; source/raw identity, targets and all waveform templates require exact equality."},
            "strict_quality_retained_float16_payload_MiB": counts["quality_retained_beats"]*5*120*2/2**20,
            "all_in_bounds_float16_payload_MiB": counts["in_bounds_beats"]*5*120*2/2**20,
            "effective_upstream_pool_float16_payload_MiB": counts["effective_upstream_pool_beats"]*5*120*2/2**20,
            "worker_subject_seconds": distribution([r["seconds"] for r in results])}


def examples_and_checks(upstream, rows, data_root, report_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    successful = [r for r in rows if r["status"] == "ok"]
    choices = [(label, next(r for r in successful if r["reference"] == label)) for label in ("direct", "guided", "unavailable")]
    quality = min((r for r in successful if r["in_bounds"]), key=lambda r: (r["quality_retained"]/r["in_bounds"], r["ID"]))
    choices.append(("lowest retained fraction", quality))
    fig, axes = plt.subplots(4, 2, figsize=(13, 12), constrained_layout=True)
    selected = []
    fixture = None
    for index, (category, row) in enumerate(choices):
        sid = row["ID"].split("_")[1]
        segment = next(s for s in upstream.loader.load_subject_segments(str(data_root/"train"/f"{sid}.mat"), channels=upstream.extract.CHANNELS, with_target=True) if s["file_id"] == row["ID"])
        output, trace = observe(upstream.extract, segment["signal_map"])
        if category == "direct":
            fixture = segment
        selected.append({"category": category, "ID": row["ID"], "reference": trace["reference"],
                         "in_bounds": row["in_bounds"], "retained": row["quality_retained"]})
        left, right = axes[index]
        left.set_title(f"{category}: {row['ID']} ({row['quality_retained']}/{row['in_bounds']} retained)")
        if len(trace["beats"]):
            beat_indices = np.flatnonzero(trace["keep"])
            if not len(beat_indices):
                beat_indices = np.arange(min(8, len(trace["beats"])))
            for b in beat_indices[np.linspace(0, len(beat_indices)-1, min(8, len(beat_indices))).astype(int)]:
                # One display scale per channel over the entire recording,
                # retaining relative beat amplitude. Both traces use one crop.
                pair = trace["beats"][:, :2]
                display_mean = pair.mean(axis=(0, 2))
                display_sd = pair.std(axis=(0, 2)) + 1e-6
                for ch, color, offset in ((0, "#2454a4", 3.), (1, "#b33d35", -3.)):
                    left.plot(np.arange(120)/100-.196,
                              (trace["beats"][b, ch]-display_mean[ch])/display_sd[ch]+offset,
                              color=color, alpha=.45, linewidth=.8)
            left.text(.02, .95, "ECG (blue, +3) / IR PPG (red, −3)", transform=left.transAxes, va="top", fontsize=8)
            centre_t = trace["centres"]/500
            amp = np.ptp(trace["beats"][:, 1], axis=-1)
            right.scatter(centre_t[trace["keep"]], amp[trace["keep"]], label="retained", s=10)
            right.scatter(centre_t[~trace["keep"]], amp[~trace["keep"]], label="rejected", marker="x", s=14)
            right.legend(fontsize=8)
        else:
            raw = segment["signal_map"]["ECG"]
            left.plot(np.arange(min(len(raw), 5000))/500, raw[:5000], linewidth=.5)
            left.text(.03, .94, "No usable R reference; raw ECG shown", transform=left.transAxes, va="top")
            right.text(.1, .5, "No beat tokens: use explicit missing state", transform=right.transAxes)
        left.axvline(0, color="grey", linestyle="--", linewidth=.7)
        left.set_xlabel("5-sample bin center relative to R (raw seconds if unavailable)")
        left.set_ylabel("Display-only channel scale + offset; raw ECG if unavailable")
        right.set_xlabel("Original R timestamp from recording start (seconds)")
        right.set_ylabel("IR beat peak-to-peak amplitude")
        for ax in (left, right):
            ax.grid(alpha=.15)
    fig.suptitle("Training-only individual beats before averaging; physical timestamps and amplitudes retained")
    plot = report_dir/"individual_beat_examples.png"
    fig.savefig(plot, dpi=140)
    plt.close(fig)
    # Missing ACC must not affect the observed ECG/PPG stack.
    _, base = observe(upstream.extract, fixture["signal_map"])
    no_acc = dict(fixture["signal_map"])
    for channel in upstream.extract.ACC_CHANNELS:
        no_acc[channel] = np.zeros_like(no_acc[channel])
    output, absent_acc = observe(upstream.extract, no_acc)
    require(np.array_equal(base["beats"], absent_acc["beats"]) and np.array_equal(base["centres"], absent_acc["centres"]), "Missing ACC altered joint beats")
    require(not output[3].any(), "Missing ACC fixture not all zero")
    # Error propagation restores instrumentation; recording retention is owned by
    # the audit subject wrapper and future BS2 adapter, never fabricate beats.
    original_process, original_stack = upstream.extract.process_round, upstream.extract._stack
    try:
        def failed(_):
            raise ValueError("synthetic failure")
        upstream.extract.process_round = failed
        try:
            observe(upstream.extract, fixture["signal_map"])
        except ValueError:
            pass
        else:
            raise AssertionError("Synthetic extraction failure swallowed")
        require(upstream.extract._stack is original_stack, "Failure did not restore instrumentation")
    finally:
        upstream.extract.process_round = original_process
    return selected, plot, {"missing_acc_preserves_beats_and_timestamps": True,
                            "synthetic_extraction_failure_restores_upstream_function": True}


def verify_inputs(args):
    require(hash_file(args.split) == SPLIT_SHA, "Frozen split bytes changed")
    require(hash_file(args.cache/"manifest.json") == PARENT_SHA, "Pinned parent manifest bytes changed")
    parent, split = read_json(args.cache/"manifest.json"), read_json(args.split)
    train_subjects = set(split["train_subjects"])
    require(len(train_subjects) == 720 and len(set(split["train_ids"])) == 2896, "Frozen training counts changed")
    require(not train_subjects & set(split["validation_subjects"]), "Subject partition overlap")
    require(not set(split["train_ids"]) & set(split["validation_ids"]), "Recording partition overlap")
    entries = sorted((e for e in parent["identity"]["inputs"] if e["split"] == "train" and e["subject_id"] in train_subjects), key=lambda e: e["subject_id"])
    require(len(entries) == 720 and {r for e in entries for r in e["record_ids"]} == set(split["train_ids"]), "Parent training membership changed")
    require(hash_file(args.data_root/"Data_Loader.py") == parent["identity"]["external_files"]["Data_Loader.py"]["sha256"], "Official loader changed")
    if args.pilot_subjects:
        entries = entries[:args.pilot_subjects]
    identity = {"schema_version": 1, "audit_script_sha256": hash_file(Path(__file__)),
                "parent_manifest_sha256": PARENT_SHA, "parent_fingerprint": parent["fingerprint"],
                "split_sha256": SPLIT_SHA, "official_loader_sha256": hash_file(args.data_root/"Data_Loader.py"),
                "upstream_manifest_sha256": hash_file(ROOT/"src/bp_monitor_hybrid/upstream/manifest.json"),
                "environment": environment(), "inputs": entries, "pilot_subjects": args.pilot_subjects,
                "analysis_partition": "development_training_only", "quality_gate": "Report strict IR correlation > 0.7 counts and effective upstream pool (all inbounds when <3 pass)",
                "scalar_feature_parity_tolerance": {"rtol": FEATURE_RTOL, "atol": FEATURE_ATOL}}
    return parent, entries, identity


def run(args):
    args.data_root, args.cache, args.split = args.data_root.resolve(), args.cache.resolve(), args.split.resolve()
    args.output, args.report_dir, args.aggregate = args.output.resolve(), args.report_dir.resolve(), args.aggregate.resolve()
    parent, entries, identity = verify_inputs(args)
    fingerprint = hash_json(identity)
    if (args.output/"complete.json").exists():
        raise ValueError("Refusing to overwrite completed audit")
    if args.aggregate.exists():
        raise ValueError("Refusing to overwrite portable aggregate")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise ValueError("Refusing nonempty output without --resume")
    if args.report_dir.exists() and any(args.report_dir.iterdir()):
        raise ValueError("Refusing nonempty report directory")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = args.output/"manifest.json"
        manifest = {"identity": identity, "fingerprint": fingerprint}
        if manifest_path.exists():
            require(read_json(manifest_path) == manifest, "Incompatible audit provenance for resume")
        else:
            require(not any(p.name != ".lock" for p in args.output.iterdir()), "Unidentified audit output cannot be resumed")
            atomic_json(manifest_path, manifest)
        parts = args.output/"parts"
        parts.mkdir(exist_ok=True)
        expected_files = {f"train_{e['subject_id']}{suffix}" for e in entries for suffix in (".json", ".sha256.json")}
        require(all(p.name in expected_files for p in parts.iterdir()), "Unknown audit shard in resume directory")
        results, jobs = [], []
        for entry in entries:
            _check_input(entry, args.data_root)
            saved = resume_shard(parts, entry, fingerprint)
            if saved is not None:
                results.append(saved)
            else:
                jobs.append((entry, str(args.data_root), str(args.cache), parent["shards"][f"train_{entry['subject_id']}.npz"], fingerprint, str(parts)))
        start = time.monotonic()
        print(json.dumps({"status": "starting", "subjects": len(entries), "resumed": len(results), "workers": args.workers, "fingerprint": fingerprint}), flush=True)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=init_worker, initargs=(str(args.data_root),)) as pool:
            futures = [pool.submit(audit_subject, job) for job in jobs]
            for future in as_completed(futures):
                results.append(future.result())
                if len(results) <= 3 or len(results) % 40 == 0 or len(results) == len(entries):
                    print(json.dumps({"completed_subjects": len(results), "recordings": sum(len(r["records"]) for r in results), "elapsed_seconds": round(time.monotonic()-start, 1)}), flush=True)
        results.sort(key=lambda r: r["subject_id"])
        summary = summarize(results)
        upstream = load_upstream(args.data_root)
        synthetic = synthetic_checks(upstream)
        args.report_dir.mkdir(parents=True, exist_ok=True)
        rows = [r for subject in results for r in subject["records"]]
        if not args.pilot_subjects:
            representatives, plot, extra = examples_and_checks(upstream, rows, args.data_root, args.report_dir)
            synthetic.update(extra)
            atomic_json(args.output/"representatives.json", representatives)
        else:
            representatives, plot = [], None
        provenance = {key: value for key, value in identity.items() if key != "inputs"}
        provenance.update({"fingerprint": fingerprint, "training_input_inventory_sha256": hash_json(entries),
                           "local_shards_identity_sha256": hash_json({p.name: hash_file(p) for p in sorted(parts.glob("*.json"))})})
        portable = {"schema_version": 1, "status": "passed", "milestone": "BS1", "pilot": bool(args.pilot_subjects),
                    "created_utc": datetime.now(timezone.utc).isoformat(), "provenance": provenance,
                    "analysis_population": "Frozen development training only; no validation/test waveform diagnostics or selection",
                    "summary": summary, "synthetic_checks": synthetic,
                    "representative_categories": [r["category"] for r in representatives],
                    "elapsed_processing_seconds": time.monotonic()-start,
                    "training_or_selection_performed": False,
                    "limitations": ["R references may be PPG-guided; shared software time does not independently verify hardware synchronization.",
                                    "1.2-second windows can overlap neighboring beats and are not independent statistical samples.",
                                    "Strict-quality count fields retain correlation >0.7 beats; effective-pool fields additionally preserve upstream all-inbounds fallback when fewer than three pass.",
                                    "Scalar feature parity permits recorded rtol1e-10/atol1e-12 arithmetic differences; source/raw/IDs/targets and waveform templates remain byte/numerically exact. The cause of occasional nonexact scalar arithmetic has not been established.",
                                    "Strict-gate amplitude-CV summaries use unquantized observations; effective-pool scale/range diagnostics follow float16 storage, float32 loading and float64 moments.",
                                    "100Hz plot coordinates show 5-sample block centers: -0.196 + 0.01*j seconds; original R centers retain 500Hz (2ms) precision.",
                                    "Input arithmetic checks do not validate a future production adapter or model.",
                                    "No predictive benefit can be inferred from input availability or amplitude variation."]}
        atomic_json(args.output/"audit.json", portable)
        atomic_json(args.aggregate, portable)
        report = "# BS1 individual-beat input audit\n\nStatus: passed. Training-partition diagnostics only; no model fitting or selection.\n\n"
        report += f"Audited {summary['counts']['subjects']} frozen training subjects and {summary['counts']['recordings']} recordings. All raw-file hashes, official IDs/targets and unchanged upstream waveform templates were verified exactly. Scalar features use declared rtol1e-10/atol1e-12 with every nonexact value recorded in the local shards.\n\n"
        report += "Strict-quality beat counts use upstream IR correlation >0.7. Effective-pool counts preserve its all-inbounds individual-beat fallback when fewer than three pass; no averaged template is converted into fictitious beats.\n\n"
        report += "```json\n"+json.dumps(summary["counts"], indent=2)+"\n```\n\n"
        if plot:
            report += f"![Individual-beat training examples]({plot.name})\n\nParticipant identifiers and waveform examples remain in this ignored local report.\n\n"
        report += f"Portable aggregate: `{args.aggregate}`. Local audit shards: `{parts}`.\n\nNo validation/test waveform diagnostics, training, selection or submissions were performed.\n"
        (args.report_dir/"README.md").write_text(report)
        files = [args.output/"audit.json", args.output/"manifest.json", args.aggregate, args.report_dir/"README.md"]
        if plot:
            files += [plot, args.output/"representatives.json"]
        atomic_json(args.output/"complete.json", {"status": "complete", "fingerprint": fingerprint,
                    "files": {str(p): hash_file(p) for p in files}, "shards_identity_sha256": provenance["local_shards_identity_sha256"]})
        print(json.dumps({"status": "complete", "summary": summary}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT/"data/bhi-2026-data-challenge-competition-track1")
    parser.add_argument("--cache", type=Path, default=ROOT/"data/processed/track1/hybrid_upstream/f746ab28e8401e7d538bb82906e7c9b96823f74d1fba91f52c5233b0379d5d72")
    parser.add_argument("--split", type=Path, default=ROOT/"reproducibility/track1/subject_holdout_80_20_seed42.json")
    parser.add_argument("--output", type=Path, default=ROOT/"results/track1/att_fusion/beat_sequence_v1/bs1_audit")
    parser.add_argument("--report-dir", type=Path, default=ROOT/"reports/track1/att_fusion/beat_sequence_v1/bs1_audit")
    parser.add_argument("--aggregate", type=Path, default=ROOT/"docs/methods/att_fusion/bs1_input_audit.json")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pilot-subjects", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    require(1 <= args.workers <= 32 and 0 <= args.pilot_subjects <= 720, "Invalid worker/pilot count")
    run(args)


if __name__ == "__main__":
    main()
