"""ECG timing, ECG-to-PPG delays, demographics, and native-rate motion.

These are deterministic within-recording calculations. No labels, other
recordings, imputation, or population-level fitted transforms are used.
"""

import numpy as np
from scipy import signal as sp_signal

from bp_monitor.data.track1 import ACC_CHANNELS

SOURCE = "track1_core_v1 documented engineering definition"
PAT_SOURCE = "Finnegan et al. 2021, doi:10.1038/s41598-021-01358-4; track1_core_v1 pairing"


def _definition(name, definition, units, prerequisites, aggregation="recording", source=SOURCE):
    return dict(name=name, definition=definition, units=units, prerequisites=prerequisites, aggregation=aggregation, source=source)


def feature_definitions():
    """Ordered registry entries for non-PPG, non-PAT features."""
    definitions = [
        _definition("ecg_available", "Finite nonconstant ECG of sufficient length for filtering and edge exclusion", "boolean", ["ECG"]),
        _definition("ecg_r_peak_count", "Count of deduplicated refined R peaks inside the usable interval", "count", ["ECG"]),
        _definition("ecg_valid_rr_count", "Count of adjacent RR intervals inside the configured duration bounds", "count", ["ECG"]),
        _definition("ecg_detection_coverage", "Valid RR count divided by all adjacent detected RR intervals; zero if none", "fraction", ["ECG"]),
        _definition("ecg_rr_s__median", "Median valid adjacent R-to-R interval", "s", ["ECG", "valid RR intervals"], "median"),
        _definition("ecg_rr_s__iqr", "Interquartile range of valid adjacent R-to-R intervals", "s", ["ECG", "valid RR intervals"], "iqr"),
        _definition("ecg_heart_rate_bpm", "Median of 60 / valid adjacent RR intervals", "beats/min", ["ECG", "valid RR intervals"], "median"),
        _definition("ecg_rr_std_s", "Sample standard deviation of valid adjacent RR intervals", "s", ["ECG", "valid RR intervals"], "sample standard deviation"),
        _definition("ecg_rmssd_s", "RMS successive RR difference using only originally adjacent pairs where both intervals are valid", "s", ["ECG", "adjacent valid RR pairs"], "root mean square"),
        _definition("demo_age_years", "Positive finite age as supplied in DemoInfo", "years", ["DemoInfo.age"]),
        _definition("demo_sex_male", "Male=1; female=0; all other/missing encodings remain missing", "binary", ["DemoInfo.sex"]),
        _definition("demo_height_cm", "Positive finite height as supplied in DemoInfo", "cm", ["DemoInfo.height"]),
        _definition("demo_weight_kg", "Positive finite weight as supplied in DemoInfo", "kg", ["DemoInfo.weight"]),
        _definition("demo_bmi_kg_m2", "Weight / (height in metres squared)", "kg/m^2", ["DemoInfo.height", "DemoInfo.weight"]),
        _definition("motion_available", "All three finite acceleration axes have equal usable lengths and are not entirely zero", "boolean", ACC_CHANNELS),
    ]
    for axis in "xyz":
        for stat in ("std", "iqr"):
            definitions.append(_definition(f"motion_{axis}_{stat}", f"Acceleration {axis} {stat} after edge exclusion (std uses population convention)", "recorded sensor units", [f"Acc_{axis}"], stat))
    definitions.extend([
        _definition("motion_centered_magnitude_rms", "RMS Euclidean magnitude after independently subtracting each axis mean", "recorded sensor units", ACC_CHANNELS, "root mean square"),
        _definition("motion_centered_magnitude_p95", "95th percentile Euclidean magnitude after independently subtracting each axis mean", "recorded sensor units", ACC_CHANNELS, "95th percentile"),
        _definition("motion_jerk_rms", "RMS Euclidean norm of first acceleration differences divided by sampling interval", "recorded sensor units/s", ACC_CHANNELS, "root mean square"),
    ])
    return definitions


def pat_feature_definitions():
    definitions = []
    for landmark in ("onset", "upslope", "peak"):
        description = {"onset": "PPG pulse onset", "upslope": "PPG maximum upslope", "peak": "PPG systolic peak"}[landmark]
        for stat in ("median", "iqr"):
            definitions.append(_definition(f"pat_{landmark}_s__{stat}", f"Delay from matched preceding R peak to {description}", "s", ["ECG R peaks", "valid PPG pulses"], stat, PAT_SOURCE))
    definitions.extend([
        _definition("pat_matched_count", "Number of pulses assigned a unique preceding R peak within the configured onset delay bounds", "count", ["ECG R peaks", "valid PPG pulses"], source=PAT_SOURCE),
        _definition("pat_match_coverage", "Matched pulse count / valid PPG pulse count; zero when no pulses", "fraction", ["ECG R peaks", "valid PPG pulses"], source=PAT_SOURCE),
    ])
    return definitions


def _blank(prefix):
    return {d["name"]: float("nan") for d in feature_definitions() if d["name"].startswith(prefix)}


def _finite_vector(value):
    try:
        array = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError):
        return None, "invalid_channel_encoding"
    if array.ndim != 1 or not array.size:
        return None, "missing_or_empty_channel"
    if not np.isfinite(array).all():
        return None, "nonfinite_channel"
    return array, None


def _median_iqr(values, minimum):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < minimum:
        return float("nan"), float("nan")
    return float(np.median(values)), float(np.percentile(values, 75) - np.percentile(values, 25))


def _rr_values(r_peaks, fs, config):
    """Keep the original RR sequence so missed beats never bridge RMSSD pairs."""
    minimum = int(config.get("min_aggregate_values", 3))
    rr = np.diff(np.asarray(r_peaks, dtype=np.float64)) / fs
    low, high = config.get("rr_duration_seconds", [0.30, 2.00])
    valid = np.isfinite(rr) & (rr >= low) & (rr <= high)
    selected = rr[valid]
    median, iqr = _median_iqr(selected, minimum)
    consecutive = np.diff(rr)[valid[:-1] & valid[1:]]
    return {
        "ecg_r_peak_count": len(r_peaks),
        "ecg_valid_rr_count": int(valid.sum()),
        "ecg_detection_coverage": float(valid.mean()) if valid.size else 0.0,
        "ecg_rr_s__median": median,
        "ecg_rr_s__iqr": iqr,
        "ecg_heart_rate_bpm": float(np.median(60.0 / selected)) if selected.size >= minimum else float("nan"),
        "ecg_rr_std_s": float(np.std(selected, ddof=1)) if selected.size >= max(2, minimum) else float("nan"),
        "ecg_rmssd_s": float(np.sqrt(np.mean(consecutive**2))) if consecutive.size >= minimum else float("nan"),
    }


def extract_ecg(signal, fs, config, return_debug=False):
    """Detect QRS energy candidates, then refine on the separate ECG signal."""
    values = _blank("ecg_")
    values["ecg_available"] = 0
    diag = {"r_peaks": [], "reason": None, "candidate_count": 0, "valid_rr_count": 0}
    debug = {}
    array, reason = _finite_vector(signal)
    if reason:
        diag["reason"] = reason
        return values, diag, debug
    edge = int(round(float(config.get("edge_seconds", 1.0)) * fs))
    stop = array.size - edge
    if stop - edge < max(3, int(fs * 0.30)):
        diag["reason"] = "too_short_for_edge_exclusion"
        return values, diag, debug
    if np.ptp(array) <= float(config.get("denominator_epsilon", 1e-12)):
        diag["reason"] = "constant_channel"
        return values, diag, debug
    order = int(config.get("filter_order", 4))
    try:
        detection_sos = sp_signal.butter(order, config.get("ecg_detection_filter_hz", [5.0, 25.0]), btype="bandpass", fs=fs, output="sos")
        refinement_sos = sp_signal.butter(order, config.get("ecg_refinement_filter_hz", [0.5, 40.0]), btype="bandpass", fs=fs, output="sos")
        qrs = sp_signal.sosfiltfilt(detection_sos, array)
        refinement = sp_signal.sosfiltfilt(refinement_sos, array)
    except ValueError as exc:
        diag["reason"] = f"filter_failed: {exc}"
        return values, diag, debug
    derivative = np.gradient(qrs, 1.0 / fs)
    width = max(1, int(round(float(config.get("qrs_average_seconds", 0.15)) * fs)))
    # An odd length gives an exactly centred average on a sampled signal.
    if width % 2 == 0:
        width += 1
    envelope = np.convolve(derivative * derivative, np.full(width, 1.0 / width), mode="same")
    trimmed = envelope[edge:stop]
    threshold = float(np.median(trimmed) + float(config.get("qrs_threshold_iqr", 0.5)) * (np.percentile(trimmed, 75) - np.percentile(trimmed, 25)))
    candidates, _ = sp_signal.find_peaks(trimmed, height=threshold, distance=max(1, int(round(float(config.get("peak_distance_seconds", 0.30)) * fs))))
    candidates = candidates + edge
    radius = int(round(float(config.get("ecg_refine_seconds", 0.1)) * fs))
    refined = []
    for candidate in candidates:
        start, end = max(edge, candidate - radius), min(stop, candidate + radius + 1)
        if end > start:
            refined.append(start + int(np.argmax(np.abs(refinement[start:end]))))
    r_peaks = sorted(set(refined))
    values["ecg_available"] = 1
    values.update(_rr_values(r_peaks, fs, config))
    diag.update(r_peaks=r_peaks, candidate_count=int(candidates.size), valid_rr_count=values["ecg_valid_rr_count"], reason=None if len(r_peaks) >= 2 else "insufficient_r_peaks")
    if return_debug:
        debug = {"filtered": refinement, "detection_signal": qrs, "envelope": envelope, "threshold": threshold, "r_peaks": r_peaks}
    return values, diag, debug


def extract_pat(pulses, r_peaks, fs, config):
    """Pair each onset to its immediate preceding R peak, never reusing R peaks.

    The acceptable delay bounds apply to the onset; delays to later landmarks
    use the same pairing and preserve the supplied ECG/PPG sample alignment.
    """
    minimum = int(config.get("min_aggregate_values", 3))
    low, high = config.get("pat_range_seconds", [0.05, 0.60])
    peaks = np.sort(np.unique(np.asarray(r_peaks, dtype=np.int64)))
    delays = {name: [] for name in ("onset", "upslope", "peak")}
    used = set()
    matched = 0
    reasons = {"no_preceding_r_peak": 0, "outside_onset_delay_range": 0, "r_peak_already_used": 0, "invalid_pulse": 0}
    for pulse in sorted(pulses, key=lambda p: p["onset"]):
        onset = pulse["onset"]
        preceding = int(np.searchsorted(peaks, onset, side="left")) - 1
        if preceding < 0:
            reasons["no_preceding_r_peak"] += 1
            continue
        r_peak = int(peaks[preceding])
        delay = (onset - r_peak) / fs
        if not low <= delay <= high:
            reasons["outside_onset_delay_range"] += 1
            continue
        if r_peak in used:
            reasons["r_peak_already_used"] += 1
            continue
        if not onset <= pulse["upslope"] <= pulse["peak"] <= pulse["end"]:
            reasons["invalid_pulse"] += 1
            continue
        used.add(r_peak)
        matched += 1
        for name in delays:
            delays[name].append((pulse[name] - r_peak) / fs)
    values = {}
    for name, items in delays.items():
        values[f"pat_{name}_s__median"], values[f"pat_{name}_s__iqr"] = _median_iqr(items, minimum)
    values["pat_matched_count"] = matched
    values["pat_match_coverage"] = matched / len(pulses) if pulses else 0.0
    diag = {"matched_count": matched, "pulse_count": len(pulses), "r_peak_count": int(peaks.size), "match_coverage": values["pat_match_coverage"], "failure_reasons": {k: v for k, v in reasons.items() if v}}
    return values, diag


def _positive_float(value):
    try:
        number = float(value)
    except (ValueError, TypeError):
        return float("nan")
    return number if np.isfinite(number) and number > 0 else float("nan")


def extract_demographics(demo):
    age = _positive_float(demo.get("age"))
    height = _positive_float(demo.get("height"))
    weight = _positive_float(demo.get("weight"))
    sex = str(demo.get("sex", "")).strip().lower()
    sex_numeric = {"m": 1, "male": 1, "f": 0, "female": 0}.get(sex, float("nan"))
    bmi = weight / (height / 100.0) ** 2 if np.isfinite(height) and np.isfinite(weight) else float("nan")
    return {"demo_age_years": age, "demo_sex_male": sex_numeric, "demo_height_cm": height, "demo_weight_kg": weight, "demo_bmi_kg_m2": float(bmi)}


def extract_motion(signals, fs, config):
    values = _blank("motion_")
    values["motion_available"] = 0
    diag = {"available": False, "reason": None, "axis_reasons": {}}
    axes = []
    all_zero_axes = []
    edge = int(round(float(config.get("edge_seconds", 1.0)) * fs))
    for name in ACC_CHANNELS:
        array, reason = _finite_vector(signals.get(name, []))
        if not reason and array.size - 2 * edge < 2:
            reason = "too_short_for_edge_exclusion"
        if reason:
            diag["axis_reasons"][name] = reason
            axes.append(None)
            all_zero_axes.append(False)
            continue
        all_zero_axes.append(bool(np.all(array == 0)))
        trimmed = array[edge:array.size - edge] if edge else array
        axes.append(trimmed)
    if all(all_zero_axes):
        diag["reason"] = "entirely_zero_accelerometry"
        return values, diag
    for name, array in zip(ACC_CHANNELS, axes):
        if array is not None:
            axis = name[-1]
            values[f"motion_{axis}_std"] = float(np.std(array))
            values[f"motion_{axis}_iqr"] = float(np.percentile(array, 75) - np.percentile(array, 25))
    if any(array is None for array in axes):
        diag["reason"] = "unavailable_acceleration_axis"
        return values, diag
    if len({array.size for array in axes}) != 1:
        diag["reason"] = "unequal_acceleration_lengths"
        return values, diag
    acceleration = np.stack(axes, axis=1)
    centered = acceleration - acceleration.mean(axis=0)
    magnitude = np.linalg.norm(centered, axis=1)
    jerk = np.diff(acceleration, axis=0) * fs
    values.update({
        "motion_available": 1,
        "motion_centered_magnitude_rms": float(np.sqrt(np.mean(magnitude**2))),
        "motion_centered_magnitude_p95": float(np.percentile(magnitude, 95)),
        "motion_jerk_rms": float(np.sqrt(np.mean(np.sum(jerk**2, axis=1)))),
    })
    diag["available"] = True
    return values, diag
