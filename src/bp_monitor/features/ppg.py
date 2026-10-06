"""Deterministic, single-channel PPG morphology and quality features.

Selected temporal/APG definitions adapted from Inventec's MIT bp-benchmark,
commit 813e1a6a938e2698d348129f2bcc01de44450df9. See THIRD_PARTY_NOTICES.md.
This is an adaptation, not an exact reproduction of its detector or feature bank.
"""
from functools import lru_cache

import numpy as np
from scipy import signal as sp_signal

UPSTREAM_COMMIT = "813e1a6a938e2698d348129f2bcc01de44450df9"
UPSTREAM = ("https://github.com/inventec-ai-center/bp-benchmark/blob/"
            + UPSTREAM_COMMIT + "/code/process/core/lib/features_extraction.py")
DEFAULTS = {
    "ppg_filter_hz": [0.5, 8.0], "filter_order": 4, "edge_seconds": 1.0,
    "derivative_window_seconds": 0.051, "derivative_polyorder": 3,
    "peak_distance_seconds": 0.30, "peak_prominence_fraction": 0.20,
    "pulse_duration_seconds": [0.30, 2.00], "min_aggregate_values": 3,
    "denominator_epsilon": 1e-12, "notch_delay_seconds": 0.08,
    "notch_max_phase": 0.90, "notch_prominence": 0.02, "notch_depth": 0.02,
    "spectrum_window_seconds": 8.0, "spectrum_overlap": 0.5,
    "template_points": 100,
}


def _beat_definitions():
    rows = [
        ("pulse_duration_s", "Time between bracketing pulse minima", "s", "extract_temp_feat: Tc"),
        ("rise_time_s", "Time from onset minimum to systolic peak", "s", "extract_temp_feat: Ts"),
        ("decay_time_s", "Time from systolic peak to ending minimum", "s", "extract_temp_feat: Td"),
        ("rise_fraction", "Rise time divided by pulse duration", "1", "extract_temp_feat: Ts_norm"),
    ]
    for percent in (25, 50, 75):
        for part, desc in (("rising", "Peak minus rising crossing"),
                           ("falling", "Falling crossing minus peak"),
                           ("total", "Falling crossing minus rising crossing")):
            rows.append((f"width_{percent}_{part}_s", f"{desc} at {percent}% pulse amplitude", "s", "width_at_per; crossings interpolated"))
        rows.append((f"width_{percent}_falling_rising_ratio", f"Falling/rising widths at {percent}% amplitude", "1", "extract_temp_feat: DWdivSW"))
    rows += [
        ("area_s", "Trapezoidal area of endpoint-detrended, amplitude-normalized pulse", "s", "extract_temp_feat: AUCsys + AUCdia; time-scaled"),
        ("rising_area_fraction", "Area up to systolic peak divided by total pulse area", "1", "extract_temp_feat: AUCsys_norm"),
        ("slope_max_per_s", "Maximum first derivative on rising phase of normalized pulse", "s^-1", "vpg_points: w; seconds-scaled"),
        ("slope_min_per_s", "Minimum first derivative on falling phase of normalized pulse", "s^-1", "extract_temp_feat: NegSteepest; global falling minimum"),
        ("slope_max_phase", "Maximum upslope position divided by pulse duration", "1", "extract_temp_feat: Tsteepest_norm"),
        ("slope_min_phase", "Minimum downslope position divided by pulse duration", "1", "extract_temp_feat: TNegSteepest_norm; global falling minimum"),
        ("apg_a_per_s2", "Early systolic positive second-derivative extremum", "s^-2", "apg_points: a"),
        ("apg_b_per_s2", "Early systolic negative second-derivative extremum after upslope", "s^-2", "apg_points: b"),
    ]
    rows += [(f"apg_{letter}_a_ratio", f"APG {letter}/a amplitude ratio", "1", f"extract_apg_feat: ratio_apg_{letter}") for letter in "bcde"]
    rows += [
        ("apg_aging_index", "APG (b - c - d - e) / a", "1", "extract_apg_feat: AI"),
        ("notch_phase", "Intervening notch position divided by pulse duration", "1", "BHI v1 optional post-systolic landmark"),
        ("notch_amplitude", "Normalized amplitude of intervening notch", "1", "BHI v1 optional post-systolic landmark"),
        ("diastolic_peak_phase", "Earliest qualifying secondary-peak position / duration", "1", "BHI v1 optional post-systolic landmark"),
        ("diastolic_peak_amplitude", "Normalized amplitude of qualifying secondary peak", "1", "BHI v1 optional post-systolic landmark"),
        ("skewness", "Population standardized third moment of normalized pulse samples", "1", "extract_temp_feat: SQI_skew; no sign rejection"),
        ("excess_kurtosis", "Population standardized fourth moment minus three", "1", "extract_temp_feat: SQI_kurtosis; excess convention"),
    ]
    return rows


def feature_definitions():
    """Registry of ordered unprefixed channel features with physical units."""
    rows = []
    for name, definition, units, source in _beat_definitions():
        for agg in ("median", "iqr"):
            prerequisites = ["valid pulse"]
            if name.startswith("apg_"):
                prerequisites.append("corresponding valid APG extrema")
            if name.startswith(("notch_", "diastolic_")):
                prerequisites.append("qualifying post-systolic peak and notch")
            rows.append(dict(name=f"{name}__{agg}", definition=definition, units=units,
                             prerequisites=prerequisites, aggregation=agg,
                             source=f"{UPSTREAM} :: {source}"))
    for name, definition, units in [
        ("dominant_frequency_0p5_3p5_hz", "Maximum Welch PSD frequency in 0.5–3.5 Hz", "Hz"),
        ("dominant_frequency_0p5_8_hz", "Maximum Welch PSD frequency in 0.5–8 Hz", "Hz"),
        ("spectral_centroid_hz", "PSD-weighted mean frequency within 0.5–8 Hz", "Hz"),
        ("spectral_entropy", "Shannon entropy of PSD-bin proportions / log(number of bins), 0.5–8 Hz", "1"),
    ] + [(f"power_fraction_{suffix}", f"Welch bin-power fraction in {label} Hz / total in 0.5–8 Hz", "1")
         for suffix, label in (("0p5_1", "[0.5, 1)"), ("1_2", "[1, 2)"), ("2_4", "[2, 4)"), ("4_8", "[4, 8]"))]:
        rows.append(dict(name=name, definition=definition, units=units,
                         prerequisites=["finite nonconstant signal", "full Welch window after edge exclusion"],
                         aggregation="recording Welch PSD", source="BHI v1 frequency-valued replacement for upstream FFT-bin features"))
    for name, definition, units in [
        ("raw_std", "Population standard deviation of raw samples after edge exclusion", "recorded sensor units"),
        ("raw_iqr", "Raw p75 minus p25 after edge exclusion", "recorded sensor units"),
        ("available", "One for finite, nonconstant, sufficiently long channel; zero otherwise", "indicator"),
        ("candidate_count", "Peak candidates within retained time span in selected polarity", "count"),
        ("valid_count", "Complete valid pulses bounded by consecutive inter-peak minima", "count"),
        ("valid_fraction", "Valid pulse count divided by candidate peak count", "1"),
        ("notch_coverage", "Pulses with qualifying notch/secondary peak divided by valid pulses", "1"),
        ("apg_coverage", "Pulses with all five valid APG landmarks divided by valid pulses", "1"),
        ("apg_ab_coverage", "Pulses with valid APG a and b divided by valid pulses", "1"),
        ("template_correlation__median", "Median Pearson correlation to median of phase-resampled normalized pulses", "1"),
        ("template_correlation__iqr", "IQR of Pearson correlations to median of phase-resampled normalized pulses", "1"),
    ]:
        rows.append(dict(name=name, definition=definition, units=units,
                         prerequisites=["valid pulses"] if "coverage" in name or "template" in name else [],
                         aggregation=name.rsplit("__", 1)[-1] if "__" in name else "recording",
                         source="BHI v1 quality; template inspired by upstream mean_norm_cycles"))
    return rows


FEATURE_NAMES = tuple(row["name"] for row in feature_definitions())
BEAT_NAMES = tuple(row[0] for row in _beat_definitions())


def _ratio(numerator, denominator, eps):
    if not np.isfinite(numerator) or not np.isfinite(denominator) or abs(denominator) <= eps:
        return float("nan")
    return float(numerator / denominator)


def _summary(values, minimum):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) < minimum:
        return float("nan"), float("nan")
    q25, median, q75 = np.percentile(values, [25, 50, 75])
    return float(median), float(q75 - q25)


@lru_cache(maxsize=32)
def _filter_sos(fs, order, low, high):
    return sp_signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")


def derivative_window(fs, config, length):
    """Closest odd sample count to requested duration, respecting polynomial order."""
    poly = int(config["derivative_polyorder"])
    target = float(config["derivative_window_seconds"]) * fs
    window = 2 * int(round((target - 1) / 2)) + 1
    window = max(window, poly + 1 + (poly % 2))
    return min(window, length if length % 2 else length - 1)


def _normalized_cycle(x, left, peak, right, eps):
    cycle = x[left:right + 1]
    detrended = cycle - np.linspace(cycle[0], cycle[-1], len(cycle))
    # Endpoint detrending can move the maximum slightly. Use the resulting peak
    # consistently in every shape measurement and its absolute timing metadata.
    peak = int(np.argmax(detrended))
    amplitude = float(detrended[peak])
    if amplitude <= eps or peak == 0 or peak == len(cycle) - 1:
        return None
    return detrended / amplitude, peak, amplitude


def _template_correlations(cycles, points):
    if not cycles:
        return np.array([], dtype=float)
    phase = np.linspace(0, 1, points)
    shapes = np.asarray([np.interp(phase, np.linspace(0, 1, len(c)), c) for c in cycles])
    template = np.median(shapes, axis=0)
    centered = shapes - shapes.mean(axis=1, keepdims=True)
    template = template - template.mean()
    denom = np.linalg.norm(centered, axis=1) * np.linalg.norm(template)
    return np.divide(centered @ template, denom, out=np.full(len(cycles), np.nan), where=denom > 0)


def _detect_pulses(x, fs, cfg, lo, hi):
    retained = x[lo:hi]
    prominence = cfg["peak_prominence_fraction"] * float(np.diff(np.percentile(retained, [5, 95]))[0])
    peaks, _ = sp_signal.find_peaks(retained, distance=max(1, int(round(fs * cfg["peak_distance_seconds"]))), prominence=prominence)
    peaks = peaks + lo
    pulses, cycles = [], []
    # Both minima are between independently detected adjacent systolic candidates;
    # first and last candidates therefore do not define complete pulses.
    for i in range(1, len(peaks) - 1):
        left = int(peaks[i - 1] + np.argmin(x[peaks[i - 1]:peaks[i]]))
        right = int(peaks[i] + np.argmin(x[peaks[i]:peaks[i + 1]]))
        duration = (right - left) / fs
        if not cfg["pulse_duration_seconds"][0] <= duration <= cfg["pulse_duration_seconds"][1]:
            continue
        result = _normalized_cycle(x, left, int(peaks[i]), right, cfg["denominator_epsilon"])
        if result is None:
            continue
        cycle, peak, amplitude = result
        pulses.append(dict(onset=left, peak=left + peak, end=right, amplitude=amplitude))
        cycles.append(cycle)
    correlations = _template_correlations(cycles, cfg["template_points"])
    fast_rise = sum((p["peak"] - p["onset"]) < (p["end"] - p["onset"]) / 2 for p in pulses)
    median_corr = float(np.nanmedian(correlations)) if len(correlations) else -np.inf
    return peaks, pulses, cycles, correlations, (fast_rise, median_corr)


def _widths(cycle, peak, height, fs):
    """Interpolated first rising and first subsequent falling level crossings."""
    rising = np.flatnonzero(cycle[:peak + 1] >= height)
    falling = np.flatnonzero(cycle[peak:] <= height)
    if not len(rising) or not len(falling):
        return float("nan"), float("nan")
    ri, fi = int(rising[0]), int(peak + falling[0])
    if ri == 0 or fi == peak:
        return float("nan"), float("nan")
    rt = ri - 1 + (height - cycle[ri - 1]) / (cycle[ri] - cycle[ri - 1])
    ft = fi - 1 + (height - cycle[fi - 1]) / (cycle[fi] - cycle[fi - 1])
    return float((peak - rt) / fs), float((ft - peak) / fs)


def apg_landmarks(apg, peak, w, y):
    """Adapt upstream apg_points, rejecting fallback boundaries/missing extrema.

    Upstream's initial extrema pool is restricted to the first 60% of a pulse.
    a is its first positive peak before the systolic peak; b is its first
    negative valley after w and before the peak; e is the largest positive
    peak after y; d is the deepest valley between peak and e; c is the largest
    peak between b and d. c/d need not have a fixed amplitude sign.
    """
    result = dict.fromkeys("abcde")
    limit = int(len(apg) * 0.6)
    pks = sp_signal.find_peaks(apg[:limit])[0]
    vlys = sp_signal.find_peaks(-apg[:limit])[0]
    a_candidates = pks[(pks < peak) & (apg[pks] > 0)]
    if not len(a_candidates):
        return result
    a = int(a_candidates[0])
    result["a"] = a
    b_candidates = vlys[(vlys > max(a, w)) & (vlys < peak - 2) & (apg[vlys] < 0)]
    if len(b_candidates):
        result["b"] = int(b_candidates[0])
    e_candidates = pks[(pks > y) & (apg[pks] > 0)]
    if not len(e_candidates):
        return result
    e = int(e_candidates[np.argmax(apg[e_candidates])])
    result["e"] = e
    d_candidates = vlys[(vlys > peak) & (vlys < e)]
    if len(d_candidates):
        d = int(d_candidates[np.argmin(apg[d_candidates])])
        result["d"] = d
        if result["b"] is not None:
            c_candidates = pks[(pks > result["b"]) & (pks < d)]
            if len(c_candidates):
                result["c"] = int(c_candidates[np.argmax(apg[c_candidates])])
    return result


def _notch(cycle, peak, fs, cfg):
    peaks, _ = sp_signal.find_peaks(cycle, prominence=cfg["notch_prominence"])
    for diastolic in peaks:
        if diastolic < peak + fs * cfg["notch_delay_seconds"] or diastolic >= (len(cycle) - 1) * cfg["notch_max_phase"]:
            continue
        notch = peak + int(np.argmin(cycle[peak:diastolic + 1]))
        if peak < notch < diastolic and cycle[diastolic] - cycle[notch] >= cfg["notch_depth"]:
            return notch, int(diastolic)
    return None, None


def _pulse_features(cycle, peak, first, second, fs, cfg):
    values = dict.fromkeys(BEAT_NAMES, float("nan"))
    duration = (len(cycle) - 1) / fs
    rise = peak / fs
    values.update(pulse_duration_s=duration, rise_time_s=rise, decay_time_s=duration - rise,
                  rise_fraction=rise / duration)
    for percent in (25, 50, 75):
        rising, falling = _widths(cycle, peak, percent / 100, fs)
        values[f"width_{percent}_rising_s"] = rising
        values[f"width_{percent}_falling_s"] = falling
        values[f"width_{percent}_total_s"] = rising + falling
        values[f"width_{percent}_falling_rising_ratio"] = _ratio(falling, rising, cfg["denominator_epsilon"])
    area = float(np.trapezoid(cycle, dx=1 / fs))
    values["area_s"] = area
    values["rising_area_fraction"] = _ratio(float(np.trapezoid(cycle[:peak + 1], dx=1 / fs)), area, cfg["denominator_epsilon"])
    w = int(np.argmax(first[:peak + 1]))
    downslope = int(peak + np.argmin(first[peak:]))
    values.update(slope_max_per_s=float(first[w]), slope_min_per_s=float(first[downslope]),
                  slope_max_phase=w / (len(cycle) - 1), slope_min_phase=downslope / (len(cycle) - 1))
    # The upstream APG definition uses y = first falling derivative valley,
    # distinct from the global minimum exported above. No boundary guess.
    derivative_valleys = sp_signal.find_peaks(-first)[0]
    derivative_valleys = derivative_valleys[derivative_valleys > peak]
    y = int(derivative_valleys[0]) if len(derivative_valleys) else len(cycle)
    landmarks = apg_landmarks(second, peak, w, y)
    amplitude = {key: float(second[index]) if index is not None else float("nan") for key, index in landmarks.items()}
    values["apg_a_per_s2"], values["apg_b_per_s2"] = amplitude["a"], amplitude["b"]
    for letter in "bcde":
        values[f"apg_{letter}_a_ratio"] = _ratio(amplitude[letter], amplitude["a"], cfg["denominator_epsilon"])
    values["apg_aging_index"] = _ratio(amplitude["b"] - amplitude["c"] - amplitude["d"] - amplitude["e"], amplitude["a"], cfg["denominator_epsilon"])
    notch, diastolic = _notch(cycle, peak, fs, cfg)
    if notch is not None:
        values.update(notch_phase=notch / (len(cycle) - 1), notch_amplitude=float(cycle[notch]),
                      diastolic_peak_phase=diastolic / (len(cycle) - 1), diastolic_peak_amplitude=float(cycle[diastolic]))
    centered = cycle - cycle.mean()
    variance = float(np.mean(centered ** 2))
    if variance > cfg["denominator_epsilon"]:
        values["skewness"] = float(np.mean(centered ** 3) / variance ** 1.5)
        values["excess_kurtosis"] = float(np.mean(centered ** 4) / variance ** 2 - 3)
    return values, dict(upslope=w, notch=notch, diastolic_peak=diastolic, apg=landmarks)


def _spectrum(x, fs, cfg):
    nperseg = int(round(fs * cfg["spectrum_window_seconds"]))
    if len(x) < nperseg:
        return {}
    frequencies, power = sp_signal.welch(x, fs=fs, window="hann", nperseg=nperseg,
                                        noverlap=int(round(nperseg * cfg["spectrum_overlap"])),
                                        nfft=nperseg, detrend="constant", scaling="density")
    mask = (frequencies >= 0.5) & (frequencies <= 8.0)
    f, p = frequencies[mask], power[mask]
    total = float(p.sum())
    if total <= cfg["denominator_epsilon"] or len(p) < 2:
        return {}
    probability = p / total
    low = f <= 3.5
    result = {
        "dominant_frequency_0p5_3p5_hz": float(f[low][np.argmax(p[low])]),
        "dominant_frequency_0p5_8_hz": float(f[np.argmax(p)]),
        "spectral_centroid_hz": float(np.dot(f, probability)),
        "spectral_entropy": float(-np.sum(probability[probability > 0] * np.log(probability[probability > 0])) / np.log(len(probability))),
    }
    for lower, upper, suffix in ((.5, 1, "0p5_1"), (1, 2, "1_2"), (2, 4, "2_4"), (4, 8, "4_8")):
        band = (f >= lower) & ((f <= upper) if upper == 8 else (f < upper))
        result[f"power_fraction_{suffix}"] = float(p[band].sum() / total)
    return result


def extract_ppg(signal, fs=500, config=None, return_debug=False):
    """Return (flat values, JSON-safe diagnostics, optional array debug data).

    Pulse indices always refer to original sample coordinates; no realignment.
    Diagnostics contain pulse timing for downstream PAT. Remove that list before
    saving long-term summaries if individual beat storage is not desired.
    """
    cfg = {**DEFAULTS, **(config or {})}
    values = dict.fromkeys(FEATURE_NAMES, float("nan"))
    values.update(available=0.0, candidate_count=0.0, valid_count=0.0)
    diagnostics = dict(reason="missing", candidate_count=0, valid_count=0, valid_fraction=None,
                       polarity=None, notch_coverage=None, apg_coverage=None, apg_ab_coverage=None, pulses=[])
    debug = {}
    if signal is None:
        return values, diagnostics, debug
    x = np.asarray(signal, dtype=np.float64).reshape(-1)
    diagnostics["sample_count"] = int(len(x))
    edge = int(round(cfg["edge_seconds"] * fs))
    lo, hi = edge, len(x) - edge
    if hi - lo < max(8, int(fs * cfg["pulse_duration_seconds"][0])):
        diagnostics["reason"] = "too_short"
        return values, diagnostics, debug
    if not np.all(np.isfinite(x)):
        diagnostics["reason"] = "nonfinite"
        return values, diagnostics, debug
    retained = x[lo:hi]
    values["raw_std"] = float(np.std(retained))
    values["raw_iqr"] = float(np.diff(np.percentile(retained, [25, 75]))[0])
    if float(np.ptp(retained)) <= cfg["denominator_epsilon"]:
        diagnostics["reason"] = "constant"
        return values, diagnostics, debug
    low, high = cfg["ppg_filter_hz"]
    try:
        filtered = sp_signal.sosfiltfilt(_filter_sos(float(fs), int(cfg["filter_order"]), float(low), float(high)), x)
    except ValueError as exc:
        diagnostics["reason"] = "filter_error"
        diagnostics["detail"] = str(exc)
        return values, diagnostics, debug
    positive = _detect_pulses(filtered, fs, cfg, lo, hi)
    negative = _detect_pulses(-filtered, fs, cfg, lo, hi)
    polarity = -1 if negative[-1] > positive[-1] else 1
    peaks, pulses, cycles, correlations, _ = negative if polarity == -1 else positive
    filtered = polarity * filtered
    values.update(available=1.0, candidate_count=float(len(peaks)), valid_count=float(len(pulses)),
                  valid_fraction=len(pulses) / len(peaks) if len(peaks) else float("nan"))
    diagnostics.update(reason="ok" if pulses else "no_valid_pulses", candidate_count=len(peaks), valid_count=len(pulses),
                       polarity=polarity, valid_fraction=values["valid_fraction"] if len(peaks) else None)
    values.update(_spectrum(filtered[lo:hi], fs, cfg))
    window = derivative_window(fs, cfg, len(filtered))
    first = sp_signal.savgol_filter(filtered, window, int(cfg["derivative_polyorder"]), deriv=1, delta=1 / fs)
    second = sp_signal.savgol_filter(filtered, window, int(cfg["derivative_polyorder"]), deriv=2, delta=1 / fs)
    beat_values = []
    notch_count = apg_count = ab_count = 0
    for pulse, cycle in zip(pulses, cycles):
        left, right, peak = pulse["onset"], pulse["end"], pulse["peak"] - pulse["onset"]
        baseline_slope = (filtered[right] - filtered[left]) * fs / (right - left)
        vpg = (first[left:right + 1] - baseline_slope) / pulse["amplitude"]
        apg = second[left:right + 1] / pulse["amplitude"]
        beat, points = _pulse_features(cycle, peak, vpg, apg, fs, cfg)
        beat_values.append([beat[name] for name in BEAT_NAMES])
        pulse.pop("amplitude")
        pulse["upslope"] = left + points["upslope"]
        for key in ("notch", "diastolic_peak"):
            pulse[key] = left + points[key] if points[key] is not None else None
        pulse["apg"] = {key: left + index if index is not None else None for key, index in points["apg"].items()}
        notch_count += points["notch"] is not None
        apg_count += all(index is not None for index in points["apg"].values())
        ab_count += all(points["apg"][key] is not None for key in "ab")
    if beat_values:
        matrix = np.asarray(beat_values)
        for i, name in enumerate(BEAT_NAMES):
            values[f"{name}__median"], values[f"{name}__iqr"] = _summary(matrix[:, i], cfg["min_aggregate_values"])
        for name, count in (("notch_coverage", notch_count), ("apg_coverage", apg_count), ("apg_ab_coverage", ab_count)):
            values[name] = float(count / len(pulses))
            diagnostics[name] = values[name]
    values["template_correlation__median"], values["template_correlation__iqr"] = _summary(correlations, cfg["min_aggregate_values"])
    diagnostics["pulses"] = pulses
    if return_debug:
        debug = dict(filtered=filtered, polarity=polarity, peaks=peaks, pulses=pulses,
                     derivative_first=first, derivative_second=second)
    # Guarantee numeric feature tables never carry infinity.
    values = {name: float(value) if np.isfinite(value) else float("nan") for name, value in values.items()}
    return values, diagnostics, debug
