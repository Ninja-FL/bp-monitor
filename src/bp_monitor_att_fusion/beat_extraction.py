"""Observe individual paired beats from the immutable upstream extractor.

This module does not replace or patch any scientific operation. Temporary
observers retain the original detector output and pre-average joint windows;
the original functions are restored even when extraction fails. Callers own
inventory/source/target validation and must never turn those errors into an
unavailable signal. Numerical replay certification is a separate prerequisite.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import threading

import numpy as np

_LOCK = threading.RLock()


class BeatIntegrityError(ValueError):
    """An alignment or reference invariant failed; do not accept this record."""


class ParentReplayError(BeatIntegrityError):
    """Keep the extraction evidence when a historical numerical check fails."""

    def __init__(self, message, differences):
        super().__init__(message)
        self.differences = differences

    def __reduce__(self):
        # ProcessPoolExecutor transports exceptions through pickle. Preserve
        # both constructor arguments so the parent receives the real rejection.
        return type(self), (str(self), self.differences)


@dataclass
class BeatExtraction:
    waveforms: np.ndarray
    r_samples: np.ndarray
    source_order: np.ndarray
    candidate_r_samples: np.ndarray
    quality_scores: np.ndarray
    quality_mask: np.ndarray
    effective_mask: np.ndarray
    reference: str
    failure_reason: str | None
    features: dict
    templates: dict[str, np.ndarray]
    evidence: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def timestamps(self):
        return self.r_samples.astype(np.float64) / 500.0

    @property
    def quality_fallback(self):
        return bool(len(self.r_samples) and self.quality_mask.sum() < 3)


def _empty(reason, features=None, templates=None, evidence=None, reference="unavailable"):
    return BeatExtraction(np.zeros((0, 5, 120), np.float16), np.zeros(0, np.int64),
                          np.zeros(0, np.int64), np.zeros(0, np.int64),
                          np.zeros(0, np.float64), np.zeros(0, bool), np.zeros(0, bool),
                          reference, reason, features or {}, templates or {}, evidence or {})


def array_digest(value):
    """Hash array metadata and exact C-order bytes, not a rounded summary."""
    value = np.asarray(value)
    header = f"{value.dtype.str}:{value.shape}:".encode()
    return hashlib.sha256(header + value.tobytes(order="C")).hexdigest()


def evidence_hashes(result):
    return {key: array_digest(value) for key, value in sorted(result.evidence.items())}


def scalar_differences(features, stored):
    """Report every nonexact scalar, including NaN/finite disagreements."""
    differences = []
    for key, actual in features.items():
        if key not in stored:
            raise BeatIntegrityError(f"Parent feature is absent: {key}")
        expected = stored[key]
        if actual == expected or (np.isnan(actual) and np.isnan(expected)):
            continue
        differences.append({"feature": key, "actual": float(actual), "expected": float(expected),
                            "absolute_difference": float(abs(actual - expected)),
                            "finite_pair": bool(np.isfinite(actual) and np.isfinite(expected))})
    return differences


def validate_parent(result, stored_row, stored_templates):
    """Apply unchanged BS1 bounds; never silently accept a new discrepancy.

    The result retains original-call evidence when this raises, so a caller
    should persist it before any diagnostic replay. This is not a gate waiver.
    Bounded nonexact scalars are returned for mandatory logging.
    """
    if not result.features:
        raise ParentReplayError("Upstream extraction did not produce parent features", [])
    differences = scalar_differences(result.features, stored_row)
    bad = [item for item in differences if not item["finite_pair"] or
           item["absolute_difference"] > 1e-12 + 1e-10 * abs(item["expected"])]
    if bad:
        raise ParentReplayError("Parent scalar replay failed; retain original-call evidence", differences)
    if set(result.templates) != set(stored_templates):
        raise ParentReplayError("Parent template inventory changed", differences)
    for key, actual in result.templates.items():
        if not np.array_equal(actual, stored_templates[key], equal_nan=True):
            raise ParentReplayError(f"Parent template replay failed: {key}", differences)
    return differences


def compare_beat_evidence(left, right):
    """Compare the *actual* two extractions, before discarding either trace.

    ppg_regular is intentionally separate: the full detector period, PPG peaks,
    R references, all unquantized paired beats, quality scores/masks and all
    parent templates must still match exactly. This function reports evidence;
    it does not grant permission to accept a previously uncertified runtime.
    """
    keys = sorted(set(left.evidence) | set(right.evidence))
    equal = {key: key in left.evidence and key in right.evidence
             and np.array_equal(left.evidence[key], right.evidence[key], equal_nan=True)
             for key in keys if key != "ppg_regular"}
    equal["reference"] = left.reference == right.reference
    equal["failure_reason"] = left.failure_reason == right.failure_reason
    return equal


def extract_recording(extract, signal_map):
    """Return all in-bounds 5×120 beats; never sample, normalize or fabricate.

    Waveforms are float16 only after quality decisions and template replay.
    Evidence retains float64 windows for certification. The caller can drop
    evidence after its checks to keep cache construction bounded in memory.
    Unusable signals are explicit empty sequences; invariant errors propagate.
    """
    with _LOCK:
        return _extract_recording(extract, signal_map)


def _extract_recording(extract, signal_map):
    original_stack, original_detector = extract._stack, extract.detect_ppg_beats
    stacks, detector, correlations = [], [], []

    def observe_stack(signal, centres, pre, post, fs):
        result = original_stack(signal, centres, pre, post, fs)
        if signal.shape[0] == 5 and fs == 500 and pre == .2 and post == 1.:
            stacks.append((signal, centres, result))
        return result

    def observe_detector(reference):
        original_correlate = np.correlate
        def observe_correlate(left, right, *args, **kwargs):
            result = original_correlate(left, right, *args, **kwargs)
            # Retain references rather than inserting copies into the detector's
            # allocation sequence. Upstream subsequently normalizes the positive
            # lag half in-place; the captured zero is its original denominator.
            correlations.append((reference, left, result, float(result[len(left) - 1])))
            return result
        np.correlate = observe_correlate
        try:
            result = original_detector(reference)
        finally:
            np.correlate = original_correlate
        detector.append(result)
        return result

    extract._stack, extract.detect_ppg_beats = observe_stack, observe_detector
    try:
        output = extract.process_round(signal_map)
    except BeatIntegrityError:
        raise
    except (ValueError, IndexError, KeyError, TypeError, FloatingPointError, OverflowError) as error:
        return _empty(f"extraction_failure:{type(error).__name__}")
    finally:
        extract._stack, extract.detect_ppg_beats = original_stack, original_detector
    features = dict(output[0])
    templates = {key: np.asarray(value).copy() for key, value in zip(("ppg", "ecg", "acc"), output[1:])}
    if len(detector) != 1:
        raise BeatIntegrityError("Expected one upstream PPG detector invocation")
    ppg_peaks, period, ppg_regular = detector[0]
    evidence = {f"template_{key}": value for key, value in templates.items()}
    evidence.update(ppg_peaks=np.asarray(ppg_peaks, np.int64).copy(),
                    ppg_period=np.asarray(period, np.float64),
                    ppg_regular=np.asarray(ppg_regular, np.float64),
                    ecg_ok=np.asarray(features["ecg_ok"], np.int64),
                    ecg_guided=np.asarray(features["ecg_guided"], np.int64))
    if len(correlations) == 1:
        reference_input, decimated_filtered, autocorrelation, denominator = correlations[0]
        evidence.update(ppg_reference=np.asarray(reference_input).copy(),
                        ppg_filtered_100hz=np.asarray(decimated_filtered).copy(),
                        ppg_normalized_autocorrelation=np.asarray(autocorrelation[len(decimated_filtered) - 1:]).copy(),
                        ppg_autocorrelation_zero=np.asarray(denominator))
    if not features["ecg_ok"]:
        if stacks or templates["ecg"].any():
            raise BeatIntegrityError("Unavailable R reference unexpectedly has paired windows")
        return _empty("unavailable_r_reference", features, templates, evidence)
    if len(stacks) != 1:
        raise BeatIntegrityError("Expected exactly one whole-minute paired R stack")
    signal, candidates, result = stacks[0]
    if np.asarray(candidates).ndim != 1 or not np.issubdtype(np.asarray(candidates).dtype, np.integer):
        raise BeatIntegrityError("R candidates must be one-dimensional integer source indices")
    candidates = np.asarray(candidates, np.int64).copy()
    if len(candidates) > 1 and np.any(np.diff(candidates) <= 0):
        raise BeatIntegrityError("R candidates must be unique and strictly increasing")
    reference = "guided" if features["ecg_guided"] else "direct"
    if not isinstance(result, tuple):
        empty = _empty("no_in_bounds_windows", features, templates, evidence, reference)
        empty.candidate_r_samples = candidates
        return empty
    beats, centres = result
    if np.asarray(centres).ndim != 1 or not np.issubdtype(np.asarray(centres).dtype, np.integer):
        raise BeatIntegrityError("R crop references must be integer source indices")
    centres = np.asarray(centres, np.int64).copy()
    selected = (candidates >= 100) & (candidates + 500 <= signal.shape[-1])
    if not np.array_equal(centres, candidates[selected]):
        raise BeatIntegrityError("Upstream R boundary selection changed")
    expected = np.stack([signal[:, r - 100:r + 500] for r in centres])
    if not np.array_equal(beats, expected, equal_nan=True):
        raise BeatIntegrityError("Paired ECG/PPG channels lost their shared crop")
    if not np.isfinite(beats).all():
        return _empty("nonfinite_waveforms", features, templates, evidence, reference)
    median = np.median(beats[:, 1], axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        scores = np.asarray([np.corrcoef(beat, median)[0, 1] for beat in beats[:, 1]], np.float64)
    quality = scores > .7
    effective = quality if quality.sum() >= 3 else np.ones(len(quality), bool)
    scale = np.asarray([1., 1000., 1000., 1000., 1000.])[None, :, None]
    resampled = extract._resample(beats) * scale
    reconstructed = np.zeros_like(templates["ecg"])
    for view in range(5):
        indices = np.ones(len(centres), bool) if view == 0 else ((centres >= (view - 1) * 7500) & (centres < view * 7500))
        reconstructed[view] = (reconstructed[0] if view and indices.sum() < 3 else
                               extract._resample(extract._template(beats[indices], quality[indices])) * scale[0])
    if not np.array_equal(reconstructed, templates["ecg"], equal_nan=True):
        raise BeatIntegrityError("Observed individual windows do not reconstruct upstream templates")
    evidence.update(beats_500hz=np.asarray(beats).copy(), waveforms_100hz=resampled.copy(),
                    candidate_r_samples=candidates, r_samples=centres,
                    quality_scores=scores, quality_mask=quality, effective_mask=effective)
    with np.errstate(over="ignore", invalid="ignore"):
        stored = resampled.astype(np.float16)
    if not np.isfinite(stored).all():
        return _empty("float16_overflow", features, templates, evidence, reference)
    return BeatExtraction(stored, centres, np.flatnonzero(selected).astype(np.int64), candidates,
                          scores, quality, effective, reference, None, features, templates, evidence)
