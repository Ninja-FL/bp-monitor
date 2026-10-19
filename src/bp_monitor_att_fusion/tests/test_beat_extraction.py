"""BS2 synthetic contracts; original scientific source remains untouched."""
from types import SimpleNamespace
import unittest
import pickle
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bp_monitor_att_fusion.beat_extraction import (
    BeatIntegrityError, compare_beat_evidence, extract_recording,
    ParentReplayError, evidence_hashes, scalar_differences, validate_parent,
)


def synthetic_extractor(signal, centres, guided=False, available=True):
    module = SimpleNamespace()
    def stack(sig, references, pre, post, fs):
        before, after = int(pre * fs), int(post * fs)
        keep = references[(references - before >= 0) & (references + after <= sig.shape[-1])]
        if not len(keep):
            return np.zeros((0, sig.shape[0], before + after))
        positions = keep[:, None] + np.arange(-before, after)[None, :]
        return sig[:, positions].transpose(1, 0, 2), keep
    def resample(value):
        return value.reshape(*value.shape[:-1], 120, 5).mean(axis=-1)
    def template(beats, keep):
        if not len(beats):
            return np.zeros(beats.shape[1:])
        return (beats[keep] if keep.sum() >= 3 else beats).mean(axis=0)
    module._stack, module._resample, module._template = stack, resample, template
    def detect(ref):
        corr = np.correlate(ref[::5], ref[::5], "full")[len(ref[::5]) - 1:]
        corr /= corr[0] + 1e-12
        return centres, .8, float(corr[80])
    module.detect_ppg_beats = detect
    def process(signal_map):
        _, _, regular = module.detect_ppg_beats(signal[1])
        features = {"ecg_ok": int(available), "ecg_guided": int(guided), "ppg_regular": regular}
        ecg = np.zeros((5, 5, 120), np.float32)
        if available:
            result = module._stack(signal, centres, .2, 1., 500)
            if isinstance(result, tuple):
                beats, references = result
                median = np.median(beats[:, 1], axis=0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    quality = np.asarray([np.corrcoef(beat, median)[0, 1] > .7 for beat in beats[:, 1]])
                scale = np.array([1., 1000., 1000., 1000., 1000.])[:, None]
                ecg[0] = resample(template(beats, quality)) * scale
                for view in range(1, 5):
                    indices = (references >= (view - 1) * 7500) & (references < view * 7500)
                    ecg[view] = resample(template(beats[indices], quality[indices])) * scale if indices.sum() >= 3 else ecg[0]
        return features, np.zeros((5, 16, 120), np.float32), ecg, np.zeros((5, 3, 120), np.float32)
    module.process_round = process
    return module


def paired_signal():
    centres = np.array([1000, 2000, 3000], np.int64)
    signal = np.zeros((5, 4500), np.float64)
    # Explicit five-sample bins: ECG at time zero and PPG at 100/200/300/400 ms.
    for reference, amplitude in zip(centres, (1., 2., 4.)):
        signal[0, reference:reference + 5] = amplitude
        for channel, delay in enumerate((50, 100, 150, 200), 1):
            signal[channel, reference + delay:reference + delay + 5] = amplitude * channel / 1000
    return signal, centres


class BeatExtractionTests(unittest.TestCase):
    def test_parent_rejection_survives_worker_exception_transport(self):
        original = ParentReplayError("scalar replay failed", [{"feature": "ppg_regular", "absolute_difference": 1e-6}])
        restored = pickle.loads(pickle.dumps(original))
        self.assertIsInstance(restored, ParentReplayError)
        self.assertEqual(str(restored), str(original))
        self.assertEqual(restored.differences, original.differences)

    def test_aligned_channel_order_delay_and_amplitudes_survive_storage(self):
        signal, centres = paired_signal()
        original = signal.copy()
        result = extract_recording(synthetic_extractor(signal, centres), {})
        self.assertEqual(result.waveforms.dtype, np.float16)
        self.assertEqual(result.waveforms.shape, (3, 5, 120))
        np.testing.assert_array_equal(result.r_samples, centres)
        np.testing.assert_array_equal(result.timestamps, centres / 500.)
        np.testing.assert_array_equal(result.source_order, np.arange(3))
        np.testing.assert_array_equal(result.waveforms.argmax(axis=-1), np.tile([20, 30, 40, 50, 60], (3, 1)))
        np.testing.assert_array_equal(result.waveforms.max(axis=-1), np.array([1., 2., 4.])[:, None] * [1, 1, 2, 3, 4])
        np.testing.assert_array_equal(signal, original)
        self.assertTrue(result.quality_mask.all())
        self.assertFalse(result.quality_fallback)

    def test_boundary_rejection_retains_original_source_positions_and_gaps(self):
        signal, centres = paired_signal()
        candidates = np.r_[50, centres, 4100]
        result = extract_recording(synthetic_extractor(signal, candidates), {})
        np.testing.assert_array_equal(result.r_samples, centres)
        np.testing.assert_array_equal(result.source_order, [1, 2, 3])
        np.testing.assert_array_equal(result.candidate_r_samples, candidates)

    def test_constant_ir_has_nan_quality_and_uses_all_beats(self):
        signal, centres = paired_signal()
        signal[1] = 0
        result = extract_recording(synthetic_extractor(signal, centres, guided=True), {})
        self.assertTrue(np.isnan(result.quality_scores).all())
        self.assertFalse(result.quality_mask.any())
        self.assertTrue(result.effective_mask.all())
        self.assertTrue(result.quality_fallback)
        self.assertEqual(result.reference, "guided")

    def test_one_or_two_good_beats_still_use_all_inbounds(self):
        signal, centres = paired_signal()
        for count in (1, 2):
            result = extract_recording(synthetic_extractor(signal, centres[:count]), {})
            self.assertTrue(result.quality_mask.all())
            self.assertTrue(result.effective_mask.all())
            self.assertTrue(result.quality_fallback)

    def test_unavailable_reference_does_not_fabricate_beats(self):
        signal, centres = paired_signal()
        result = extract_recording(synthetic_extractor(signal, centres, available=False), {})
        self.assertEqual(result.failure_reason, "unavailable_r_reference")
        self.assertEqual(result.waveforms.shape, (0, 5, 120))
        self.assertEqual(result.reference, "unavailable")

    def test_no_complete_window_is_explicit_empty(self):
        signal, _ = paired_signal()
        result = extract_recording(synthetic_extractor(signal, np.array([50, 4100])), {})
        self.assertEqual(result.failure_reason, "no_in_bounds_windows")
        np.testing.assert_array_equal(result.candidate_r_samples, [50, 4100])

    def test_duplicate_or_decreasing_r_indices_stop_without_repair(self):
        signal, centres = paired_signal()
        for invalid in (np.r_[centres, centres[-1]], centres[::-1]):
            with self.assertRaisesRegex(BeatIntegrityError, "unique and strictly increasing"):
                extract_recording(synthetic_extractor(signal, invalid), {})

    def test_failure_restores_every_observer(self):
        signal, centres = paired_signal()
        module = synthetic_extractor(signal, centres)
        original_stack, original_detector, original_correlate = module._stack, module.detect_ppg_beats, np.correlate
        def failure(_):
            module.detect_ppg_beats(signal[1])
            raise ValueError("unusable signal")
        module.process_round = failure
        result = extract_recording(module, {})
        self.assertEqual(result.failure_reason, "extraction_failure:ValueError")
        self.assertIs(module._stack, original_stack)
        self.assertIs(module.detect_ppg_beats, original_detector)
        self.assertIs(np.correlate, original_correlate)

    def test_integrity_errors_are_not_reclassified_as_signal_failures(self):
        signal, centres = paired_signal()
        module = synthetic_extractor(signal, centres)
        def failure(_):
            raise BeatIntegrityError("fatal")
        module.process_round = failure
        with self.assertRaisesRegex(BeatIntegrityError, "fatal"):
            extract_recording(module, {})

    def test_nonfinite_and_float16_overflow_are_empty(self):
        signal, centres = paired_signal()
        for value, reason in ((np.nan, "nonfinite_waveforms"), (1e9, "float16_overflow")):
            broken = signal.copy()
            broken[4, centres[0] + 200] = value
            result = extract_recording(synthetic_extractor(broken, centres), {})
            self.assertEqual(result.failure_reason, reason)
            self.assertEqual(result.waveforms.shape, (0, 5, 120))

    def test_scalar_change_is_distinct_from_operational_evidence(self):
        signal, centres = paired_signal()
        module = synthetic_extractor(signal, centres)
        first, second = extract_recording(module, {}), extract_recording(module, {})
        self.assertTrue(all(compare_beat_evidence(first, second).values()))
        self.assertEqual(evidence_hashes(first), evidence_hashes(second))
        second.features["ppg_regular"] += 1e-6
        second.evidence["ppg_regular"] += 1e-6
        self.assertEqual(scalar_differences(second.features, first.features)[0]["feature"], "ppg_regular")
        self.assertTrue(all(compare_beat_evidence(first, second).values()))
        second.evidence["r_samples"][0] += 1
        self.assertFalse(compare_beat_evidence(first, second)["r_samples"])

    def test_parent_guard_retains_original_arrays_and_does_not_widen_tolerance(self):
        signal, centres = paired_signal()
        result = extract_recording(synthetic_extractor(signal, centres), {})
        stored = dict(result.features)
        self.assertEqual(validate_parent(result, stored, result.templates), [])
        result.features["ppg_regular"] += 1e-12
        self.assertEqual(len(validate_parent(result, stored, result.templates)), 1)
        result.features["ppg_regular"] += 1e-7
        before = evidence_hashes(result)
        with self.assertRaises(ParentReplayError) as raised:
            validate_parent(result, stored, result.templates)
        self.assertEqual(raised.exception.differences[0]["feature"], "ppg_regular")
        self.assertEqual(evidence_hashes(result), before)
        self.assertIn("beats_500hz", result.evidence)
        self.assertIn("ppg_normalized_autocorrelation", result.evidence)

    def test_parent_guard_rejects_changed_templates_even_if_scalar_features_match(self):
        signal, centres = paired_signal()
        result = extract_recording(synthetic_extractor(signal, centres), {})
        parent = {key: value.copy() for key, value in result.templates.items()}
        parent["ecg"][0, 0, 0] += .01
        with self.assertRaisesRegex(ParentReplayError, "template replay failed"):
            validate_parent(result, result.features, parent)


if __name__ == "__main__":
    unittest.main()
