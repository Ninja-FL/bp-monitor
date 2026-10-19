"""Actual perturbations must fail two-load cache acceptance without retries."""
import copy
from pathlib import Path
import pickle
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bp_monitor_att_fusion import beat_guard as guard
from bp_monitor_att_fusion.beat_extraction import extract_recording, evidence_hashes, array_digest
from bp_monitor_att_fusion.tests.test_beat_extraction import paired_signal, synthetic_extractor


class BeatGuardTests(unittest.TestCase):
    def setUp(self):
        self.signal, self.centres = paired_signal()
        self.extract = synthetic_extractor(self.signal, self.centres)
        self.parent = extract_recording(self.extract, {})
        self.a = {"ECG": np.zeros(30000, np.float32), "PPG_IR_1": np.full(30000, 55479000., np.float32)}
        self.b = {key: value.copy() for key, value in self.a.items()}

    def run_guard(self):
        return guard.guarded_extract(self.extract, self.a, self.b, self.parent.features, self.parent.templates)

    def test_pass_has_two_calls_full_proof_and_restores_observers(self):
        original = (self.extract._stack, self.extract.detect_ppg_beats, np.correlate)
        with patch.object(guard, "extract_recording", wraps=extract_recording) as observed:
            result, proof = self.run_guard()
        self.assertEqual(observed.call_count, 2)
        self.assertEqual(proof["pass_count"], 2)
        self.assertEqual(proof["raw_before_hashes"], proof["raw_after_each_call_hashes"]["a"])
        self.assertEqual(proof["raw_before_hashes"], proof["raw_after_each_call_hashes"]["b"])
        self.assertEqual(proof["evidence_hashes"]["a"], proof["evidence_hashes"]["b"])
        self.assertEqual(proof["output_hashes"]["a"], proof["output_hashes"]["b"])
        self.assertEqual(original, (self.extract._stack, self.extract.detect_ppg_beats, np.correlate))
        self.assertTrue(guard.validate_guard_proof(proof, guard._stored_arrays(result), evidence_hashes(result)))

    def test_actual_single_float32_bit_change_in_second_input_is_rejected_before_calls(self):
        self.b["PPG_IR_1"][20734:20735].view(np.uint32)[0] ^= np.uint32(0x200)
        self.assertEqual(float(self.b["PPG_IR_1"][20734]) - float(self.a["PPG_IR_1"][20734]), -2048.)
        with patch.object(guard, "extract_recording", wraps=extract_recording) as observed:
            with self.assertRaises(guard.GuardedExtractionError) as caught:
                self.run_guard()
        self.assertEqual(observed.call_count, 0)
        self.assertEqual(caught.exception.details["call_count"], 0)
        self.assertIn("raw_a_before__PPG_IR_1", caught.exception.evidence)
        self.assertIn("raw_b_before__PPG_IR_1", caught.exception.evidence)

    def test_shared_inputs_are_not_independent_reloads(self):
        self.b = self.a
        with self.assertRaisesRegex(guard.GuardedExtractionError, "preflight"):
            self.run_guard()

    def test_internal_first_call_perturbation_retains_both_outputs_and_never_retries(self):
        calls = []
        def inject(extract, raw):
            calls.append(1)
            original = self.signal[1, self.centres[0] + 50]
            if len(calls) == 1:
                self.signal[1, self.centres[0] + 50] += .001
            try:
                return extract_recording(extract, raw)
            finally:
                self.signal[1, self.centres[0] + 50] = original
        with patch.object(guard, "extract_recording", side_effect=inject):
            with self.assertRaises(guard.GuardedExtractionError) as caught:
                self.run_guard()
        self.assertEqual(len(calls), 2)
        error = caught.exception
        self.assertTrue(error.details["raw_arrays_unchanged"])
        self.assertFalse(error.details["output_array_comparison"]["evidence__beats_500hz"])
        self.assertIn("output_a__evidence__beats_500hz", error.evidence)
        self.assertIn("output_b__evidence__beats_500hz", error.evidence)
        self.assertIn("a", error.details["parent_errors"])

    def test_waveform_correlation_timestamp_and_source_order_changes_are_rejected(self):
        for changed in ("waveform", "correlation", "timestamps", "source_order", "feature_missingness"):
            calls = []
            def inject(extract, raw):
                result = extract_recording(extract, raw)
                calls.append(1)
                if len(calls) == 1:
                    if changed == "waveform":
                        result.evidence["beats_500hz"][0, 1, 1] += .0001
                    elif changed == "correlation":
                        result.evidence["ppg_normalized_autocorrelation"][1] += 1e-7
                    elif changed == "timestamps":
                        result.r_samples[0] += 1
                    elif changed == "source_order":
                        result.source_order[0] += 1
                    else:
                        result.features["ppg_regular"] = np.nan
                return result
            with self.subTest(changed=changed), patch.object(guard, "extract_recording", side_effect=inject):
                with self.assertRaises(guard.GuardedExtractionError):
                    self.run_guard()
            self.assertEqual(len(calls), 2)

    def test_consistently_changed_outputs_still_fail_historical_parent_anchor(self):
        def inject(extract, raw):
            result = extract_recording(extract, raw)
            result.features["ppg_regular"] += 1e-6
            result.evidence["ppg_regular"] += 1e-6
            return result
        with patch.object(guard, "extract_recording", side_effect=inject):
            with self.assertRaises(guard.GuardedExtractionError) as caught:
                self.run_guard()
        self.assertTrue(all(caught.exception.details["output_array_comparison"].values()))
        self.assertEqual(set(caught.exception.details["parent_errors"]), {"a", "b"})

    def test_raw_mutation_is_detected_even_if_second_call_restores_it(self):
        calls = []
        original = self.a["PPG_IR_1"][20734].copy()
        def inject(extract, raw):
            calls.append(1)
            if len(calls) == 1:
                self.a["PPG_IR_1"][20734] -= 2048.
            else:
                self.a["PPG_IR_1"][20734] = original
            return extract_recording(extract, raw)
        with patch.object(guard, "extract_recording", side_effect=inject):
            with self.assertRaises(guard.GuardedExtractionError) as caught:
                self.run_guard()
        self.assertFalse(caught.exception.details["raw_arrays_unchanged"])
        self.assertEqual(caught.exception.details["raw_after_call_b_hashes"], caught.exception.details["raw_before_hashes"])
        self.assertNotEqual(caught.exception.details["raw_after_call_a_hashes"], caught.exception.details["raw_before_hashes"])

    def test_unavailable_r_reference_is_accepted_with_matching_parent(self):
        self.extract = synthetic_extractor(self.signal, self.centres, available=False)
        self.parent = extract_recording(self.extract, {})
        result, proof = self.run_guard()
        self.assertEqual(result.waveforms.shape, (0, 5, 120))
        self.assertEqual(proof["missing_reason"], "unavailable_r_reference")
        self.assertTrue(guard.validate_guard_proof(proof, guard._stored_arrays(result)))

    def test_historical_extraction_failure_retained_but_new_failure_rejected(self):
        def fail(_):
            raise ValueError("unusable signal")
        self.extract.process_round = fail
        result, proof = guard.guarded_extract(self.extract, self.a, self.b, {"failed": 1}, {})
        self.assertEqual(proof["missing_reason"], "extraction_failure:ValueError")
        self.assertTrue(guard.validate_guard_proof(proof, guard._stored_arrays(result)))
        with self.assertRaises(guard.GuardedExtractionError):
            self.run_guard()

    def test_exception_is_pickle_safe_with_original_arrays(self):
        self.b["PPG_IR_1"][20734] -= 2048.
        with self.assertRaises(guard.GuardedExtractionError) as caught:
            self.run_guard()
        restored = pickle.loads(pickle.dumps(caught.exception))
        self.assertEqual(restored.details, caught.exception.details)
        self.assertEqual(str(restored), str(caught.exception))
        self.assertEqual({k: array_digest(v) for k, v in restored.evidence.items()},
                         {k: array_digest(v) for k, v in caught.exception.evidence.items()})

    def test_corrupt_saved_proof_or_arrays_are_rejected(self):
        result, proof = self.run_guard()
        arrays = guard._stored_arrays(result)
        mutations = [lambda p: p.update(pass_count=1),
                     lambda p: p.update(underlying_runtime_cause_resolved=True),
                     lambda p: p["raw_after_each_call_hashes"]["a"]["a"].update(ECG="0" * 64),
                     lambda p: p["evidence_hashes"]["b"].update(ppg_period="0" * 64),
                     lambda p: p["stored_array_hashes"].update(windows="0" * 64)]
        for mutation in mutations:
            altered = copy.deepcopy(proof)
            mutation(altered)
            with self.assertRaises(ValueError):
                guard.validate_guard_proof(altered, arrays)
        arrays["windows"][0, 0, 0] += 1.
        with self.assertRaises(ValueError):
            guard.validate_guard_proof(proof, arrays)


if __name__ == "__main__":
    unittest.main()
