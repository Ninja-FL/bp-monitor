"""Independent synthetic physiological and data-integrity BS2 checks."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from bp_monitor_att_fusion import beat_data, data, sampling

spec = importlib.util.spec_from_file_location("bs2_acceptance", ROOT / "scripts/verify_track1_att_fusion_bs2.py")
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


def fixture(name="train"):
    """Different lengths, missingness, qualities and known waveform delays."""
    counts = [73, 20, 0, 5, 40, 3]
    ids = tuple(f"synthetic_{i}" for i in range(len(counts)))
    subjects = tuple(f"subject_{i}" for i in range(len(counts)))
    generator = torch.Generator().manual_seed(9127)
    arrays = {"ppg": torch.randn((6, 5, 16, 120), generator=generator),
              "ecg": torch.randn((6, 5, 5, 120), generator=generator),
              "acc": torch.randn((6, 5, 3, 120), generator=generator),
              "tab": torch.randn((6, 309), generator=generator),
              "acc_sc": torch.randn((6, 7), generator=generator),
              "ecg_ok": torch.tensor([[1.], [1.], [0.], [1.], [1.], [1.]]),
              "y": torch.randn((6, 2), generator=generator)}
    arrays["ecg"][2] = 0
    arrays["acc"][2] = 0
    context = data.PreparedPartition(name, ids, subjects, arrays)
    records = {}
    for row, count in enumerate(counts):
        # Absolute centers include sub-10ms resolution and an irregular gap.
        centers = (603 + np.arange(count, dtype=np.int64) * 381)
        if count > 3:
            centers[3:] += 117
        windows = np.zeros((count, 5, 120), dtype=np.float16)
        if count:
            amplitude = 2. ** (np.arange(count) % 3)
            for channel, peak in enumerate((20, 30, 40, 50, 60)):
                windows[:, channel, peak] = amplitude
        scores = np.ones(count, dtype=np.float64)
        if row == 3:
            scores = np.array([np.nan, 0.7, 0.700001, 0.1, 0.6], dtype=np.float64)
        if row == 4:
            scores[::3] = 0.7
            scores[1] = np.nan
        if row == 5:
            windows[:, 4] = 7  # Constant channel remains available and normalizes to zero.
        quality = scores > 0.7
        fallback = bool(count and quality.sum() < 3)
        effective = np.ones(count, bool) if fallback else quality
        records[ids[row]] = beat_data.BeatRecord(
            recording_id=ids[row], subject_id=subjects[row], windows=windows,
            centers=centers, quality_scores=scores, quality_pass=quality,
            effective_mask=effective, available=bool(count),
            reference_mode="direct" if count else "unavailable", fallback=fallback,
            failure_reason=None if count else "unavailable_r_reference")
    return context, records, beat_data.prepare_beat_partition(context, records)


class IndependentBeatVerificationTests(unittest.TestCase):
    def test_uncommitted_shard_review_preserves_id_and_trace_limitations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            incidents, reviews = root / "incidents", root / "incident_reviews"
            incidents.mkdir()
            reviews.mkdir()
            arrays = incidents / "rejected_serialized.npz"
            metadata = arrays.with_suffix(".json")
            np.savez_compressed(arrays, rows=np.asarray([
                json.dumps({"ID": "synthetic", "subject_id": "subject"})]))
            event = {"accepted": False, "fingerprint": "fixed", "record_id": "synthetic",
                     "subject_id": "subject", "stage": "post_serialization_proof_check",
                     "evidence_kind": "uncommitted_serialized_subject_shard",
                     "raw_call_traces_available": False,
                     "original_call_evidence_sha256": verify.hash_file(arrays),
                     "details": {"policy": "two_independent_official_loads_exact_replay_v1"}}

            def save_review(value):
                verify.atomic_json(metadata, value)
                verify.atomic_json(reviews / "review.json", {
                    "status": "reviewed_for_guarded_reexecution", "fingerprint": "fixed",
                    "underlying_cause_resolved": False, "reason": "Uncommitted shard retained verbatim.",
                    "files": {str(path.relative_to(root)): verify.hash_file(path)
                              for path in (arrays, metadata)}})

            save_review(event)
            result = verify.incident_review_checks(root, "fixed", {"synthetic", "another"})
            self.assertEqual(result["rejected_event_stages"], {"post_serialization_proof_check": 1})
            self.assertEqual(result["post_serialization_events_without_raw_call_traces"], 1)
            for changed in ({"record_id": "another"}, {"subject_id": "different"}):
                save_review({**event, **changed})
                with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "identity differs"):
                    verify.incident_review_checks(root, "fixed", {"synthetic", "another"})
            save_review({**event, "raw_call_traces_available": True})
            with self.assertRaisesRegex(ValueError, "incomplete original-call traces"):
                verify.incident_review_checks(root, "fixed", {"synthetic"})

    def test_incident_review_checks_bind_rejected_events_and_explicit_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            incidents, reviews = root / "incidents", root / "incident_reviews"
            incidents.mkdir()
            reviews.mkdir()
            arrays = incidents / "synthetic_1.npz"
            np.savez_compressed(arrays, raw_a=np.zeros(3), raw_b=np.ones(3))
            metadata = arrays.with_suffix(".json")
            event = {"accepted": False, "fingerprint": "fixed", "record_id": "synthetic",
                     "original_call_evidence_sha256": verify.hash_file(arrays),
                     "details": {"policy": "two_independent_official_loads_exact_replay_v1", "call_count": 2}}
            verify.atomic_json(metadata, event)
            review = {"status": "reviewed_for_guarded_reexecution", "fingerprint": "fixed",
                      "underlying_cause_resolved": False, "reason": "Rejected raw mismatch retained; fresh two-pass check required.",
                      "files": {str(path.relative_to(root)): verify.hash_file(path) for path in (arrays, metadata)}}
            receipt = reviews / "review.json"
            verify.atomic_json(receipt, review)
            result = verify.incident_review_checks(root, "fixed", {"synthetic"})
            self.assertEqual(result["rejected_recording_events"], 1)
            self.assertEqual(result["technical_review_receipts"], 1)
            self.assertEqual(result["post_extraction_rejections_two_calls"], 1)
            self.assertEqual(result["raw_preflight_rejections_zero_calls"], 0)
            with self.assertRaisesRegex(ValueError, "Invalid technical"):
                verify.incident_review_checks(root, "different", {"synthetic"})
            original = arrays.read_bytes()
            arrays.write_bytes(original + b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify.incident_review_checks(root, "fixed", {"synthetic"})
            arrays.write_bytes(original)
            verify.atomic_json(metadata, {**event, "accepted": True})
            review["files"][str(metadata.relative_to(root))] = verify.hash_file(metadata)
            verify.atomic_json(receipt, review)
            with self.assertRaisesRegex(ValueError, "Rejected incident identity or status"):
                verify.incident_review_checks(root, "fixed", {"synthetic"})

    def test_guard_proof_binds_both_passes_raw_immutability_and_stored_values(self):
        stored = {"windows": np.arange(3 * 5 * 120, dtype=np.float16).reshape(3, 5, 120),
                  "centers": np.asarray([603, 984, 1365], dtype=np.int64)}
        hashes = {key: verify.extraction_array_hash(value) for key, value in stored.items()}
        raw = {"a": {"ECG": "raw-ecg", "PPG_IR_1": "raw-IR"},
               "b": {"ECG": "raw-ecg", "PPG_IR_1": "raw-IR"}}
        proof = {"status": "passed", "policy": "two_independent_official_loads_exact_replay_v1",
                 "pass_count": 2, "call_count": 2, "raw_before_hashes": raw,
                 "raw_digests": {key: verify.hash_json(value) for key, value in raw.items()},
                 "raw_after_each_call_hashes": {"a": copy.deepcopy(raw), "b": copy.deepcopy(raw)},
                 "raw_after_hashes": copy.deepcopy(raw),
                 "output_hashes": {"a": {**hashes, "evidence__beats": "same-unquantized"},
                                   "b": {**hashes, "evidence__beats": "same-unquantized"}},
                 "evidence_hashes": {"a": {"beats": "same-unquantized"}, "b": {"beats": "same-unquantized"}},
                 "stored_array_hashes": dict(hashes), "raw_arrays_exact_before": True,
                 "raw_arrays_unchanged": True, "underlying_runtime_cause_resolved": False}
        verify.check_guard_proof(proof, stored)
        for key in ("raw_after_hashes", "output_hashes", "evidence_hashes"):
            corrupt = copy.deepcopy(proof)
            corrupt[key]["b"][next(iter(corrupt[key]["b"]))] = "changed"
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify.check_guard_proof(corrupt, stored)
        for call in ("a", "b"):
            corrupt = copy.deepcopy(proof)
            corrupt["raw_after_each_call_hashes"][call]["b"]["ECG"] = "changed"
            with self.subTest(call=call), self.assertRaises(ValueError):
                verify.check_guard_proof(corrupt, stored)
        for key, value in (("pass_count", 1), ("call_count", 3), ("underlying_runtime_cause_resolved", True)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify.check_guard_proof({**proof, key: value}, stored)
        changed = {key: value.copy() for key, value in stored.items()}
        changed["windows"][0, 0, 0] = 1
        with self.assertRaisesRegex(ValueError, "Stored beat arrays differ"):
            verify.check_guard_proof(proof, changed)

    def test_full_pool_normalization_matches_independent_reference(self):
        context, records, partition = fixture()
        for row, rid in enumerate(context.ids):
            normalized, centers, original = verify.reference_pool(records[rid])
            np.testing.assert_array_equal(partition.waveforms[row], normalized)
            np.testing.assert_array_equal(partition.centers[row], centers)
            np.testing.assert_array_equal(partition.timestamps[row], centers / 500.)
            np.testing.assert_array_equal(partition.cache_indices[row], original)

    def test_delays_amplitude_ratios_and_original_gaps_survive_batching(self):
        context, records, partition = fixture()
        batch = beat_data.sample_beat_batch(partition, [1], training=False, view=0)
        verify.check_batch(partition, records, [1], batch)
        values = batch["beat_waveforms"][0, :20].numpy()
        peaks = np.argmax(values, axis=-1)
        np.testing.assert_array_equal(peaks - peaks[:, :1], np.tile([0, 10, 20, 30, 40], (20, 1)))
        amplitudes = np.ptp(values, axis=-1)
        np.testing.assert_allclose(amplitudes[1] / amplitudes[0], 2., rtol=1e-6)
        np.testing.assert_allclose(amplitudes[2] / amplitudes[0], 4., rtol=1e-6)
        self.assertAlmostEqual(float(batch["beat_timestamps"][0, 3] - batch["beat_timestamps"][0, 2]),
                               498 / 500.)
        self.assertEqual(float(batch["beat_timestamps"][0, 0]), 603 / 500.)
        self.assertFalse(bool(batch["beat_valid_mask"][0, 20:].any()))
        self.assertFalse(bool(batch["beat_waveforms"][0, 20:].any()))

    def test_missing_short_fallback_constant_channel_and_five_views(self):
        _, records, partition = fixture()
        expected = None
        for view in range(5):
            batch = beat_data.sample_beat_batch(partition, list(range(6)), training=False, view=view)
            counts = verify.check_batch(partition, records, list(range(6)), batch)
            self.assertEqual(counts, {"rows": 6, "unavailable": 1, "partial": 4, "full": 1})
            for key in ("beat_waveforms", "beat_timestamps", "beat_valid_mask", "beat_pool_indices"):
                if expected is not None:
                    self.assertTrue(torch.equal(batch[key], expected[key]))
            expected = batch
        self.assertEqual(int(expected["beat_valid_mask"][3].sum()), 5)  # All-beat fallback, not 1 strict pass.
        self.assertFalse(bool(expected["beat_waveforms"][5, :, 4].any()))
        self.assertFalse(bool(expected["beat_present"][2]))

    def test_training_matches_independent_uniform_mapping_and_context_rng(self):
        context, records, partition = fixture()
        generator = sampling.make_data_generator(2)
        reference_context = sampling.make_data_generator(2)
        beat_generator = beat_data.make_beat_generator(2)
        reference_beats = torch.Generator().manual_seed(40002)
        for indices in ([2, 1, 0, 5], [3, 4, 2, 0]):
            batch = beat_data.sample_beat_batch(partition, indices, training=True,
                context_generator=generator, beat_generator=beat_generator)
            expected_context = sampling.sample_batch(context, indices, training=True, generator=reference_context)
            uniforms = torch.rand((len(indices), 32), dtype=torch.float64, generator=reference_beats).numpy()
            verify.check_context_batch(batch, expected_context)
            verify.check_batch(partition, records, indices, batch, uniforms=uniforms)
        self.assertTrue(torch.equal(generator.get_state(), reference_context.get_state()))
        self.assertTrue(torch.equal(beat_generator.get_state(), reference_beats.get_state()))

    def test_inference_between_training_batches_does_not_consume_rng(self):
        _, _, partition = fixture()
        context_generator = sampling.make_data_generator(0)
        beat_generator = beat_data.make_beat_generator(0)
        before = [context_generator.get_state().clone(), beat_generator.get_state().clone(), torch.get_rng_state().clone()]
        for view in range(5):
            beat_data.sample_beat_batch(partition, [0, 2], training=False, view=view,
                context_generator=context_generator, beat_generator=beat_generator)
        after = [context_generator.get_state(), beat_generator.get_state(), torch.get_rng_state()]
        self.assertTrue(all(torch.equal(left, right) for left, right in zip(before, after)))

    def test_independent_verifier_catches_wrong_time_channel_pair_and_padding(self):
        _, records, partition = fixture()
        for field, index, value in (("beat_timestamps", (0, 0), 1.0),
                                    ("beat_waveforms", (0, 0, 1, 30), 0.0),
                                    ("beat_valid_mask", (0, 31), True),
                                    ("beat_centers", (0, 0), 600)):
            batch = beat_data.sample_beat_batch(partition, [1], training=False, view=0)
            batch[field][index] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Independent"):
                verify.check_batch(partition, records, [1], batch)

    def test_saved_generator_states_replay_next_batch_exactly(self):
        _, _, partition = fixture()
        context_generator = sampling.make_data_generator(1)
        beat_generator = beat_data.make_beat_generator(1)
        beat_data.sample_beat_batch(partition, [4, 0], training=True,
            context_generator=context_generator, beat_generator=beat_generator)
        states = context_generator.get_state().clone(), beat_generator.get_state().clone()
        expected = beat_data.sample_beat_batch(partition, [1, 2, 3], training=True,
            context_generator=context_generator, beat_generator=beat_generator)
        fresh_context, fresh_beats = torch.Generator(), torch.Generator()
        fresh_context.set_state(states[0])
        fresh_beats.set_state(states[1])
        actual = beat_data.sample_beat_batch(partition, [1, 2, 3], training=True,
            context_generator=fresh_context, beat_generator=fresh_beats)
        verify.check_context_batch(actual, expected)

    def test_normalization_uses_unselected_beats_before_sampling(self):
        context, records, partition = fixture()
        record = records[context.ids[0]]
        selected = verify.reference_indices(len(record.centers))
        unselected = next(index for index in range(len(record.centers)) if index not in selected)
        before = beat_data.sample_beat_batch(partition, [0], training=False, view=0)
        record.windows[unselected, :, 20] = 1000
        prepared_again = beat_data.prepare_beat_partition(context, records)
        after = beat_data.sample_beat_batch(prepared_again, [0], training=False, view=0)
        self.assertTrue(torch.equal(before["beat_centers"], after["beat_centers"]))
        self.assertFalse(torch.equal(before["beat_waveforms"], after["beat_waveforms"]))
        verify.check_batch(prepared_again, records, [0], after)


if __name__ == "__main__":
    unittest.main()
