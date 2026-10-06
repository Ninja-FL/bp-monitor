"""Reader isolation and physical/timing invariants for multimodal features."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import savemat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor.data.track1 import ACC_CHANNELS, PPG_CHANNELS, load_subject, load_targets
from bp_monitor.features.modalities import (
    _rr_values,
    extract_demographics,
    extract_ecg,
    extract_motion,
    extract_pat,
    feature_definitions,
    pat_feature_definitions,
)


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "0007.mat"
        self.mat = {
            "data": {
                "round2_20250203000000_1": {"PPG_IR_1": np.arange(70), "ECG": np.arange(61), "Acc_x": np.arange(15)},
                "round1_20250203000000_0": {"PPG_IR_1": np.arange(71), "ECG": np.arange(63), "Acc_x": np.arange(17)},
            },
            "DemoInfo": {"age": "43", "sex": "unknown", "height": "170", "weight": "65", "medicationToday": "yes", "userName": "excluded"},
            "sbpdbp": np.array([[180, 90], [190, 100], [200, 110]], dtype=np.uint8),
        }
        savemat(self.path, self.mat)

    def test_identity_order_native_lengths_missing_channels(self):
        records = load_subject(self.path)
        self.assertEqual([r["id"] for r in records], ["subject_0007_1", "subject_0007_2"])
        self.assertEqual(records[0]["subject_id"], "0007")
        self.assertEqual(records[0]["signals"]["PPG_IR_1"].size, 71)
        self.assertEqual(records[0]["signals"]["ECG"].size, 63)
        self.assertEqual(records[0]["signals"]["Acc_x"].size, 17)
        self.assertEqual(records[0]["signals"]["PPG_R_1"].size, 0)
        self.assertEqual(records[0]["signal_errors"]["PPG_R_1"], "missing_channel")
        self.assertEqual(records[0]["signals"]["ECG"].dtype, np.float64)
        self.assertEqual(set(records[0]["demographics"]), {"age", "sex", "height", "weight"})

    def test_cuffs_are_float_averaged_and_inventory_is_strict(self):
        labels = load_targets(self.path, load_subject(self.path))
        self.assertEqual(labels, [{"id": "subject_0007_1", "SBP": 185.0, "DBP": 95.0}, {"id": "subject_0007_2", "SBP": 195.0, "DBP": 105.0}])
        with self.assertRaisesRegex(ValueError, "inventory mismatch"):
            load_targets(self.path, 3)
        with self.assertRaisesRegex(ValueError, "identities"):
            load_targets(self.path, [{"id": "wrong"}])

    def test_feature_input_does_not_load_cuffs_or_other_metadata(self):
        from bp_monitor.data import track1
        with patch.object(track1, "loadmat", wraps=track1.loadmat) as mocked:
            first = load_subject(self.path)
            self.assertEqual(mocked.call_args.kwargs["variable_names"], ["data", "DemoInfo"])
        self.mat["sbpdbp"][:] = 1
        self.mat["DemoInfo"]["medicationToday"] = "no"
        savemat(self.path, self.mat)
        second = load_subject(self.path)
        for a, b in zip(first, second):
            self.assertEqual(a["demographics"], b["demographics"])
            for name in a["signals"]:
                np.testing.assert_array_equal(a["signals"][name], b["signals"][name])

    def test_missing_demo_and_unreadable_input(self):
        self.mat.pop("DemoInfo")
        savemat(self.path, self.mat)
        self.assertTrue(all(v is None for v in load_subject(self.path)[0]["demographics"].values()))
        with self.assertRaises(ValueError):
            load_subject(self.path.parent / "absent.mat")
        self.mat["data"] = {"invalid": 1}
        savemat(self.path, self.mat)
        with self.assertRaisesRegex(ValueError, "No recording rounds"):
            load_subject(self.path)

    def test_real_records_match_official_loader(self):
        data_root = ROOT / "data" / "bhi-2026-data-challenge-competition-track1"
        paths = sorted((data_root / "train").glob("*.mat"))
        if not paths:
            self.skipTest("Competition data not installed")
        spec = importlib.util.spec_from_file_location("official_track1_parity", data_root / "Data_Loader.py")
        official = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(official)
        for path in (paths[0], paths[len(paths) // 2], paths[-1]):
            records = load_subject(path)
            labels = load_targets(path, records)
            reference = official.load_subject_segments(str(path), channels=PPG_CHANNELS + ["ECG"])
            self.assertEqual([r["id"] for r in records], [r["file_id"] for r in reference])
            for record, target, old in zip(records, labels, reference):
                self.assertEqual(target["SBP"], old["sbp"])
                self.assertEqual(target["DBP"], old["dbp"])
                demo = extract_demographics(record["demographics"])
                np.testing.assert_allclose([demo["demo_age_years"], demo["demo_sex_male"], demo["demo_height_cm"], demo["demo_weight_kg"]], old["demos"])
                self.assertEqual(record["signals"]["ECG"].size, 30000)
                self.assertEqual(record["signals"]["Acc_x"].size, 6000)


class ModalityTests(unittest.TestCase):
    def test_ecg_gaussian_peaks_and_polarity_have_known_timing(self):
        for fs in (250, 500):
            time = np.arange(12 * fs) / fs
            peaks = np.arange(0.5, 12, 1)
            ecg = np.sum(np.exp(-0.5 * ((time[:, None] - peaks[None, :]) / 0.012) ** 2), axis=1)
            outputs = []
            for polarity in (1, -1):
                values, diag, debug = extract_ecg(ecg * polarity, fs, {}, return_debug=True)
                self.assertEqual(values["ecg_available"], 1)
                self.assertEqual(len(diag["r_peaks"]), 10)
                np.testing.assert_allclose(np.asarray(diag["r_peaks"]) / fs, peaks[1:-1], atol=1 / fs)
                self.assertAlmostEqual(values["ecg_heart_rate_bpm"], 60, places=8)
                self.assertAlmostEqual(values["ecg_rr_s__median"], 1)
                self.assertAlmostEqual(values["ecg_rmssd_s"], 0)
                self.assertEqual(debug["filtered"].size, time.size)
                outputs.append(diag["r_peaks"])
            self.assertEqual(outputs[0], outputs[1])

    def test_rr_rmssd_never_bridges_missing_or_invalid_intervals(self):
        rr = np.array([1.0, 1.1, 1.2, 3.0, 0.7, 0.8, 0.9])
        peaks = np.rint(np.r_[0, rr.cumsum()] * 1000).astype(int)
        values = _rr_values(peaks, 1000, {})
        self.assertEqual(values["ecg_valid_rr_count"], 6)
        self.assertAlmostEqual(values["ecg_detection_coverage"], 6 / 7)
        self.assertAlmostEqual(values["ecg_rmssd_s"], 0.1, places=8)
        self.assertAlmostEqual(values["ecg_rr_std_s"], np.std(rr[rr < 2], ddof=1))

    def test_pat_known_delays_unique_pairing_and_no_realignment(self):
        fs = 500
        peaks = [500, 1000, 1500, 2000]
        pulses = [{"onset": r + 100, "upslope": r + 150, "peak": r + 200, "end": r + 400} for r in peaks]
        duplicate = {"onset": 620, "upslope": 660, "peak": 710, "end": 920}
        values, diag = extract_pat(pulses + [duplicate], peaks, fs, {})
        self.assertEqual(values["pat_matched_count"], 4)
        self.assertAlmostEqual(values["pat_match_coverage"], 0.8)
        self.assertAlmostEqual(values["pat_onset_s__median"], 0.2)
        self.assertAlmostEqual(values["pat_upslope_s__median"], 0.3)
        self.assertAlmostEqual(values["pat_peak_s__median"], 0.4)
        self.assertEqual(diag["failure_reasons"]["r_peak_already_used"], 1)
        shifted = [{key: value + 50 for key, value in pulse.items()} for pulse in pulses]
        shifted_values, _ = extract_pat(shifted, peaks, fs, {})
        self.assertAlmostEqual(shifted_values["pat_onset_s__median"], 0.3)
        partial, _ = extract_pat(pulses, peaks[:2], fs, {})
        self.assertEqual(partial["pat_matched_count"], 2)
        self.assertTrue(np.isnan(partial["pat_onset_s__median"]))

    def test_pat_immediate_preceding_peak_and_delay_bounds(self):
        pulse = {"onset": 1000, "upslope": 1050, "peak": 1100, "end": 1300}
        values, _ = extract_pat([pulse], [800, 990], 500, {"min_aggregate_values": 1})
        # Do not skip a too-close preceding R to choose an older, plausible R.
        self.assertEqual(values["pat_matched_count"], 0)
        values, _ = extract_pat([pulse], [975], 500, {"min_aggregate_values": 1})
        self.assertAlmostEqual(values["pat_onset_s__median"], 0.05)

    def test_unavailable_ecg_and_unknown_demographics_stay_missing(self):
        for ecg in ([], np.zeros(3000), np.full(3000, np.nan), np.ones(4)):
            values, diag, _ = extract_ecg(ecg, 500, {})
            self.assertEqual(values["ecg_available"], 0)
            self.assertTrue(np.isnan(values["ecg_rr_s__median"]))
            self.assertEqual(diag["r_peaks"], [])
            self.assertIsNotNone(diag["reason"])
        demo = extract_demographics({"sex": "unrecorded", "age": -1, "height": "170", "weight": 68})
        self.assertTrue(np.isnan(demo["demo_sex_male"]))
        self.assertTrue(np.isnan(demo["demo_age_years"]))
        self.assertAlmostEqual(demo["demo_bmi_kg_m2"], 68 / 1.7**2)

    def test_motion_centering_native_derivative_and_zero_unavailability(self):
        fs = 100
        t = np.arange(1000) / fs
        signals = {"Acc_x": 10 + 2 * t, "Acc_y": np.ones(1000) * 20, "Acc_z": np.ones(1000) * -7}
        values, diag = extract_motion(signals, fs, {})
        self.assertTrue(diag["available"])
        self.assertAlmostEqual(values["motion_jerk_rms"], 2.0, places=10)
        self.assertAlmostEqual(values["motion_centered_magnitude_rms"], np.std(2 * t[100:-100]))
        zeros, diag = extract_motion({name: np.zeros(1000) for name in ACC_CHANNELS}, fs, {})
        self.assertEqual(zeros["motion_available"], 0)
        self.assertTrue(np.isnan(zeros["motion_x_std"]))
        self.assertEqual(diag["reason"], "entirely_zero_accelerometry")
        incomplete, diag = extract_motion({"Acc_x": t}, fs, {})
        self.assertEqual(incomplete["motion_available"], 0)
        self.assertTrue(np.isfinite(incomplete["motion_x_std"]))
        self.assertTrue(np.isnan(incomplete["motion_jerk_rms"]))

    def test_registry_matches_outputs_without_duplicate_names(self):
        all_definitions = feature_definitions() + pat_feature_definitions()
        names = [item["name"] for item in all_definitions]
        self.assertEqual(len(names), len(set(names)))
        for item in all_definitions:
            self.assertEqual(set(item), {"name", "definition", "units", "prerequisites", "aggregation", "source"})
        values = extract_ecg([], 500, {})[0] | extract_demographics({}) | extract_motion({}, 100, {})[0] | extract_pat([], [], 500, {})[0]
        self.assertEqual(set(values), set(names))


if __name__ == "__main__":
    unittest.main()
