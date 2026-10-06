"""Physical-unit, morphology, quality, and missing-data tests for PPG features."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bp_monitor.features.ppg import (
    DEFAULTS, BEAT_NAMES, FEATURE_NAMES, _pulse_features, _ratio, _summary,
    _widths, apg_landmarks, extract_ppg, feature_definitions,
)


def waveform(fs=500, seconds=16):
    phase = np.arange(fs * seconds, dtype=np.float64) / fs % 1
    return phase ** 3 * (1 - phase) ** 9 * 10000


class PulseGeometryTests(unittest.TestCase):
    def test_triangle_interpolated_widths_and_seconds_area(self):
        fs = 500
        peak = 100
        cycle = np.r_[np.arange(peak) / peak, np.linspace(1, 0, 401)]
        first = np.r_[np.full(peak, 5.0), np.full(401, -1.25)]
        values, _ = _pulse_features(cycle, peak, first, np.zeros(501), fs, DEFAULTS)
        self.assertAlmostEqual(values["pulse_duration_s"], 1.0)
        self.assertAlmostEqual(values["rise_time_s"], .2)
        self.assertAlmostEqual(values["area_s"], .5)
        self.assertAlmostEqual(values["rising_area_fraction"], .2)
        for percent in (25, 50, 75):
            fraction = 1 - percent / 100
            self.assertAlmostEqual(values[f"width_{percent}_rising_s"], .2 * fraction)
            self.assertAlmostEqual(values[f"width_{percent}_falling_s"], .8 * fraction)
            self.assertAlmostEqual(values[f"width_{percent}_falling_rising_ratio"], 4)
        self.assertAlmostEqual(values["slope_max_per_s"], 5)
        self.assertAlmostEqual(values["slope_min_per_s"], -1.25)
        self.assertTrue(np.isnan(values["apg_b_a_ratio"]))
        self.assertTrue(np.isnan(values["notch_phase"]))

    def test_fractional_crossings_not_rounded_to_sample(self):
        left, right = _widths(np.array([0, .4, 1, .6, 0]), 2, .5, 10)
        self.assertAlmostEqual(left, (1 - .1 / .6) / 10)
        self.assertAlmostEqual(right, (1 + .1 / .6) / 10)

    def test_apg_missing_extrema_never_replaced_with_zero_index(self):
        self.assertEqual(apg_landmarks(np.zeros(100), 35, 20, 45), dict.fromkeys("abcde"))
        apg = np.zeros(100)
        apg[10], apg[25] = 5, -3
        points = apg_landmarks(apg, 35, 20, 45)
        self.assertEqual(points["a"], 10)
        self.assertEqual(points["b"], 25)
        self.assertIsNone(points["c"])
        self.assertIsNone(points["d"])
        self.assertIsNone(points["e"])

    def test_apg_landmark_order_and_search_window(self):
        apg = np.zeros(100)
        apg[[10, 25, 40, 46, 55, 80]] = [5, -3, 1, -2, 4, 20]
        points = apg_landmarks(apg, 35, 20, 43)
        self.assertEqual(points, dict(a=10, b=25, c=40, d=46, e=55))

    def test_zero_denominators_and_aggregate_minimum(self):
        self.assertTrue(np.isnan(_ratio(1, 1e-13, 1e-12)))
        self.assertTrue(np.isnan(_summary([1, 2, np.nan], 3)[0]))
        self.assertEqual(_summary([1, 2, 3, np.nan], 3), (2, 1))


class RecordingTests(unittest.TestCase):
    def test_schema_is_fixed_complete_and_unique(self):
        defs = feature_definitions()
        self.assertEqual(len(defs), 89)
        self.assertEqual(len(set(FEATURE_NAMES)), len(FEATURE_NAMES))
        for row in defs:
            self.assertEqual(set(row), {"name", "definition", "units", "prerequisites", "aggregation", "source"})
        values, _, _ = extract_ppg(waveform())
        self.assertEqual(list(values), list(FEATURE_NAMES))
        self.assertFalse(any(np.isinf(value) for value in values.values()))

    def test_polarity_preserves_shape_and_indices(self):
        values, diag, debug = extract_ppg(waveform(), return_debug=True)
        inverse, inverse_diag, _ = extract_ppg(-waveform())
        self.assertEqual(diag["polarity"], -inverse_diag["polarity"])
        self.assertEqual(diag["pulses"], inverse_diag["pulses"])
        np.testing.assert_allclose(list(values.values()), list(inverse.values()), equal_nan=True)
        self.assertGreater(diag["valid_count"], 10)
        for pulse in diag["pulses"]:
            self.assertLessEqual(500, pulse["onset"])
            self.assertLess(pulse["end"], len(waveform()) - 500)
            self.assertLess(pulse["onset"], pulse["peak"])
            self.assertLess(pulse["peak"], pulse["end"])
            self.assertLessEqual(pulse["upslope"], pulse["peak"])
        self.assertEqual(len(debug["filtered"]), len(waveform()))

    def test_sampling_rate_consistency_including_derivative_units(self):
        low, _, _ = extract_ppg(waveform(250), fs=250)
        high, _, _ = extract_ppg(waveform(500), fs=500)
        for feature in ("pulse_duration_s", "rise_time_s", "area_s", "slope_max_per_s",
                        "slope_min_per_s", "apg_a_per_s2", "apg_b_per_s2"):
            with self.subTest(feature=feature):
                key = feature + "__median"
                self.assertTrue(np.isfinite(low[key]))
                np.testing.assert_allclose(low[key], high[key], rtol=.05, atol=.006)

    def test_amplitude_offset_invariance_and_separate_raw_statistics(self):
        values, _, _ = extract_ppg(waveform())
        scaled, _, _ = extract_ppg(7 * waveform() + 30)
        for feature in BEAT_NAMES:
            with self.subTest(feature=feature):
                np.testing.assert_allclose(values[feature + "__median"], scaled[feature + "__median"], rtol=1e-7, atol=1e-7, equal_nan=True)
        self.assertAlmostEqual(scaled["raw_std"], 7 * values["raw_std"])

    def test_welch_hz_and_power_fractions(self):
        fs = 500
        t = np.arange(fs * 20) / fs
        values, _, _ = extract_ppg(np.sin(2 * np.pi * 1.25 * t), fs)
        self.assertEqual(values["dominant_frequency_0p5_3p5_hz"], 1.25)
        self.assertEqual(values["dominant_frequency_0p5_8_hz"], 1.25)
        self.assertAlmostEqual(sum(value for key, value in values.items() if key.startswith("power_fraction_")), 1)
        self.assertGreater(values["power_fraction_1_2"], .99)
        self.assertTrue(0 <= values["spectral_entropy"] <= 1)

    def test_invalid_channels_retained_with_diagnostics(self):
        nonfinite = waveform()
        nonfinite[100] = np.nan
        for x, reason in ((None, "missing"), (np.ones(30000), "constant"),
                          (nonfinite, "nonfinite"), (np.ones(3), "too_short")):
            with self.subTest(reason=reason):
                values, diag, _ = extract_ppg(x)
                self.assertEqual(diag["reason"], reason)
                self.assertEqual(diag["pulses"], [])
                self.assertEqual(values["available"], 0)
                self.assertEqual(set(values), set(FEATURE_NAMES))
                self.assertTrue(np.isnan(values["pulse_duration_s__median"]))

    def test_debug_request_does_not_change_features(self):
        plain, d1, debug1 = extract_ppg(waveform())
        full, d2, debug2 = extract_ppg(waveform(), return_debug=True)
        np.testing.assert_allclose(list(plain.values()), list(full.values()), equal_nan=True)
        self.assertEqual(d1, d2)
        self.assertEqual(debug1, {})
        self.assertIn("filtered", debug2)


if __name__ == "__main__":
    unittest.main()
