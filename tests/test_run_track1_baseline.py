"""Small CPU-only checks for the baseline runner's experiment bookkeeping.

Run with: python -m unittest discover -s tests -v
"""

import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.io import savemat
import torch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_track1_baseline.py"
SPEC = importlib.util.spec_from_file_location("run_track1_baseline", SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class SubjectSplitTests(unittest.TestCase):
    def test_split_is_reproducible_disjoint_and_complete(self):
        subjects = [f"subject_{i:03d}" for i in range(23)]
        train, validation = runner.split_subjects(subjects, 0.2, 42)
        self.assertEqual(
            (train, validation), runner.split_subjects(list(reversed(subjects)), 0.2, 42)
        )
        self.assertEqual(len(validation), 5)
        self.assertFalse(set(train) & set(validation))
        self.assertEqual(sorted(train + validation), subjects)
        self.assertNotEqual(validation, runner.split_subjects(subjects, 0.2, 43)[1])

    def test_zero_fraction_preserves_all_subjects(self):
        self.assertEqual(runner.split_subjects(["b", "a"], 0, 42), (["a", "b"], []))

    def test_invalid_or_empty_partition_is_rejected(self):
        for subjects, fraction in [([], 0), (["a"], 0.1), (["a", "b"], -0.1),
                                   (["a", "b"], 1.0)]:
            with self.subTest(subjects=subjects, fraction=fraction):
                with self.assertRaises(ValueError):
                    runner.split_subjects(subjects, fraction, 42)


class MetricTests(unittest.TestCase):
    def test_record_weighting_and_bp_column_order(self):
        metrics = runner.MetricAccumulator()
        # Uneven batches must not contribute equally. Coordinates are DBP, SBP.
        metrics.update(torch.tensor([[1.0, 10.0], [3.0, 20.0]], requires_grad=True),
                       torch.zeros((2, 2)), 2.0)
        metrics.update(torch.tensor([[8.0, 30.0]]), torch.zeros((1, 2)), 8.0)
        result = metrics.result()
        self.assertEqual(result["records"], 3)
        self.assertAlmostEqual(result["loss"], 4.0)
        self.assertAlmostEqual(result["dbp_mae"], 4.0)
        self.assertAlmostEqual(result["sbp_mae"], 20.0)
        self.assertAlmostEqual(result["weighted_mae"], 13.6)

    def test_errors_are_absolute_differences_from_targets(self):
        metrics = runner.MetricAccumulator()
        metrics.update(torch.tensor([[70.0, 130.0], [85.0, 110.0]]),
                       torch.tensor([[75.0, 120.0], [80.0, 120.0]]), 0.0)
        result = metrics.result()
        self.assertAlmostEqual(result["dbp_mae"], 5.0)
        self.assertAlmostEqual(result["sbp_mae"], 10.0)
        self.assertAlmostEqual(result["weighted_mae"], 8.0)

    def test_empty_metrics_are_rejected(self):
        with self.assertRaises(ValueError):
            runner.MetricAccumulator().result()


class BatchSamplerTests(unittest.TestCase):
    def test_every_record_occurs_once_without_singleton_batch(self):
        for size, batch_size in [(2, 16), (3, 16), (16, 16), (17, 16), (33, 16),
                                 (34, 16), (3, 2), (5, 2), (8, 3)]:
            with self.subTest(size=size, batch_size=batch_size):
                sampler = runner.NonSingletonBatchSampler(
                    size, batch_size, torch.Generator().manual_seed(42)
                )
                batches = list(sampler)
                self.assertEqual(len(batches), len(sampler))
                self.assertEqual(sorted(i for batch in batches for i in batch), list(range(size)))
                self.assertTrue(all(2 <= len(batch) <= batch_size + 1 for batch in batches))
                if size == 17 and batch_size == 16:
                    self.assertEqual([len(batch) for batch in batches], [17])

    def test_seed_reproduces_order_and_epochs_reshuffle(self):
        left = runner.NonSingletonBatchSampler(33, 16, torch.Generator().manual_seed(123))
        right = runner.NonSingletonBatchSampler(33, 16, torch.Generator().manual_seed(123))
        first_epoch = list(left)
        self.assertEqual(first_epoch, list(right))
        self.assertNotEqual(first_epoch, list(left))

    def test_unsupported_single_example_training_is_rejected(self):
        for size, batch_size in [(0, 16), (1, 16), (10, 1)]:
            with self.subTest(size=size, batch_size=batch_size):
                with self.assertRaises(ValueError):
                    runner.NonSingletonBatchSampler(size, batch_size, torch.Generator())


class TargetStatisticsTests(unittest.TestCase):
    def test_float_cuff_averages_record_weighting_and_training_subjects_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            # int16 cuff values are SBP, DBP. Adjacent means include half units.
            savemat(root / "train_a.mat", {"sbpdbp": np.array(
                [[100, 60], [101, 61], [104, 64]], dtype=np.int16
            )})
            savemat(root / "train_b.mat", {"sbpdbp": np.array(
                [[110, 70], [115, 75]], dtype=np.int16
            )})
            # An extreme held-out subject must not affect training statistics.
            savemat(root / "held_out.mat", {"sbpdbp": np.array(
                [[200, 120], [240, 160]], dtype=np.int16
            )})
            mean, std = runner.target_statistics([root / "train_a.mat", root / "train_b.mat"])
            expected = np.array([[60.5, 100.5], [62.5, 102.5], [72.5, 112.5]])
            np.testing.assert_allclose(mean, expected.mean(axis=0))
            np.testing.assert_allclose(std, expected.std(axis=0))

    def test_constant_targets_have_usable_scale(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "subject.mat"
            savemat(path, {"sbpdbp": np.array([[120, 80], [120, 80]])})
            mean, std = runner.target_statistics([path])
            self.assertEqual(mean, [80.0, 120.0])
            self.assertEqual(std, [1.0, 1.0])


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.sample = self.root / "Sample_Submission.csv"
        self.output = self.root / "submission.csv"
        self.write_sample(["record_b", "record_a"])

    def write_sample(self, ids):
        with self.sample.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["ID", "Predicted_SBP", "Predicted_DBP"])
            writer.writerows((record_id, 116, 75.6) for record_id in ids)

    def test_preserves_template_order_and_writes_sbp_before_dbp(self):
        count = runner.write_submission(
            self.output, ["record_a", "record_b"], [[80.34, 120.76], [70.26, 110.64]], self.sample
        )
        self.assertEqual(count, 2)
        with self.output.open(newline="") as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(reader.fieldnames, ["ID", "Predicted_SBP", "Predicted_DBP"])
            rows = list(reader)
        self.assertEqual(rows, [
            {"ID": "record_b", "Predicted_SBP": "110.6", "Predicted_DBP": "70.3"},
            {"ID": "record_a", "Predicted_SBP": "120.8", "Predicted_DBP": "80.3"},
        ])

    def test_nonfinite_and_malformed_predictions_are_rejected(self):
        for predictions in [[[80, float("nan")], [70, 110]],
                            [[80, 120], [70, float("inf")]], [[80, 120]], [80, 120]]:
            with self.subTest(predictions=predictions):
                with self.assertRaises(ValueError):
                    runner.write_submission(self.output, ["record_a", "record_b"],
                                            predictions, self.sample)
                self.assertFalse(self.output.exists())

    def test_duplicate_missing_and_unexpected_prediction_ids_are_rejected(self):
        for ids in [["record_a", "record_a"], ["record_a"],
                    ["record_a", "unexpected"], ["record_a", "record_b", "unexpected"]]:
            with self.subTest(ids=ids):
                with self.assertRaises(ValueError):
                    runner.write_submission(self.output, ids, [[80, 120]] * len(ids), self.sample)
                self.assertFalse(self.output.exists())

    def test_duplicate_template_ids_are_rejected(self):
        self.write_sample(["record_a", "record_a"])
        with self.assertRaises(ValueError):
            runner.write_submission(self.output, ["record_a"], [[80, 120]], self.sample)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
