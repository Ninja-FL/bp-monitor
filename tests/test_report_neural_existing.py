import numpy as np
import unittest
from pathlib import Path
import tempfile

from bp_monitor_report.neural_existing import Bindings, align, earliest_best, hash_file, prohibit_updates


class ExistingNeuralTest(unittest.TestCase):
    def test_historical_selection_retains_earliest_tolerance_tie(self):
        self.assertEqual(earliest_best([5.0, 5.0 - 0.5e-9, 5.0 - 2e-9, 5.0 - 2.5e-9]), 3)


    def test_alignment_preserves_float32_values_and_manifest_order(self):
        original = np.array([[125.125, 75.25], [145.5, 95.75]], dtype=np.float32)
        actual = align(original, ["b", "a"], ["a", "b"])
        self.assertEqual(actual.dtype, np.float32)
        self.assertTrue(np.array_equal(actual, original[[1, 0]]))
        self.assertTrue(np.array_equal(original, np.array([[125.125, 75.25], [145.5, 95.75]], dtype=np.float32)))


    def test_alignment_rejects_duplicate_or_different_population(self):
        for source, target in [(["a", "a"], ["a", "b"]), (["a", "b"], ["a", "test"]), (["a", "b"], ["a", "a"])]:
            with self.subTest(source=source, target=target), self.assertRaises(ValueError):
                align(np.ones((2, 2)), source, target)


    def test_optimization_guard_restores_original_method(self):
        import torch
        original = torch.optim.AdamW.step
        with prohibit_updates(), self.assertRaisesRegex(RuntimeError, "prohibited"):
            torch.optim.AdamW.step(None)
        self.assertIs(torch.optim.AdamW.step, original)

    def test_manifest_bound_dependency_remains_bound_on_repeat(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "observer.py"
            path.write_text("accepted source")
            bindings = Bindings({"files": []})
            with self.assertRaisesRegex(ValueError, "No historical binding"):
                bindings.file(path)
            first = bindings.file(path, hash_file(path))
            self.assertEqual(bindings.file(path), first)
            path.write_text("changed source")
            with self.assertRaisesRegex(ValueError, "changed"):
                bindings.file(path)


if __name__ == "__main__":
    unittest.main()
