"""Selection, alignment and provenance tests; no model fitting or inference."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from bp_monitor_report import neural_comparison as comparison


class ComparisonTests(unittest.TestCase):
    def test_ties_are_to_global_minimum_not_chained(self):
        scores = {'N01-01': 1.8e-9, 'N02-01': .9e-9, 'N03-01': 0.}
        self.assertEqual(comparison.choose(scores), 'N02-01')
        self.assertEqual(comparison.choose(dict(reversed(list(scores.items())))), 'N02-01')

    def test_alpha_ties_use_numeric_order_and_allow_endpoints(self):
        self.assertEqual(comparison.choose({10: 0., 9: 1., 2: 0.}), 2)
        self.assertEqual(comparison.choose({0: 0., 10: 1.}), 0)
        self.assertEqual(comparison.choose({0: 1., 10: 0.}), 10)
        with self.assertRaises(ValueError):
            comparison.choose({'N01-01': float('nan')})
        with self.assertRaises(ValueError):
            comparison.choose({})

    def test_seed_averaging_is_float64_and_requires_complete_finite_arrays(self):
        values = np.array([[[1e8, 0]], [[1, 0]], [[-1e8, 0]]], dtype=np.float32)
        saved, mean = comparison.ensemble(values, 1)
        self.assertEqual(saved.dtype, np.float64)
        self.assertEqual(mean[0, 0], 1 / 3)
        for malformed in (values[:2], values[:, :, :1], np.full((3, 1, 2), np.nan)):
            with self.assertRaises(ValueError):
                comparison.ensemble(malformed, 1)

    def test_scores_use_mean_predictions_and_preserve_seed_scores(self):
        values = np.array([[[1., -1.]], [[-1., 1.]], [[0., 0.]]])
        targets = {part: np.zeros((1, 2)) for part in ('train', 'validation')}
        score, mean = comparison.score_policy({part: values for part in targets}, [0, 1, 2], targets)
        self.assertEqual(score['ensemble']['validation']['weighted_MAE'], 0.)
        self.assertEqual(score['per_seed']['0']['validation']['weighted_MAE'], 1.)
        np.testing.assert_array_equal(mean['validation'], [[0., 0.]])

    def test_equal_row_counts_cannot_hide_reordered_ids_or_targets(self):
        canonical = {part + '_' + suffix: value for part in ('train', 'validation')
                     for suffix, value in {'ids': np.array(['a', 'b']),
                                           'subjects': np.array(['A', 'B']),
                                           'targets': np.array([[120., 70.], [130., 80.]])}.items()}
        comparison.aligned_metadata(canonical, canonical)
        for key in ('validation_ids', 'train_subjects', 'validation_targets'):
            altered = {name: value.copy() for name, value in canonical.items()}
            altered[key] = altered[key][::-1]
            with self.assertRaises(ValueError):
                comparison.aligned_metadata(altered, canonical)

    def test_acceptance_must_bind_current_completion_and_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary) / 'run'
            run.mkdir()
            payload = run / 'predictions.npz'
            payload.write_bytes(b'opaque fixture')
            (run / 'complete.json').write_text(json.dumps({'files': {
                payload.name: comparison.hash_file(payload)}}))
            receipt = Path(temporary) / 'verification.json'
            receipt.write_text(json.dumps({'status': 'passed', 'run': str(run),
                'complete_sha256': comparison.hash_file(run / 'complete.json')}))
            comparison.accepted_export(run, receipt)
            payload.write_bytes(b'altered')
            with self.assertRaisesRegex(ValueError, 'Changed source artifact'):
                comparison.accepted_export(run, receipt)
            (run / 'complete.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Stale acceptance'):
                comparison.accepted_export(run, receipt)

    def test_completion_cannot_reference_files_outside_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary) / 'run'
            run.mkdir()
            external = Path(temporary) / 'external'
            external.write_bytes(b'fixture')
            (run / 'complete.json').write_text(json.dumps({'files': {
                '../external': comparison.hash_file(external)}}))
            receipt = Path(temporary) / 'verification.json'
            receipt.write_text(json.dumps({'status': 'passed', 'run': str(run),
                'complete_sha256': comparison.hash_file(run / 'complete.json')}))
            with self.assertRaisesRegex(ValueError, 'Unsafe completion'):
                comparison.accepted_export(run, receipt)

    def test_preserves_historical_checkpoint_and_full_seed_inventory(self):
        architecture = {'planned_main_seeds': [0, 1, 2]}
        condition = {'new_report_candidate_policy': 'best_validation_selected', 'epochs': 32,
                     'policies': {'best_validation_selected': {'epochs_by_seed': {'0': 7, '1': 9, '2': 2}},
                                  'final': {'epochs_by_seed': {'0': 32, '1': 32, '2': 32}}}}
        item = {'seeds': [0, 1, 2], 'main_policy': 'best_validation_selected',
                'epochs': {'main': {'0': 7, '1': 9, '2': 2}, 'final': {'0': 32, '1': 32, '2': 32}}}
        comparison.validate_epochs(item, architecture, condition)
        item['epochs']['main']['0'] = 8
        with self.assertRaisesRegex(ValueError, 'Historical checkpoint changed'):
            comparison.validate_epochs(item, architecture, condition)


if __name__ == '__main__':
    unittest.main()
