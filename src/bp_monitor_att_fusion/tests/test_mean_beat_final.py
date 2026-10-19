"""Frozen full-data orchestration safety and submission checks."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from bp_monitor_att_fusion import mean_beat_final as final
from bp_monitor_hybrid import blending


class FinalPipelineTests(unittest.TestCase):
    def test_configuration_is_frozen_and_retains_selected_float_weight(self):
        config = final.configuration()
        self.assertEqual(config['settings']['blend_weight'], float(np.arange(0, 1.01, .1)[7]))
        self.assertEqual(config['settings']['total_updates'], 3135)
        self.assertEqual(config['settings']['scheduled_steps_per_fit'], 1824)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'changed.yaml'
            path.write_text(final.CONFIG.read_text() + '\n# changed\n')
            with self.assertRaisesRegex(ValueError, 'frozen'):
                final.configuration(path)

    def test_completed_output_rejects_source_or_payload_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            payload = path / 'prediction.txt'
            payload.write_text('unchanged')
            manifest = final.seal({'status': 'complete', 'method': final.METHOD,
                'source_hashes': final.sources(), 'files': final.inventory(path)})
            final.atomic_json(path / 'complete.json', manifest)
            final.verify_completed(path)
            payload.write_text('corrupted')
            with self.assertRaisesRegex(ValueError, 'inventory'):
                final.verify_completed(path)

    def test_fresh_prediction_output_required_before_any_model_is_loaded(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(final, 'verify_completed') as check:
            with self.assertRaisesRegex(ValueError, 'exists'):
                final.predict('/unused', temporary)
            check.assert_not_called()

    def test_submission_keeps_upstream_stage_order_rounding_and_weight(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_root = root / 'raw'
            data_root.mkdir()
            run = root / 'run'
            (run / 'prepared').mkdir(parents=True)
            (run / 'prepared/manifest.json').write_text('{}')
            rows = 401
            frame = pd.DataFrame({'ID': [f'test_{i:04}' for i in range(rows)],
                'pid': [f'p{i//4}' for i in range(rows)], 'round': np.arange(rows) % 4 + 1})
            frame[['ID']].to_csv(data_root / 'Sample_Submission.csv', index=False)
            train = pd.DataFrame({'ID': ['a1','a2','b1','b2'], 'pid':['a','a','b','b'],
                'round':[1,2,1,2], 'sbp':[118.,122.,138.,142.], 'dbp':[68.,72.,78.,82.]})
            neural = np.full((5, rows, 2), [130., 80.], dtype=np.float32)
            gbm = np.full((5, rows, 2), [120., 70.], dtype=np.float64)
            weight = float(np.arange(0, 1.01, .1)[7])
            config = {'settings': {'blend_weight':weight}, 'paths': {'data_root':str(data_root)}}
            prepared = {'test_frame':frame, 'preprocessing':{'bp_center':[130.,75.], 'bp_scale':12.}}
            calibration = blending.fit_calibration(train)
            final._write_final(root/'final', config, prepared, neural, np.zeros((5,5,rows,2),np.float32),
                gbm, calibration, {'status':'passed'}, run)
            with np.load(root/'final/test_predictions.npz', allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['stage_blend_raw'], np.full((rows,2),[127.,77.]))
                values = saved['stage_blend_round_corrected']
                high = saved['stage_blend_high_bp']
                centre = np.asarray(calibration['centre'])
                np.testing.assert_array_equal(high,np.where(values>centre,centre+1.3*(values-centre),values))
                for name,expected in [('sub_blend.csv',values),('sub_blend_aami.csv',high)]:
                    table = pd.read_csv(root/'final'/name)
                    self.assertEqual(table.ID.tolist(),frame.ID.tolist())
                    np.testing.assert_array_equal(table[['Predicted_SBP','Predicted_DBP']],np.round(expected,2))
            with self.assertRaisesRegex(ValueError,'exists'):
                final._write_final(root/'final',config,prepared,neural,np.zeros((5,5,rows,2)),gbm,calibration,{},run)

    def test_output_inventory_rejects_symlinks(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)
            (path/'data').write_text('source')
            (path/'alias').symlink_to(path/'data')
            with self.assertRaisesRegex(ValueError,'Symbolic'):
                final.inventory(path)


if __name__=='__main__':
    unittest.main()
