"""Check upstream parity and shared-mask handling without training any model."""
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from bp_monitor_att_fusion.data import PreparedPartition
from bp_monitor_att_fusion.sampling import sample_batch
from bp_monitor_hybrid.runtime import load_upstream
from bp_monitor_report.matched_fusion import forward_sampled


ROOT = Path(__file__).resolve().parents[3]


class MatchedFusionAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        upstream = load_upstream(ROOT / "data/bhi-2026-data-challenge-competition-track1")
        torch.manual_seed(8123)
        cls.model = upstream.fusion.FusionNet(309, 7).eval()
        arrays = {"ppg": torch.randn(3, 5, 16, 120), "ecg": torch.randn(3, 5, 5, 120),
                  "acc": torch.randn(3, 5, 3, 120), "tab": torch.randn(3, 309),
                  "acc_sc": torch.randn(3, 7), "ecg_ok": torch.tensor([[1.], [0.], [1.]]),
                  "y": torch.randn(3, 2)}
        cls.partition = PreparedPartition("validation", ("a_1", "a_2", "b_1"), ("a", "a", "b"), arrays)

    def test_sampled_adapter_matches_unchanged_upstream_for_all_views(self):
        for view in range(5):
            sampled = sample_batch(self.partition, [0, 1, 2], training=False, view=view)
            original = {key: value[:, view] if key in ("ppg", "ecg", "acc") else value
                        for key, value in self.partition.arrays.items()}
            with torch.inference_mode(), patch.object(torch, "rand", side_effect=AssertionError("Unexpected modality dropout")):
                expected = self.model(original)
                actual = forward_sampled(self.model, sampled)
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-7)

    def test_external_missing_masks_remove_waveform_influence_without_second_draw(self):
        sampled = sample_batch(self.partition, [0, 1, 2], training=False, view=0)
        sampled["present"][:, 1:] = False
        changed = dict(sampled)
        for field in ("ppg_morph", "ecg_r", "ppg_r", "acc", "acc_sc"):
            changed[field] = sampled[field] * 10 + 20
        with torch.inference_mode(), patch.object(torch, "rand", side_effect=AssertionError("Second modality mask draw")):
            expected = forward_sampled(self.model, sampled)
            actual = forward_sampled(self.model, changed)
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
