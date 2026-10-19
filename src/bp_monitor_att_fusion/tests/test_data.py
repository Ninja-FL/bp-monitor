"""Synthetic tests for the isolated M2 adapter; no participant files are read."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_att_fusion import data
from bp_monitor_hybrid.runtime import hash_file, hash_json, load_upstream


class DataAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        # Only import-time names are needed. No scientific loader is replaced
        # in production, and no data are read through this test-only stub.
        (cls.root / "Data_Loader.py").write_text(
            "ACC_CHANNELS = []\nPPG_CHANNELS = []\n"
            "def load_subject_segments(*args, **kwargs):\n"
            "    raise AssertionError('Unit tests must not read participant data')\n")
        cls.upstream = load_upstream(cls.root)
        cls.columns = data._schemas(cls.upstream)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        columns = list(dict.fromkeys(self.upstream.common.DEMO + self.upstream.common.SIGNAL))
        self.frame = pd.DataFrame({name: np.arange(7, dtype=float) + index / 10
                                   for index, name in enumerate(columns)})
        self.frame["ID"] = ["subject_0001_1", "subject_0001_2", "subject_0002_1",
                            "subject_0002_2", "subject_0003_1", "subject_0003_2", "subject_0004_1"]
        self.frame["pid"] = ["0001", "0001", "0002", "0002", "0003", "0003", "0004"]
        self.frame["split"] = ["train"] * 6 + ["test"]
        self.frame["sbp"] = [111.25, 123.5, 136.75, 149.0, 170.0, 180.0, np.nan]
        self.frame["dbp"] = [60.0, 72.25, 84.5, 96.75, 110.0, 120.0, np.nan]
        self.frame["ecg_ok"] = [1, 1, 0, 0, 1, 0, 0]
        self.frame["ecg_guided"] = [0, 1, 0, 0, 0, 0, 0]
        self.frame["failed"] = [0, 0, 0, 1, 0, 0, 0]
        self.frame.loc[3, self.upstream.fusion.TAB_SIGNAL] = np.nan
        # This column must remain undefined when validation has valid values.
        self.frame.loc[:3, "IR_rise"] = np.nan
        generator = np.random.default_rng(123)
        self.templates = {key: generator.normal(size=(7, 5, channels, 120)).astype(np.float16).astype(np.float32)
                          for key, channels in data.WAVE_CHANNELS.items()}
        self.templates["ecg"][0] = 0
        self.templates["ecg"][0, :, 0, 20] = 2
        self.templates["ecg"][0, :, 1:, 40] = 3
        self.templates["ecg"][0, 3] = self.templates["ecg"][0, 0]
        self.templates["acc"][1] = 0  # Usable ECG does not imply nonzero ACC.
        for key in ("ecg", "acc"):
            self.templates[key][[2, 3, 5, 6]] = 0
        self.templates["ppg"][3] = 0
        self.frozen = {"schema_version": 1,
                       "train_ids": self.frame["ID"].tolist()[:4], "train_subjects": ["0001", "0002"],
                       "validation_ids": self.frame["ID"].tolist()[4:6], "validation_subjects": ["0003"]}
        self.expected = {"train": {"subjects": 2, "recordings": 4},
                         "validation": {"subjects": 1, "recordings": 2}}
        self.inputs = self.make_inputs()

    def make_inputs(self, frame=None, templates=None):
        frame = self.frame if frame is None else frame
        templates = self.templates if templates is None else templates
        indices = data._partition_indices(frame, self.frozen, self.expected)
        return data.VerifiedInputs(self.root, {"test_fixture": "synthetic"}, {}, frame, templates, indices)

    def test_normalization_matches_untouched_upstream_exactly(self):
        state = data.fit_preprocessing(self.inputs)
        train_frame, train_templates = self.inputs.partition("train")
        _, stats = self.upstream.fusion.make_arrays(train_frame, train_templates)
        for name in ("train", "validation"):
            frame, templates = self.inputs.partition(name)
            expected, _ = self.upstream.fusion.make_arrays(frame, templates, stats)
            actual = data.transform_partition(self.inputs, name, state)
            self.assertEqual(actual.ids, tuple(self.frozen[f"{name}_ids"]))
            for key in expected:
                if key != "y":
                    self.assertTrue(torch.equal(actual.arrays[key], expected[key]), key)
            centered = ((frame[["sbp", "dbp"]].to_numpy(dtype=float)
                         - train_frame[["sbp", "dbp"]].mean().to_numpy(dtype=np.float32)) / 12).astype(np.float32)
            np.testing.assert_array_equal(actual.arrays["y"].numpy(), centered)
        self.assertEqual(data.transform_partition(self.inputs, "train", state).arrays["tab"].shape, (4, 309))

    def test_training_statistics_do_not_read_validation_values_or_targets(self):
        state = data.fit_preprocessing(self.inputs)
        altered = self.frame.copy(deep=True)
        altered.loc[4:5, self.columns["tab"]] = 99999
        altered.loc[4:5, ["sbp", "dbp"]] = -99999
        self.assertEqual(state, data.fit_preprocessing(self.make_inputs(frame=altered)))
        train = self.frame.iloc[:4]
        tab = train[self.columns["tab"]].astype(float)
        index = self.columns["tab"].index("age")
        self.assertEqual(state["stats"]["tab"]["mean"][index], tab["age"].mean())
        self.assertEqual(state["stats"]["tab"]["std_plus_epsilon"][index], tab["age"].std(ddof=1) + 1e-6)
        self.assertEqual(state["bp_center"], train[["sbp", "dbp"]].mean().to_numpy(dtype=np.float32).astype(float).tolist())

    def test_saved_preprocessing_roundtrip_and_missing_column(self):
        state = data.fit_preprocessing(self.inputs)
        serialized = json.dumps(state, allow_nan=False)
        loaded = json.loads(serialized)
        index = self.columns["tab"].index("IR_rise")
        self.assertIsNone(loaded["stats"]["tab"]["mean"][index])
        self.assertIsNone(loaded["stats"]["tab"]["std_plus_epsilon"][index])
        for name in ("train", "validation"):
            before = data.transform_partition(self.inputs, name, state)
            after = data.transform_partition(self.inputs, name, loaded)
            for key in before.arrays:
                self.assertTrue(torch.equal(before.arrays[key], after.arrays[key]))
            self.assertTrue(torch.equal(after.arrays["tab"][:, index], torch.zeros(len(after.ids))))
        train = data.transform_partition(self.inputs, "train", loaded)
        missing_index = 159 + self.columns["missing_indicators"].index("IR_rise")
        self.assertTrue(torch.equal(train.arrays["tab"][:, missing_index], torch.ones(4)))

    def test_wave_timing_and_quarter_fallback_survive_preprocessing(self):
        prepared = data.transform_partition(self.inputs, "train", data.fit_preprocessing(self.inputs))
        pair = prepared.arrays["ecg"]
        self.assertEqual(tuple(pair.shape), (4, 5, 5, 120))
        self.assertEqual(int(pair[0, 0, 0].argmax()), 20)
        self.assertEqual(int(pair[0, 0, 1].argmax()), 40)
        self.assertTrue(torch.equal(pair[0, 3], pair[0, 0]))
        self.assertEqual(prepared.ids, tuple(self.frozen["train_ids"]))

    def test_missing_failed_and_zero_acc_rows_are_retained(self):
        prepared = data.transform_partition(self.inputs, "train", data.fit_preprocessing(self.inputs))
        self.assertEqual(len(prepared.ids), 4)
        self.assertEqual(prepared.arrays["ecg_ok"].flatten().tolist(), [1, 1, 0, 0])
        self.assertEqual(float(prepared.arrays["ecg"][2:].abs().sum()), 0)
        self.assertEqual(float(prepared.arrays["acc"][1].abs().sum()), 0)
        self.assertEqual(float(prepared.arrays["ppg"][3].abs().sum()), 0)
        self.assertTrue(all(torch.isfinite(value).all() for value in prepared.arrays.values()))

    def test_id_join_reorders_frame_and_templates_together(self):
        order = np.array([6, 3, 0, 5, 1, 4, 2])
        shuffled = self.make_inputs(self.frame.iloc[order].reset_index(drop=True),
                                   {key: value[order] for key, value in self.templates.items()})
        for name in ("train", "validation"):
            expected_frame, expected_templates = self.inputs.partition(name)
            actual_frame, actual_templates = shuffled.partition(name)
            pd.testing.assert_frame_equal(actual_frame, expected_frame)
            for key in expected_templates:
                np.testing.assert_array_equal(actual_templates[key], expected_templates[key])
        self.assertEqual(data.fit_preprocessing(self.inputs), data.fit_preprocessing(shuffled))

    def test_partition_outputs_cannot_mutate_parent(self):
        frame, templates = self.inputs.partition("train")
        frame.loc[0, "sbp"] = -100
        templates["ecg"][0] = -100
        self.assertEqual(self.inputs._frame.iloc[0]["sbp"], 111.25)
        self.assertEqual(self.inputs._templates["ecg"][0, 0, 0, 20], 2)

    def test_test_partition_is_forbidden(self):
        with self.assertRaisesRegex(ValueError, "inventory-only"):
            self.inputs.partition("test")
        with self.assertRaisesRegex(ValueError, "inventory-only"):
            data.transform_partition(self.inputs, "test", data.fit_preprocessing(self.inputs))

    def test_state_rejects_changed_identity_order_scale_and_corruption(self):
        original = data.fit_preprocessing(self.inputs)
        mutations = [lambda s: s["identity"].update(changed=True),
                     lambda s: s["columns"]["targets"].reverse(),
                     lambda s: s.update(bp_scale=13),
                     lambda s: s.update(training_ids_sha256="wrong"),
                     lambda s: s["stats"]["tab"]["mean"].__setitem__(0, 42)]
        for mutate in mutations:
            state = copy.deepcopy(original)
            mutate(state)
            with self.subTest(state=state["bp_scale"]), self.assertRaises(ValueError):
                data.transform_partition(self.inputs, "validation", state)

    def test_state_rejects_invalid_numbers_even_with_updated_checksum(self):
        original = data.fit_preprocessing(self.inputs)
        for field, number in (("std_plus_epsilon", 0), ("std_plus_epsilon", -1), ("mean", float("inf"))):
            state = copy.deepcopy(original)
            state["stats"]["tab"][field][0] = number
            state["state_sha256"] = hash_json({key: value for key, value in state.items() if key != "state_sha256"})
            with self.assertRaisesRegex(ValueError, "statistics"):
                data.transform_partition(self.inputs, "validation", state)

    def test_partial_targets_rejected_and_unlabelled_helper_has_no_y(self):
        state = data.fit_preprocessing(self.inputs)
        frame, templates = self.inputs.partition("train")
        with self.assertRaisesRegex(ValueError, "both target"):
            data._transform_arrays(self.upstream, frame.drop(columns="dbp"), templates, state)
        arrays = data._transform_arrays(self.upstream, frame.drop(columns=["sbp", "dbp"]), templates, state)
        self.assertNotIn("y", arrays)

    def test_missing_ids_and_swapped_subjects_rejected(self):
        wrong = self.frame.copy()
        wrong.loc[0, "ID"] = "subject_9999_1"
        with self.assertRaisesRegex(ValueError, "missing"):
            self.make_inputs(wrong)
        wrong = self.frame.copy()
        wrong.loc[[0, 2], "pid"] = ["0002", "0001"]
        with self.assertRaisesRegex(ValueError, "identity"):
            self.make_inputs(wrong)

    def test_bad_shape_dtype_infinity_and_availability_rejected(self):
        for key, replacement in (("ecg", self.templates["ecg"][:, :, :1]),
                                 ("ppg", self.templates["ppg"].astype(np.float16))):
            templates = dict(self.templates, **{key: replacement})
            with self.assertRaisesRegex(ValueError, "shape or dtype"):
                data._check_frame_and_templates(self.frame, templates, self.columns, labelled=False)
        for column, value in (("age", np.inf), ("ecg_ok", 0.5)):
            frame = self.frame.copy()
            frame[column] = frame[column].astype(float)
            frame.loc[0, column] = value
            with self.assertRaises(ValueError):
                data._check_frame_and_templates(frame, self.templates, self.columns, labelled=False)

    def test_verified_loader_pins_id_join_and_inventory_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "manifest.json").write_text('{"fixture":true}\n')
            (root / "split.json").write_text(json.dumps(self.frozen))
            parent_hash, split_hash = hash_file(root / "manifest.json"), hash_file(root / "split.json")
            config = {"parent_manifest_sha256": parent_hash, "split_manifest_sha256": split_hash,
                      "parent_cache": "fixture", "partitions": self.expected}
            manifest = {"pilot": 0, "fingerprint": "fixture", "record_counts": {"train": 6, "test": 1},
                        "subject_counts": {"train": 3, "test": 1}}
            order = [6, 3, 0, 5, 1, 4, 2]
            loaded = (self.frame.iloc[order].reset_index(drop=True),
                      {key: value[order] for key, value in self.templates.items()}, manifest)
            with patch.multiple(data, PARENT_MANIFEST_SHA256=parent_hash, SPLIT_MANIFEST_SHA256=split_hash,
                                PARENT_CACHE_FINGERPRINT="fixture"), patch.object(data, "load_cache", return_value=loaded) as loader:
                actual = data.load_verified_inputs(config, data_root=self.root, cache_dir=root, split_path=root / "split.json")
                loader.assert_called_once()
                self.assertEqual(actual.partition("train")[0]["ID"].tolist(), self.frozen["train_ids"])
                self.assertEqual(actual.counts["train"], {"recordings": 4, "subjects": 2,
                                                        "unusable_r": 2, "extraction_failures": 1})
                self.assertEqual(actual.counts["validation"], {"recordings": 2, "subjects": 1})
                self.assertEqual(actual.counts["test_inventory"], {"recordings": 1, "subjects": 1})
                self.assertEqual(actual.identity["partition_ids_sha256"]["train"], hash_json(self.frozen["train_ids"]))
                (root / "manifest.json").write_text("corrupted")
                loader.reset_mock()
                with self.assertRaisesRegex(ValueError, "manifest differs"):
                    data.load_verified_inputs(config, data_root=self.root, cache_dir=root, split_path=root / "split.json")
                loader.assert_not_called()

    def test_arbitrary_config_pin_cannot_bypass_m1_acceptance(self):
        config = {"parent_manifest_sha256": "wrong", "split_manifest_sha256": "wrong", "parent_cache": "wrong"}
        with self.assertRaisesRegex(ValueError, "accepted M1 pins"):
            data.load_verified_inputs(config, data_root=self.root, cache_dir=self.root, split_path=self.root / "missing")


if __name__ == "__main__":
    unittest.main()
