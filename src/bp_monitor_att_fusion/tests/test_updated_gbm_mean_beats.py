"""Saved-prediction baseline contract checks, using synthetic arrays only."""
from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from bp_monitor_att_fusion import updated_gbm_mean_beats as experiment
from bp_monitor_hybrid import blending
from bp_monitor_hybrid.runtime import atomic_json, hash_file


def fixture():
    frames = {
        "train": pd.DataFrame({"ID": ["t1-1", "t1-2", "t2-1", "t2-2"],
            "pid": ["t1", "t1", "t2", "t2"], "round": [1, 2, 1, 2],
            "sbp": [108., 112., 128., 132.], "dbp": [68., 72., 88., 92.]}),
        "validation": pd.DataFrame({"ID": ["v1-1", "v1-2", "v2-1"],
            "pid": ["v1", "v1", "v2"], "round": [1, 2, 1],
            "sbp": [98., 102., 120.], "dbp": [58., 62., 80.]}),
        "test": pd.DataFrame({"ID": ["s1-1", "s1-2", "s2-1"],
            "pid": ["s1", "s1", "s2"], "round": [1, 2, 1]}),
    }
    frames["all_labelled"] = pd.concat([frames["train"], frames["validation"]], ignore_index=True)
    arrays = {}
    for name, frame in frames.items():
        arrays.update({name + "_ids": frame.ID.to_numpy(dtype=str),
                       name + "_subjects": frame.pid.to_numpy(dtype=str),
                       name + "_rounds": frame["round"].to_numpy(dtype=np.int64)})
        if name != "test":
            arrays[name + "_targets"] = frame[["sbp", "dbp"]].to_numpy(dtype=np.float64).copy()
    y = arrays["validation_targets"]
    for partition in ("validation", "test"):
        for name, bias in (("original_gbm", 6.), ("updated_gbm", 3.),
                           ("updated_fusion", -2.), ("mean_beats", -1.)):
            arrays[f"{name}_{partition}"] = y + bias
    return arrays


class UpdatedGBMMeanBeatsTests(unittest.TestCase):
    def test_selection_scores_round_corrected_output_and_all_eleven_weights(self):
        arrays = fixture()
        validation = experiment._frame(arrays, "validation")
        calibration = blending.fit_calibration(experiment._frame(arrays, "train"))
        result = experiment.select_weight(validation, arrays["updated_gbm_validation"],
                                          arrays["mean_beats_validation"], calibration)
        self.assertEqual(len(result["candidates"]), 11)
        self.assertEqual([r["weight"] for r in result["candidates"]], list(experiment.WEIGHTS))
        for row in result["candidates"]:
            pred = experiment.stages(validation, arrays["updated_gbm_validation"],
                                     arrays["mean_beats_validation"], row["weight"], calibration)
            self.assertEqual(row["weighted_MAE"], blending.metrics(validation, pred["blend_round_corrected"])["weighted_MAE"])
        avg = blending.select_blend(validation, arrays["updated_gbm_validation"], arrays["mean_beats_validation"])
        self.assertTrue(any(a["weighted_MAE"] != b["weighted_MAE"]
                            for a, b in zip(result["candidates"], avg["candidates"])))

    def test_tie_keeps_smaller_weight_and_requires_strict_tolerance(self):
        arrays = fixture()
        val = experiment._frame(arrays, "validation")
        cal = blending.fit_calibration(experiment._frame(arrays, "train"))
        pred = arrays["updated_gbm_validation"]
        self.assertEqual(experiment.select_weight(val, pred, pred, cal)["weight"], 0.)
        score = iter([5.] + [5. - 5e-10] * 10)
        with patch.object(blending, "metrics", side_effect=lambda *a: {
                "SBP_MAE": 5., "DBP_MAE": 5., "weighted_MAE": next(score)}):
            self.assertEqual(experiment.select_weight(val, pred, pred, cal)["weight"], 0.)
        score = iter([5., 5. - 2e-9] + [5. - 2e-9] * 9)
        with patch.object(blending, "metrics", side_effect=lambda *a: {
                "SBP_MAE": 5., "DBP_MAE": 5., "weighted_MAE": next(score)}):
            self.assertEqual(experiment.select_weight(val, pred, pred, cal)["weight"], .1)

    def test_round_correction_centres_within_recipient_and_stretches_only_above_median(self):
        arrays = fixture()
        rows = experiment._frame(arrays, "validation")
        cal = blending.fit_calibration(experiment._frame(arrays, "train"))
        raw = np.array([[130., 90.], [130., 90.], [110., 70.]])
        result = experiment.stages(rows, raw, raw, .7, cal)
        np.testing.assert_array_equal(result["blend_round_corrected"], [[128., 88.], [132., 92.], [110., 70.]])
        np.testing.assert_array_equal(result["blend_high_bp_1_7"], [[133.6, 93.6], [140.4, 100.4], [110., 70.]])
        self.assertEqual(tuple(result), experiment.STAGES)

    def test_development_calibration_uses_training_only_and_final_uses_all_labels(self):
        arrays = fixture()
        first = experiment.analyze(arrays, full=False, bootstrap_draws=30)
        changed = copy.deepcopy(arrays)
        changed["validation_targets"] += 20.
        changed["all_labelled_targets"][-3:] += 20.
        second = experiment.analyze(changed, full=False, bootstrap_draws=30)
        self.assertEqual(first["calibration"]["development"], second["calibration"]["development"])
        self.assertNotEqual(first["calibration"]["final"], second["calibration"]["final"])
        self.assertEqual(first["calibration"]["development"]["fit_recording_ids"], arrays["train_ids"].tolist())
        self.assertEqual(first["calibration"]["final"]["fit_recording_ids"], arrays["all_labelled_ids"].tolist())

    def test_final_application_freezes_validation_weights_and_has_no_test_scores(self):
        arrays = fixture()
        result = experiment.analyze(arrays, full=False, bootstrap_draws=30)
        self.assertEqual(set(result["metrics"]), {"schema_version", "validation", "contrasts"})
        for arm, (gbm, neural) in experiment.ARM_SOURCES.items():
            w = result["selection"]["arms"][arm]["weight"]
            expected = (1 - w) * arrays[f"{gbm}_test"] + w * arrays[f"{neural}_test"]
            np.testing.assert_array_equal(result["predictions"][f"test__{arm}__blend_raw"], expected)
        self.assertEqual(len(result["predictions"]), 54)

    def test_bootstrap_retains_whole_subjects_and_recording_weighted_metric(self):
        arrays = fixture()
        result = experiment.analyze(arrays, full=False, bootstrap_draws=30)
        saved = result["bootstrap"]
        self.assertEqual(saved["indices"].shape, (30, 2))
        rows = experiment._frame(arrays, "validation")
        for i, draw in enumerate(saved["indices"]):
            indices = np.concatenate([np.flatnonzero(rows.pid == saved["subject_ids"][j]) for j in draw])
            actual = []
            for arm in ("updated_gbm_mean_beats", "updated_gbm_fusion"):
                p = result["predictions"][f"validation__{arm}__blend_round_corrected"][indices]
                m = blending.metrics(rows.iloc[indices].assign(ID=[f"r{k}" for k in range(len(indices))]), p)
                actual.append(np.array([m[k] for k in experiment.METRICS]))
            np.testing.assert_allclose(saved["primary"][i], actual[0] - actual[1], atol=1e-14, rtol=0)
        repeat = experiment.analyze(arrays, full=False, bootstrap_draws=30)
        np.testing.assert_array_equal(saved["indices"], repeat["bootstrap"]["indices"])
        np.testing.assert_array_equal(saved["primary"], repeat["bootstrap"]["primary"])

    def test_partition_and_numeric_failures_are_rejected(self):
        for mutate in (
            lambda a: a["test_subjects"].__setitem__(0, "t1"),
            lambda a: a["validation_ids"].__setitem__(0, "v1-2"),
            lambda a: a["all_labelled_targets"].__setitem__((0, 0), 100.),
            lambda a: a["updated_gbm_validation"].__setitem__((0, 0), np.nan),
            lambda a: a["mean_beats_test"].__setitem__((0, 0), 10.),
            lambda a: a.update(test_targets=np.ones((3, 2))),
        ):
            arrays = fixture()
            mutate(arrays)
            with self.assertRaises(ValueError):
                experiment.validate_arrays(arrays, full=False)
        with self.assertRaisesRegex(ValueError, "population"):
            experiment.validate_arrays(fixture())

    def test_submission_rounding_ids_order_and_finite_guard(self):
        ids = ["b", "a"]
        df = experiment.submission_frame(ids, np.array([[120.123, 80.456], [110.789, 70.111]]))
        self.assertEqual(df.ID.tolist(), ids)
        np.testing.assert_array_equal(df[["Predicted_SBP", "Predicted_DBP"]], [[120.12, 80.46], [110.79, 70.11]])
        for bad_ids, pred in ((["a", "a"], [[100., 80.], [100., 80.]]),
                              (ids, [[np.nan, 80.], [100., 80.]]),
                              (ids, [[80.001, 80.], [100., 80.]])):
            with self.assertRaises(ValueError):
                experiment.submission_frame(bad_ids, pred)

    def test_artifact_integrity_detects_tampering_and_extra_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "metrics.json"
            atomic_json(artifact, {"synthetic": True})
            manifest = {"schema_version": 1, "status": "complete", "method": experiment.METHOD,
                        "files": {artifact.name: hash_file(artifact)}}
            atomic_json(root / "complete.json", experiment.seal(manifest))
            self.assertEqual(experiment.verify(root)["status"], "complete")
            (root / "extra").write_text("extra")
            with self.assertRaisesRegex(ValueError, "inventory"):
                experiment.verify(root)
            (root / "extra").unlink()
            artifact.write_text("changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                experiment.verify(root)

    def test_existing_output_is_refused_before_any_sources_or_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "keep").write_text("historical")
            with patch.object(experiment, "load_inputs", side_effect=AssertionError("must not load")):
                with self.assertRaises(FileExistsError):
                    experiment.run(output=root)
            self.assertEqual((root / "keep").read_text(), "historical")

    def test_configuration_tampering_is_rejected_before_input_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text("method: changed\n")
            with self.assertRaisesRegex(ValueError, "pre-score"):
                experiment.load_inputs(path)

    def test_relocated_sources_are_checked_against_original_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original, moved = root / "original", root / "relocated"
            (original / "preds").mkdir(parents=True)
            (moved / "preds").mkdir(parents=True)
            p, q = original / "preds/a.npy", moved / "preds/a.npy"
            p.write_bytes(b"synthetic immutable prediction artifact")
            q.write_bytes(p.read_bytes())
            reference = {"path": str(p), "sha256": hash_file(p)}
            loaded, record = experiment.checked_source(reference, original_archive=original, destination=moved)
            self.assertEqual(loaded, q)
            self.assertEqual(record["sha256"], reference["sha256"])
            q.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "checksum"):
                experiment.checked_source(reference, original_archive=original, destination=moved)

    def test_explicit_id_permutation_rejects_missing_or_duplicate_witnesses(self):
        np.testing.assert_array_equal(experiment._align(["b", "a", "c"], ["a", "b", "c"], "fixture"), [1, 0, 2])
        for source, target in ((["a", "a"], ["a", "b"]), (["a", "b"], ["a", "a"]),
                               (["a", "b"], ["a", "c"])):
            with self.assertRaises(ValueError):
                experiment._align(source, target, "fixture")


if __name__ == "__main__":
    unittest.main()
