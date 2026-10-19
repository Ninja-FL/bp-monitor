"""Focused M6 contract checks; synthetic data only and no fitting or inference."""
from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from bp_monitor_att_fusion import mean_beat_hybrid as comparison
from bp_monitor_hybrid import blending
from bp_monitor_hybrid.runtime import atomic_json, hash_file


def fixture():
    train = pd.DataFrame({
        "ID": ["t1-1", "t1-2", "t2-1", "t2-2"], "pid": ["t1", "t1", "t2", "t2"],
        "round": [1, 2, 1, 2], "sbp": [118., 122., 98., 102.], "dbp": [78., 82., 58., 62.],
    })
    validation = pd.DataFrame({
        "ID": ["v1-1", "v1-2", "v2-1", "v2-2"], "pid": ["v1", "v1", "v2", "v2"],
        "round": [1, 2, 1, 2], "sbp": [100., 100., 120., 120.], "dbp": [60., 60., 80., 80.],
    })
    arrays, split = {}, {}
    for name, rows in (("train", train), ("validation", validation)):
        arrays[name + "_ids"] = rows.ID.to_numpy(dtype=str)
        arrays[name + "_subjects"] = rows.pid.to_numpy(dtype=str)
        arrays[name + "_rounds"] = rows["round"].to_numpy(dtype=np.int64)
        arrays[name + "_targets"] = rows[["sbp", "dbp"]].to_numpy(dtype=np.float64)
        split[name + "_ids"] = rows.ID.tolist()
        split[name + "_subjects"] = rows.pid.drop_duplicates().tolist()
    # The known training-only calibration is independent of the validation labels.
    calibration = {
        "schema_version": 1, "target_order": ["sbp", "dbp"],
        "round_offsets": {"1": [-2., -2.], "2": [2., 2.]}, "centre": [110., 70.],
        "high_bp_factor": 1.3, "fit_recording_ids": train.ID.tolist(), "fit_subject_ids": ["t1", "t2"],
    }
    y = arrays["validation_targets"]
    arrays["gbm"] = y + 8.
    arrays["original_per_seed"] = np.stack([y + bias for bias in (2., 4., 6.)]).astype(np.float32)
    arrays["original_nn"] = arrays["original_per_seed"].mean(axis=0)
    arrays["candidate_per_seed"] = np.stack([y + bias for bias in (-24., -6., 12.)])
    arrays["candidate_nn"] = arrays["candidate_per_seed"].mean(axis=0, dtype=np.float64)
    # These stand in for immutable historical receipts. Other tests deliberately
    # alter each receipt independently to exercise reproduction rejection.
    selection = blending.select_blend(validation, arrays["gbm"], arrays["original_nn"])
    stages = blending.apply_pipeline(validation, arrays["gbm"], arrays["original_nn"], selection["weight"], calibration)
    inputs = {"arrays": arrays, "calibration": calibration, "original_selection": selection,
              "original_stages": stages,
              "original_metrics": {stage: blending.metrics(validation, values) for stage, values in stages.items()}}
    return train, validation, split, inputs


class MeanBeatHybridTests(unittest.TestCase):
    def test_accepts_exact_frozen_alignment_and_known_training_calibration(self):
        train, validation, split, inputs = fixture()
        comparison.validate_alignment(train, validation, split, inputs["arrays"], inputs["calibration"], full=False)
        with self.assertRaisesRegex(ValueError, "720/180"):
            comparison.validate_alignment(train, validation, split, inputs["arrays"], inputs["calibration"])

    def test_refuses_shuffled_ids_and_changed_targets_without_silent_reordering(self):
        train, validation, split, inputs = fixture()
        for name in ("train", "validation"):
            with self.subTest(partition=name, change="IDs"):
                changed = copy.deepcopy(inputs["arrays"])
                changed[name + "_ids"] = changed[name + "_ids"][[1, 0, 2, 3]]
                with self.assertRaisesRegex(ValueError, name + " BS4 IDs"):
                    comparison.validate_alignment(train, validation, split, changed, inputs["calibration"], full=False)
            with self.subTest(partition=name, change="targets"):
                changed = copy.deepcopy(inputs["arrays"])
                changed[name + "_targets"][0, 1] += .01
                with self.assertRaisesRegex(ValueError, name + " targets"):
                    comparison.validate_alignment(train, validation, split, changed, inputs["calibration"], full=False)
        shuffled = validation.iloc[[1, 0, 2, 3]].reset_index(drop=True)
        with self.assertRaisesRegex(ValueError, "validation frozen IDs"):
            comparison.validate_alignment(train, shuffled, split, inputs["arrays"], inputs["calibration"], full=False)

    def test_rejects_calibration_from_wrong_population_or_changed_training_statistics(self):
        train, validation, split, inputs = fixture()
        for mutate in (
            lambda c: c["fit_recording_ids"].__setitem__(0, "v1-1"),
            lambda c: c["centre"].__setitem__(0, 111.),
            lambda c: c["round_offsets"]["1"].__setitem__(0, -1.5),
        ):
            calibration = copy.deepcopy(inputs["calibration"])
            mutate(calibration)
            with self.assertRaisesRegex(ValueError, "calibration"):
                comparison.validate_alignment(train, validation, split, inputs["arrays"], calibration, full=False)
        # Validation labels may change without changing fitted calibration.
        changed = validation.copy()
        changed["sbp"] += 50.
        arrays = copy.deepcopy(inputs["arrays"])
        arrays["validation_targets"] = changed[["sbp", "dbp"]].to_numpy()
        comparison.validate_alignment(train, changed, split, arrays, inputs["calibration"], full=False)

    def test_rejects_subject_overlap_even_when_each_source_agrees(self):
        train, validation, split, inputs = fixture()
        validation.loc[validation.pid == "v1", "pid"] = "t1"
        inputs["arrays"]["validation_subjects"] = validation.pid.to_numpy(dtype=str)
        split["validation_subjects"] = validation.pid.drop_duplicates().tolist()
        with self.assertRaisesRegex(ValueError, "overlap"):
            comparison.validate_alignment(train, validation, split, inputs["arrays"], inputs["calibration"], full=False)

    def test_rejects_nonfinite_or_malformed_ensemble_and_seed_predictions(self):
        _, _, _, inputs = fixture()
        for key in ("gbm", "original_nn", "candidate_nn", "original_per_seed", "candidate_per_seed"):
            for invalid in ("nan", "shape"):
                with self.subTest(array=key, invalid=invalid):
                    changed = copy.deepcopy(inputs)
                    if invalid == "nan":
                        changed["arrays"][key].flat[0] = np.nan
                    else:
                        changed["arrays"][key] = changed["arrays"][key][:-1]
                    with self.assertRaises(ValueError):
                        comparison.analyze(changed)

    def test_rejects_ensemble_that_is_not_the_prescribed_seed_mean(self):
        _, _, _, inputs = fixture()
        for arm in comparison.ARMS:
            with self.subTest(arm=arm):
                changed = copy.deepcopy(inputs)
                changed["arrays"][arm + "_nn"][0, 0] += .1
                with self.assertRaisesRegex(ValueError, arm + " seed aggregation"):
                    comparison.analyze(changed)

    def test_rejects_changed_historical_selection_metrics_and_predictions(self):
        _, _, _, inputs = fixture()
        cases = (
            ("selection", lambda x: x["original_selection"]["candidates"][0].__setitem__("weighted_MAE", 999.)),
            ("metrics", lambda x: x["original_metrics"]["blend_round_corrected"].__setitem__("SBP_MAE", 999.)),
            ("blend_high_bp", lambda x: x["original_stages"]["blend_high_bp"].__setitem__((0, 0), 999.)),
        )
        for description, mutate in cases:
            with self.subTest(receipt=description):
                changed = copy.deepcopy(inputs)
                mutate(changed)
                with self.assertRaisesRegex(ValueError, "historical"):
                    comparison.analyze(changed)

    def test_seed_diagnostics_use_one_ensemble_weight_and_preserve_stage_contract(self):
        _, _, _, inputs = fixture()
        with patch.object(blending, "select_blend", wraps=blending.select_blend) as selector:
            result, predictions, bootstraps = comparison.analyze(inputs)
        self.assertEqual(selector.call_count, 2)  # No per-seed selection.
        self.assertAlmostEqual(result["arms"]["candidate"]["selection"]["weight"], .6)
        self.assertEqual(len(predictions), 64)
        self.assertEqual(set(bootstraps), set(comparison.CONTRAST_STAGES))
        self.assertEqual(result["primary_stage"], "blend_round_corrected")
        self.assertEqual((result["new_model_fits"], result["model_forward_passes"], result["optimizer_updates"]), (0, 0, 0))
        for arm in comparison.ARMS:
            weight = result["arms"][arm]["selection"]["weight"]
            for seed in comparison.SEEDS:
                expected = (1 - weight) * inputs["arrays"]["gbm"] + weight * inputs["arrays"][arm + "_per_seed"][seed].astype(np.float64)
                np.testing.assert_array_equal(predictions[f"{arm}__seed{seed}__blend_raw"], expected)
                error = np.abs(expected - inputs["arrays"]["validation_targets"]).mean(axis=0)
                self.assertAlmostEqual(result["arms"][arm]["per_seed"][str(seed)]["blend_raw"]["weighted_MAE"], .6 * error[0] + .4 * error[1])
        # Seed 0 alone would prefer weight .2 or .3, but retains the ensemble's .6.
        self.assertGreater(result["arms"]["candidate"]["per_seed"]["0"]["blend_raw"]["weighted_MAE"], 10.)

    def test_config_modification_rejected_before_reading_any_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "configuration.yaml"
            config.write_text(comparison.DEFAULT_CONFIG.read_text() + "\n# changed provenance\n")
            with self.assertRaisesRegex(ValueError, "frozen protocol"):
                comparison.load_inputs(config)

    def test_completed_output_rejects_corruption_extra_files_and_changed_seal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = root / "metrics.json"
            payload.write_text("{}\n")
            atomic_json(root / "provenance.json", {"references": [], "source_hashes": comparison.sources()})
            manifest = comparison.seal({"method": comparison.METHOD, "status": "complete",
                "config_sha256": comparison.CONFIG_SHA256, "source_hashes": comparison.sources(),
                "files": {name: hash_file(root / name) for name in ("metrics.json", "provenance.json")}})
            atomic_json(root / "manifest.json", manifest)
            comparison.verify_output(root)
            payload.write_text("{\"changed\": true}\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                comparison.verify_output(root)
            payload.write_text("{}\n")
            extra = root / "unexpected.txt"
            extra.write_text("unexpected")
            with self.assertRaisesRegex(ValueError, "inventory"):
                comparison.verify_output(root)
            extra.unlink()
            manifest["status"] = "failed"
            atomic_json(root / "manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "seal mismatch"):
                comparison.verify_output(root)

    def test_existing_directory_cannot_be_overwritten_even_if_incomplete(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(comparison, "load_inputs") as loader:
            root = Path(directory) / "existing"
            root.mkdir()
            sentinel = root / "old.txt"
            sentinel.write_text("keep")
            with self.assertRaisesRegex(ValueError, "cannot be overwritten"):
                comparison.run(output=root)
            loader.assert_not_called()
            self.assertEqual(sentinel.read_text(), "keep")
            self.assertEqual(list(root.iterdir()), [sentinel])

    def test_input_failure_is_retained_with_zero_fit_and_inference_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "failed"
            with patch.object(comparison, "load_inputs", side_effect=ValueError("bad checksum")), patch.object(comparison, "analyze") as analyzer:
                with self.assertRaisesRegex(ValueError, "bad checksum"):
                    comparison.run(output=root)
                analyzer.assert_not_called()
            failure = comparison.read_sealed(root / "failure.json")
            self.assertEqual(failure["status"], "failed")
            self.assertEqual([failure[key] for key in ("new_model_fits", "model_forward_passes", "optimizer_updates")], [0, 0, 0])
            self.assertFalse((root / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
