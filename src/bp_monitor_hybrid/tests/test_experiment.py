"""Exercise orchestration with synthetic inventories and mocked model fitting."""
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_hybrid import experiment
from bp_monitor_hybrid.blending import fit_calibration, select_blend
from bp_monitor_hybrid.runtime import atomic_json, read_json


class HybridExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)
        rows, training_ids, validation_ids = [], [], []
        for subject in range(1000):
            partition = "train" if subject < 900 else "test"
            extra = subject < 16 or 720 <= subject < 724 or subject == 900
            for round_number in range(1, 5 + int(extra)):
                identifier = f"record_{subject:04}_{round_number}"
                base = 108 if subject < 720 else 125
                sbp, dbp = base + (subject % 3) + 0.2 * round_number, base - 40 + 0.1 * round_number
                rows.append({"ID": identifier, "pid": f"{subject:04}", "round": round_number,
                             "split": partition, "sbp": sbp if partition == "train" else np.nan,
                             "dbp": dbp if partition == "train" else np.nan})
                if subject < 720:
                    training_ids.append(identifier)
                elif subject < 900:
                    validation_ids.append(identifier)
        self.frame = pd.DataFrame(rows).sample(frac=1, random_state=19).reset_index(drop=True)
        self.templates = {"ppg": np.arange(len(self.frame), dtype=np.float32)[:, None]}
        self.split = {"train_ids": training_ids, "validation_ids": validation_ids,
                      "train_subjects": [f"{i:04}" for i in range(720)],
                      "validation_subjects": [f"{i:04}" for i in range(720, 900)]}
        self.test_ids = sorted(self.frame.loc[self.frame.split == "test", "ID"], reverse=True)
        self.data_root = self.root / "inputs"
        self.data_root.mkdir()
        pd.DataFrame({"ID": self.test_ids, "Predicted_SBP": 0, "Predicted_DBP": 0}).to_csv(
            self.data_root / "Sample_Submission.csv", index=False)
        split_path = self.root / "split.json"
        atomic_json(split_path, self.split)
        self.config = {"data_root": str(self.data_root), "cache_root": str(self.root / "cache"),
                       "workers": 2, "split_manifest": str(split_path), "device": "auto",
                       "method": "hybrid_upstream_holdout_v1", "comparison_study": "unused", "comparison_cnn": "unused"}
        self.cache_manifest = {"pilot": False, "fingerprint": "synthetic-cache", "failed_recordings": 0}
        self.fits, self.actual_fits = [], []
        self.fail_final_once = False

    def fake_fit(self, df, templates, output_dir, *, data_root, stage, device, resume=False, identity):
        self.assertEqual(device, "cpu")
        self.assertEqual(data_root, self.config["data_root"])
        # The row marker establishes that partition() carries waveforms along
        # with recording IDs, even when the source cache is shuffled.
        markers = pd.Index(self.frame.ID).get_indexer(df.ID)
        np.testing.assert_array_equal(templates["ppg"][:, 0], markers)
        self.assertTrue(np.isfinite(df[["sbp", "dbp"]].to_numpy()).all())
        self.fits.append({"stage": stage, "ids": df.ID.tolist(), "resume": resume})
        if stage == "final" and self.fail_final_once:
            self.fail_final_once = False
            raise RuntimeError("Simulated final training interruption")
        directory = Path(output_dir)
        manifest = directory / "manifest.json"
        if manifest.exists():
            self.assertTrue(resume)
            return read_json(manifest)
        self.actual_fits.append(stage)
        directory.mkdir(parents=True)
        result = {"stage": stage, "training_ids": df.ID.tolist(), "complete": True}
        atomic_json(manifest, result)
        return result

    def fake_predict(self, bundle_dir, df, templates, *, data_root, device):
        self.assertTrue((Path(bundle_dir) / "manifest.json").exists())
        self.assertEqual(device, "cpu")
        markers = pd.Index(self.frame.ID).get_indexer(df.ID)
        np.testing.assert_array_equal(templates["ppg"][:, 0], markers)
        gbm = np.tile([110.0, 70.0], (len(df), 1))
        fusion = np.tile([130.0, 90.0], (len(df), 1))
        return {"gbm": gbm, "fusion": fusion, "gbm_per_seed": gbm[None], "fusion_per_seed": fusion[None]}

    def mocks(self):
        stack = ExitStack()
        stack.enter_context(patch.object(experiment, "extract_cache", return_value=self.root / "cache"))
        stack.enter_context(patch.object(experiment, "load_cache", return_value=(self.frame, self.templates, self.cache_manifest)))
        stack.enter_context(patch.object(experiment, "source_manifest", return_value={"fixture.py": "fixed-source"}))
        stack.enter_context(patch.object(experiment, "environment", return_value={"python": "fixture"}))
        stack.enter_context(patch.object(experiment, "resolve_device", return_value="cpu"))
        stack.enter_context(patch.object(experiment, "fit_models", side_effect=self.fake_fit))
        stack.enter_context(patch.object(experiment, "predict_models", side_effect=self.fake_predict))
        stack.enter_context(patch.object(experiment, "existing_comparisons", return_value=[]))
        self.calibration_calls = stack.enter_context(patch.object(experiment, "fit_calibration", wraps=fit_calibration))
        self.selection_calls = stack.enter_context(patch.object(experiment, "select_blend", wraps=select_blend))
        return stack

    def test_fixed_holdout_training_only_calibration_and_final_weight_freeze(self):
        run = self.root / "run"
        with self.mocks():
            summary = experiment.study(self.config, run)
        self.assertEqual([item["stage"] for item in self.fits], ["development", "final"])
        self.assertEqual(self.fits[0]["ids"], self.split["train_ids"])
        self.assertFalse(set(self.fits[0]["ids"]) & set(self.split["validation_ids"]))
        self.assertEqual(set(self.fits[1]["ids"]), set(self.split["train_ids"] + self.split["validation_ids"]))
        self.assertEqual(self.selection_calls.call_count, 1)  # No folds or model-search loop.
        self.assertEqual(self.selection_calls.call_args.args[0].ID.tolist(), self.split["validation_ids"])
        self.assertEqual(self.calibration_calls.call_count, 2)
        self.assertEqual(self.calibration_calls.call_args_list[0].args[0].ID.tolist(), self.split["train_ids"])
        development = read_json(run / "development" / "bundle.json")
        final = read_json(run / "final" / "bundle.json")
        self.assertEqual(development["weight"], final["weight"])
        self.assertEqual(summary["weight"], final["weight"])
        self.assertEqual(summary["evaluation_scope"], "development-selection")
        calibration = read_json(run / "development" / "calibration.json")
        self.assertEqual(calibration["fit_recording_ids"], self.split["train_ids"])
        self.assertFalse(set(calibration["fit_subject_ids"]) & set(self.split["validation_subjects"]))
        final_calibration = read_json(run / "final" / "calibration.json")
        self.assertEqual(len(final_calibration["fit_recording_ids"]), 3620)
        self.assertEqual(len(final_calibration["fit_subject_ids"]), 900)
        for name in ("sub_blend.csv", "sub_blend_aami.csv"):
            submission = pd.read_csv(run / "final" / name)
            self.assertEqual(submission.ID.tolist(), self.test_ids)
            self.assertTrue(np.isfinite(submission[["Predicted_SBP", "Predicted_DBP"]].to_numpy()).all())

    def test_completed_resume_does_not_refit_or_reselect_and_detects_artifact_corruption(self):
        run = self.root / "run"
        with self.mocks():
            first = experiment.study(self.config, run)
            second = experiment.study(self.config, run, resume=True)
            self.assertEqual(first, second)
            self.assertEqual(self.actual_fits, ["development", "final"])
            self.assertEqual(len(self.fits), 2)
            self.assertEqual(self.selection_calls.call_count, 1)
            artifact = run / "final" / "sub_blend.csv"
            artifact.write_text(artifact.read_text() + "corrupted\n")
            with self.assertRaisesRegex(ValueError, "corrupt"):
                experiment.study(self.config, run, resume=True)

    def test_partial_resume_preserves_completed_development_models(self):
        run = self.root / "run"
        self.fail_final_once = True
        with self.mocks():
            with self.assertRaisesRegex(RuntimeError, "Simulated final training interruption"):
                experiment.study(self.config, run)
            self.assertTrue((run / "development" / "bundle.json").exists())
            self.assertFalse((run / "complete.json").exists())
            summary = experiment.study(self.config, run, resume=True)
        self.assertEqual(summary["status"], "complete")
        self.assertEqual(self.actual_fits, ["development", "final"])
        self.assertEqual([(f["stage"], f["resume"]) for f in self.fits],
                         [("development", False), ("final", False), ("development", True), ("final", True)])

    def test_resume_rejects_changed_scientific_identity_before_model_calls(self):
        run = self.root / "run"
        with self.mocks():
            experiment.study(self.config, run)
            with patch.object(experiment, "source_manifest", return_value={"fixture.py": "changed-source"}):
                with self.assertRaisesRegex(ValueError, "Incompatible run identity"):
                    experiment.study(self.config, run, resume=True)
            self.assertEqual(len(self.fits), 2)

    def test_prediction_and_evaluation_reload_without_training_or_selection(self):
        run = self.root / "run"
        with self.mocks():
            experiment.study(self.config, run)
            # Saved bundles must own their prediction ID order. A parent run
            # file is not part of a development bundle's artifact inventory.
            atomic_json(run / "split.json", {"validation_ids": self.split["validation_ids"][::-1]})
            with patch.object(experiment, "fit_models", side_effect=AssertionError("Must not train")), \
                    patch.object(experiment, "fit_calibration", side_effect=AssertionError("Must not calibrate")), \
                    patch.object(experiment, "select_blend", side_effect=AssertionError("Must not reselect")):
                for stage, count in (("development", 724), ("final", 401)):
                    report = experiment.predict_bundle(run / stage / "bundle.json", self.config,
                                                       self.root / f"verify_{stage}", verify_saved=True)
                    self.assertEqual(report["status"], "passed")
                    self.assertEqual(report["records"], count)
                    self.assertTrue(all(d == 0 for d in report["prediction_max_absolute_difference"].values()))

    def test_bundle_rejects_changed_weight_and_changed_official_test_order(self):
        run = self.root / "run"
        with self.mocks():
            experiment.study(self.config, run)
            path = run / "final" / "bundle.json"
            saved = read_json(path)
            changed = {**saved, "weight": 0.1}
            atomic_json(path, changed)
            with self.assertRaisesRegex(ValueError, "metadata checksum"):
                experiment.predict_bundle(path, self.config, self.root / "changed_weight")
            atomic_json(path, saved)
            sample = pd.read_csv(self.data_root / "Sample_Submission.csv")
            sample.iloc[::-1].to_csv(self.data_root / "Sample_Submission.csv", index=False)
            with self.assertRaisesRegex(ValueError, "recording order"):
                experiment.predict_bundle(path, self.config, self.root / "changed_order")

    def test_frozen_split_rejects_subject_overlap_and_recording_misassignment(self):
        invalid = {**self.split, "validation_subjects": self.split["validation_subjects"] + [self.split["train_subjects"][0]]}
        with self.assertRaisesRegex(ValueError, "overlaps"):
            experiment.frozen_split(self.frame, invalid, "cache")
        invalid = {**self.split, "train_ids": list(self.split["train_ids"]),
                   "validation_ids": list(self.split["validation_ids"])}
        invalid["train_ids"][0], invalid["validation_ids"][0] = invalid["validation_ids"][0], invalid["train_ids"][0]
        with self.assertRaisesRegex(ValueError, "assignments"):
            experiment.frozen_split(self.frame, invalid, "cache")


if __name__ == "__main__":
    unittest.main()
