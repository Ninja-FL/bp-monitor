"""Portable selected-comparison refits preserve provenance and fixed training."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor.data.classical import FeatureCache
from bp_monitor.experiments import classical as study
from bp_monitor.experiments import classical_refit as refit
from bp_monitor.experiments.provenance import atomic_json, digest, file_hash
from bp_monitor.methods.classical import fit_pair, load_bundle


class ClassicalRefitTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "relocated-checkout"
        self.root.mkdir()
        for name in refit.HELPER_SOURCES:
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
        (self.root / "training.py").write_text("# frozen training source\n")
        self.sources = {"training.py": file_hash(self.root / "training.py")}
        source_patch = patch.object(refit, "training_sources", return_value=self.sources)
        source_patch.start()
        self.addCleanup(source_patch.stop)
        self.study = self.root / "results/track1/feat2lab_study/fixture"
        self.study.mkdir(parents=True)
        self.output = self.root / "results/new-refit"
        self.cache_path = self.root / "data/processed/track1/features/fixture_features" / ("a" * 64)
        self.cache_path.mkdir(parents=True)
        names = ("ppg_ir_1__rise_time_s__median", "demo_age_years")
        x = np.column_stack([np.linspace(.1, .9, 48), np.tile([30., 40., 50., 60.], 12)])
        x[0, 1] = np.nan
        subjects = np.repeat([f"{i:04d}" for i in range(1, 9)], 6)
        ids = np.array([f"subject_{subject}_{i % 6 + 1}" for i, subject in enumerate(subjects)])
        self.cache = FeatureCache(
            cache_path=self.cache_path, fingerprint="a" * 64,
            schema={"features": [{"name": name, "role": "feature"} for name in names]},
            feature_names=names, train_ids=ids, test_ids=np.array(["subject_0099_1", "subject_0100_1"]),
            train_subjects=subjects, test_subjects=np.array(["0099", "0100"]),
            x_train=x, x_test=np.array([[.2, 33.], [.7, np.nan]]),
            y_train=np.column_stack([100 + np.arange(48), 60 + np.arange(48) * .4]),
            groups={"ppg": names[:1], "ecg": (), "pat": (), "demo": names[1:], "motion": ()},
            completion={"file_sha256": {"features_train.csv.gz": "fixture-checksum"}},
        )
        loader_patch = patch.object(refit, "load_feature_cache", return_value=self.cache)
        self.loader = loader_patch.start()
        self.addCleanup(loader_patch.stop)
        self.sample = self.root / "data/bhi-2026-data-challenge-competition-track1/Sample_Submission.csv"
        study.write_submission(self.sample, self.cache.test_ids, np.zeros((2, 2)))
        self.params = {"objective": "regression_l1", "n_estimators": 12, "num_leaves": 3,
                       "min_child_samples": 2, "verbosity": -1, "early_stopping_rounds": 3,
                       "deterministic": True, "force_col_wise": True, "n_jobs": 1}
        atomic_json(self.study / "split_manifest.json", {"train_subjects": subjects[:36].tolist(),
                    "validation_subjects": subjects[36:].tolist()})
        environment = study.numerical_environment()
        # A relocated checkout may have another kernel; package versions stay fixed.
        environment["platform"] = "Archived platform"
        payload = {
            "sources": self.sources, "environment": environment,
            "scientific": {"feature_sets": ["ppg_demo"], "pilot": False, "seed": 42},
            "candidates": {"lgbm": [self.params]}, "cache_fingerprint": self.cache.fingerprint,
            "cache_files": self.cache.completion["file_sha256"],
            "sample_submission_sha256": file_hash(self.sample),
            "split_sha256": digest(json.loads((self.study / "split_manifest.json").read_text())),
        }
        self.parent = {"fingerprint": digest(payload), **payload}
        atomic_json(self.study / "provenance.json", self.parent)
        atomic_json(self.study / "status.json", {"status": "complete", "fingerprint": self.parent["fingerprint"]})
        atomic_json(self.study / "resolved_config.json", {"feature_cache": "/old-machine/unavailable/cache",
                    "sample_submission": "/old-machine/unavailable/sample.csv"})
        self.comparison = self.root / "results/track1/feat2lab_lgbm/fixture/ppg_demo"
        self.trial_id = f"lgbm__ppg_demo__001_{digest(self.params)[:10]}"
        study._worker_init({
            "x": self.cache.x_train, "y": self.cache.y_train,
            "ids": self.cache.train_ids, "subjects": self.cache.train_subjects,
            "train_indices": np.arange(36), "validation_indices": np.arange(36, 48),
            "columns": {"ppg_demo": names}, "column_indices": {"ppg_demo": np.array([0, 1])},
            "identity": self.parent["fingerprint"], "feature_fingerprint": self.cache.fingerprint,
            "seed": 42, "stop_file": str(self.root / "stop.json"),
        })
        self.addCleanup(study._worker_init, None)
        self.selected = study.run_comparison({"model": "lgbm", "feature_group": "ppg_demo",
            "directory": str(self.comparison), "candidates": [{"trial_id": self.trial_id, "params": self.params}]})["best"]
        self.args = argparse.Namespace(study_dir=self.study, model="lgbm", feature_set="ppg_demo",
                    output_dir=self.output, feature_cache=None, sample_submission=None, resume=False)

    def run_refit(self):
        return refit.run_refit(self.args, self.root)

    def test_relocated_paths_refit_all_rows_fixed_rounds_and_roundtrip(self):
        preserved = {path: file_hash(path) for path in self.comparison.rglob("*") if path.is_file()}
        with patch.object(study, "fit_pair", wraps=fit_pair) as fit:
            path = self.run_refit()
        self.loader.assert_called_once_with(self.cache_path)
        np.testing.assert_array_equal(fit.call_args.args[2], self.cache.x_train)
        np.testing.assert_array_equal(fit.call_args.args[3], self.cache.y_train)
        self.assertEqual(fit.call_args.args[1], self.params)
        self.assertEqual(fit.call_args.kwargs["fixed_iterations"], self.selected["best_iterations"])
        self.assertNotIn("X_val", fit.call_args.kwargs)
        self.assertNotIn("y_val", fit.call_args.kwargs)
        bundle = load_bundle(self.output / "model.joblib")
        self.assertEqual(bundle["training_records"], 48)
        self.assertEqual(bundle["validation_records"], 0)
        self.assertEqual(bundle["history"], {"SBP": {}, "DBP": {}})
        self.assertEqual(bundle["preprocessor"].training_records, 48)
        self.assertEqual(bundle["best_iterations"], self.selected["best_iterations"])
        acceptance = json.loads((self.output / "acceptance.json").read_text())
        self.assertEqual(acceptance["training_subjects"], 8)
        self.assertEqual(acceptance["test_records"], 2)
        self.assertEqual(acceptance["roundtrip"], "byte-identical CSV")
        self.assertEqual(acceptance["submission_sha256"], file_hash(path))
        self.assertTrue(acceptance["historical_artifacts_unchanged"])
        self.assertEqual(preserved, {p: file_hash(p) for p in preserved})
        self.assertTrue((self.output / "source/scripts/refit_track1_classical.py").is_file())

    def test_explicit_relocated_inputs_and_changed_test_features_do_not_fit_preprocessing(self):
        self.run_refit()
        first = load_bundle(self.output / "model.joblib")
        other_cache = self.root / "external-cache"
        self.cache_path.rename(other_cache)
        other_sample = self.root / "external-sample.csv"
        self.sample.rename(other_sample)
        self.loader.return_value = replace(self.cache, cache_path=other_cache, x_test=np.full((2, 2), 1e8))
        self.args.feature_cache, self.args.sample_submission = other_cache, other_sample
        self.args.output_dir = self.root / "results/second-refit"
        self.run_refit()
        second = load_bundle(self.args.output_dir / "model.joblib")
        self.assertEqual(first["preprocessing_summary"], second["preprocessing_summary"])
        for target in ("SBP", "DBP"):
            self.assertEqual(first["models"][target].booster_.model_to_string(),
                             second["models"][target].booster_.model_to_string())

    def test_existing_historical_output_refused_without_mutation(self):
        self.output.mkdir(parents=True)
        (self.output / "model.joblib").write_bytes(b"existing historical model")
        before = file_hash(self.output / "model.joblib")
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.run_refit()
        self.assertEqual(before, file_hash(self.output / "model.joblib"))
        self.args.resume = True
        with self.assertRaisesRegex(ValueError, "Cannot read metadata"):
            self.run_refit()
        self.assertEqual(before, file_hash(self.output / "model.joblib"))

    def test_interrupted_run_can_resume_then_completed_fit_is_reused(self):
        with patch.object(refit, "final_refit", side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.run_refit()
        self.assertEqual(json.loads((self.output / "status.json").read_text())["status"], "incomplete")
        self.args.resume = True
        path = self.run_refit()
        checksum = file_hash(path)
        with patch.object(study, "fit_pair", side_effect=AssertionError("Completed fit repeated")):
            self.run_refit()
        self.assertEqual(file_hash(path), checksum)

    def test_resume_rejects_changed_helper_provenance(self):
        self.run_refit()
        self.args.resume = True
        (self.root / refit.HELPER_SOURCES[0]).write_text("# changed helper\n")
        with self.assertRaisesRegex(ValueError, "incompatible refit provenance"):
            self.run_refit()

    def test_resume_rejects_corrupted_submission(self):
        path = self.run_refit()
        path.write_text("corrupted\n")
        self.args.resume = True
        with self.assertRaisesRegex(ValueError, "Corrupted completed final refit"):
            self.run_refit()

    def test_parent_provenance_and_numerical_mismatch_rejected(self):
        with patch.object(refit, "numerical_environment", return_value={"python": "wrong", "packages": {}}):
            with self.assertRaisesRegex(ValueError, "numerical environment"):
                self.run_refit()
        self.parent["scientific"]["seed"] = 7
        atomic_json(self.study / "provenance.json", self.parent)
        with self.assertRaisesRegex(ValueError, "fingerprint does not match"):
            self.run_refit()
        self.assertFalse(self.output.exists())

    def test_cache_and_sample_checksums_are_enforced(self):
        self.loader.return_value = replace(self.cache, fingerprint="b" * 64)
        with self.assertRaisesRegex(ValueError, "cache differs"):
            self.run_refit()
        self.loader.return_value = self.cache
        self.sample.write_text("ID,Predicted_SBP,Predicted_DBP\nchanged,0,0\n")
        with self.assertRaisesRegex(ValueError, "Sample-submission checksum"):
            self.run_refit()

    def test_changed_split_is_rejected(self):
        atomic_json(self.study / "split_manifest.json", {"train_subjects": [], "validation_subjects": []})
        with self.assertRaisesRegex(ValueError, "Saved split checksum"):
            self.run_refit()

    def test_ridge_and_svr_use_saved_parameters_without_boosting_budgets(self):
        for model, parameters in (
            ("ridge", {"alpha": 1., "solver": "cholesky", "fit_intercept": True}),
            ("svr", {"C": 1., "epsilon": .5, "gamma_multiplier": .3, "kernel": "rbf"}),
        ):
            with self.subTest(model=model):
                self.parent["candidates"] = {model: [parameters]}
                self.parent["fingerprint"] = digest({k: v for k, v in self.parent.items() if k != "fingerprint"})
                atomic_json(self.study / "provenance.json", self.parent)
                atomic_json(self.study / "status.json", {"status": "complete", "fingerprint": self.parent["fingerprint"]})
                study._worker_init({**study.CONTEXT, "identity": self.parent["fingerprint"]})
                comparison = self.root / "results/track1" / f"feat2lab_{model}/fixture/ppg_demo"
                trial_id = f"{model}__ppg_demo__001_{digest(parameters)[:10]}"
                study.run_comparison({"model": model, "feature_group": "ppg_demo", "directory": str(comparison),
                                      "candidates": [{"trial_id": trial_id, "params": parameters}]})
                self.args.model, self.args.output_dir = model, self.root / f"results/refit-{model}"
                with patch.object(study, "fit_pair", wraps=fit_pair) as fit:
                    self.run_refit()
                self.assertIsNone(fit.call_args.kwargs["fixed_iterations"])
                self.assertEqual(fit.call_args.args[1], parameters)
                self.assertNotIn("X_val", fit.call_args.kwargs)

    def test_changed_selection_or_trial_payload_is_rejected(self):
        selected_path = self.comparison / "best_result.json"
        changed = json.loads(selected_path.read_text())
        changed["best_iterations"]["SBP"] += 1
        atomic_json(selected_path, changed)
        with self.assertRaisesRegex(ValueError, "not the winning committed candidate"):
            self.run_refit()
        atomic_json(selected_path, self.selected)
        payload = self.comparison / "trials" / self.trial_id / "validation_predictions.csv"
        payload.write_text("corrupted\n")
        with self.assertRaisesRegex(ValueError, "Corrupted completed trial payload"):
            self.run_refit()

    def test_cli_reports_missing_inputs_without_traceback(self):
        completed = subprocess.run([sys.executable, str(ROOT / "scripts/refit_track1_classical.py"),
            "--study-dir", str(self.root / "absent"), "--model", "lgbm", "--feature-set", "ppg_demo",
            "--output-dir", str(self.output)], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("Study directory does not exist", completed.stderr)
        self.assertNotIn("Traceback", completed.stderr)
        bad_model = subprocess.run([sys.executable, str(ROOT / "scripts/refit_track1_classical.py"),
            "--study-dir", str(self.study), "--model", "unknown", "--feature-set", "ppg_demo",
            "--output-dir", str(self.output)], capture_output=True, text=True)
        self.assertEqual(bad_model.returncode, 2)
        self.assertIn("invalid choice", bad_model.stderr)


if __name__ == "__main__":
    unittest.main()
