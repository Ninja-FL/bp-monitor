"""Study selection, committed trials, recovery, final fitting, and inference."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import csv
import json
import multiprocessing
from pathlib import Path
import signal
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor.data.classical import FeatureCache, feature_set_columns, feature_set_indices
from bp_monitor.experiments import classical as study
from bp_monitor.experiments.provenance import atomic_json, digest, file_hash
from bp_monitor.methods.classical import candidate_parameters, fit_pair, load_bundle, predict_bundle


def hold_study_lock(path, ready):
    """Spawn-safe helper; the parent terminates this process to test OS release."""
    with study.study_lock(Path(path)):
        ready.set()
        signal.alarm(30)
        signal.pause()


def tiny_cache(root):
    names = ("ppg_ir_1__pulse_duration_s__median", "demo_age_years")
    x = np.column_stack([np.linspace(0.4, 1.2, 12), np.linspace(20, 70, 12)])
    x[2, 1] = np.nan
    y = np.column_stack([90 + np.arange(12) * 3, 55 + np.arange(12) * 1.5])
    subjects = np.repeat(["0001", "0002", "0003", "0004"], 3)
    ids = np.array([f"subject_{subject}_{index % 3 + 1}" for index, subject in enumerate(subjects)])
    return FeatureCache(
        cache_path=root / "frozen", fingerprint="a" * 64,
        schema={"features": [{"name": name, "role": "feature"} for name in names]},
        feature_names=names, train_ids=ids, test_ids=np.array(["subject_0099_1", "subject_0100_1"]),
        train_subjects=subjects, test_subjects=np.array(["0099", "0100"]),
        x_train=x, x_test=np.array([[0.5, 35], [0.9, np.nan]]), y_train=y,
        groups={"ppg": names[:1], "ecg": (), "pat": (), "demo": names[1:], "motion": ()},
        completion={"file_sha256": {"features_train.csv.gz": "frozen-cache-checksum"}},
    )


class ClassicalStudyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.cache = tiny_cache(self.root)
        self.names = feature_set_columns(self.cache, "all")
        self.context = {
            "x": self.cache.x_train, "y": self.cache.y_train,
            "ids": self.cache.train_ids, "subjects": self.cache.train_subjects,
            "train_indices": np.arange(9), "validation_indices": np.arange(9, 12),
            "columns": {"all": self.names}, "column_indices": {"all": feature_set_indices(self.cache, "all")},
            "identity": "test-study", "feature_fingerprint": self.cache.fingerprint,
            "seed": 42, "stop_file": str(self.root / "stop_requested.json"),
        }
        study._worker_init(self.context)
        self.addCleanup(study._worker_init, None)
        self.job = {
            "model": "ridge", "feature_group": "all", "directory": str(self.root / "comparison"),
            "candidates": [
                {"trial_id": "ridge-small", "params": {"alpha": 0.1, "solver": "svd"}},
                {"trial_id": "ridge-large", "params": {"alpha": 100.0, "solver": "svd"}},
            ],
        }

    def test_metrics_weight_records_and_validate_target_order(self):
        truth = np.array([[100, 60], [130, 80], [160, 100]])
        prediction = truth + np.array([[10, 2], [4, -3], [-1, 7]])
        score = study.metrics(truth, prediction)
        self.assertEqual(score["sbp_mae"], 5)
        self.assertEqual(score["dbp_mae"], 4)
        self.assertAlmostEqual(score["weighted_mae"], 4.6)
        for malformed in (np.empty((0, 2)), np.ones((3, 1)), np.full((3, 2), np.nan)):
            with self.assertRaises(ValueError):
                study.metrics(truth, malformed)

    def test_complete_grid_has_385_deterministic_candidate_pairs(self):
        config = study.resolve_config(ROOT / "configs/methods/feat2lab_study/track1_core_v1.yaml")
        sizes = {}
        for model, model_config in config["model_configs"].items():
            candidates = candidate_parameters(model, model_config)
            sizes[model] = len(candidates)
            self.assertEqual(len({digest(candidate) for candidate in candidates}), len(candidates))
            reordered = copy.deepcopy(model_config)
            reordered["grid"] = dict(reversed(list(reordered["grid"].items())))
            self.assertEqual(candidates, candidate_parameters(model, reordered))
        self.assertEqual(sizes, {"ridge": 7, "lgbm": 24, "svr": 24})
        self.assertEqual(len(config["feature_sets"]) * sum(sizes.values()), 385)

    def test_completed_trials_skip_fitting_and_corrupt_payloads_fail(self):
        result = study.run_comparison(self.job)
        self.assertTrue(result["complete"])
        self.assertEqual(len(result["trials"]), 2)
        best = result["best"]
        bundle = load_bundle(best["model_path"])
        pred = predict_bundle(bundle, self.cache.x_train[9:], self.names)
        self.assertEqual(study.metrics(self.cache.y_train[9:], pred), best["validation_metrics"])
        self.assertEqual(bundle["study_metadata"]["fit_partition"], "development_training")
        with patch.object(study, "fit_pair", side_effect=AssertionError("Completed trial was refitted")):
            resumed = study.run_comparison(self.job)
        self.assertEqual([row["trial_id"] for row in resumed["trials"]], [row["trial_id"] for row in result["trials"]])
        marker = Path(self.job["directory"]) / "trials" / self.job["candidates"][0]["trial_id"] / "result.json"
        with self.assertRaisesRegex(ValueError, "Incompatible trial provenance"):
            study.read_completed(marker, "different-study")
        with (marker.parent / "validation_predictions.csv").open("a") as stream:
            stream.write("corrupted row\n")
        with self.assertRaisesRegex(ValueError, "Corrupted completed trial"):
            study.run_comparison(self.job)

    def test_partial_and_failed_trials_retry_but_completed_trials_do_not(self):
        first_path = Path(self.job["directory"]) / "trials/ridge-small"
        first_path.mkdir(parents=True)
        (first_path / "validation_predictions.csv").write_text("partial previous attempt\n")
        self.assertIsNone(study.read_completed(first_path / "result.json", self.context["identity"]))
        calls = []

        def once_failed(*args, **kwargs):
            calls.append(args)
            if len(calls) == 1:
                raise RuntimeError("simulated interrupted candidate")
            return fit_pair(*args, **kwargs)

        with patch.object(study, "fit_pair", side_effect=once_failed):
            failed = study.run_comparison(self.job)
        self.assertFalse(failed["complete"])
        self.assertEqual({row["status"] for row in failed["trials"]}, {"complete", "failed"})
        self.assertTrue((first_path / "failure.txt").exists())
        with patch.object(study, "fit_pair", wraps=fit_pair) as fitter:
            recovered = study.run_comparison(self.job)
        self.assertTrue(recovered["complete"])
        self.assertEqual(fitter.call_count, 1)
        self.assertTrue(all(row["status"] == "complete" for row in recovered["trials"]))

    def test_lost_best_bundle_is_rebuilt_from_committed_winner(self):
        original = study.run_comparison(self.job)
        Path(original["best"]["model_path"]).unlink()
        with patch.object(study, "fit_pair", wraps=fit_pair) as fitter:
            restored = study.run_comparison(self.job)
        self.assertEqual(fitter.call_count, 1)
        self.assertEqual(original["best"]["validation_metrics"], restored["best"]["validation_metrics"])
        self.assertTrue(Path(restored["best"]["model_path"]).is_file())

    def test_final_refit_uses_all_rows_and_predictions_round_trip(self):
        best = study.run_comparison(self.job)["best"]
        directory = self.root / "final_fit"
        with patch.object(study, "fit_pair", wraps=fit_pair) as fitter:
            result = study.final_refit(best, self.cache, directory, self.context["identity"], seed=42)
        args, kwargs = fitter.call_args
        self.assertEqual(len(args[2]), len(self.cache.train_ids))
        self.assertNotIn("X_val", kwargs)
        self.assertIsNone(kwargs["fixed_iterations"])
        bundle = load_bundle(directory / "model.joblib")
        self.assertEqual(bundle["training_records"], 12)
        self.assertEqual(bundle["validation_records"], 0)
        self.assertEqual(bundle["preprocessing_summary"]["training_records"], 12)
        self.assertEqual(result["training_subjects"], 4)
        self.assertEqual(result["fit_partition"], "all_training")
        self.assertNotIn("validation_metrics", result)
        regenerated = self.root / "regenerated.csv"
        cli = argparse.Namespace(feature_cache="fixture", model=str(directory / "model.joblib"), output=str(regenerated))
        with patch.object(study, "load_feature_cache", return_value=self.cache):
            study.predict_saved(cli)
        self.assertEqual(file_hash(regenerated), file_hash(directory / "final_submission.csv"))
        with regenerated.open() as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(reader.fieldnames, ["ID", "Predicted_SBP", "Predicted_DBP"])
            rows = list(reader)
        self.assertEqual([row["ID"] for row in rows], self.cache.test_ids.tolist())
        self.assertTrue(np.isfinite([[float(row["Predicted_SBP"]), float(row["Predicted_DBP"])] for row in rows]).all())

    def test_lightgbm_final_refit_reuses_each_target_iteration_budget(self):
        winner = {
            "feature_group": "all", "model": "lgbm", "trial_id": "fixture-lgbm",
            "params": {"objective": "regression_l1", "n_estimators": 30, "learning_rate": 0.1,
                       "num_leaves": 3, "min_child_samples": 2, "verbosity": -1,
                       "early_stopping_rounds": 5, "deterministic": True},
            "best_iterations": {"SBP": 3, "DBP": 5},
        }
        directory = self.root / "final_lgbm"
        with patch.object(study, "fit_pair", wraps=fit_pair) as fitter:
            study.final_refit(winner, self.cache, directory, self.context["identity"], seed=42)
        self.assertEqual(fitter.call_args.kwargs["fixed_iterations"], winner["best_iterations"])
        self.assertNotIn("X_val", fitter.call_args.kwargs)
        bundle = load_bundle(directory / "model.joblib")
        self.assertEqual(bundle["best_iterations"], winner["best_iterations"])
        self.assertEqual(bundle["validation_records"], 0)
        for target, count in winner["best_iterations"].items():
            self.assertEqual(bundle["models"][target].get_params()["n_estimators"], count)
            self.assertEqual(bundle["history"][target], {})

    def test_final_refit_reuses_verified_completion_and_rejects_corruption(self):
        best = study.run_comparison(self.job)["best"]
        directory = self.root / "final_fit"
        original = study.final_refit(best, self.cache, directory, self.context["identity"], seed=42)
        before = {path.name: file_hash(path) for path in directory.iterdir() if path.is_file()}
        with patch.object(study, "fit_pair", side_effect=AssertionError("Completed final refit was trained again")):
            reused = study.final_refit(best, self.cache, directory, self.context["identity"], seed=42)
            self.assertEqual(reused, original)
            self.assertEqual(before, {path.name: file_hash(path) for path in directory.iterdir() if path.is_file()})
            with self.assertRaisesRegex(ValueError, "incompatible provenance"):
                study.final_refit(best, self.cache, directory, "different-study", seed=42)
            with self.assertRaisesRegex(ValueError, "incompatible provenance"):
                study.final_refit({**best, "trial_id": "different-trial"}, self.cache, directory, self.context["identity"], seed=42)
            with (directory / "final_submission.csv").open("a") as stream:
                stream.write("corruption\n")
            with self.assertRaisesRegex(ValueError, "Corrupted completed final refit"):
                study.final_refit(best, self.cache, directory, self.context["identity"], seed=42)

    def test_lock_contention_and_os_release_after_process_termination(self):
        path = self.root / ".locks/study.lock"
        context = multiprocessing.get_context("spawn")
        ready = context.Event()
        process = context.Process(target=hold_study_lock, args=(str(path), ready))
        process.start()
        try:
            self.assertTrue(ready.wait(timeout=10), "Lock holder failed to start")
            with self.assertRaisesRegex(ValueError, "Another process owns this study"):
                with study.study_lock(path):
                    self.fail("Concurrent study acquired an owned lock")
        finally:
            process.terminate()
            process.join(timeout=10)
            if process.is_alive():
                process.kill()
                process.join(timeout=10)
        self.assertTrue(path.exists(), "The stale lock file should remain harmless")
        with study.study_lock(path):
            self.assertTrue(path.read_text().strip().isdigit())

    def test_wrong_best_pointer_identity_is_repaired(self):
        best = study.run_comparison(self.job)["best"]
        pointer = Path(self.job["directory"]) / "best_model.json"
        metadata = json.loads(pointer.read_text())
        metadata["study_fingerprint"] = "other-study"
        atomic_json(pointer, metadata)
        with patch.object(study, "fit_pair", wraps=fit_pair) as fitter:
            restored = study.run_comparison(self.job)
        self.assertEqual(fitter.call_count, 1)
        self.assertEqual(restored["best"]["validation_metrics"], best["validation_metrics"])
        self.assertEqual(json.loads(pointer.read_text())["study_fingerprint"], self.context["identity"])

    def test_per_trial_progress_runs_for_new_and_resumed_candidates(self):
        events = []
        study.run_comparison(self.job, on_trial_end=lambda: events.append("completed"))
        self.assertEqual(len(events), len(self.job["candidates"]))
        with patch.object(study, "fit_pair", side_effect=AssertionError("Completed candidates refitted")):
            study.run_comparison(self.job, on_trial_end=lambda: events.append("resumed"))
        self.assertEqual(events, ["completed", "completed", "resumed", "resumed"])

    def test_two_spawned_workers_match_serial_predictions_for_all_models(self):
        parameters = {
            "ridge": {"alpha": 0.1, "solver": "svd"},
            "svr": {"C": 10, "epsilon": 0.5, "kernel": "rbf", "gamma_multiplier": 0.3},
            "lgbm": {"objective": "regression_l1", "n_estimators": 20, "learning_rate": 0.1,
                     "num_leaves": 3, "min_child_samples": 2, "verbosity": -1,
                     "early_stopping_rounds": 3, "deterministic": True},
        }
        jobs = [{"model": model, "feature_group": "all", "directory": str(self.root / "serial" / model),
                 "candidates": [{"trial_id": model + "-fixture", "params": params}]}
                for model, params in parameters.items()]
        serial = [study.run_comparison(job) for job in jobs]
        parallel_jobs = [{**job, "directory": str(self.root / "parallel" / job["model"])} for job in jobs]
        with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=study._worker_init, initargs=(self.context,)) as pool:
            futures = [pool.submit(study.run_comparison, job) for job in parallel_jobs]
            parallel = [future.result(timeout=60) for future in futures]
        for first, second in zip(serial, parallel):
            self.assertTrue(first["complete"])
            self.assertTrue(second["complete"])
            for key in ("train_metrics", "validation_metrics", "best_iterations", "retained_feature_count", "params"):
                self.assertEqual(first["best"][key], second["best"][key])
            self.assertEqual(file_hash(first["best"]["prediction_path"]), file_hash(second["best"]["prediction_path"]))

    def test_source_changes_before_refit_or_after_reporting_leave_study_incomplete(self):
        for stage in ("before_refit", "after_reporting"):
            with self.subTest(stage=stage):
                run_root = self.root / stage
                run_root.mkdir()
                sample = run_root / "sample.csv"
                study.write_submission(sample, self.cache.test_ids, np.zeros((2, 2)))
                config = {
                    "study": "fixture", "feature_cache": str(self.cache.cache_path), "sample_submission": str(sample),
                    "split_manifest": str(run_root / "split.json"), "seed": 42, "validation_subjects": 1,
                    "feature_sets": ["demo"], "models": {"ridge": "fixture"}, "final_refit": True,
                    "model_configs": {"ridge": {"model": "ridge", "parameters": {"solver": "svd"}, "grid": {"alpha": [1.0]}}},
                }
                args = argparse.Namespace(config="fixture", workers=1, resume=None, pilot=False, no_progress=True)
                sources = [{}, {"changed.py": "new-hash"}] if stage == "before_refit" else [{}, {}, {"changed.py": "new-hash"}]
                with patch.object(study, "resolve_config", return_value=config), patch.object(study, "load_feature_cache", return_value=self.cache), patch.object(study, "numerical_environment", return_value={"python": "fixture"}), patch.object(study, "training_sources", side_effect=sources), patch("bp_monitor.experiments.classical_reporting.build_classical_report", return_value={}), patch.object(study, "final_refit", wraps=study.final_refit) as refitter:
                    with self.assertLogs(study.LOGGER, level="ERROR"), self.assertRaisesRegex(RuntimeError, "[Ss]ource"):
                        study.run_study(args, root=run_root)
                status_files = list((run_root / "results/track1/feat2lab_study").glob("*/status.json"))
                self.assertEqual(len(status_files), 1)
                status = json.loads(status_files[0].read_text())
                self.assertEqual(status["status"], "incomplete")
                self.assertTrue((status_files[0].parent / "stop_requested.json").exists())
                self.assertFalse((status_files[0].parent / "summary.json").exists())
                self.assertEqual(refitter.call_count, 0 if stage == "before_refit" else 1)

    def test_study_resume_rejects_changed_provenance(self):
        sample = self.root / "sample.csv"
        study.write_submission(sample, self.cache.test_ids, np.zeros((2, 2)))
        config = {
            "study": "fixture", "feature_cache": str(self.cache.cache_path), "sample_submission": str(sample),
            "split_manifest": str(self.root / "split.json"), "seed": 42, "validation_subjects": 1,
            "feature_sets": ["demo"], "models": {"ridge": "fixture"}, "final_refit": False,
            "model_configs": {"ridge": {"model": "ridge", "parameters": {"solver": "svd"}, "grid": {"alpha": [1.0]}}},
        }
        args = argparse.Namespace(config="fixture", workers=1, resume=None, pilot=False, no_progress=True)
        env = {"python": "fixture", "packages": {"numpy": np.__version__}}
        with patch.object(study, "resolve_config", return_value=config), patch.object(study, "load_feature_cache", return_value=self.cache), patch.object(study, "numerical_environment", return_value=env), patch.object(study, "training_sources", return_value={}), patch("bp_monitor.experiments.classical_reporting.build_classical_report", return_value={}):
            directory = study.run_study(args, root=self.root)
            args.resume = directory.name
            with patch.object(study, "fit_pair", side_effect=AssertionError("Completed study refitted candidates")):
                self.assertEqual(study.run_study(args, root=self.root), directory)
            changed = copy.deepcopy(config)
            changed["model_configs"]["ridge"]["grid"]["alpha"] = [2.0]
            with patch.object(study, "resolve_config", return_value=changed), self.assertRaisesRegex(ValueError, "Resume refused"):
                study.run_study(args, root=self.root)
            with patch.object(study, "training_sources", return_value={"changed-source.py": "changed-hash"}), self.assertRaisesRegex(ValueError, "Resume refused"):
                study.run_study(args, root=self.root)
            with patch.object(study, "numerical_environment", return_value={"python": "changed"}), self.assertRaisesRegex(ValueError, "Resume refused"):
                study.run_study(args, root=self.root)


if __name__ == "__main__":
    unittest.main()
