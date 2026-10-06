"""Classical-model feature isolation, missingness, refit and persistence checks."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor.methods.classical import (
    build_model, candidate_parameters, fit_pair, fit_preprocessor,
    load_bundle, predict_bundle, save_bundle, score_pair,
)


class ClassicalModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.thread_limit = threadpool_limits(limits=1)

    @classmethod
    def tearDownClass(cls):
        cls.thread_limit.restore_original_limits()

    def setUp(self):
        self.names = ["varying", "empty", "complete_constant", "partial_constant", "partly_missing"]
        self.X = np.array([[1, np.nan, 7, 3, np.nan],
                           [2, np.nan, 7, np.nan, 0],
                           [3, np.nan, 7, 3, 1],
                           [4, np.nan, 7, 3, 0]], dtype=float)
        self.ridge_params = {"alpha": 1.0, "fit_intercept": True, "solver": "cholesky"}

    def _lgbm_params(self):
        return {"objective": "regression_l1", "learning_rate": 0.1,
                "n_estimators": 30, "num_leaves": 7, "min_child_samples": 2,
                "deterministic": True, "force_col_wise": True,
                "n_jobs": 1, "verbosity": -1, "early_stopping_rounds": 4}

    def _regression_data(self):
        rng = np.random.default_rng(81)
        X = rng.normal(size=(72, 4))
        y = np.column_stack([115 + 8 * X[:, 0] - 3 * X[:, 1],
                             75 + 4 * X[:, 2] + 2 * X[:, 3]])
        X[::7, 1] = np.nan
        return X[:52], y[:52], X[52:], y[52:], ["a", "b", "c", "d"]

    def test_candidate_grids_have_exact_counts_and_no_duplicate_parameters(self):
        expected = {"ridge": 7, "lgbm": 24, "svr": 24}
        for model_id, count in expected.items():
            with self.subTest(model=model_id):
                config = yaml.safe_load((ROOT / f"configs/methods/feat2lab_{model_id}/track1_core_v1.yaml").read_text())
                candidates = candidate_parameters(model_id, config)
                self.assertEqual(len(candidates), count)
                self.assertEqual(len({repr(sorted(candidate.items())) for candidate in candidates}), count)
                self.assertEqual(candidates, candidate_parameters(model_id, config))
                if model_id == "ridge":
                    self.assertEqual([candidate["alpha"] for candidate in candidates], [.01, .1, 1, 10, 100, 1000, 10000])
                elif model_id == "lgbm":
                    self.assertTrue(all(candidate["early_stopping_rounds"] == 100 for candidate in candidates))

    def test_preprocessing_uses_only_training_data_and_reuses_column_mask(self):
        processor = fit_preprocessor("ridge", self.X, self.names)
        self.assertEqual(processor.retained_features, ["varying", "partly_missing"])
        self.assertEqual(processor.dropped_all_missing, ("empty",))
        self.assertEqual(processor.dropped_fully_observed_constant, ("complete_constant",))
        self.assertEqual(processor.dropped_after_imputation, ("partial_constant",))
        np.testing.assert_allclose(processor.medians, [2.5, 0])
        np.testing.assert_allclose(processor.scaler.mean_, [2.5, .25])
        validation = np.array([[1000, 999, -2000, -3000, np.nan]], dtype=float)
        transformed = processor.transform(validation, self.names)
        self.assertEqual(transformed.shape, (1, 2))
        expected_last = (0 - .25) / np.sqrt(3 / 16)
        self.assertAlmostEqual(transformed[0, 1], expected_last)
        np.testing.assert_allclose(processor.medians, [2.5, 0])
        np.testing.assert_allclose(processor.scaler.mean_, [2.5, .25])
        self.assertTrue(np.isfinite(transformed).all())

    def test_lightgbm_retains_native_missingness_in_partial_constant_column(self):
        processor = fit_preprocessor("lgbm", self.X, self.names)
        self.assertEqual(processor.retained_features, ["varying", "partial_constant", "partly_missing"])
        transformed = processor.transform(self.X, self.names)
        self.assertTrue(np.isnan(transformed[1, 1]))
        self.assertTrue(np.isnan(transformed[0, 2]))
        self.assertIsNone(processor.medians)
        self.assertIsNone(processor.scaler)

    def test_svr_gamma_uses_final_retained_dimension(self):
        processor = fit_preprocessor("svr", self.X, self.names)
        params = {"C": 10, "epsilon": .5, "gamma_multiplier": .3, "kernel": "rbf"}
        model = build_model("svr", params, len(processor.retained_features))
        self.assertAlmostEqual(model.gamma, .15)
        self.assertEqual(params["gamma_multiplier"], .3)
        self.assertNotIn("gamma", params)

    def test_invalid_inputs_and_feature_order_are_rejected(self):
        processor = fit_preprocessor("ridge", self.X, self.names)
        with self.assertRaisesRegex(ValueError, "names/order"):
            processor.transform(self.X[:, ::-1], self.names[::-1])
        with self.assertRaisesRegex(ValueError, "Infinite"):
            processor.transform(np.full((2, 5), np.inf), self.names)
        with self.assertRaisesRegex(ValueError, "No usable"):
            fit_preprocessor("ridge", np.array([[np.nan, 2], [np.nan, 2]]), ["empty", "constant"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            fit_preprocessor("ridge", np.ones((3, 2)), ["same", "same"])

    def test_pair_target_order_and_joblib_roundtrip(self):
        X, y, X_val, y_val, names = self._regression_data()
        choices = {
            "ridge": self.ridge_params,
            "svr": {"C": 10, "epsilon": .5, "gamma_multiplier": .3, "kernel": "rbf"},
            "lgbm": self._lgbm_params(),
        }
        with tempfile.TemporaryDirectory() as folder:
            for model_id, parameters in choices.items():
                with self.subTest(model=model_id):
                    bundle = fit_pair(model_id, parameters, X, y, names, X_val, y_val)
                    prediction = predict_bundle(bundle, X_val, names)
                    self.assertEqual(prediction.shape, y_val.shape)
                    self.assertTrue(np.isfinite(prediction).all())
                    self.assertEqual(bundle["target_names"], ["SBP", "DBP"])
                    self.assertGreater(prediction[:, 0].mean(), prediction[:, 1].mean())
                    path = Path(folder) / (model_id + ".joblib")
                    save_bundle(path, bundle)
                    restored = load_bundle(path)
                    np.testing.assert_allclose(prediction, predict_bundle(restored, X_val, names), rtol=0, atol=0)
                    with self.assertRaisesRegex(ValueError, "names/order"):
                        predict_bundle(restored, X_val[:, ::-1], names[::-1])
                    if model_id == "lgbm":
                        for target in ("SBP", "DBP"):
                            self.assertGreaterEqual(bundle["best_iterations"][target], 1)
                            self.assertLessEqual(bundle["best_iterations"][target], parameters["n_estimators"])
                            self.assertIn("l1", bundle["history"][target]["validation"])
                            self.assertEqual(len(bundle["history"][target]["train"]["l1"]),
                                             len(bundle["history"][target]["validation"]["l1"]))

    def test_final_lightgbm_refit_uses_target_budgets_without_validation_callbacks(self):
        from lightgbm import LGBMRegressor
        X, y, X_val, y_val, names = self._regression_data()
        calls = []
        original = LGBMRegressor.fit

        def record_fit(estimator, *args, **kwargs):
            calls.append({"n_estimators": estimator.get_params()["n_estimators"], "kwargs": dict(kwargs)})
            return original(estimator, *args, **kwargs)

        with patch.object(LGBMRegressor, "fit", new=record_fit):
            bundle = fit_pair("lgbm", self._lgbm_params(), np.vstack([X, X_val]),
                              np.vstack([y, y_val]), names, fixed_iterations={"SBP": 7, "DBP": 11})
        self.assertEqual([call["n_estimators"] for call in calls], [7, 11])
        self.assertTrue(all("eval_set" not in call["kwargs"] and "callbacks" not in call["kwargs"] for call in calls))
        self.assertEqual(bundle["best_iterations"], {"SBP": 7, "DBP": 11})
        self.assertEqual(bundle["history"], {"SBP": {}, "DBP": {}})
        self.assertEqual(bundle["validation_records"], 0)
        self.assertEqual(bundle["training_records"], 72)
        with self.assertRaisesRegex(ValueError, "no validation"):
            fit_pair("lgbm", self._lgbm_params(), X, y, names, X_val, y_val,
                     fixed_iterations={"SBP": 7, "DBP": 11})

    def test_validation_targets_cannot_change_ridge_fit_or_training_statistics(self):
        X, y, X_val, y_val, names = self._regression_data()
        first = fit_pair("ridge", self.ridge_params, X, y, names, X_val, y_val)
        second = fit_pair("ridge", self.ridge_params, X, y, names, X_val * 1000, y_val + 500)
        np.testing.assert_array_equal(first["preprocessor"].medians, second["preprocessor"].medians)
        np.testing.assert_array_equal(first["preprocessor"].scaler.mean_, second["preprocessor"].scaler.mean_)
        np.testing.assert_array_equal(predict_bundle(first, X_val, names), predict_bundle(second, X_val, names))

    def test_record_weighted_metric_has_correct_target_order(self):
        actual = np.array([[110, 70], [120, 80]])
        predicted = np.array([[112, 72], [126, 84]])
        metrics = score_pair(actual, predicted)
        self.assertEqual(metrics["records"], 2)
        self.assertEqual(metrics["sbp_mae"], 4)
        self.assertEqual(metrics["dbp_mae"], 3)
        self.assertAlmostEqual(metrics["weighted_mae"], 3.6)


if __name__ == "__main__":
    unittest.main()
