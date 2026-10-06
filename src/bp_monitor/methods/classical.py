"""Training-only preprocessing and paired SBP/DBP conventional regressors.

All public matrices use columns in the supplied ``feature_names`` order, and
target matrices always use [SBP, DBP] in mmHg. No target scaling is applied.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math
import os
from pathlib import Path
import tempfile

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


TARGET_NAMES = ("SBP", "DBP")
MODEL_IDS = ("ridge", "lgbm", "svr")


def _model_id(model_id):
    if model_id not in MODEL_IDS:
        raise ValueError(f"Unknown classical model: {model_id}")
    return model_id


def _names(feature_names):
    names = tuple(feature_names)
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("Feature names must be nonempty strings")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate feature names")
    return names


def _matrix(values, feature_names, require_rows=True):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(feature_names):
        raise ValueError("Feature matrix shape does not match ordered feature names")
    if require_rows and values.shape[0] == 0:
        raise ValueError("Feature matrix has no records")
    if np.isinf(values).any():
        raise ValueError("Infinite feature values are invalid; missing values must be NaN")
    return values


def _targets(values, records):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (records, 2) or not np.isfinite(values).all():
        raise ValueError("Targets must be finite [SBP, DBP] pairs for every record")
    return values


def candidate_parameters(model_id, config):
    """Expand an explicit Cartesian grid in stable, alphabetical key order.

    Returned dictionaries include base parameters and internal settings such as
    ``gamma_multiplier`` and ``early_stopping_rounds`` needed by ``fit_pair``.
    """
    _model_id(model_id)
    if config.get("model") != model_id:
        raise ValueError("Model configuration identity mismatch")
    allowed = {"model", "parameters", "grid"}
    if model_id == "lgbm":
        allowed.add("early_stopping_rounds")
    if set(config) - allowed or not {"model", "parameters", "grid"} <= set(config):
        raise ValueError("Invalid model configuration keys")
    base, grid = config["parameters"], config["grid"]
    if not isinstance(base, dict) or not isinstance(grid, dict) or not grid:
        raise ValueError("Model parameters and a nonempty grid must be mappings")
    if set(base) & set(grid):
        raise ValueError("A parameter cannot occur in both base parameters and the grid")
    for name, values in grid.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"Grid values must be nonempty lists: {name}")
        if len({repr(value) for value in values}) != len(values):
            raise ValueError(f"Duplicate candidate values: {name}")
    keys = sorted(grid)
    candidates = [{**base, **dict(zip(keys, values))}
                  for values in product(*(grid[key] for key in keys))]
    if model_id == "lgbm":
        patience = config.get("early_stopping_rounds")
        if not isinstance(patience, int) or isinstance(patience, bool) or patience < 1:
            raise ValueError("LightGBM early_stopping_rounds must be a positive integer")
        candidates = [{**candidate, "early_stopping_rounds": patience} for candidate in candidates]
    return candidates


@dataclass
class FeaturePreprocessor:
    """Fitted column selection and numeric transforms shared by the target pair."""

    model_id: str
    feature_names: tuple[str, ...]
    retained_indices: np.ndarray
    medians: np.ndarray | None
    scaler: StandardScaler | None
    dropped_all_missing: tuple[str, ...]
    dropped_fully_observed_constant: tuple[str, ...]
    dropped_after_imputation: tuple[str, ...]
    training_records: int

    @property
    def retained_features(self):
        return [self.feature_names[index] for index in self.retained_indices]

    def transform(self, values, feature_names):
        if _names(feature_names) != self.feature_names:
            raise ValueError("Input feature names/order differ from the fitted preprocessing bundle")
        matrix = _matrix(values, self.feature_names, require_rows=False)
        result = matrix[:, self.retained_indices].copy()
        if self.medians is not None:
            result = np.where(np.isnan(result), self.medians, result)
        if self.scaler is not None and len(result):
            result = self.scaler.transform(result)
        return result

    def summary(self):
        return {
            "input_features": len(self.feature_names),
            "retained_features": len(self.retained_indices),
            "training_records": self.training_records,
            "dropped_all_missing": list(self.dropped_all_missing),
            "dropped_fully_observed_constant": list(self.dropped_fully_observed_constant),
            "dropped_after_imputation": list(self.dropped_after_imputation),
            "imputation": "training median" if self.medians is not None else "none; native NaN",
            "scaling": "training StandardScaler" if self.scaler is not None else "none",
            "missing_indicators": False,
        }


def fit_preprocessor(model_id, X_train, feature_names):
    """Fit without access to validation or test observations or BP targets."""
    _model_id(model_id)
    names = _names(feature_names)
    matrix = _matrix(X_train, names)
    finite = ~np.isnan(matrix)
    counts = finite.sum(axis=0)
    minimum = np.where(finite, matrix, np.inf).min(axis=0)
    maximum = np.where(finite, matrix, -np.inf).max(axis=0)
    all_missing = counts == 0
    complete_constant = (counts == len(matrix)) & (minimum == maximum)
    keep = np.flatnonzero(~all_missing & ~complete_constant)
    if not len(keep):
        raise ValueError("No usable training features remain after missing/constant filtering")
    medians, scaler = None, None
    dropped_imputed = []
    if model_id in ("ridge", "svr"):
        selected = matrix[:, keep]
        medians = np.nanmedian(selected, axis=0)
        imputed = np.where(np.isnan(selected), medians, selected)
        nonconstant = np.ptp(imputed, axis=0) != 0
        dropped_imputed = [names[index] for index in keep[~nonconstant]]
        keep, medians, imputed = keep[nonconstant], medians[nonconstant], imputed[:, nonconstant]
        if not len(keep):
            raise ValueError("No usable training features remain after median imputation")
        scaler = StandardScaler().fit(imputed)
    return FeaturePreprocessor(
        model_id=model_id, feature_names=names, retained_indices=keep,
        medians=medians, scaler=scaler,
        dropped_all_missing=tuple(name for name, drop in zip(names, all_missing) if drop),
        dropped_fully_observed_constant=tuple(name for name, drop in zip(names, complete_constant) if drop),
        dropped_after_imputation=tuple(dropped_imputed), training_records=len(matrix),
    )


def build_model(model_id, parameters, n_features, seed=42, fixed_iterations=None):
    """Construct one target regressor; callers control external thread pools."""
    _model_id(model_id)
    if n_features < 1:
        raise ValueError("At least one retained predictor is required")
    params = dict(parameters)
    if model_id == "ridge":
        return Ridge(**params)
    if model_id == "svr":
        if "gamma" in params:
            raise ValueError("Specify gamma_multiplier, not an independent SVR gamma")
        multiplier = float(params.pop("gamma_multiplier"))
        if not math.isfinite(multiplier) or multiplier <= 0:
            raise ValueError("SVR gamma_multiplier must be finite and positive")
        params["gamma"] = multiplier / n_features
        return SVR(**params)
    from lightgbm import LGBMRegressor
    params.pop("early_stopping_rounds", None)
    if params.get("n_jobs", 1) != 1:
        raise ValueError("LightGBM candidate fits use n_jobs=1; parallelism belongs to the study")
    params.update(n_jobs=1, random_state=seed, use_missing=True, zero_as_missing=False)
    if fixed_iterations is not None:
        if not isinstance(fixed_iterations, (int, np.integer)) or isinstance(fixed_iterations, bool) or fixed_iterations < 1:
            raise ValueError("Fixed LightGBM iterations must be a positive integer")
        params["n_estimators"] = int(fixed_iterations)
    return LGBMRegressor(**params)


def fit_pair(model_id, params, X_train, y_train, feature_names, X_val=None, y_val=None,
             fixed_iterations=None, seed=42):
    """Fit separate named BP models sharing one candidate and preprocessor.

    LightGBM development fits use per-target MAE early stopping. Final refits
    require saved target-specific ``fixed_iterations`` and receive no eval set.
    """
    _model_id(model_id)
    names = _names(feature_names)
    matrix = _matrix(X_train, names)
    targets = _targets(y_train, len(matrix))
    if len(matrix) < 2:
        raise ValueError("Model fitting requires at least two training records")
    if (X_val is None) != (y_val is None):
        raise ValueError("Validation features and targets must be supplied together")
    validation = _matrix(X_val, names) if X_val is not None else None
    validation_targets = _targets(y_val, len(validation)) if validation is not None else None
    if model_id != "lgbm" and fixed_iterations is not None:
        raise ValueError("Fixed iteration budgets apply only to LightGBM")
    if model_id == "lgbm":
        if fixed_iterations is not None:
            if validation is not None or set(fixed_iterations) != set(TARGET_NAMES):
                raise ValueError("LightGBM final refit requires both target iteration counts and no validation set")
        elif validation is None:
            raise ValueError("LightGBM requires validation data for development or fixed iterations for final refit")
    processor = fit_preprocessor(model_id, matrix, names)
    train = processor.transform(matrix, names)
    valid = processor.transform(validation, names) if validation is not None else None
    models, iterations, histories, fitted_iterations = {}, {}, {}, {}
    for index, target in enumerate(TARGET_NAMES):
        fixed = fixed_iterations[target] if fixed_iterations is not None else None
        estimator = build_model(model_id, params, train.shape[1], seed=seed, fixed_iterations=fixed)
        history = {}
        if model_id == "lgbm" and fixed is None:
            from lightgbm import early_stopping, record_evaluation
            patience = params.get("early_stopping_rounds")
            if not isinstance(patience, int) or patience < 1:
                raise ValueError("Development LightGBM fitting needs positive early_stopping_rounds")
            estimator.fit(
                train, targets[:, index],
                eval_set=[(train, targets[:, index]), (valid, validation_targets[:, index])],
                eval_names=["train", "validation"], eval_metric="l1",
                callbacks=[early_stopping(patience, first_metric_only=True, verbose=False),
                           record_evaluation(history)],
            )
            iterations[target] = int(estimator.best_iteration_)
        else:
            estimator.fit(train, targets[:, index])
            iterations[target] = int(fixed) if fixed is not None else None
        if model_id == "lgbm":
            fitted_iterations[target] = int(estimator.booster_.current_iteration())
        models[target], histories[target] = estimator, history
    return {
        "bundle_version": 1, "model_id": model_id, "target_names": list(TARGET_NAMES),
        "feature_names": list(names), "retained_features": processor.retained_features,
        "parameters": dict(params), "seed": seed, "preprocessor": processor,
        "preprocessing_summary": processor.summary(), "models": models,
        "best_iterations": iterations, "fitted_iterations": fitted_iterations,
        "history": histories, "training_records": len(matrix),
        "validation_records": len(validation) if validation is not None else 0,
        "fit_role": "final_refit" if fixed_iterations is not None else "development" if validation is not None else "training",
    }


def predict_bundle(bundle, X, feature_names):
    """Return unrounded mmHg predictions in the declared [SBP, DBP] order."""
    if bundle.get("bundle_version") != 1 or bundle.get("target_names") != list(TARGET_NAMES):
        raise ValueError("Unsupported model bundle or target order")
    if list(feature_names) != bundle["feature_names"]:
        raise ValueError("Input feature names/order differ from the saved model bundle")
    transformed = bundle["preprocessor"].transform(X, feature_names)
    if not len(transformed):
        return np.empty((0, 2), dtype=np.float64)
    predictions = []
    for target in TARGET_NAMES:
        model = bundle["models"][target]
        kwargs = {"num_iteration": bundle["best_iterations"][target]} if bundle["model_id"] == "lgbm" else {}
        predictions.append(model.predict(transformed, **kwargs))
    result = np.column_stack(predictions).astype(np.float64, copy=False)
    if result.shape != (len(transformed), 2) or not np.isfinite(result).all():
        raise ValueError("Regressor produced missing or nonfinite BP predictions")
    return result


def score_pair(y_true, y_pred):
    predictions = np.asarray(y_pred, dtype=np.float64)
    if predictions.ndim != 2 or not len(predictions):
        raise ValueError("Cannot score empty or malformed BP predictions")
    targets = _targets(y_true, len(predictions))
    _targets(predictions, len(predictions))
    sbp, dbp = np.abs(predictions - targets).mean(axis=0)
    return {"records": len(targets), "sbp_mae": float(sbp), "dbp_mae": float(dbp),
            "weighted_mae": float(0.6 * sbp + 0.4 * dbp)}


def save_bundle(path, bundle):
    """Atomically serialize fitted preprocessing and both target estimators."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    try:
        joblib.dump(bundle, temporary, compress=3)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_bundle(path):
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or bundle.get("bundle_version") != 1:
        raise ValueError("Unsupported classical model bundle")
    if bundle.get("target_names") != list(TARGET_NAMES):
        raise ValueError("Model bundle target order differs from [SBP, DBP]")
    return bundle
