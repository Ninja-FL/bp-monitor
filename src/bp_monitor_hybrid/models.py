"""Fixed upstream hybrid models with training-only scaling and saved inference.

The architecture and preprocessing come from the pinned upstream source.  The
small training-loop copy below adds histories and persistence; it does not add a
validation argument, early stopping, or a hyperparameter search.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .runtime import atomic_json, hash_file, load_upstream, read_json


MODALITIES = ("tab", "ppg", "ecg", "acc")
TARGETS = ("sbp", "dbp")
EPOCHS = 8
LEARNING_RATE = 0.002
BP_SCALE = 12.0
THREADS = 4
SEEDS = {
    "development": {"gbm": [0], "fusion": [0, 1, 2]},
    "final": {"gbm": [0, 1, 2, 3, 4], "fusion": [1000, 1001, 1002, 1003, 1004]},
}
SCHEMA_VERSION = 1


def _schemas(upstream):
    common, fusion = upstream.common, upstream.fusion
    return {
        "gbm": list(common.DEMO + common.SIGNAL),
        "tab": list(common.DEMO + fusion.TAB_SIGNAL),
        "missing_indicators": list(fusion.TAB_SIGNAL),
        "acc": list(fusion.ACC_SCALARS),
        "targets": list(TARGETS),
    }


def _check_inputs(df, templates, schemas, *, training):
    required = set(schemas["gbm"] + schemas["tab"] + schemas["acc"])
    if training:
        required.update(TARGETS)
        required.update(("ID", "pid"))
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Hybrid input columns missing: {missing}")
    if len(df) < (2 if training else 1):
        raise ValueError("Hybrid fitting requires at least two rows; prediction requires at least one")
    if "ID" in df and (df["ID"].isna().any() or not df["ID"].is_unique):
        raise ValueError("Recording IDs must be nonmissing and unique")
    if training and (df["pid"].isna().any() or not np.isfinite(df[list(TARGETS)].to_numpy(dtype=float)).all()):
        raise ValueError("Training subjects and finite training targets are required")
    for key, channels in (("ppg", 16), ("ecg", 5), ("acc", 3)):
        if key not in templates:
            raise ValueError(f"Missing {key} templates")
        value = np.asarray(templates[key])
        if value.shape != (len(df), 5, channels, 120):
            raise ValueError(f"Invalid {key} template shape: {value.shape}")
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite {key} templates")


def _training_fingerprint(df, templates, schemas):
    digest = hashlib.sha256()
    columns = list(dict.fromkeys(["ID", "pid"] + schemas["gbm"] + list(TARGETS)))
    digest.update(json.dumps(columns, separators=(",", ":")).encode())
    digest.update(pd.util.hash_pandas_object(df[columns], index=False).to_numpy().tobytes())
    for key in ("ppg", "ecg", "acc"):
        value = np.ascontiguousarray(templates[key])
        digest.update(json.dumps([key, list(value.shape), str(value.dtype)]).encode())
        digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def _json_values(series):
    return [None if pd.isna(value) else float(value) for value in series]


def _fit_preprocessing(df, schemas):
    stats = {}
    for key in ("tab", "acc"):
        frame = df[schemas[key]].astype(float)
        stats[key] = {
            "columns": schemas[key],
            "mean": _json_values(frame.mean()),
            "std_plus_epsilon": _json_values(frame.std() + 1e-6),
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "stats": stats,
        "bp_center": df[list(TARGETS)].mean().to_numpy(dtype=np.float32).astype(float).tolist(),
        "bp_scale": BP_SCALE,
        "columns": schemas,
    }


def _prepare_arrays(upstream, df, templates, preprocessing):
    """Apply upstream transformations using saved statistics; never estimate any."""
    stats = {}
    for key, value in preprocessing["stats"].items():
        stats[key] = tuple(pd.Series(value[field], index=value["columns"], dtype=float)
                           for field in ("mean", "std_plus_epsilon"))
    frame = df.copy()
    for target in TARGETS:
        if target not in frame:
            frame[target] = np.nan
    arrays, _ = upstream.fusion.make_arrays(
        frame, {key: np.asarray(templates[key], dtype=np.float32) for key in ("ppg", "ecg", "acc")}, stats
    )
    # Upstream uses hardcoded all-data means only in y. Replace that single
    # transform with the training partition's saved mean, retaining scale 12.
    target = (frame[list(TARGETS)].to_numpy(dtype=float)
              - np.asarray(preprocessing["bp_center"], dtype=np.float32)) / BP_SCALE
    arrays["y"] = torch.from_numpy(np.ascontiguousarray(target, dtype=np.float32))
    for key, value in arrays.items():
        if key != "y" and not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite transformed {key} inputs")
    return arrays


def _train_fusion(upstream, arrays, *, seed, device, epochs=EPOCHS):
    """Upstream fit loop, with a private epoch override for the parity test."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    fusion = upstream.fusion
    model = fusion.FusionNet(arrays["tab"].shape[1], arrays["acc_sc"].shape[1], MODALITIES, "attention").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.05)
    n, batch_size = len(arrays["y"]), 64
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LEARNING_RATE,
        total_steps=epochs * int(np.ceil(n / batch_size)), pct_start=0.15,
    )
    weights = fusion.LOSS_W.to(device)
    history = []
    for epoch in range(epochs):
        model.train()
        permutation = torch.randperm(n)
        total, seen, steps = 0.0, 0, 0
        for i in range(0, n, batch_size):
            indices = permutation[i:i + batch_size]
            if len(indices) < 2:
                continue
            batch = fusion.take(arrays, indices, None, device)
            for key in ("ppg", "ecg", "acc"):
                batch[key] = batch[key] + 0.03 * torch.randn_like(batch[key])
            loss = ((model(batch) - batch["y"]).abs() * weights).sum(dim=1).mean()
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite fusion loss at seed {seed}, epoch {epoch + 1}")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += float(loss.detach().cpu()) * len(indices)
            seen += len(indices)
            steps += 1
        history.append({"epoch": epoch + 1, "augmented_training_weighted_mae_mmhg": total / seen * BP_SCALE,
                        "rows_seen": seen, "optimizer_steps": steps, "learning_rate": scheduler.get_last_lr()[0]})
    model.eval()
    return model, history


def _predict_fusion(upstream, model, arrays, bp_center, *, device):
    model.eval()
    predictions = []
    with torch.no_grad():
        for window in range(arrays["ppg"].shape[1]):
            values = torch.cat([
                model(upstream.fusion.take(arrays, torch.arange(i, min(i + 512, len(arrays["y"]))), window, device)).cpu()
                for i in range(0, len(arrays["y"]), 512)
            ])
            predictions.append(values.numpy())
    return np.mean(predictions, axis=0) * BP_SCALE + np.asarray(bp_center, dtype=np.float32)


def _settings(upstream):
    return {"gbm": dict(upstream.common.GBM_PARAMS, n_jobs=THREADS), "fusion": {
        "modalities": list(MODALITIES), "fusion": "attention", "epochs": EPOCHS, "batch_size": 64,
        "learning_rate": LEARNING_RATE, "weight_decay": 0.05, "gradient_clip": 1.0,
        "noise_std": 0.03, "threads": THREADS,
    }}


def _seed_files(kind, seed):
    if kind == "gbm":
        return [f"gbm_seed{seed}_{target}.txt" for target in TARGETS] + [f"gbm_seed{seed}_history.json"]
    return [f"fusion_seed{seed}.pt", f"fusion_seed{seed}_history.json"]


def _verify_files(directory, manifest, *, complete=False):
    if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("kind") != "hybrid_models":
        raise ValueError("Unsupported hybrid model bundle")
    if complete and not manifest.get("complete"):
        raise ValueError("Hybrid model bundle is incomplete")
    expected = set()
    for kind, seeds in manifest["seeds"].items():
        completed = manifest["completed"][kind]
        if not set(completed).issubset({str(seed) for seed in seeds}):
            raise ValueError("Unexpected completed seed in hybrid bundle")
        if complete and set(completed) != {str(seed) for seed in seeds}:
            raise ValueError("Hybrid model bundle is missing completed seeds")
        for seed, files in completed.items():
            if files != _seed_files(kind, int(seed)):
                raise ValueError("Unexpected seed artifacts in hybrid bundle")
            expected.update(files)
    if complete:
        expected.add("preprocessing.json")
    if not expected.issubset(manifest["files"]):
        raise ValueError("Hybrid model bundle has missing file checksums")
    for name, digest in manifest["files"].items():
        if Path(name).name != name:
            raise ValueError("Unsafe hybrid bundle artifact path")
        path = directory / name
        if not path.is_file() or hash_file(path) != digest:
            raise ValueError(f"Hybrid artifact checksum mismatch: {name}")


def _record_seed(directory, manifest, kind, seed):
    files = _seed_files(kind, seed)
    for name in files:
        manifest["files"][name] = hash_file(directory / name)
    manifest["completed"][kind][str(seed)] = files
    atomic_json(directory / "manifest.json", manifest)


def fit_models(df, T, output_dir, *, data_root, stage, device, resume=False, identity):
    """Fit fixed models from training rows only, resuming completed seeds safely."""
    if stage not in SEEDS:
        raise ValueError("stage must be 'development' or 'final'")
    upstream = load_upstream(data_root)
    schemas = _schemas(upstream)
    _check_inputs(df, T, schemas, training=True)
    torch.set_num_threads(THREADS)
    directory = Path(output_dir)
    manifest_path = directory / "manifest.json"
    preprocessing = _fit_preprocessing(df, schemas)
    expected = {
        "schema_version": SCHEMA_VERSION, "kind": "hybrid_models", "stage": stage,
        "identity": identity, "training_fingerprint": _training_fingerprint(df, T, schemas),
        "training_rows": len(df), "training_subjects": int(df["pid"].nunique()),
        "device": str(device), "seeds": SEEDS[stage], "columns": schemas,
        "bp_center": preprocessing["bp_center"], "bp_scale": BP_SCALE, "settings": _settings(upstream),
    }
    # Validate the identity's JSON representation before creating any artifacts.
    expected = json.loads(json.dumps(expected, allow_nan=False))
    if manifest_path.exists():
        if not resume:
            raise ValueError(f"Model output already exists; use resume: {directory}")
        manifest = read_json(manifest_path)
        if any(manifest.get(key) != value for key, value in expected.items()):
            raise ValueError("Resume refused: model identity, training data, schema, settings or device changed")
        _verify_files(directory, manifest)
    else:
        if directory.exists() and any(directory.iterdir()):
            raise ValueError("Model directory is nonempty but has no valid manifest")
        directory.mkdir(parents=True, exist_ok=True)
        manifest = dict(expected, files={}, completed={"gbm": {}, "fusion": {}}, complete=False)
        atomic_json(manifest_path, manifest)
    if "preprocessing.json" not in manifest["files"]:
        atomic_json(directory / "preprocessing.json", preprocessing)
        manifest["files"]["preprocessing.json"] = hash_file(directory / "preprocessing.json")
        atomic_json(manifest_path, manifest)
    elif read_json(directory / "preprocessing.json") != preprocessing:
        raise ValueError("Saved preprocessing differs from training-only statistics")
    if manifest["complete"]:
        _verify_files(directory, manifest, complete=True)
        return manifest

    import lightgbm as lgb

    for seed in SEEDS[stage]["gbm"]:
        if str(seed) in manifest["completed"]["gbm"]:
            continue
        print(f"hybrid {stage}: fitting GBM seed {seed}", flush=True)
        histories = {}
        for target in TARGETS:
            estimator = lgb.LGBMRegressor(**upstream.common.GBM_PARAMS, random_state=seed, n_jobs=THREADS)
            history = {}
            features, labels = df[schemas["gbm"]], df[target]
            estimator.fit(features, labels, eval_set=[(features, labels)], eval_names=["training"],
                          callbacks=[lgb.record_evaluation(history)])
            name = f"gbm_seed{seed}_{target}.txt"
            temporary = directory / (name + ".tmp")
            estimator.booster_.save_model(str(temporary))
            os.replace(temporary, directory / name)
            histories[target] = history
        atomic_json(directory / f"gbm_seed{seed}_history.json", histories)
        _record_seed(directory, manifest, "gbm", seed)
    arrays = None
    for seed in SEEDS[stage]["fusion"]:
        if str(seed) in manifest["completed"]["fusion"]:
            continue
        if arrays is None:
            arrays = _prepare_arrays(upstream, df, T, preprocessing)
        print(f"hybrid {stage}: fitting FusionNet seed {seed} ({EPOCHS} epochs)", flush=True)
        model, history = _train_fusion(upstream, arrays, seed=seed, device=device)
        temporary = directory / f"fusion_seed{seed}.pt.tmp"
        torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, temporary)
        os.replace(temporary, directory / f"fusion_seed{seed}.pt")
        atomic_json(directory / f"fusion_seed{seed}_history.json", history)
        _record_seed(directory, manifest, "fusion", seed)
        del model
    manifest["complete"] = True
    atomic_json(manifest_path, manifest)
    _verify_files(directory, manifest, complete=True)
    return manifest


def predict_models(bundle_dir, df, T, *, data_root, device):
    """Load models/statistics and return recording predictions without fitting."""
    import lightgbm as lgb

    directory = Path(bundle_dir)
    manifest = read_json(directory / "manifest.json")
    _verify_files(directory, manifest, complete=True)
    upstream = load_upstream(data_root)
    if manifest["columns"] != _schemas(upstream) or manifest["settings"] != _settings(upstream):
        raise ValueError("Current upstream schema or settings differ from the saved model")
    _check_inputs(df, T, manifest["columns"], training=False)
    torch.set_num_threads(THREADS)
    preprocessing = read_json(directory / "preprocessing.json")
    arrays = _prepare_arrays(upstream, df, T, preprocessing)
    gbm_predictions, fusion_predictions = [], []
    for seed in manifest["seeds"]["gbm"]:
        values = [lgb.Booster(model_file=str(directory / f"gbm_seed{seed}_{target}.txt")).predict(
            df[manifest["columns"]["gbm"]], num_threads=THREADS) for target in TARGETS]
        gbm_predictions.append(np.column_stack(values))
    for seed in manifest["seeds"]["fusion"]:
        model = upstream.fusion.FusionNet(arrays["tab"].shape[1], arrays["acc_sc"].shape[1], MODALITIES, "attention")
        state = torch.load(directory / f"fusion_seed{seed}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.to(device)
        fusion_predictions.append(_predict_fusion(upstream, model, arrays, preprocessing["bp_center"], device=device))
        del model
    gbm, fusion = np.stack(gbm_predictions), np.stack(fusion_predictions)
    if not np.isfinite(gbm).all() or not np.isfinite(fusion).all():
        raise ValueError("Saved hybrid models produced nonfinite predictions")
    return {"gbm": np.mean(gbm, axis=0), "fusion": np.mean(fusion, axis=0),
            "gbm_per_seed": gbm, "fusion_per_seed": fusion}
