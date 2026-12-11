"""Portable native Mean Beats training and inference for the frozen full900 recipe.

The native architecture and both random-stream samplers are copied unchanged
into neural_core. Prediction consumes freshly extracted records and saved
training statistics, never saved prediction arrays or other subjects' records.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import time

import numpy as np
import pandas as pd
import torch

from .neural_core.beat_data import (
    BeatRecord, epoch_beat_batches, make_beat_generator,
    prepare_beat_partition, sample_beat_batch,
)
from .neural_core.beat_models import BeatFusionNet, initialization_record
from .neural_core.data import PreparedPartition
from .neural_core.models import parameter_count
from .neural_core.sampling import make_data_generator


SEEDS = (1000, 1001, 1002)
EPOCHS = 11
SCHEDULE_EPOCHS = 32
TRAIN_BATCH_SIZE = 64
ARCHITECTURE = "mean_beat_embeddings"
PARAMETERS = 495554
SCHEMA_PATH = Path(__file__).with_name("neural_core") / "schema.json"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _field(raw, name):
    return raw[name] if isinstance(raw, Mapping) else getattr(raw, name)


def _state_sha(state):
    """Original state hash, including shape, dtype and native tensor bytes."""
    hashes = {}
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest = hashlib.sha256()
        digest.update(json.dumps([list(value.shape), str(value.dtype)]).encode())
        digest.update(value.numpy().tobytes())
        hashes[name] = digest.hexdigest()
    return _json_hash(hashes)


def configure_backend(device="cpu"):
    """Install the original deterministic float32 CPU/CUDA policy."""
    if torch.cuda.is_initialized() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before initializing CUDA")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    selected = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    target = torch.device(selected)
    _require(target.type in ("cpu", "cuda"), "Only CPU and CUDA inference are supported")
    _require(target.type != "cpu" or target.index is None, "A CPU device cannot have an index")
    if target.type == "cuda":
        _require(torch.cuda.is_available(), "CUDA requested but unavailable")
        target = torch.device("cuda", torch.cuda.current_device() if target.index is None else target.index)
        _require(target.index < torch.cuda.device_count(), "CUDA device does not exist")
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return target


def _validate_preprocessing(state):
    schema = json.loads(SCHEMA_PATH.read_text())
    _require(state.get("columns") == schema, "Neural feature schema/order differs")
    _require(state.get("bp_scale") == 12.0, "Neural target scale differs")
    center = np.asarray(state.get("bp_center"), dtype=np.float32)
    _require(center.shape == (2,) and np.isfinite(center).all(), "Invalid target center")
    _require(state.get("state_sha256") == _json_hash({k: v for k, v in state.items()
                                                      if k != "state_sha256"}),
             "Neural preprocessing state checksum differs")
    _require(state.get("training_rows") == 3620 and state.get("training_subjects") == 900,
             "Neural preprocessing must come from all 900 labelled subjects")
    for name in ("tab", "acc"):
        stats = state["stats"][name]
        _require(stats["columns"] == schema[name], "Preprocessing statistic order differs")
        for key in ("mean", "std_plus_epsilon"):
            values = stats[key]
            _require(len(values) == len(schema[name]), "Invalid statistic length")
            _require(all(v is None or (isinstance(v, (int, float)) and np.isfinite(v)
                         and (key != "std_plus_epsilon" or v > 0)) for v in values),
                     "Invalid preprocessing statistics")
    return schema


def fit_preprocessing(raw):
    """Fit the original sample-SD context scaling using labelled rows only."""
    frame = _field(raw, "frame")
    _require(len(frame) == 3620 and frame.pid.nunique() == 900,
             "Full900 training requires 3620 recordings from 900 subjects")
    if "split" in frame:
        _require((frame["split"] == "train").all(), "Training input contains non-training rows")
    columns = json.loads(SCHEMA_PATH.read_text())
    targets = frame[["sbp", "dbp"]].to_numpy(dtype=np.float64)
    _require(np.isfinite(targets).all(), "Training requires both finite named BP targets")
    stats = {}
    for name in ("tab", "acc"):
        values = frame[columns[name]].astype(float)
        encode = lambda x: [None if pd.isna(value) else float(value) for value in x]
        stats[name] = {"columns": columns[name], "mean": encode(values.mean()),
                       "std_plus_epsilon": encode(values.std() + 1e-6)}
    ids = frame.ID.astype(str).tolist()
    _require(len(set(ids)) == len(ids), "Duplicate training recording IDs")
    state = {
        "schema_version": 1, "kind": "att_fusion_training_preprocessing",
        "identity": {"scope": "all_900_labelled_subjects_final_refit",
                     "training_ids_sha256": _json_hash(ids), "target_order": ["sbp", "dbp"]},
        "columns": columns, "stats": stats,
        "bp_center": frame[["sbp", "dbp"]].mean().to_numpy(dtype=np.float32).astype(float).tolist(),
        "bp_scale": 12.0, "training_ids_sha256": _json_hash(ids),
        "training_rows": len(frame), "training_subjects": int(frame.pid.nunique()),
    }
    state["state_sha256"] = _json_hash(state)
    _validate_preprocessing(state)
    return state


def prepare(raw, state, *, training=False):
    """Apply saved transforms and create the unchanged sampler's beat partition.

    `validation` is only the original sampler's evaluation tag. No targets are
    attached unless training=True, including when predicting on labelled data.
    """
    columns = _validate_preprocessing(state)
    frame = _field(raw, "frame")
    templates = _field(raw, "templates")
    beat_inputs = _field(raw, "beats")
    ids, subjects = tuple(frame.ID.astype(str)), tuple(frame.pid.astype(str))
    _require(len(ids) > 0 and len(set(ids)) == len(ids), "Empty or duplicated recording IDs")
    for name, channels in (("ppg", 16), ("ecg", 5), ("acc", 3)):
        value = templates[name]
        _require(value.dtype == np.float32 and value.shape == (len(ids), 5, channels, 120)
                 and np.isfinite(value).all(), f"Invalid {name} template shape/dtype/values")
    stats = {key: tuple(pd.Series(value[field], index=value["columns"], dtype=float)
                        for field in ("mean", "std_plus_epsilon"))
             for key, value in state["stats"].items()}
    tab = frame[columns["tab"]].astype(float)
    acc_sc = frame[columns["acc"]].astype(float)
    _require(not np.isinf(tab.to_numpy()).any() and not np.isinf(acc_sc.to_numpy()).any(),
             "Infinite neural scalar inputs")
    missing = tab[columns["missing_indicators"]].isna().astype(float).values
    tabz = ((tab - stats["tab"][0]) / stats["tab"][1]).clip(-5, 5).fillna(0).values
    accz = ((acc_sc - stats["acc"][0]) / stats["acc"][1]).clip(-5, 5).fillna(0).values

    def norm_wave(value):
        value = value - value.mean(axis=-1, keepdims=True)
        return value / (value.std(axis=-1, keepdims=True) + 1e-6)

    ecg = templates["ecg"].copy()
    ecg[:, :, 1:] = norm_wave(ecg[:, :, 1:])
    ecg[:, :, :1] = ecg[:, :, :1] / (np.abs(ecg[:, :, :1]).max(axis=-1, keepdims=True) + 1e-6)
    arrays = {
        "ppg": norm_wave(templates["ppg"]), "ecg": ecg,
        "acc": np.clip(templates["acc"] / 5.0, -5, 5),
        "tab": np.concatenate([tabz, missing], axis=1), "acc_sc": accz,
        "ecg_ok": frame[["ecg_ok"]].fillna(0).values.astype(float),
    }
    if training:
        targets = frame[["sbp", "dbp"]].to_numpy(dtype=np.float64)
        _require(np.isfinite(targets).all(), "Training targets must be finite")
        arrays["y"] = (targets - np.asarray(state["bp_center"], dtype=np.float32)) / 12.0
    tensors = {key: torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32))
               for key, value in arrays.items()}
    _require(all(bool(torch.isfinite(value).all()) for value in tensors.values()),
             "Neural transformation produced nonfinite values")
    records = {}
    for rid, subject in zip(ids, subjects):
        value = beat_inputs[rid]
        if isinstance(value, BeatRecord):
            records[rid] = value
        else:
            _require(isinstance(value, Mapping), "Raw beat records must be mappings")
            records[rid] = BeatRecord(recording_id=rid, subject_id=subject,
                **{name: value[name] for name in ("windows", "centers", "quality_scores",
                    "quality_pass", "effective_mask", "available", "reference_mode", "fallback",
                    "failure_reason")})
    context = PreparedPartition("train" if training else "validation", ids, subjects, tensors)
    return prepare_beat_partition(context, records)


def _load_assets(model_dir):
    directory = Path(model_dir) / "neural"
    manifest = json.loads((directory / "manifest.json").read_text())
    _require(manifest.get("schema_version") == 1 and manifest.get("status") == "complete"
             and manifest.get("architecture") == ARCHITECTURE
             and manifest.get("parameter_count") == PARAMETERS
             and manifest.get("seeds") == list(SEEDS), "Invalid neural model manifest")
    _require(manifest.get("epochs") == 11 and manifest.get("schedule_epochs") == 32
             and manifest.get("selection") == "fixed_epoch_no_validation", "Neural recipe differs")
    _require(manifest.get("preprocessing_file") == "preprocessing.json", "Invalid preprocessing filename")
    path = directory / "preprocessing.json"
    _require(_sha(path) == manifest["preprocessing_sha256"], "Preprocessing file checksum differs")
    state = json.loads(path.read_text())
    _validate_preprocessing(state)
    _require(state["state_sha256"] == manifest["preprocessing_state_sha256"],
             "Preprocessing identity differs from model manifest")
    _require([entry["seed"] for entry in manifest["models"]] == list(SEEDS),
             "Checkpoint seed inventory differs")
    return directory, manifest, state


def _load_model(directory, entry, state, device):
    _require(entry["file"] == f"seed{entry['seed']}.pt", "Invalid checkpoint filename")
    path = directory / entry["file"]
    _require(_sha(path) == entry["sha256"], "Native checkpoint checksum differs")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    _require(checkpoint.get("schema_version") == entry["checkpoint_schema_version"]
             and checkpoint.get("kind") == entry["checkpoint_kind"]
             and checkpoint.get("variant") == ARCHITECTURE
             and checkpoint.get("seed") == entry["seed"]
             and checkpoint.get("epoch") == 11 and checkpoint.get("schedule_epochs") == 32
             and checkpoint.get("selection") == "fixed_epoch_no_validation",
             "Native checkpoint schema/recipe differs")
    _require(checkpoint.get("target_state") == state, "Checkpoint preprocessing differs")
    _require(_state_sha(checkpoint["state_dict"]) == entry["state_sha256"],
             "Native tensor state checksum differs")
    with torch.random.fork_rng(devices=[]):
        model = BeatFusionNet(ARCHITECTURE, seed=entry["seed"])
    _require(parameter_count(model) == PARAMETERS, "Neural architecture parameter count differs")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device).eval()


def predict_prepared(model, partition, state, *, device="cpu", batch_size=128, return_views=False):
    """Native five-view float32 prediction, available separately for verification."""
    _require(type(batch_size) is int and batch_size > 0, "Positive inference batch size required")
    model.eval()
    views = []
    with torch.no_grad():
        for view in range(5):
            values = []
            for start in range(0, len(partition.ids), batch_size):
                batch = sample_beat_batch(partition,
                    range(start, min(start + batch_size, len(partition.ids))),
                    training=False, view=view, device=device)
                prediction = model(batch)
                _require(prediction.dtype == torch.float32 and bool(torch.isfinite(prediction).all()),
                         "Nonfinite or invalid native model prediction")
                values.append(prediction.detach().cpu().numpy())
            views.append(np.concatenate(values, axis=0))
    standardized = np.stack(views)
    prediction = standardized.mean(axis=0) * np.float32(12.0) + np.asarray(state["bp_center"], np.float32)
    return (prediction, standardized) if return_views else prediction


def predict(raw, model_dir, device="cpu", batch_size=128):
    """Return (N,2) float64 SBP/DBP in the supplied recording order."""
    target = configure_backend(device)
    directory, manifest, state = _load_assets(model_dir)
    partition = prepare(raw, state)
    predictions = []
    for entry in manifest["models"]:
        model = _load_model(directory, entry, state, target)
        predictions.append(predict_prepared(model, partition, state, device=target,
                                           batch_size=batch_size).astype(np.float64))
        del model
    output = np.stack(predictions).mean(axis=0, dtype=np.float64)
    _require(output.shape == (len(partition.ids), 2) and np.isfinite(output).all(),
             "Invalid neural ensemble prediction")
    return output


def train(raw, model_dir, device="cuda"):
    """Fit all three seeds for 11 epochs of the original 32-epoch schedule.

    Requires labelled training data only. Historical artifacts and test data
    are never read. Existing model directories are not overwritten.
    """
    directory = Path(model_dir) / "neural"
    _require(not directory.exists(), "Neural output already exists; choose a new model directory")
    target = configure_backend(device)
    state = fit_preprocessing(raw)
    partition = prepare(raw, state, training=True)
    per_epoch = math.ceil(len(partition.ids) / TRAIN_BATCH_SIZE)
    _require(per_epoch == 57, "Full900 update count differs")
    directory.mkdir(parents=True)
    _write_json(directory / "preprocessing.json", state)
    entries = []
    backend = {"device": str(target), "device_name": torch.cuda.get_device_name(target) if target.type == "cuda" else "CPU",
               "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
               "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
               "precision": "float32", "cpu_threads": 4, "deterministic_algorithms": True,
               "tf32": False, "cublas_workspace_config": ":4096:8"}
    recipe = {"optimizer": "AdamW", "max_lr": 0.002, "weight_decay": 0.05,
              "betas": [0.9, 0.999], "epsilon": 1e-8, "gradient_clip_norm": 1.0,
              "scheduler": "OneCycleLR", "schedule_steps": 1824, "pct_start": 0.15,
              "anneal_strategy": "cos", "base_momentum": 0.85, "max_momentum": 0.95,
              "div_factor": 25.0, "final_div_factor": 10000.0,
              "loss": "mean(0.6*abs(SBP_error)+0.4*abs(DBP_error)) in standardized units"}
    for seed in SEEDS:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model = BeatFusionNet(ARCHITECTURE, seed=seed).to(target)
        initial = initialization_record(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.05,
                                      betas=(0.9, 0.999), eps=1e-8, amsgrad=False)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.002,
            total_steps=per_epoch * 32, pct_start=0.15, anneal_strategy="cos",
            cycle_momentum=True, base_momentum=0.85, max_momentum=0.95,
            div_factor=25.0, final_div_factor=10000.0, three_phase=False)
        context_rng, beat_rng = make_data_generator(seed), make_beat_generator(seed)
        history, steps = [], []
        start_time = time.perf_counter()
        for epoch in range(1, EPOCHS + 1):
            model.train()
            loss_sum, count = 0.0, 0
            for batch in epoch_beat_batches(partition, context_generator=context_rng,
                    beat_generator=beat_rng, batch_size=64, device=target):
                prediction = model(batch)
                loss = ((prediction - batch["y"]).abs() * prediction.new_tensor([0.6, 0.4])).sum(dim=1).mean()
                _require(bool(torch.isfinite(loss)), "Nonfinite training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                lr = float(optimizer.param_groups[0]["lr"])
                beta1 = float(optimizer.param_groups[0]["betas"][0])
                optimizer.step()
                scheduler.step()
                _require(all(bool(torch.isfinite(tensor).all()) for tensor in model.state_dict().values()
                             if tensor.is_floating_point()), "Nonfinite model state after update")
                rows, scalar = len(batch["ids"]), float(loss.detach().cpu())
                loss_sum += rows * scalar
                count += rows
                steps.append({"step": len(steps) + 1, "epoch": epoch, "rows": rows,
                              "loss_standardized": scalar, "learning_rate_used": lr,
                              "beta1_used": beta1, "gradient_norm_before_clip": float(norm.detach().cpu())})
            _require(count == len(partition.ids), "Training epoch omitted records")
            history.append({"epoch": epoch, "records": count, "optimizer_updates": per_epoch,
                            "augmented_weighted_mae_mmhg": loss_sum / count * 12,
                            "learning_rate_next": float(scheduler.get_last_lr()[0])})
            print(f"Mean Beats seed={seed} epoch={epoch}/11 loss={loss_sum / count * 12:.6f} mmHg", flush=True)
        _require(len(steps) == 627, "Fixed training update count differs")
        native_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        name = f"seed{seed}.pt"
        checkpoint = {"schema_version": 1, "kind": "finalist_mean_beats_weights",
                      "variant": ARCHITECTURE, "seed": seed, "epoch": 11,
                      "schedule_epochs": 32, "selection": "fixed_epoch_no_validation",
                      "target_state": state, "state_dict": native_state}
        torch.save(checkpoint, directory / name)
        _write_json(directory / f"seed{seed}_history.json", {"initialization": initial,
                    "epochs": history, "steps": steps, "backend": backend, "recipe": recipe})
        entries.append({"seed": seed, "file": name, "sha256": _sha(directory / name),
                        "state_sha256": _state_sha(native_state), "checkpoint_schema_version": 1,
                        "checkpoint_kind": "finalist_mean_beats_weights", "epoch": 11,
                        "schedule_epochs": 32, "optimizer_updates": 627,
                        "elapsed_seconds": time.perf_counter() - start_time})
        del model, optimizer, scheduler
    manifest = {"schema_version": 1, "status": "complete", "architecture": ARCHITECTURE,
                "parameter_count": PARAMETERS, "seeds": list(SEEDS), "training_subjects": 900,
                "training_records": 3620, "target_order": ["SBP", "DBP"], "epochs": 11,
                "schedule_epochs": 32, "batch_size": 64, "schedule_steps": 1824,
                "optimizer_updates_per_seed": 627, "selection": "fixed_epoch_no_validation",
                "preprocessing_file": "preprocessing.json", "preprocessing_sha256": _sha(directory / "preprocessing.json"),
                "preprocessing_state_sha256": state["state_sha256"], "models": entries,
                "source": "fresh_full900_training", "test_labels_used": False,
                "validation_labels_used": False, "backend": backend, "recipe": recipe}
    _write_json(directory / "manifest.json", manifest)
    return manifest
