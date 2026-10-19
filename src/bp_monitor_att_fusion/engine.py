"""Frozen M1 optimization and five-view inference, separate from M2 artifacts.

The shortened M3 fit is explicitly a smoke fit. It uses the *beginning* of the
same 368-update schedule as a full development fit; it is never a shortened
schedule, checkpoint selection, or validation experiment.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
import os
import random
import time
from typing import Any

import numpy as np
import torch

from .data import PreparedPartition
from .sampling import epoch_batches, make_data_generator, sample_batch


def tensor_sha256(value: torch.Tensor) -> str:
    """Hash shape, dtype and exact tensor values independently of device."""
    value = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(json.dumps([list(value.shape), str(value.dtype)]).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def state_dict_sha256(state: Mapping[str, torch.Tensor]) -> str:
    """Hash model parameters and buffers without serialization metadata."""
    return hashlib.sha256(json.dumps(
        {key: tensor_sha256(value) for key, value in sorted(state.items())},
        sort_keys=True, separators=(",", ":"),
    ).encode()).hexdigest()


def configure_backend(request: str = "auto") -> dict[str, Any]:
    """Select one backend and install the frozen deterministic float32 policy."""
    if not isinstance(request, str):
        raise ValueError("device must be auto, cpu, cuda or cuda:<index>")
    if torch.cuda.is_initialized() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("CUDA was initialized before the required CUBLAS workspace configuration")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    available = torch.cuda.is_available()
    selected = ("cuda" if available else "cpu") if request == "auto" else request
    try:
        device = torch.device(selected)
    except (RuntimeError, ValueError) as error:
        raise ValueError("device must be auto, cpu, cuda or cuda:<index>") from error
    if device.type not in {"cpu", "cuda"} or (device.type == "cpu" and device.index is not None):
        raise ValueError("only the frozen CPU/CUDA backends are supported")
    if device.type == "cuda":
        if not available:
            raise ValueError("CUDA was requested but is unavailable")
        index = torch.cuda.current_device() if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError("requested CUDA device does not exist")
        device = torch.device("cuda", index)
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {
        "device": str(device), "device_type": device.type,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "cuda_available": available, "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda, "cudnn_version": torch.backends.cudnn.version(),
        "precision": "float32", "mixed_precision": False,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "nondeterministic_operation": "error", "cpu_threads": torch.get_num_threads(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
    }


def seed_everything(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 32:
        raise ValueError("model seed must be an integer from 0 through 2**32-1")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _recipe(config: Mapping[str, Any]) -> Mapping[str, Any]:
    """Reject accidental recipe drift even outside the provenance-aware CLI."""
    recipe = config["training"]
    fixed = {
        "epochs": 8, "batch_size": 64, "optimizer": "AdamW",
        "learning_rate": 0.002, "weight_decay": 0.05,
        "betas": [0.9, 0.999], "epsilon": 1e-8, "amsgrad": False,
        "gradient_clip_norm": 1.0, "target_weights": [0.6, 0.4],
        "target_scale": 12.0, "precision": "float32", "mixed_precision": False,
    }
    schedule = {
        "name": "OneCycleLR", "total_steps": 368, "max_lr": 0.002,
        "pct_start": 0.15, "anneal_strategy": "cos", "cycle_momentum": True,
        "base_momentum": 0.85, "max_momentum": 0.95, "div_factor": 25.0,
        "final_div_factor": 10000.0, "three_phase": False,
    }
    if any(recipe.get(key) != value for key, value in fixed.items()):
        raise ValueError("training settings differ from the frozen M1 recipe")
    if recipe.get("scheduler") != schedule:
        raise ValueError("scheduler settings differ from the frozen 368-update recipe")
    return recipe


def build_optimizer(model: torch.nn.Module, config: Mapping[str, Any]):
    recipe = _recipe(config)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=recipe["learning_rate"], weight_decay=recipe["weight_decay"],
        betas=tuple(recipe["betas"]), eps=recipe["epsilon"], amsgrad=recipe["amsgrad"],
    )
    schedule = recipe["scheduler"]
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, **{key: value for key, value in schedule.items() if key != "name"},
    )
    return optimizer, scheduler


def weighted_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean recording-weighted absolute error in centered/scaled BP units."""
    if prediction.ndim != 2 or prediction.shape[1] != 2 or prediction.shape != target.shape:
        raise ValueError("predictions and targets must have the same (batch, 2) shape")
    if prediction.shape[0] == 0:
        raise ValueError("loss requires at least one recording")
    if prediction.dtype != torch.float32 or target.dtype != torch.float32:
        raise ValueError("the frozen objective requires float32 predictions and targets")
    if not bool(torch.isfinite(prediction).all()) or not bool(torch.isfinite(target).all()):
        raise ValueError("nonfinite predictions or targets")
    weights = prediction.new_tensor([0.6, 0.4])
    loss = ((prediction - target).abs() * weights).sum(dim=1).mean()
    if not bool(torch.isfinite(loss)):
        raise ValueError("nonfinite weighted training loss")
    return loss


def batch_sha256(batch: Mapping[str, Any]) -> str:
    """Digest sampled data, identities and masks without model RNG state."""
    values = {
        key: tensor_sha256(value) if isinstance(value, torch.Tensor) else value
        for key, value in sorted(batch.items())
    }
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _new_model(variant: str):
    from .models import AttFusionNet
    return AttFusionNet(variant)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def fit_model(
    train: PreparedPartition, variant: str, seed: int, config: Mapping[str, Any],
    backend: Mapping[str, Any], *, max_steps: int | None = None,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Fit the frozen recipe, or explicitly stop early for M3 training-only QA.

    There is no validation argument, metric selection, early stopping, or
    continuation of interrupted fits. A new invocation restarts at its seed.
    """
    recipe = _recipe(config)
    if train.name != "train":
        raise ValueError("fitting is restricted to the train partition")
    count = len(train.ids)
    if count < 2:
        raise ValueError("fitting requires at least two training recordings")
    targets = train.arrays.get("y")
    if (not isinstance(targets, torch.Tensor) or tuple(targets.shape) != (count, 2)
            or targets.dtype != torch.float32 or not bool(torch.isfinite(targets).all())):
        raise ValueError("fitting requires finite float32 training targets of shape (N, 2)")
    possible_steps = recipe["epochs"] * math.ceil(count / recipe["batch_size"])
    if max_steps is None:
        if (count != 2896 or len(set(train.ids)) != 2896
                or len(train.subjects) != 2896 or len(set(train.subjects)) != 720):
            raise ValueError("a full fit requires the frozen 2,896 recordings and 720 subjects")
        limit = recipe["scheduler"]["total_steps"]
        if possible_steps != limit:
            raise ValueError("full-fit batch count differs from the frozen schedule")
    else:
        if (isinstance(max_steps, bool) or not isinstance(max_steps, int)
                or not 1 <= max_steps <= min(possible_steps, recipe["scheduler"]["total_steps"])):
            raise ValueError("smoke max_steps must fit within eight epochs and the 368-update schedule")
        limit = max_steps
    device = torch.device(backend["device"])
    if backend.get("precision") != "float32" or not backend.get("deterministic_algorithms"):
        raise ValueError("fitting requires the recorded deterministic float32 backend")
    if not torch.are_deterministic_algorithms_enabled():
        raise ValueError("configure the deterministic backend before fitting")
    seed_everything(seed)
    model = _new_model(variant).to(device)
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise ValueError("model parameters must be float32")
    initial_state = state_dict_sha256(model.state_dict())
    optimizer, scheduler = build_optimizer(model, config)
    generator = make_data_generator(seed)
    steps: list[dict[str, Any]] = []
    epochs: list[dict[str, Any]] = []
    data_digests: list[str] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _synchronize(device)
    started = time.perf_counter()
    for epoch in range(1, recipe["epochs"] + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        epoch_steps = 0
        for batch in epoch_batches(train, generator=generator, batch_size=recipe["batch_size"], device=device):
            if any(not bool(torch.isfinite(value).all()) for value in batch.values()
                   if isinstance(value, torch.Tensor) and value.is_floating_point()):
                raise ValueError("nonfinite sampled training inputs")
            data_digests.append(batch_sha256(batch))
            learning_rate = float(optimizer.param_groups[0]["lr"])
            beta1 = float(optimizer.param_groups[0]["betas"][0])
            prediction = model(batch)
            loss = weighted_loss(prediction, batch["y"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradients = {}
            absent = []
            for name, parameter in model.named_parameters():
                if not parameter.requires_grad:
                    continue
                if parameter.grad is None:
                    absent.append(name)
                    continue
                if not bool(torch.isfinite(parameter.grad).all()):
                    raise ValueError(f"nonfinite gradient: {name}")
                gradients[name] = float(parameter.grad.detach().norm().cpu())
            if not gradients:
                raise ValueError("training produced no parameter gradients")
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), recipe["gradient_clip_norm"], error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            if any(not bool(torch.isfinite(value).all()) for value in model.state_dict().values()
                   if value.is_floating_point()):
                raise ValueError("optimizer update produced nonfinite model state")
            rows = len(batch["ids"])
            scalar_loss = float(loss.detach().cpu())
            total_loss += scalar_loss * rows
            seen += rows
            epoch_steps += 1
            steps.append({
                "step": len(steps) + 1, "epoch": epoch, "rows": rows,
                "weighted_loss_standardized": scalar_loss,
                "augmented_training_weighted_mae_mmhg": scalar_loss * recipe["target_scale"],
                "learning_rate_used": learning_rate, "beta1_used": beta1,
                "learning_rate_next": float(scheduler.get_last_lr()[0]),
                "gradient_norm_before_clip": float(norm.detach().cpu()),
                "gradient_norms_by_parameter": gradients, "parameters_without_gradient": absent,
                "all_gradients_finite": True, "sampled_data_sha256": data_digests[-1],
            })
            if len(steps) == limit:
                break
        epochs.append({
            "epoch": epoch, "rows_seen": seen, "optimizer_steps": epoch_steps,
            "complete_epoch": seen == count,
            "augmented_training_weighted_mae_mmhg": total_loss / seen * recipe["target_scale"],
            "learning_rate": float(scheduler.get_last_lr()[0]),
        })
        if len(steps) == limit:
            break
    _synchronize(device)
    elapsed = time.perf_counter() - started
    model.eval()
    return model, {
        "schema_version": 1, "variant": variant, "seed": seed, "partition": "train",
        "training_rows": count, "training_subjects": len(set(train.subjects)),
        "smoke": max_steps is not None, "full_training_complete": max_steps is None,
        "requested_smoke_steps": max_steps, "completed_steps": len(steps),
        "scheduled_steps": recipe["scheduler"]["total_steps"],
        "checkpoint": "smoke_incomplete" if max_steps is not None else "final_epoch",
        "validation_used": False, "backend": dict(backend), "steps": steps, "epochs": epochs,
        "sampled_data_sha256": data_digests,
        "final_data_generator_sha256": tensor_sha256(generator.get_state()),
        "initial_state_sha256": initial_state, "final_state_sha256": state_dict_sha256(model.state_dict()),
        "elapsed_seconds": elapsed,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    }


def predict(
    model: torch.nn.Module, partition: PreparedPartition, target_state: Mapping[str, Any], *,
    device: str | torch.device, batch_size: int = 512,
) -> np.ndarray:
    """Average all five fixed-view predictions, then invert the target transform."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("prediction batch size must be a positive integer")
    if partition.name not in {"train", "validation"}:
        raise ValueError("this development protocol permits only train/validation predictions")
    center = np.asarray(target_state.get("bp_center"), dtype=np.float32)
    if center.shape != (2,) or not np.isfinite(center).all() or target_state.get("bp_scale") != 12.0:
        raise ValueError("saved target transform must have two finite centers and scale 12")
    count = len(partition.ids)
    if not count:
        raise ValueError("prediction partition is empty")
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise ValueError("model parameters must be float32")
    model.to(device)
    was_training = model.training
    model.eval()
    views = []
    try:
        with torch.no_grad():
            for view in range(5):
                values = []
                for start in range(0, count, batch_size):
                    batch = sample_batch(partition, range(start, min(start + batch_size, count)), training=False, view=view, device=device)
                    prediction = model(batch)
                    if (prediction.shape != (len(batch["ids"]), 2) or prediction.dtype != torch.float32
                            or not bool(torch.isfinite(prediction).all())):
                        raise ValueError("model inference must return finite float32 predictions of shape (batch, 2)")
                    values.append(prediction.detach().cpu().numpy())
                views.append(np.concatenate(values, axis=0))
    finally:
        model.train(was_training)
    predictions = np.mean(np.stack(views, axis=0), axis=0) * np.float32(12.0) + center
    if not np.isfinite(predictions).all():
        raise ValueError("inverse target transform produced nonfinite predictions")
    return predictions.astype(np.float32, copy=False)
