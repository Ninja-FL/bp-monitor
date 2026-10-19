"""BS3 individual-beat fitting, five-view monitoring and transactional recovery.

All accepted M1–M4 source files are intentionally unchanged. ``latest.pt`` is
the authoritative epoch-boundary transaction: it contains every completed
epoch's predictions and the best weights as well as all optimizer/RNG state.
Other outputs can therefore be regenerated after interrupted publication.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch

from . import engine
from .beat_data import (PreparedBeatPartition, epoch_beat_batches, make_beat_generator, sample_beat_batch)
from .sampling import make_data_generator


VARIANTS = ("average_waveform", "mean_beat_embeddings", "unordered_beat_attention", "timed_beat_attention")
EXPECTED_PARAMETERS = {VARIANTS[0]: 495554, VARIANTS[1]: 495554, VARIANTS[2]: 529026, VARIANTS[3]: 529026}
LEARNING_RATES = (0.002,)
BEST_TOLERANCE = 1e-9
KIND = "att_fusion_beat_sequence_fit"
READOUT = "cls_plus_five_context_summaries"


class QAEpochStop(RuntimeError):
    """Intentional training-only acceptance interruption after a committed epoch."""


def _new_model(variant: str, seed: int):
    from .beat_models import BeatFusionNet
    return BeatFusionNet(variant, seed=seed)


def _model_initialization(model: torch.nn.Module) -> dict:
    """Record seeded construction without creating another network or RNG draw."""
    from .beat_models import initialization_record
    return initialization_record(model)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def source_hashes() -> dict[str, str]:
    """Bind the complete local computation dependency closure, without paths."""
    root = Path(__file__).parent
    return {name: _hash_file(root / name) for name in
            ("beat_engine.py", "beat_models.py", "beat_data.py", "engine.py",
             "models.py", "sampling.py", "data.py")}


def partition_sha256(partition: PreparedBeatPartition) -> str:
    arrays = {key: engine.tensor_sha256(value) for key, value in partition.context.arrays.items()}
    fields = {key: [engine.tensor_sha256(torch.from_numpy(value)) for value in getattr(partition, key)]
              for key in ("waveforms", "centers", "timestamps", "cache_indices")}
    return _hash_json({"name": partition.name, "ids": list(partition.ids), "subjects": list(partition.subjects),
                       "context": arrays, "beats": fields,
                       "availability": engine.tensor_sha256(partition.availability),
                       "normalization": list(partition.normalization), "metadata": list(partition.metadata)})


def _seal(value: Mapping) -> dict:
    result = dict(value)
    result["sha256"] = _hash_json(result)
    return result


def _read_sealed(path: Path) -> dict:
    value = json.loads(path.read_text())
    check = dict(value)
    expected = check.pop("sha256", None)
    if _hash_json(check) != expected:
        raise ValueError(f"Invalid sealed JSON: {path}")
    return value


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_json(path: Path, value: Mapping) -> None:
    temporary = path.with_name("." + path.name + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    _sync_directory(path.parent)


def _atomic_torch(path: Path, value: Mapping) -> None:
    temporary = path.with_name("." + path.name + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    _sync_directory(path.parent)


def _cpu_state(model: torch.nn.Module) -> dict:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def _rng_state(generator: torch.Generator, beat_generator: torch.Generator) -> dict:
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": [state.clone() for state in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
        "data_generator": generator.get_state().clone(),
        "beat_generator": beat_generator.get_state().clone(),
    }


def _restore_rng(state: Mapping, generator: torch.Generator, beat_generator: torch.Generator) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["torch_cuda"]:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["torch_cuda"]])
    generator.set_state(state["data_generator"].cpu())
    beat_generator.set_state(state["beat_generator"].cpu())


def _rng_equal(left: Mapping, right: Mapping) -> bool:
    return (left["python"] == right["python"]
            and left["numpy"][0] == right["numpy"][0]
            and np.array_equal(left["numpy"][1], right["numpy"][1])
            and left["numpy"][2:] == right["numpy"][2:]
            and torch.equal(left["torch_cpu"], right["torch_cpu"])
            and len(left["torch_cuda"]) == len(right["torch_cuda"])
            and all(torch.equal(a, b) for a, b in zip(left["torch_cuda"], right["torch_cuda"]))
            and torch.equal(left["data_generator"], right["data_generator"])
            and torch.equal(left["beat_generator"], right["beat_generator"]))


def metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    prediction, target = np.asarray(prediction), np.asarray(target)
    if (prediction.ndim != 2 or prediction.shape[1] != 2 or prediction.shape != target.shape
            or not len(prediction) or not np.isfinite(prediction).all() or not np.isfinite(target).all()):
        raise ValueError("Metrics require finite matching nonempty (N, 2) arrays")
    error = np.abs(prediction.astype(np.float64) - target.astype(np.float64)).mean(axis=0)
    return {"sbp_mae": float(error[0]), "dbp_mae": float(error[1]),
            "weighted_mae": float(0.6 * error[0] + 0.4 * error[1])}


def better_validation(candidate: float, incumbent: float | None) -> bool:
    if not math.isfinite(candidate):
        raise ValueError("Nonfinite validation selection score")
    return incumbent is None or incumbent - candidate > BEST_TOLERANCE


def build_optimizer(model: torch.nn.Module, *, max_lr: float, total_steps: int):
    if max_lr not in LEARNING_RATES or isinstance(max_lr, bool):
        raise ValueError("BS3 fixes the maximum learning rate at 0.002")
    if isinstance(total_steps, bool) or not isinstance(total_steps, int) or total_steps < 2:
        raise ValueError("At least two optimizer updates are required")
    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=0.05,
                                 betas=(0.9, 0.999), eps=1e-8, amsgrad=False)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lr, total_steps=total_steps, pct_start=0.15,
        anneal_strategy="cos", cycle_momentum=True, base_momentum=0.85,
        max_momentum=0.95, div_factor=25.0, final_div_factor=10000.0, three_phase=False,
    )
    return optimizer, scheduler


def canonical_batch_hashes(train: PreparedBeatPartition, *, seed: int, epochs: int) -> list[str]:
    """Generate the architecture-independent input stream without a model fit."""
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    context, beats = make_data_generator(seed), make_beat_generator(seed)
    return [engine.batch_sha256(batch) for _ in range(epochs)
            for batch in epoch_beat_batches(train, context_generator=context,
                                           beat_generator=beats, batch_size=64)]


def predict(model, partition: PreparedBeatPartition, target_state: Mapping, *,
            device: str | torch.device = "cpu", batch_size: int = 128,
            return_views: bool = False):
    """Recompute the identical whole-minute beat sequence in all five views.

    Return unrounded float32 mmHg predictions; optionally also return the
    five standardized arrays. Every module's original train/eval flag is
    restored, including deliberately mixed modes. No random generator is used.
    """
    if not isinstance(partition, PreparedBeatPartition) or not len(partition.ids):
        raise ValueError("Prediction requires nonempty prepared beat inputs")
    if batch_size != 128 or isinstance(batch_size, bool):
        raise ValueError("The frozen inference batch size is 128")
    center = np.asarray(target_state.get("bp_center"), dtype=np.float32)
    if center.shape != (2,) or not np.isfinite(center).all() or target_state.get("bp_scale") != 12.0:
        raise ValueError("Invalid saved target transform")
    device = torch.device(device)
    if any(value.dtype != torch.float32 or value.device != device for value in model.parameters()):
        raise ValueError("Inference requires float32 model parameters on the requested device")
    modules = tuple(model.modules())
    modes = tuple(module.training for module in modules)
    views = []
    try:
        model.eval()
        with torch.no_grad():
            for view in range(5):
                values = []
                for start in range(0, len(partition.ids), batch_size):
                    batch = sample_beat_batch(partition, range(start, min(start + batch_size, len(partition.ids))),
                                              training=False, view=view, device=device)
                    prediction = model(batch)
                    if (prediction.shape != (len(batch["ids"]), 2) or prediction.dtype != torch.float32
                            or not bool(torch.isfinite(prediction).all())):
                        raise ValueError("Inference must return finite float32 (N, 2) predictions")
                    values.append(prediction.detach().cpu().numpy())
                views.append(np.concatenate(values, axis=0))
    finally:
        for module, mode in zip(modules, modes):
            module.training = mode
    standardized = np.stack(views, axis=0)
    prediction = np.mean(standardized, axis=0) * np.float32(12.0) + center
    if not np.isfinite(prediction).all():
        raise ValueError("Inverse target transform produced nonfinite predictions")
    return (prediction, standardized) if return_views else prediction


def monitored_predictions(model, partitions, target_state, *, device, generator, beat_generator) -> dict:
    """Five-view evaluation must not consume any training RNG or alter buffers."""
    state_before = engine.state_dict_sha256(model.state_dict())
    rng_before = _rng_state(generator, beat_generator)
    modes_before = [module.training for module in model.modules()]
    result = {name: predict(model, partition, target_state, device=device)
              for name, partition in partitions.items()}
    if (state_before != engine.state_dict_sha256(model.state_dict())
            or modes_before != [module.training for module in model.modules()]
            or not _rng_equal(rng_before, _rng_state(generator, beat_generator))):
        raise RuntimeError("Monitoring mutated training model state, modes or random generators")
    return result


def _recover_transaction(output: Path) -> None:
    pending = output / ".latest.pending.json"
    temporary = output / ".latest.next.pt"
    latest = output / "latest.pt"
    receipt = output / "latest.json"
    if pending.exists():
        intent = _read_sealed(pending)
        if latest.exists() and _hash_file(latest) == intent["file_sha256"]:
            pass  # The data rename completed; only its receipt needs publication.
        elif temporary.exists() and _hash_file(temporary) == intent["file_sha256"]:
            if receipt.exists():
                old = _read_sealed(receipt)
                if not latest.exists() or _hash_file(latest) != old["file_sha256"]:
                    raise ValueError("Corrupt previous recovery checkpoint")
            elif latest.exists():
                raise ValueError("Unreceipted previous recovery checkpoint")
            os.replace(temporary, latest)
        else:
            raise ValueError("Corrupt pending recovery transaction")
        os.replace(pending, receipt)
        _sync_directory(output)
    if receipt.exists():
        record = _read_sealed(receipt)
        if not latest.exists() or _hash_file(latest) != record["file_sha256"]:
            raise ValueError("Recovery checkpoint checksum mismatch")
    elif latest.exists():
        raise ValueError("Recovery checkpoint has no checksum receipt")
    if temporary.exists():
        # No commit intent exists; this is an unfinished write from the last
        # attempted epoch. The verified previous committed epoch is retained.
        temporary.unlink()


def _commit(output: Path, state: dict) -> None:
    temporary = output / ".latest.next.pt"
    with temporary.open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    receipt = _seal({"schema_version": 1, "file": "latest.pt", "file_sha256": _hash_file(temporary),
                     "epoch": state["completed_epochs"], "identity_sha256": state["identity_sha256"]})
    _atomic_json(output / ".latest.pending.json", receipt)
    os.replace(temporary, output / "latest.pt")
    _sync_directory(output)
    os.replace(output / ".latest.pending.json", output / "latest.json")
    _sync_directory(output)


def _checkpoint(state: dict, *, best: bool) -> dict:
    return {"schema_version": 1, "kind": KIND + "_weights", "variant": state["variant"],
            "readout": READOUT,
            "seed": state["seed"], "max_lr": state["max_lr"], "identity_sha256": state["identity_sha256"],
            "epoch": state["best_epoch"] if best else state["completed_epochs"],
            "selection": "best_validation_weighted_mae_earliest_tie" if best else "final_epoch",
            "state_dict": state["best_state"] if best else state["model_state"],
            "target_state": state["target_state"], "source_hashes": state["source_hashes"],
            "qa_training_only": state["history"]["qa_training_only"]}


def _publish(output: Path, state: dict, *, complete: bool) -> None:
    _atomic_json(output / "history.json", state["history"])
    temporary = output / ".predictions.npz.tmp"
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **{name: np.stack(values) for name, values in state["predictions"].items() if values})
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, output / "predictions.npz")
    if state["best_state"] is not None:
        _atomic_torch(output / "best.pt", _checkpoint(state, best=True))
    if complete:
        _atomic_torch(output / "final.pt", _checkpoint(state, best=False))


def load_checkpoint(path: str | Path, *, device: str = "cpu") -> torch.nn.Module:
    """Verify the enclosing completed run before loading final/best weights."""
    path = Path(path)
    if path.name not in ("final.pt", "best.pt"):
        raise ValueError("Only completed final/best weights can be used for prediction")
    manifest = verify_run(path.parent)
    value = torch.load(path, map_location="cpu", weights_only=False)
    if value.get("kind") != KIND + "_weights" or value.get("readout") != READOUT:
        raise ValueError("Not an BS3 beat-sequence weights checkpoint")
    # The constructor's initialization record must describe the checkpoint's
    # original seeded control, while replay must not perturb a caller's RNG.
    if value.get("identity_sha256") != manifest["identity_sha256"] or value.get("source_hashes") != source_hashes():
        raise ValueError("Checkpoint identity or source mismatch")
    private, beats = make_data_generator(value["seed"]), make_beat_generator(value["seed"])
    previous_rng = _rng_state(private, beats)
    try:
        engine.seed_everything(value["seed"])
        model = _new_model(value["variant"], value["seed"])
    finally:
        _restore_rng(previous_rng, private, beats)
    model.load_state_dict(value["state_dict"], strict=True)
    return model.to(device).eval()


def verify_run(output: str | Path, *, identity: Mapping | None = None) -> dict:
    output = Path(output)
    if output.is_symlink() or any(path.is_symlink() for path in output.rglob("*")):
        raise ValueError("Fit artifacts may not contain symlinks")
    manifest = _read_sealed(output / "manifest.json")
    if manifest.get("kind") != KIND or manifest.get("status") != "complete" or manifest.get("readout") != READOUT:
        raise ValueError("Not a completed BS3 beat-sequence fit")
    if identity is not None and manifest["external_identity_sha256"] != _hash_json(identity):
        raise ValueError("Completed fit provenance mismatch")
    if source_hashes() != manifest["source_hashes"]:
        raise ValueError("Exploration engine source differs from the completed fit")
    actual = {str(path.relative_to(output)): _hash_file(path) for path in output.rglob("*")
              if path.is_file() and path.name != "manifest.json" and path.name != ".fit.lock"}
    if actual != manifest["files"]:
        raise ValueError("Completed fit artifact inventory or checksum mismatch")
    return manifest


def _validate(train, validation, targets, target_state, variant, seed, max_lr, backend, expected, qa, epochs):
    if variant not in VARIANTS or isinstance(seed, bool) or seed not in (0, 1, 2):
        raise ValueError("Frozen variants and seeds 0, 1, 2 are required")
    if max_lr not in LEARNING_RATES or isinstance(max_lr, bool):
        raise ValueError("Unregistered maximum learning rate")
    if not isinstance(qa, bool) or isinstance(epochs, bool) or not isinstance(epochs, int):
        raise ValueError("Invalid QA/epoch selection")
    if not isinstance(train, PreparedBeatPartition) or not isinstance(validation, PreparedBeatPartition):
        raise ValueError("Both partitions must contain prepared beat and context inputs")
    if train.name != "train" or len(train.ids) < 2 or len(set(train.ids)) != len(train.ids):
        raise ValueError("Training requires a unique nonempty train partition")
    if qa:
        if epochs != 2 or len(train.ids) != 128 or validation.name != "train" or not set(validation.ids) <= set(train.ids):
            raise ValueError("QA requires 128 training rows, two epochs and training-only subset monitoring")
    elif (epochs != 32 or validation.name != "validation"
          or (len(train.ids), len(set(train.subjects)), len(validation.ids), len(set(validation.subjects))) != (2896, 720, 724, 180)
          or set(train.ids) & set(validation.ids) or set(train.subjects) & set(validation.subjects)):
        raise ValueError("Development requires the frozen train/validation partitions and 32 epochs")
    if not qa and backend.get("device_type") != "cuda":
        raise ValueError("The registered BS3 beat-sequence requires CUDA")
    device = torch.device(backend.get("device", "invalid"))
    if (device.type not in ("cpu", "cuda") or backend.get("device_type") != device.type
            or backend.get("cuda_available") != torch.cuda.is_available()
            or (device.type == "cuda" and not torch.cuda.is_available())):
        raise ValueError("Recorded execution device differs from the available backend")
    if backend.get("precision") != "float32" or not backend.get("deterministic_algorithms") or not torch.are_deterministic_algorithms_enabled():
        raise ValueError("Configure the deterministic float32 backend before fitting")
    actual_backend = {
        "precision": "float32", "mixed_precision": False, "cpu_threads": torch.get_num_threads(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
    }
    if (any(backend.get(key) != value for key, value in actual_backend.items())
            or torch.get_default_dtype() != torch.float32 or torch.get_num_threads() != 4
            or torch.backends.cudnn.benchmark or not torch.backends.cudnn.deterministic
            or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
            or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"):
        raise ValueError("Actual numerical backend differs from the frozen or recorded settings")
    center = np.asarray(target_state.get("bp_center"), dtype=np.float32)
    if center.shape != (2,) or not np.isfinite(center).all() or target_state.get("bp_scale") != 12.0:
        raise ValueError("Invalid training-only target transform")
    if set(targets) != {"train", "validation"}:
        raise ValueError("Both monitoring target partitions are required")
    for name, partition in (("train", train), ("validation", validation)):
        value = np.asarray(targets[name])
        if value.dtype != np.float64 or value.shape != (len(partition.ids), 2) or not np.isfinite(value).all():
            raise ValueError("Monitoring must use original finite float64 BP targets")
        expected_y = ((value - center) / 12.0).astype(np.float32)
        if "y" not in partition.context.arrays or not np.array_equal(partition.context.arrays["y"].numpy(), expected_y):
            raise ValueError("Original targets disagree with the prepared target transformation")
    if qa:
        lookup = {recording_id: i for i, recording_id in enumerate(train.ids)}
        rows = [lookup[value] for value in validation.ids]
        if (tuple(train.subjects[i] for i in rows) != validation.subjects
                or not np.array_equal(targets["train"][rows], targets["validation"])):
            raise ValueError("QA monitoring identities or targets differ from training rows")
    total_steps = epochs * math.ceil(len(train.ids) / 64)
    if len(expected) != total_steps or any(not isinstance(value, str) or len(value) != 64 for value in expected):
        raise ValueError("A complete canonical sampled-batch hash sequence is required")
    return total_steps


def _started_record(*, train, validation, targets, target_state, variant, seed, max_lr, backend, identity, expected, qa, epochs, total_steps, qa_monitoring_disabled):
    return _seal({
        "schema_version": 1, "kind": KIND, "readout": READOUT, "external_identity": copy.deepcopy(identity),
        "external_identity_sha256": _hash_json(identity), "engine_source_sha256": _hash_file(Path(__file__)),
        "variant": variant, "seed": seed, "max_lr": max_lr, "backend": dict(backend),
        "qa_training_only": qa, "epochs": epochs, "total_steps": total_steps,
        "source_hashes": source_hashes(), "qa_monitoring_disabled": qa_monitoring_disabled,
        "batch_size": 64, "target_state": dict(target_state),
        "partitions": {name: {"ids": list(partition.ids), "subjects": list(partition.subjects),
                              "targets_sha256": hashlib.sha256(np.asarray(targets[name]).tobytes()).hexdigest(),
                              "inputs_sha256": partition_sha256(partition)}
                       for name, partition in (("train", train), ("validation", validation))},
        "canonical_batch_hashes_sha256": _hash_json(list(expected)),
        "optimizer": {"name": "AdamW", "weight_decay": 0.05, "betas": [0.9, 0.999], "eps": 1e-8,
                      "amsgrad": False, "gradient_clip_norm": 1.0},
        "scheduler": {"name": "OneCycleLR", "max_lr": max_lr, "total_steps": total_steps,
                      "pct_start": 0.15, "anneal_strategy": "cos", "cycle_momentum": True,
                      "base_momentum": 0.85, "max_momentum": 0.95, "div_factor": 25.0,
                      "final_div_factor": 10000.0, "three_phase": False},
        "best_selection": {"metric": "per_fit_validation_weighted_mae", "tolerance": BEST_TOLERANCE,
                           "tie": "earliest_epoch", "early_stopping": False},
    })


def _fit_impl(output: Path, *, train, validation, targets, target_state, variant, seed, max_lr, backend,
              identity, expected_batch_hashes, resume, qa, epochs, qa_stop_after_epoch, qa_monitoring_disabled):
    total_steps = _validate(train, validation, targets, target_state, variant, seed, max_lr, backend, expected_batch_hashes, qa, epochs)
    requested = _started_record(train=train, validation=validation, targets=targets, target_state=target_state,
                                variant=variant, seed=seed, max_lr=max_lr, backend=backend, identity=identity,
                                expected=expected_batch_hashes, qa=qa, epochs=epochs, total_steps=total_steps,
                                qa_monitoring_disabled=qa_monitoring_disabled)
    if (output / "manifest.json").exists():
        if not resume:
            raise FileExistsError("Refusing to overwrite a completed BS3 beat-sequence fit")
        manifest = verify_run(output, identity=identity)
        if manifest["identity_sha256"] != requested["sha256"]:
            raise ValueError("Completed fit configuration or input mismatch")
        return manifest
    started_path = output / "started.json"
    if started_path.exists():
        if not resume:
            raise FileExistsError("Partial BS3 beat-sequence fit requires explicit resume")
        if _read_sealed(started_path) != requested:
            raise ValueError("Interrupted fit provenance/configuration mismatch")
    else:
        if any(path.name != ".fit.lock" for path in output.iterdir()):
            raise ValueError("Refusing an unrecognized nonempty output directory")
        _atomic_json(started_path, requested)
    _recover_transaction(output)
    device = torch.device(backend["device"])
    engine.seed_everything(seed)
    model = _new_model(variant, seed).to(device)
    initialization = _model_initialization(model)
    if not qa and sum(parameter.numel() for parameter in model.parameters()) != EXPECTED_PARAMETERS[variant]:
        raise ValueError("Frozen architecture parameter count differs")
    optimizer, scheduler = build_optimizer(model, max_lr=max_lr, total_steps=total_steps)
    generator = make_data_generator(seed)
    beat_generator = make_beat_generator(seed)
    latest = output / "latest.pt"
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        if (state["identity_sha256"] != requested["sha256"] or state.get("readout") != READOUT
                or state.get("kind") != KIND + "_recovery"
                or state["history"].get("initialization") != initialization):
            raise ValueError("Recovery checkpoint provenance mismatch")
        model.load_state_dict(state["model_state"], strict=True)
        optimizer.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["scheduler_state"])
        _restore_rng(state["rng_state"], generator, beat_generator)
        if state["completed_epochs"]:
            _publish(output, state, complete=state["completed_epochs"] == epochs)
    else:
        state = {
            "schema_version": 1, "kind": KIND + "_recovery", "readout": READOUT,
            "identity_sha256": requested["sha256"],
            "source_hashes": requested["source_hashes"],
            "variant": variant, "seed": seed, "max_lr": max_lr, "target_state": dict(target_state),
            "completed_epochs": 0, "model_state": _cpu_state(model),
            "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
            "rng_state": _rng_state(generator, beat_generator), "best_epoch": None, "best_score": None, "best_state": None,
            "predictions": {"train": [], "validation": []},
            "history": {"schema_version": 1, "kind": KIND, "readout": READOUT, "variant": variant, "seed": seed,
                        "max_lr": max_lr, "qa_training_only": qa, "backend": dict(backend),
                        "qa_monitoring_disabled": qa_monitoring_disabled,
                        "initialization": initialization,
                        "initial_state_sha256": engine.state_dict_sha256(model.state_dict()),
                        "epochs": [], "steps": [], "sampled_data_sha256": []},
        }
        _commit(output, state)
    attempts_path = output / "attempts.json"
    attempts = json.loads(attempts_path.read_text()) if attempts_path.exists() else []
    attempt = {"attempt": len(attempts) + 1, "start_epoch": state["completed_epochs"] + 1,
               "status": "running", "started_unix": time.time(), "elapsed_seconds": None,
               "completed_epoch_at_start": state["completed_epochs"]}
    attempts.append(attempt)
    _atomic_json(attempts_path, attempts)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    engine._synchronize(device)
    started_time = time.perf_counter()
    completed_at_start = state["completed_epochs"]
    try:
        for epoch in range(state["completed_epochs"] + 1, epochs + 1):
            model.train()
            epoch_started = time.perf_counter()
            loss_sum, seen, epoch_steps = 0.0, 0, 0
            generator_epoch_start = generator.get_state().clone()
            beat_generator_epoch_start = beat_generator.get_state().clone()
            batches = iter(epoch_beat_batches(train, context_generator=generator, beat_generator=beat_generator, batch_size=64, device=device))
            while True:
                before_batch = generator.get_state().clone()
                before_beat_batch = beat_generator.get_state().clone()
                try:
                    batch = next(batches)
                except StopIteration:
                    break
                step = len(state["history"]["steps"]) + 1
                digest = engine.batch_sha256(batch)
                if digest != expected_batch_hashes[step - 1]:
                    diagnostic = {"step": step, "epoch": epoch, "expected": expected_batch_hashes[step - 1],
                                  "actual": digest, "batch": {key: value.detach().cpu().clone() if isinstance(value, torch.Tensor) else value
                                                             for key, value in batch.items()},
                                  "generator_before_batch": before_batch, "generator_after_batch": generator.get_state().clone(),
                                  "generator_epoch_start": generator_epoch_start,
                                  "beat_generator_before_batch": before_beat_batch,
                                  "beat_generator_after_batch": beat_generator.get_state().clone(),
                                  "beat_generator_epoch_start": beat_generator_epoch_start,
                                  "rng_state": _rng_state(generator, beat_generator)}
                    diagnostic_path = output / f"mismatch_attempt{attempt['attempt']}_step{step}.pt"
                    if diagnostic_path.exists():
                        raise FileExistsError("Refusing to replace an earlier sampled-input incident")
                    _atomic_torch(diagnostic_path, diagnostic)
                    raise ValueError(f"Canonical sampled training input mismatch at step {step}; batch and RNG saved")
                if any(not bool(torch.isfinite(value).all()) for value in batch.values()
                       if isinstance(value, torch.Tensor) and value.is_floating_point()):
                    raise ValueError("Nonfinite sampled training inputs")
                lr, beta1 = float(optimizer.param_groups[0]["lr"]), float(optimizer.param_groups[0]["betas"][0])
                prediction = model(batch)
                loss = engine.weighted_loss(prediction, batch["y"])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
                if not gradients or any(not bool(torch.isfinite(value).all()) for value in gradients):
                    raise ValueError("Absent or nonfinite parameter gradients")
                gradient_norms = {name: float(parameter.grad.detach().norm().cpu())
                                  for name, parameter in model.named_parameters() if parameter.grad is not None}
                absent_gradients = [name for name, parameter in model.named_parameters()
                                    if parameter.requires_grad and parameter.grad is None]
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                if any(not bool(torch.isfinite(value).all()) for value in model.state_dict().values() if value.is_floating_point()):
                    raise ValueError("Nonfinite model state after optimizer update")
                rows, scalar = len(batch["ids"]), float(loss.detach().cpu())
                loss_sum += rows * scalar
                seen += rows
                epoch_steps += 1
                state["history"]["steps"].append({
                    "step": step, "epoch": epoch, "rows": rows, "weighted_loss_standardized": scalar,
                    "augmented_training_weighted_mae_mmhg": scalar * 12.0,
                    "learning_rate_used": lr, "learning_rate_next": float(scheduler.get_last_lr()[0]),
                    "beta1_used": beta1, "gradient_norm_before_clip": float(norm.detach().cpu()),
                    "all_gradients_finite": True, "sampled_data_sha256": digest,
                    "gradients": gradient_norms, "absent_gradients": absent_gradients,
                })
                state["history"]["sampled_data_sha256"].append(digest)
            engine._synchronize(device)
            train_seconds = time.perf_counter() - epoch_started
            if seen != len(train.ids):
                raise ValueError("Epoch did not visit every training recording")
            monitor_started = time.perf_counter()
            predictions = ({} if qa_monitoring_disabled else
                           monitored_predictions(model, {"train": train, "validation": validation}, target_state,
                                                 device=device, generator=generator, beat_generator=beat_generator))
            engine._synchronize(device)
            monitor_seconds = time.perf_counter() - monitor_started
            scores = {name: metrics(predictions[name], targets[name]) for name in predictions}
            improved = bool(scores) and better_validation(scores["validation"]["weighted_mae"], state["best_score"])
            if improved:
                state["best_epoch"], state["best_score"] = epoch, scores["validation"]["weighted_mae"]
                state["best_state"] = _cpu_state(model)
            for name, values in predictions.items():
                state["predictions"][name].append(values)
            epoch_record = {
                "epoch": epoch, "rows_seen": seen, "optimizer_steps": epoch_steps, "complete_epoch": True,
                "augmented_training_weighted_mae_mmhg": loss_sum / seen * 12.0,
                "train": scores.get("train"), "validation": scores.get("validation"),
                "best_validation_so_far": improved, "best_epoch_so_far": state["best_epoch"],
                "learning_rate_next": float(scheduler.get_last_lr()[0]),
                "training_seconds": train_seconds, "monitoring_seconds": monitor_seconds,
                "monitoring_preserved_model_and_rng": None if qa_monitoring_disabled else True,
                "monitoring_performed": not qa_monitoring_disabled,
                "model_state_sha256": engine.state_dict_sha256(model.state_dict()),
                "data_generator_sha256": engine.tensor_sha256(generator.get_state()),
                "beat_generator_sha256": engine.tensor_sha256(beat_generator.get_state()),
            }
            state["history"]["epochs"].append(epoch_record)
            state["completed_epochs"] = epoch
            state["model_state"] = _cpu_state(model)
            state["optimizer_state"] = optimizer.state_dict()
            state["scheduler_state"] = scheduler.state_dict()
            state["rng_state"] = _rng_state(generator, beat_generator)
            _commit(output, state)
            _publish(output, state, complete=epoch == epochs)
            score_message = ("monitoring disabled for training-only QA" if qa_monitoring_disabled else
                             f"train={scores['train']['weighted_mae']:.6f} validation={scores['validation']['weighted_mae']:.6f}")
            print(f"{variant} lr={max_lr:g} seed={seed} epoch={epoch}/{epochs}: {score_message}", flush=True)
            if qa_stop_after_epoch == epoch:
                raise QAEpochStop(f"Intentional QA stop after committed epoch {epoch}")
        attempt["status"] = "complete"
    except BaseException as error:
        attempt["status"] = "interrupted"
        attempt["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        engine._synchronize(device)
        attempt["elapsed_seconds"] = time.perf_counter() - started_time
        attempt["last_committed_epoch"] = _read_sealed(output / "latest.json")["epoch"]
        attempt["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        _atomic_json(attempts_path, attempts)
    history = state["history"]
    if source_hashes() != requested["source_hashes"]:
        raise ValueError("Execution source files changed during the fit")
    if (len(history["steps"]) != total_steps or history["sampled_data_sha256"] != list(expected_batch_hashes)
            or scheduler.last_epoch != total_steps):
        raise ValueError("Final update budget or data-pairing verification failed")
    manifest = _seal({
        "schema_version": 1, "kind": KIND, "readout": READOUT, "status": "complete", "identity_sha256": requested["sha256"],
        "external_identity_sha256": requested["external_identity_sha256"], "engine_source_sha256": requested["engine_source_sha256"],
        "external_identity": requested["external_identity"], "identity": requested["external_identity"],
        "source_hashes": requested["source_hashes"],
        "partitions": requested["partitions"], "target_state": requested["target_state"],
        "variant": variant, "seed": seed, "max_lr": max_lr, "qa_training_only": qa,
        "epochs": epochs, "completed_steps": total_steps, "scheduled_steps": total_steps,
        "backend": dict(backend), "parameter_count": sum(value.numel() for value in model.parameters()),
        "initial_state_sha256": history["initial_state_sha256"],
        "initialization": history["initialization"],
        "initialization_verified_by_model": True,
        "final_state_sha256": engine.state_dict_sha256(state["model_state"]),
        "best_state_sha256": None if state["best_state"] is None else engine.state_dict_sha256(state["best_state"]), "best_epoch": state["best_epoch"],
        "best_validation_weighted_mae": state["best_score"], "best_selection": requested["best_selection"],
        "final_metrics": {name: history["epochs"][-1][name] for name in ("train", "validation")},
        "best_metrics": None if state["best_epoch"] is None else
                        {name: history["epochs"][state["best_epoch"] - 1][name] for name in ("train", "validation")},
        "final_data_generator_sha256": engine.tensor_sha256(generator.get_state()),
        "final_beat_generator_sha256": engine.tensor_sha256(beat_generator.get_state()),
        "canonical_sampled_inputs_exact": True, "monitoring_preserved_model_and_rng": None if qa_monitoring_disabled else True,
        "qa_monitoring_disabled": qa_monitoring_disabled,
        "resumed_from_epoch": completed_at_start,
        "resources": {"committed_training_seconds": sum(item["training_seconds"] for item in history["epochs"]),
                      "committed_monitoring_seconds": sum(item["monitoring_seconds"] for item in history["epochs"]),
                      "recorded_attempt_seconds": sum(item["elapsed_seconds"] or 0 for item in attempts),
                      "attempts_with_unknown_elapsed": sum(item["elapsed_seconds"] is None for item in attempts),
                      "attempt_count": len(attempts),
                      "peak_cuda_allocated_bytes": max((item.get("peak_cuda_allocated_bytes") or 0 for item in attempts), default=0) if device.type == "cuda" else None,
                      "timing_scope": "Committed epoch timings exclude discarded partial epochs; recorded attempt timings include caught interruptions and publication; killed attempts have unknown duration."},
        "files": {str(path.relative_to(output)): _hash_file(path) for path in output.rglob("*")
                  if path.is_file() and path.name not in {"manifest.json", ".fit.lock"}},
    })
    _atomic_json(output / "manifest.json", manifest)
    return manifest


def fit_run(output: str | Path, *, train: PreparedBeatPartition, validation: PreparedBeatPartition,
            targets: Mapping[str, np.ndarray], target_state: Mapping[str, Any], variant: str,
            seed: int, max_lr: float, backend: Mapping[str, Any], identity: Mapping[str, Any],
            expected_batch_hashes: Sequence[str], resume: bool = False, qa: bool = False,
            epochs: int = 32, qa_stop_after_epoch: int | None = None,
            qa_monitoring_disabled: bool = False) -> dict:
    """Train from scratch or exactly resume the last committed epoch boundary.

    QA accepts only two-epoch training-only inputs and is explicitly labelled;
    its checkpoints can never masquerade as completed development experiments.
    A partial epoch is replayed from its preceding committed recovery state.
    """
    if qa_stop_after_epoch is not None and (not qa or type(qa_stop_after_epoch) is not int or qa_stop_after_epoch != 1):
        raise ValueError("Intentional interruption is restricted to QA epoch 1")
    if not isinstance(qa_monitoring_disabled, bool) or (qa_monitoring_disabled and not qa):
        raise ValueError("Monitoring can be disabled only for training-only QA")
    output = Path(output)
    if output.is_symlink() or (output.exists() and any(path.is_symlink() for path in output.rglob("*"))):
        raise ValueError("Fit outputs may not contain symlinks")
    output.mkdir(parents=True, exist_ok=True)
    # Advisory locking is released by the OS even on SIGKILL. Unlike an O_EXCL
    # sentinel it cannot strand an interrupted experiment behind a stale lock.
    import fcntl
    with (output / ".fit.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another process owns this fit output") from error
        return _fit_impl(output, train=train, validation=validation, targets=targets,
                         target_state=target_state, variant=variant, seed=seed, max_lr=max_lr,
                         backend=backend, identity=identity, expected_batch_hashes=expected_batch_hashes,
                         resume=resume, qa=qa, epochs=epochs, qa_stop_after_epoch=qa_stop_after_epoch,
                         qa_monitoring_disabled=qa_monitoring_disabled)
