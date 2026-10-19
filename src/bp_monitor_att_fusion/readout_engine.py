"""Isolated M5 CLS-only fitting with verified M4 monitoring and recovery.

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
from .data import PreparedPartition
from .sampling import epoch_batches, make_data_generator


VARIANTS = ("matched_global_v1", "temporal_patch_v1")
LEARNING_RATES = (0.002,)
BEST_TOLERANCE = 1e-9
KIND = "att_fusion_m5_cls_only_fit"
READOUT = "cls_only"


class QAEpochStop(RuntimeError):
    """Intentional training-only acceptance interruption after a committed epoch."""


def _new_model(variant: str, seed: int):
    from .readout_models import CLSOnlyFusionNet
    return CLSOnlyFusionNet(variant, seed=seed)


def _model_initialization(model: torch.nn.Module) -> dict:
    from .readout_models import shared_state_dict
    record = copy.deepcopy(model.initialization_record)
    current = engine.state_dict_sha256(shared_state_dict(model))
    if current != record["fresh_control_shared_state_sha256"]:
        raise ValueError("CLS-only shared initial weights differ from the fresh seeded control")
    record["initial_shared_state_sha256"] = current
    record["shared_initialization_matches_fresh_control"] = True
    return record


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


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


def _rng_state(generator: torch.Generator) -> dict:
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": [state.clone() for state in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
        "data_generator": generator.get_state().clone(),
    }


def _restore_rng(state: Mapping, generator: torch.Generator) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["torch_cuda"]:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["torch_cuda"]])
    generator.set_state(state["data_generator"].cpu())


def _rng_equal(left: Mapping, right: Mapping) -> bool:
    return (left["python"] == right["python"]
            and left["numpy"][0] == right["numpy"][0]
            and np.array_equal(left["numpy"][1], right["numpy"][1])
            and left["numpy"][2:] == right["numpy"][2:]
            and torch.equal(left["torch_cpu"], right["torch_cpu"])
            and len(left["torch_cuda"]) == len(right["torch_cuda"])
            and all(torch.equal(a, b) for a, b in zip(left["torch_cuda"], right["torch_cuda"]))
            and torch.equal(left["data_generator"], right["data_generator"]))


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
        raise ValueError("M5 fixes the maximum learning rate at 0.002")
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


def monitored_predictions(model, partitions, target_state, *, device, generator) -> dict:
    """Five-view evaluation must not consume any training RNG or alter buffers."""
    state_before = engine.state_dict_sha256(model.state_dict())
    rng_before = _rng_state(generator)
    modes_before = [module.training for module in model.modules()]
    result = {name: engine.predict(model, partition, target_state, device=device)
              for name, partition in partitions.items()}
    if (state_before != engine.state_dict_sha256(model.state_dict())
            or modes_before != [module.training for module in model.modules()]
            or not _rng_equal(rng_before, _rng_state(generator))):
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
            "target_state": state["target_state"]}


def _publish(output: Path, state: dict, *, complete: bool) -> None:
    _atomic_json(output / "history.json", state["history"])
    temporary = output / ".predictions.npz.tmp"
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **{name: np.stack(values) for name, values in state["predictions"].items()})
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, output / "predictions.npz")
    _atomic_torch(output / "best.pt", _checkpoint(state, best=True))
    if complete:
        _atomic_torch(output / "final.pt", _checkpoint(state, best=False))


def load_checkpoint(path: str | Path, *, device: str = "cpu") -> torch.nn.Module:
    """Load a checkpoint after its enclosing run has been checksum-verified."""
    value = torch.load(Path(path), map_location="cpu", weights_only=False)
    if value.get("kind") != KIND + "_weights" or value.get("readout") != READOUT:
        raise ValueError("Not an M5 CLS-only weights checkpoint")
    # The constructor's initialization record must describe the checkpoint's
    # original seeded control, while replay must not perturb a caller's RNG.
    private = make_data_generator(value["seed"])
    previous_rng = _rng_state(private)
    try:
        engine.seed_everything(value["seed"])
        model = _new_model(value["variant"], value["seed"])
    finally:
        _restore_rng(previous_rng, private)
    model.load_state_dict(value["state_dict"], strict=True)
    return model.to(device).eval()


def verify_run(output: str | Path, *, identity: Mapping | None = None) -> dict:
    output = Path(output)
    manifest = _read_sealed(output / "manifest.json")
    if manifest.get("kind") != KIND or manifest.get("status") != "complete" or manifest.get("readout") != READOUT:
        raise ValueError("Not a completed M5 CLS-only fit")
    if identity is not None and manifest["external_identity_sha256"] != _hash_json(identity):
        raise ValueError("Completed fit provenance mismatch")
    if _hash_file(Path(__file__)) != manifest["engine_source_sha256"]:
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
    if train.name != "train" or len(train.ids) < 2 or len(set(train.ids)) != len(train.ids):
        raise ValueError("Training requires a unique nonempty train partition")
    if qa:
        if epochs != 2 or validation.name != "train":
            raise ValueError("QA is restricted to two epochs and training-only monitoring inputs")
    elif (epochs != 32 or validation.name != "validation"
          or (len(train.ids), len(set(train.subjects)), len(validation.ids), len(set(validation.subjects))) != (2896, 720, 724, 180)
          or set(train.ids) & set(validation.ids) or set(train.subjects) & set(validation.subjects)):
        raise ValueError("Development requires the frozen train/validation partitions and 32 epochs")
    if not qa and backend.get("device_type") != "cuda":
        raise ValueError("The registered M5 CLS-only requires CUDA")
    if backend.get("precision") != "float32" or not backend.get("deterministic_algorithms") or not torch.are_deterministic_algorithms_enabled():
        raise ValueError("Configure the deterministic float32 backend before fitting")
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
        if "y" not in partition.arrays or not np.array_equal(partition.arrays["y"].numpy(), expected_y):
            raise ValueError("Original targets disagree with the prepared target transformation")
    total_steps = epochs * math.ceil(len(train.ids) / 64)
    if len(expected) != total_steps or any(not isinstance(value, str) or len(value) != 64 for value in expected):
        raise ValueError("A complete canonical sampled-batch hash sequence is required")
    return total_steps


def _started_record(*, train, validation, targets, target_state, variant, seed, max_lr, backend, identity, expected, qa, epochs, total_steps):
    return _seal({
        "schema_version": 1, "kind": KIND, "readout": READOUT, "external_identity": copy.deepcopy(identity),
        "external_identity_sha256": _hash_json(identity), "engine_source_sha256": _hash_file(Path(__file__)),
        "variant": variant, "seed": seed, "max_lr": max_lr, "backend": dict(backend),
        "qa_training_only": qa, "epochs": epochs, "total_steps": total_steps,
        "batch_size": 64, "target_state": dict(target_state),
        "partitions": {name: {"ids": list(partition.ids), "subjects": list(partition.subjects),
                              "targets_sha256": hashlib.sha256(np.asarray(targets[name]).tobytes()).hexdigest()}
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
              identity, expected_batch_hashes, resume, qa, epochs, qa_stop_after_epoch):
    total_steps = _validate(train, validation, targets, target_state, variant, seed, max_lr, backend, expected_batch_hashes, qa, epochs)
    requested = _started_record(train=train, validation=validation, targets=targets, target_state=target_state,
                                variant=variant, seed=seed, max_lr=max_lr, backend=backend, identity=identity,
                                expected=expected_batch_hashes, qa=qa, epochs=epochs, total_steps=total_steps)
    if (output / "manifest.json").exists():
        if not resume:
            raise FileExistsError("Refusing to overwrite a completed M5 CLS-only fit")
        manifest = verify_run(output, identity=identity)
        if manifest["identity_sha256"] != requested["sha256"]:
            raise ValueError("Completed fit configuration or input mismatch")
        return manifest
    started_path = output / "started.json"
    if started_path.exists():
        if not resume:
            raise FileExistsError("Partial M5 CLS-only fit requires explicit resume")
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
    if not qa and sum(parameter.numel() for parameter in model.parameters()) != 361794:
        raise ValueError("Frozen architecture parameter count differs")
    optimizer, scheduler = build_optimizer(model, max_lr=max_lr, total_steps=total_steps)
    generator = make_data_generator(seed)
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
        _restore_rng(state["rng_state"], generator)
        if state["completed_epochs"]:
            _publish(output, state, complete=state["completed_epochs"] == epochs)
    else:
        state = {
            "schema_version": 1, "kind": KIND + "_recovery", "readout": READOUT,
            "identity_sha256": requested["sha256"],
            "variant": variant, "seed": seed, "max_lr": max_lr, "target_state": dict(target_state),
            "completed_epochs": 0, "model_state": _cpu_state(model),
            "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
            "rng_state": _rng_state(generator), "best_epoch": None, "best_score": None, "best_state": None,
            "predictions": {"train": [], "validation": []},
            "history": {"schema_version": 1, "kind": KIND, "readout": READOUT, "variant": variant, "seed": seed,
                        "max_lr": max_lr, "qa_training_only": qa, "backend": dict(backend),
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
            batches = iter(epoch_batches(train, generator=generator, batch_size=64, device=device))
            while True:
                before_batch = generator.get_state().clone()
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
                                  "generator_epoch_start": generator_epoch_start, "rng_state": _rng_state(generator)}
                    _atomic_torch(output / f"mismatch_step{step}.pt", diagnostic)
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
                })
                state["history"]["sampled_data_sha256"].append(digest)
            engine._synchronize(device)
            train_seconds = time.perf_counter() - epoch_started
            if seen != len(train.ids):
                raise ValueError("Epoch did not visit every training recording")
            monitor_started = time.perf_counter()
            predictions = monitored_predictions(model, {"train": train, "validation": validation}, target_state,
                                                 device=device, generator=generator)
            engine._synchronize(device)
            monitor_seconds = time.perf_counter() - monitor_started
            scores = {name: metrics(predictions[name], targets[name]) for name in predictions}
            improved = better_validation(scores["validation"]["weighted_mae"], state["best_score"])
            if improved:
                state["best_epoch"], state["best_score"] = epoch, scores["validation"]["weighted_mae"]
                state["best_state"] = _cpu_state(model)
            for name, values in predictions.items():
                state["predictions"][name].append(values)
            epoch_record = {
                "epoch": epoch, "rows_seen": seen, "optimizer_steps": epoch_steps, "complete_epoch": True,
                "augmented_training_weighted_mae_mmhg": loss_sum / seen * 12.0,
                "train": scores["train"], "validation": scores["validation"],
                "best_validation_so_far": improved, "best_epoch_so_far": state["best_epoch"],
                "learning_rate_next": float(scheduler.get_last_lr()[0]),
                "training_seconds": train_seconds, "monitoring_seconds": monitor_seconds,
                "monitoring_preserved_model_and_rng": True,
                "model_state_sha256": engine.state_dict_sha256(model.state_dict()),
                "data_generator_sha256": engine.tensor_sha256(generator.get_state()),
            }
            state["history"]["epochs"].append(epoch_record)
            state["completed_epochs"] = epoch
            state["model_state"] = _cpu_state(model)
            state["optimizer_state"] = optimizer.state_dict()
            state["scheduler_state"] = scheduler.state_dict()
            state["rng_state"] = _rng_state(generator)
            _commit(output, state)
            _publish(output, state, complete=epoch == epochs)
            print(f"{variant} lr={max_lr:g} seed={seed} epoch={epoch}/{epochs}: "
                  f"train={scores['train']['weighted_mae']:.6f} validation={scores['validation']['weighted_mae']:.6f}", flush=True)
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
    if (len(history["steps"]) != total_steps or history["sampled_data_sha256"] != list(expected_batch_hashes)
            or scheduler.last_epoch != total_steps):
        raise ValueError("Final update budget or data-pairing verification failed")
    manifest = _seal({
        "schema_version": 1, "kind": KIND, "readout": READOUT, "status": "complete", "identity_sha256": requested["sha256"],
        "external_identity_sha256": requested["external_identity_sha256"], "engine_source_sha256": requested["engine_source_sha256"],
        "variant": variant, "seed": seed, "max_lr": max_lr, "qa_training_only": qa,
        "epochs": epochs, "completed_steps": total_steps, "scheduled_steps": total_steps,
        "backend": dict(backend), "parameter_count": sum(value.numel() for value in model.parameters()),
        "initial_state_sha256": history["initial_state_sha256"],
        "initialization": history["initialization"],
        "initial_shared_state_sha256": history["initialization"]["initial_shared_state_sha256"],
        "final_state_sha256": engine.state_dict_sha256(state["model_state"]),
        "best_state_sha256": engine.state_dict_sha256(state["best_state"]), "best_epoch": state["best_epoch"],
        "best_validation_weighted_mae": state["best_score"], "best_selection": requested["best_selection"],
        "final_metrics": {name: history["epochs"][-1][name] for name in ("train", "validation")},
        "best_metrics": {name: history["epochs"][state["best_epoch"] - 1][name] for name in ("train", "validation")},
        "final_data_generator_sha256": engine.tensor_sha256(generator.get_state()),
        "canonical_sampled_inputs_exact": True, "monitoring_preserved_model_and_rng": True,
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


def fit_run(output: str | Path, *, train: PreparedPartition, validation: PreparedPartition,
            targets: Mapping[str, np.ndarray], target_state: Mapping[str, Any], variant: str,
            seed: int, max_lr: float, backend: Mapping[str, Any], identity: Mapping[str, Any],
            expected_batch_hashes: Sequence[str], resume: bool = False, qa: bool = False,
            epochs: int = 32, qa_stop_after_epoch: int | None = None) -> dict:
    """Train from scratch or exactly resume the last committed epoch boundary.

    QA accepts only two-epoch training-only inputs and is explicitly labelled;
    its checkpoints can never masquerade as completed development experiments.
    A partial epoch is replayed from its preceding committed recovery state.
    """
    if qa_stop_after_epoch is not None and (not qa or type(qa_stop_after_epoch) is not int or qa_stop_after_epoch != 1):
        raise ValueError("Intentional interruption is restricted to QA epoch 1")
    output = Path(output)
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
                         resume=resume, qa=qa, epochs=epochs, qa_stop_after_epoch=qa_stop_after_epoch)
