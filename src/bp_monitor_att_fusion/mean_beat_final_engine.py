"""Full-labelled-data Mean Beats refit with a frozen, truncated BS4 schedule.

No validation partition, score-based checkpoint choice or test labels are
accepted. The original architecture, sampler, objective and optimizer remain
unchanged. A fixed stopping epoch uses the beginning of the 32-epoch learning
rate schedule; it does not compress that schedule into fewer epochs.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
import copy
import fcntl
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from . import beat_engine as original, engine
from .beat_data import PreparedBeatPartition, epoch_beat_batches, make_beat_generator, sample_beat_batch
from .sampling import make_data_generator


KIND = "att_fusion_mean_beat_full_refit"
VARIANT = "mean_beat_embeddings"
READOUT = original.READOUT
MAX_LR = 0.002
PARAMETERS = 495554
HASH = original._hash_json
SEAL = original._seal
HASH_FILE = original._hash_file
READ = original._read_sealed
WRITE = original._atomic_json


def source_hashes() -> dict[str, str]:
    names = tuple(original.source_hashes()) + (Path(__file__).name,)
    return {name: HASH_FILE(Path(__file__).with_name(name)) for name in names}


def _new_model(seed: int):
    return original._new_model(VARIANT, seed)


def _initialization(model):
    return original._model_initialization(model)


def _sampling_partition(partition: PreparedBeatPartition) -> PreparedBeatPartition:
    """Permit unlabelled test inference through the untouched BS2 sampler.

    Only its local partition tag is aliased. Identities, arrays, masks and beat
    pools are retained, and neither training augmentation nor targets are added.
    """
    if not isinstance(partition, PreparedBeatPartition):
        raise ValueError("Prepared beat inputs are required")
    if partition.name == "test":
        if "y" in partition.context.arrays:
            raise ValueError("Test inputs must not contain targets")
        return replace(partition, context=replace(partition.context, name="validation"))
    if partition.name != "train":
        raise ValueError("Final fitting accepts only train and unlabelled test inputs")
    return partition


def canonical_inference_hashes(partition: PreparedBeatPartition) -> list[str]:
    source = _sampling_partition(partition)
    if not len(source.ids):
        raise ValueError("Empty inference partition")
    return [engine.batch_sha256(sample_beat_batch(
        source, range(start, min(start + 128, len(source.ids))), training=False, view=view))
        for view in range(5) for start in range(0, len(source.ids), 128)]


def _hash_sequence(values: Sequence[str], count: int, label: str) -> None:
    if (isinstance(values, (str, bytes)) or len(values) != count
            or any(not isinstance(v, str) or len(v) != 64
                   or any(c not in "0123456789abcdef" for c in v) for v in values)):
        raise ValueError(f"Complete canonical {label} hashes are required")


def _save_mismatch(path: Path | None, value: dict) -> None:
    if path is not None:
        if path.exists():
            raise FileExistsError("Refusing to replace a retained input mismatch")
        original._atomic_torch(path, value)


def predict(model, partition: PreparedBeatPartition, target_state: Mapping, *,
            expected_hashes: Sequence[str], device: str | torch.device = "cpu",
            return_views: bool = False, diagnostic_directory: Path | None = None,
            diagnostic_prefix: str = "prediction"):
    """Exactly preserve BS4 five-view arithmetic, with a guard before each forward."""
    source = _sampling_partition(partition)
    if not len(source.ids):
        raise ValueError("Empty inference partition")
    _hash_sequence(expected_hashes, 5 * math.ceil(len(source.ids) / 128), "inference")
    center = np.asarray(target_state.get("bp_center"), dtype=np.float32)
    if (center.shape != (2,) or not np.isfinite(center).all()
            or target_state.get("bp_scale") != 12.0):
        raise ValueError("Invalid saved target transform")
    device = torch.device(device)
    if any(value.dtype != torch.float32 or value.device != device for value in model.parameters()):
        raise ValueError("Inference requires float32 parameters on the requested device")
    modes = [(module, module.training) for module in model.modules()]
    views, ordinal = [], 0
    try:
        model.eval()
        with torch.no_grad():
            for view in range(5):
                values = []
                for start in range(0, len(source.ids), 128):
                    batch = sample_beat_batch(source, range(start, min(start + 128, len(source.ids))),
                                              training=False, view=view, device=device)
                    digest = engine.batch_sha256(batch)
                    if digest != expected_hashes[ordinal]:
                        path = (None if diagnostic_directory is None else Path(diagnostic_directory)
                                / f"mismatch_{diagnostic_prefix}_{partition.name}_view{view}_row{start}.pt")
                        _save_mismatch(path, {"kind": "inference_input_mismatch", "view": view,
                            "start": start, "partition": partition.name,
                            "expected": expected_hashes[ordinal], "actual": digest,
                            "batch": {k: v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v
                                      for k, v in batch.items()}})
                        raise ValueError(f"Canonical inference input mismatch: {partition.name} view {view} row {start}")
                    ordinal += 1
                    value = model(batch)
                    if (value.shape != (len(batch["ids"]), 2) or value.dtype != torch.float32
                            or not bool(torch.isfinite(value).all())):
                        raise ValueError("Inference must return finite float32 (N, 2) predictions")
                    values.append(value.detach().cpu().numpy())
                views.append(np.concatenate(values, axis=0))
    finally:
        for module, mode in modes:
            module.training = mode
    standardized = np.stack(views, axis=0)
    prediction = standardized.mean(axis=0) * np.float32(12.0) + center
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite inverse target transform")
    return (prediction, standardized) if return_views else prediction


def _monitor(model, partition, target_state, *, expected_hashes, device, generator,
             beat_generator, output, prefix, return_views=False):
    before = original._rng_state(generator, beat_generator)
    state = engine.state_dict_sha256(model.state_dict())
    modes = [m.training for m in model.modules()]
    prediction = predict(model, partition, target_state, expected_hashes=expected_hashes,
                         device=device, return_views=return_views, diagnostic_directory=output,
                         diagnostic_prefix=prefix)
    if (state != engine.state_dict_sha256(model.state_dict())
            or modes != [m.training for m in model.modules()]
            or not original._rng_equal(before, original._rng_state(generator, beat_generator))):
        raise RuntimeError("Inference changed model state, module modes or random generators")
    return prediction


def _validate(*, train, test, targets, target_state, seed, epochs, schedule_epochs,
              backend, expected_batch_hashes, expected_inference_hashes, qa):
    if (type(seed) is not int or seed not in (0, 1, 2, 1000, 1001, 1002, 1003, 1004)
            or type(epochs) is not int or not 1 <= epochs <= 32
            or type(schedule_epochs) is not int or schedule_epochs != 32 or type(qa) is not bool):
        raise ValueError("An explicit registered seed, 1–32 stopping epochs and a 32-epoch schedule are required")
    if not isinstance(train, PreparedBeatPartition) or not isinstance(test, PreparedBeatPartition):
        raise ValueError("Prepared train and test beat inputs are required")
    if train.name != "train" or test.name != "test" or len(train.ids) < 2 or not len(test.ids):
        raise ValueError("Final fitting requires a labelled train and unlabelled test partition")
    if (len(set(train.ids)) != len(train.ids) or len(set(test.ids)) != len(test.ids)
            or set(train.ids) & set(test.ids) or set(train.subjects) & set(test.subjects)):
        raise ValueError("Train/test identities must be unique and subject-disjoint")
    if "y" in test.context.arrays:
        raise ValueError("Test inputs must not contain targets")
    if not qa and (len(train.ids), len(set(train.subjects)), len(test.ids)) != (3620, 900, 401):
        raise ValueError("Full refitting requires all 3620 labelled recordings / 900 subjects and 401 test recordings")
    if qa and (len(train.ids) > 128 or len(test.ids) > 128 or epochs > 2):
        raise ValueError("Synthetic QA is bounded to 128 rows per partition and two epochs")
    if not qa and (seed not in (1000, 1001, 1002, 1003, 1004) or epochs != 11):
        raise ValueError("The frozen full-data recipe uses seeds 1000–1004 and 11 stopping epochs")
    if (not isinstance(targets, np.ndarray) or targets.dtype != np.float64
            or targets.shape != (len(train.ids), 2) or not np.isfinite(targets).all()):
        raise ValueError("Original finite float64 training targets are required")
    center = np.asarray(target_state.get("bp_center"), dtype=np.float32)
    if (center.shape != (2,) or not np.isfinite(center).all() or target_state.get("bp_scale") != 12.0
            or not np.array_equal(center, targets.mean(axis=0).astype(np.float32))):
        raise ValueError("Target centering must use all training rows and common scale 12")
    if ("y" not in train.context.arrays
            or train.context.arrays["y"].dtype != torch.float32
            or not np.array_equal(train.context.arrays["y"].numpy(), ((targets - center) / 12).astype(np.float32))):
        raise ValueError("Prepared targets disagree with full-training target transformation")
    device = torch.device(backend.get("device", "invalid"))
    actual = {"device_type": device.type, "precision": "float32", "mixed_precision": False,
              "cuda_available": torch.cuda.is_available(), "cpu_threads": torch.get_num_threads(),
              "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
              "cudnn_benchmark": torch.backends.cudnn.benchmark,
              "cudnn_deterministic": torch.backends.cudnn.deterministic,
              "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
              "cudnn_tf32": torch.backends.cudnn.allow_tf32,
              "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
              "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
              "cudnn_version": torch.backends.cudnn.version()}
    if (device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available())
            or any(backend.get(key) != value for key, value in actual.items())
            or not actual["deterministic_algorithms"] or actual["cpu_threads"] != 4
            or not actual["cudnn_deterministic"] or actual["cudnn_benchmark"]
            or actual["matmul_tf32"] or actual["cudnn_tf32"]
            or actual["cublas_workspace_config"] != ":4096:8"
            or torch.get_default_dtype() != torch.float32):
        raise ValueError("Actual backend differs from the recorded deterministic float32 settings")
    if not qa and device.type != "cuda":
        raise ValueError("The full-data refit requires the registered CUDA backend")
    steps_per_epoch = math.ceil(len(train.ids) / 64)
    _hash_sequence(expected_batch_hashes, epochs * steps_per_epoch, "training")
    if set(expected_inference_hashes) != {"train", "test"}:
        raise ValueError("Both train and test canonical inference hashes are required")
    for name, partition in (("train", train), ("test", test)):
        _hash_sequence(expected_inference_hashes[name], 5 * math.ceil(len(partition.ids) / 128), name)
    return steps_per_epoch, device


def _publish_history(output, state):
    WRITE(output / "history.json", state["history"])


def verify_run(output: str | Path, *, identity: Mapping | None = None) -> dict:
    output = Path(output)
    if output.is_symlink() or any(p.is_symlink() for p in output.rglob("*")):
        raise ValueError("Final fit artifacts may not contain symlinks")
    value = READ(output / "manifest.json")
    if (value.get("kind") != KIND or value.get("status") != "complete"
            or value.get("variant") != VARIANT or value.get("selection") != "fixed_epoch_no_validation"):
        raise ValueError("Not a completed fixed-epoch Mean Beats refit")
    if identity is not None and value["external_identity_sha256"] != HASH(identity):
        raise ValueError("Completed fit external provenance mismatch")
    if value["source_hashes"] != source_hashes():
        raise ValueError("Refit computational sources changed")
    files = {str(p.relative_to(output)): HASH_FILE(p) for p in output.rglob("*")
             if p.is_file() and p.name not in ("manifest.json", ".fit.lock")}
    if files != value["files"]:
        raise ValueError("Completed fit artifact inventory or checksum mismatch")
    return value


def load_checkpoint(path: str | Path, *, device: str = "cpu"):
    path = Path(path)
    if path.name != "final.pt":
        raise ValueError("Only the completed final checkpoint is available")
    manifest = verify_run(path.parent)
    value = torch.load(path, map_location="cpu", weights_only=False)
    if (value.get("kind") != KIND + "_weights" or value.get("variant") != VARIANT
            or value.get("readout") != READOUT or value.get("source_hashes") != source_hashes()
            or value.get("identity_sha256") != manifest["identity_sha256"]
            or value.get("epoch") != manifest["epochs"]
            or value.get("selection") != "fixed_epoch_no_validation"
            or value.get("target_state") != manifest["target_state"]
            or engine.state_dict_sha256(value["state_dict"]) != manifest["final_state_sha256"]):
        raise ValueError("Final checkpoint identity, configuration or state mismatch")
    private, beats = make_data_generator(value["seed"]), make_beat_generator(value["seed"])
    previous = original._rng_state(private, beats)
    try:
        engine.seed_everything(value["seed"])
        model = _new_model(value["seed"])
    finally:
        original._restore_rng(previous, private, beats)
    model.load_state_dict(value["state_dict"], strict=True)
    return model.to(device).eval()


def _fit(output: Path, *, train, test, targets, target_state, seed, epochs, schedule_epochs,
         backend, identity, expected_batch_hashes, expected_inference_hashes, resume, qa,
         qa_stop_after_epoch):
    per_epoch, device = _validate(train=train, test=test, targets=targets, target_state=target_state,
        seed=seed, epochs=epochs, schedule_epochs=schedule_epochs, backend=backend,
        expected_batch_hashes=expected_batch_hashes, expected_inference_hashes=expected_inference_hashes, qa=qa)
    partitions = {name: {"ids": list(p.ids), "subjects": list(p.subjects),
                        "inputs_sha256": original.partition_sha256(p)}
                  for name, p in (("train", train), ("test", test))}
    partitions["train"]["targets_sha256"] = engine.tensor_sha256(torch.from_numpy(targets))
    requested = SEAL({"schema_version": 1, "kind": KIND, "variant": VARIANT, "readout": READOUT,
        "external_identity": copy.deepcopy(identity), "external_identity_sha256": HASH(identity),
        "source_hashes": source_hashes(), "seed": seed, "epochs": epochs,
        "schedule_epochs": schedule_epochs, "scheduled_steps": per_epoch * schedule_epochs,
        "stopping_steps": per_epoch * epochs, "steps_per_epoch": per_epoch,
        "max_lr": MAX_LR, "batch_size": 64, "backend": dict(backend), "qa_synthetic": qa,
        "target_state": dict(target_state), "partitions": partitions,
        "selection": "fixed_epoch_no_validation", "validation_labels_used": False,
        "canonical_batch_hashes_sha256": HASH(list(expected_batch_hashes)),
        "canonical_inference_hashes_sha256": HASH(expected_inference_hashes),
        "optimizer": {"name": "AdamW", "weight_decay": 0.05, "betas": [0.9, 0.999],
                      "eps": 1e-8, "amsgrad": False, "gradient_clip_norm": 1.0},
        "scheduler": {"name": "OneCycleLR", "max_lr": MAX_LR, "total_steps": per_epoch * schedule_epochs,
                      "pct_start": 0.15, "anneal_strategy": "cos", "cycle_momentum": True,
                      "base_momentum": 0.85, "max_momentum": 0.95, "div_factor": 25.0,
                      "final_div_factor": 10000.0, "three_phase": False}})
    if (output / "manifest.json").exists():
        if not resume:
            raise FileExistsError("Refusing to overwrite a completed full-data fit")
        result = verify_run(output, identity=identity)
        if result["identity_sha256"] != requested["sha256"]:
            raise ValueError("Completed fit requested configuration mismatch")
        return result
    if any(output.glob("mismatch_*.pt")):
        raise ValueError("A retained input mismatch requires investigation; automatic resume is forbidden")
    if (output / "started.json").exists():
        if not resume:
            raise FileExistsError("Interrupted fitting requires explicit resume")
        if READ(output / "started.json") != requested:
            raise ValueError("Interrupted fit provenance or configuration mismatch")
    else:
        if any(p.name != ".fit.lock" for p in output.iterdir()):
            raise ValueError("Unrecognized nonempty fit output")
        WRITE(output / "started.json", requested)
    original._recover_transaction(output)
    engine.seed_everything(seed)
    model = _new_model(seed).to(device)
    initialization = _initialization(model)
    if not qa and sum(p.numel() for p in model.parameters()) != PARAMETERS:
        raise ValueError("Unexpected Mean Beats architecture parameter count")
    optimizer, scheduler = original.build_optimizer(model, max_lr=MAX_LR, total_steps=per_epoch * schedule_epochs)
    generator, beat_generator = make_data_generator(seed), make_beat_generator(seed)
    if (output / "latest.pt").exists():
        state = torch.load(output / "latest.pt", map_location="cpu", weights_only=False)
        if (state.get("kind") != KIND + "_recovery" or state["identity_sha256"] != requested["sha256"]
                or state["history"]["initialization"] != initialization):
            raise ValueError("Recovery checkpoint identity mismatch")
        model.load_state_dict(state["model_state"], strict=True)
        optimizer.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["scheduler_state"])
        original._restore_rng(state["rng_state"], generator, beat_generator)
        _publish_history(output, state)
    else:
        state = {"schema_version": 1, "kind": KIND + "_recovery", "identity_sha256": requested["sha256"],
            "completed_epochs": 0, "model_state": original._cpu_state(model),
            "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
            "rng_state": original._rng_state(generator, beat_generator),
            "history": {"schema_version": 1, "kind": KIND, "seed": seed, "variant": VARIANT,
                        "max_lr": MAX_LR, "schedule_epochs": schedule_epochs, "stopping_epoch": epochs,
                        "qa_synthetic": qa, "selection": "fixed_epoch_no_validation",
                        "initialization": initialization, "initial_state_sha256": engine.state_dict_sha256(model.state_dict()),
                        "epochs": [], "steps": [], "sampled_data_sha256": []}}
        original._commit(output, state)
    attempts_path = output / "attempts.json"
    attempts = json.loads(attempts_path.read_text()) if attempts_path.exists() else []
    resumed_from = state["completed_epochs"]
    attempt = {"attempt": len(attempts) + 1, "start_epoch": resumed_from + 1, "status": "running",
               "started_unix": time.time(), "elapsed_seconds": None}
    attempts.append(attempt)
    WRITE(attempts_path, attempts)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    engine._synchronize(device)
    started = time.perf_counter()
    try:
        for epoch in range(resumed_from + 1, epochs + 1):
            model.train()
            epoch_start = time.perf_counter()
            seen, loss_sum = 0, 0.0
            for batch in epoch_beat_batches(train, context_generator=generator, beat_generator=beat_generator,
                                            batch_size=64, device=device):
                step = len(state["history"]["steps"]) + 1
                digest = engine.batch_sha256(batch)
                if digest != expected_batch_hashes[step - 1]:
                    _save_mismatch(output / f"mismatch_attempt{attempt['attempt']}_step{step}.pt",
                        {"kind": "training_input_mismatch", "step": step, "epoch": epoch,
                         "expected": expected_batch_hashes[step - 1], "actual": digest,
                         "batch": {k: v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v
                                   for k, v in batch.items()},
                         "rng_state": original._rng_state(generator, beat_generator)})
                    raise ValueError(f"Canonical sampled training input mismatch at step {step}; diagnostic retained")
                if any(not bool(torch.isfinite(v).all()) for v in batch.values()
                       if isinstance(v, torch.Tensor) and v.is_floating_point()):
                    raise ValueError("Nonfinite sampled training input")
                lr, beta1 = float(optimizer.param_groups[0]["lr"]), float(optimizer.param_groups[0]["betas"][0])
                prediction = model(batch)
                loss = engine.weighted_loss(prediction, batch["y"])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradients = [p.grad for p in model.parameters() if p.grad is not None]
                if not gradients or any(not bool(torch.isfinite(v).all()) for v in gradients):
                    raise ValueError("Absent or nonfinite gradients")
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                if any(not bool(torch.isfinite(v).all()) for v in model.state_dict().values() if v.is_floating_point()):
                    raise ValueError("Nonfinite state after update")
                rows, scalar = len(batch["ids"]), float(loss.detach().cpu())
                seen += rows
                loss_sum += rows * scalar
                state["history"]["steps"].append({"step": step, "epoch": epoch, "rows": rows,
                    "weighted_loss_standardized": scalar, "augmented_training_weighted_mae_mmhg": scalar * 12,
                    "learning_rate_used": lr, "learning_rate_next": float(scheduler.get_last_lr()[0]),
                    "beta1_used": beta1, "gradient_norm_before_clip": float(norm.detach().cpu()),
                    "sampled_data_sha256": digest, "all_gradients_finite": True})
                state["history"]["sampled_data_sha256"].append(digest)
            engine._synchronize(device)
            train_seconds = time.perf_counter() - epoch_start
            if seen != len(train.ids):
                raise ValueError("Epoch did not visit every training row")
            monitor_start = time.perf_counter()
            train_predictions = _monitor(model, train, target_state, expected_hashes=expected_inference_hashes["train"],
                device=device, generator=generator, beat_generator=beat_generator,
                output=output, prefix=f"epoch{epoch}")
            score = original.metrics(train_predictions, targets)
            engine._synchronize(device)
            state["history"]["epochs"].append({"epoch": epoch, "rows_seen": seen,
                "optimizer_steps": per_epoch, "complete_epoch": True,
                "augmented_training_weighted_mae_mmhg": loss_sum / seen * 12,
                "train": score, "validation": None, "test_metrics": None,
                "training_seconds": train_seconds, "monitoring_seconds": time.perf_counter() - monitor_start,
                "learning_rate_next": float(scheduler.get_last_lr()[0]),
                "monitoring_preserved_model_and_rng": True,
                "model_state_sha256": engine.state_dict_sha256(model.state_dict())})
            state["completed_epochs"] = epoch
            state["model_state"] = original._cpu_state(model)
            state["optimizer_state"] = optimizer.state_dict()
            state["scheduler_state"] = scheduler.state_dict()
            state["rng_state"] = original._rng_state(generator, beat_generator)
            original._commit(output, state)
            _publish_history(output, state)
            print(f"{VARIANT} full-refit seed={seed} epoch={epoch}/{epochs} (schedule {schedule_epochs}): train={score['weighted_mae']:.6f}", flush=True)
            if qa_stop_after_epoch == epoch:
                raise original.QAEpochStop(f"Intentional QA stop after committed epoch {epoch}")
        if (state["history"]["sampled_data_sha256"] != list(expected_batch_hashes)
                or len(state["history"]["steps"]) != per_epoch * epochs
                or scheduler.last_epoch != per_epoch * epochs):
            raise ValueError("Completed update or canonical input budget differs")
        predictions = {}
        for name, partition in (("train", train), ("test", test)):
            predictions[name], predictions[name + "_views"] = _monitor(model, partition, target_state,
                expected_hashes=expected_inference_hashes[name], device=device, generator=generator,
                beat_generator=beat_generator, output=output, prefix="final", return_views=True)
        checkpoint = {"schema_version": 1, "kind": KIND + "_weights", "variant": VARIANT,
            "readout": READOUT, "seed": seed, "epoch": epochs, "schedule_epochs": schedule_epochs,
            "selection": "fixed_epoch_no_validation", "identity_sha256": requested["sha256"],
            "source_hashes": requested["source_hashes"], "target_state": dict(target_state),
            "state_dict": state["model_state"], "qa_synthetic": qa}
        original._atomic_torch(output / "final.pt", checkpoint)
        temporary = output / ".predictions.npz.tmp"
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **predictions)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output / "predictions.npz")
        original._sync_directory(output)
        if source_hashes() != requested["source_hashes"]:
            raise ValueError("Computational sources changed during fitting")
        if any(original.partition_sha256(p) != partitions[name]["inputs_sha256"]
               for name, p in (("train", train), ("test", test))):
            raise ValueError("Prepared inputs changed during fitting")
        attempt["status"] = "complete"
    except BaseException as error:
        attempt["status"] = "interrupted"
        attempt["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        engine._synchronize(device)
        attempt["elapsed_seconds"] = time.perf_counter() - started
        attempt["last_committed_epoch"] = READ(output / "latest.json")["epoch"]
        attempt["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        WRITE(attempts_path, attempts)
    result = SEAL({"schema_version": 1, "kind": KIND, "variant": VARIANT, "readout": READOUT,
        "status": "complete", "identity_sha256": requested["sha256"],
        "external_identity": copy.deepcopy(identity), "external_identity_sha256": HASH(identity),
        "source_hashes": source_hashes(), "partitions": partitions, "target_state": dict(target_state),
        "seed": seed, "epochs": epochs, "schedule_epochs": schedule_epochs, "max_lr": MAX_LR,
        "completed_steps": per_epoch * epochs, "scheduled_steps": per_epoch * schedule_epochs,
        "backend": dict(backend), "qa_synthetic": qa, "selection": "fixed_epoch_no_validation",
        "validation_labels_used": False, "test_labels_used": False,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "initial_state_sha256": state["history"]["initial_state_sha256"],
        "final_state_sha256": engine.state_dict_sha256(state["model_state"]),
        "initialization": initialization, "final_training_metrics": original.metrics(predictions["train"], targets),
        "canonical_sampled_inputs_exact": True, "canonical_inference_inputs_exact": True,
        "monitoring_preserved_model_and_rng": True, "resumed_from_epoch": resumed_from,
        "resources": {"attempt_count": len(attempts),
            "committed_training_seconds": sum(v["training_seconds"] for v in state["history"]["epochs"]),
            "committed_monitoring_seconds": sum(v["monitoring_seconds"] for v in state["history"]["epochs"]),
            "recorded_attempt_seconds": sum(v["elapsed_seconds"] or 0 for v in attempts),
            "attempts_with_unknown_elapsed": sum(v["elapsed_seconds"] is None for v in attempts),
            "peak_cuda_allocated_bytes": max((v.get("peak_cuda_allocated_bytes") or 0 for v in attempts), default=0)},
        "files": {str(p.relative_to(output)): HASH_FILE(p) for p in output.rglob("*")
                  if p.is_file() and p.name not in ("manifest.json", ".fit.lock")}})
    WRITE(output / "manifest.json", result)
    return result


def fit_run(output: str | Path, *, train: PreparedBeatPartition, test: PreparedBeatPartition,
            targets: np.ndarray, target_state: Mapping[str, Any], seed: int, epochs: int,
            schedule_epochs: int = 32, backend: Mapping[str, Any], identity: Mapping[str, Any],
            expected_batch_hashes: Sequence[str], expected_inference_hashes: Mapping[str, Sequence[str]],
            resume: bool = False, qa: bool = False, qa_stop_after_epoch: int | None = None) -> dict:
    """Fit a frozen duration; resume only an explicit verified epoch transaction.

    The retained recovery checkpoint is replaced each epoch. No best checkpoint
    is created, no test label is accepted, and only the final checkpoint is used
    for prediction. A recorded canonical-input mismatch blocks continuation.
    """
    if type(resume) is not bool:
        raise ValueError("resume must be explicit boolean")
    if qa_stop_after_epoch is not None and (not qa or type(qa_stop_after_epoch) is not int or qa_stop_after_epoch != 1):
        raise ValueError("Intentional interruption is restricted to synthetic QA epoch 1")
    output = Path(output)
    if output.is_symlink() or (output.exists() and any(p.is_symlink() for p in output.rglob("*"))):
        raise ValueError("Fit outputs may not contain symlinks")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".fit.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another process owns this fit output") from error
        return _fit(output, train=train, test=test, targets=targets, target_state=target_state,
            seed=seed, epochs=epochs, schedule_epochs=schedule_epochs, backend=backend,
            identity=identity, expected_batch_hashes=expected_batch_hashes,
            expected_inference_hashes=expected_inference_hashes, resume=resume, qa=qa,
            qa_stop_after_epoch=qa_stop_after_epoch)
