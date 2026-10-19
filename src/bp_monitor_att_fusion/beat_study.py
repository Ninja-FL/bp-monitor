"""BS4 orchestration around the immutable, accepted BS3 training engine.

This module adds no model, sampling, optimization or checkpoint-selection math.
An input or training failure is recorded and stops the study. Resumption needs
an explicit review referencing that incident's checksum; it never retries itself.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from . import beat_engine, beat_model_runs as runs, beat_preparation
from .runtime import ROOT, atomic_json, hash_file, hash_json, output_lock, read_json

VARIANTS = beat_engine.VARIANTS
SEEDS = (0, 1, 2)
EPOCHS = 32
STEPS_PER_FIT = 1472
SETTINGS = {"variants": list(VARIANTS), "seeds": list(SEEDS), "epochs": EPOCHS,
    "max_lr": .002, "batch_size": 64, "fits": 12, "updates_per_fit": STEPS_PER_FIT,
    "total_optimizer_updates": 17664, "primary_checkpoint": "final",
    "secondary_checkpoint": "best_validation", "prediction_views": 5,
    "training_subjects": 720, "training_recordings": 2896,
    "validation_subjects": 180, "validation_recordings": 724,
    "test_predictions": False, "hyperparameter_search": False,
    "postprocessing": False, "final_refit": False}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sources():
    paths = [Path(__file__), ROOT / "scripts/run_track1_att_fusion_beat_study.py"]
    return {str(path.relative_to(ROOT)): hash_file(path) for path in paths}


def seal(value):
    result = dict(value)
    if "sha256" in result:
        raise ValueError("Cannot reseal an already sealed value")
    return {**result, "sha256": hash_json(result)}


def read_sealed(path):
    value = read_json(path)
    expected = dict(value)
    digest = expected.pop("sha256", None)
    if digest != hash_json(expected):
        raise ValueError(f"Sealed study record checksum differs: {path}")
    return value


def inventory(directory):
    directory = Path(directory)
    if directory.is_symlink() or any(path.is_symlink() for path in directory.rglob("*")):
        raise ValueError("Study artifacts may not contain symlinks")
    return {str(path.relative_to(directory)): hash_file(path)
            for path in sorted(directory.rglob("*")) if path.is_file()
            and path.name != ".fit.lock"}


def _numerics():
    return {"torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "default_dtype": str(torch.get_default_dtype()),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "environment": {key: os.environ.get(key) for key in
                        ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                         "CUBLAS_WORKSPACE_CONFIG")}}


@contextmanager
def observe_preparation(prepared, destination):
    """Observe the same replay call; save its actual arrays on rejection.

    Originals run exactly once and their values/errors pass through unchanged.
    No tolerance, fallback, second preparation or frozen-source edit is used.
    """
    prepared, destination = Path(prepared), Path(destination)
    original_verification = beat_preparation._verification
    original_normalization = beat_preparation._normalization_record
    expected_verification = read_json(prepared / "verification.json")
    expected_normalization = read_json(prepared / "normalization.json")

    def capture(name, partitions, expected, actual=None, error=None):
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / (name + "_actual_partitions.pt")
        with path.open("xb") as handle:
            torch.save(partitions, handle)
        atomic_json(destination / (name + "_rejection.json"), seal({
            "status": "rejected", "created_utc": utc_now(), "operation": name,
            "expected": expected, "actual": actual, "error": error,
            "actual_arrays": path.name, "actual_arrays_sha256": hash_file(path),
            "same_call_partitions": True, "numerical_runtime": _numerics(),
            "training_started": False}))

    def verification(partitions):
        try:
            actual = original_verification(partitions)
        except BaseException as error:
            capture("verification", partitions, expected_verification,
                    error=f"{type(error).__name__}: {error}")
            raise
        if actual != expected_verification:
            capture("verification", partitions, expected_verification, actual)
        return actual

    def normalization(partitions):
        actual = original_normalization(partitions)
        if actual != expected_normalization:
            capture("normalization", partitions, expected_normalization, actual)
        return actual

    beat_preparation._verification = verification
    beat_preparation._normalization_record = normalization
    try:
        yield
    finally:
        beat_preparation._verification = original_verification
        beat_preparation._normalization_record = original_normalization


def load_context_observed(prepared, diagnostic_output, **options):
    with observe_preparation(prepared, diagnostic_output):
        return runs.load_context(prepared, **options)


def _safe_output(output, prepared, config, acceptance, preservation, options):
    protected = [prepared, config, acceptance, preservation,
        *[ROOT / name for name in ("src", "scripts", "configs", "docs", "dev_plans",
                                  "reproducibility", "tests")]]
    locations = read_json(Path(prepared) / "locations.json")
    protected.extend(locations.values())
    protected.extend(value for name, value in options.items() if name in
                     ("beat_cache", "data_root", "parent_cache", "split_path") and value is not None)
    runs.beat_runtime.separate_output(output, protected)
    for parent in output.parents:
        if (parent / "manifest.json").is_file():
            raise ValueError("Study cannot be nested in an existing artifact")
    inventory(output)


def _latest_incident(output):
    paths = sorted((Path(output) / "incidents").glob("incident_*.json"))
    if not paths:
        raise ValueError("Resume requires a retained incident and explicit review")
    path = paths[-1]
    return path, read_sealed(path)


def validate_review(output, review):
    if review is None:
        raise ValueError("Resume requires --review referencing the retained incident checksum")
    path, incident = _latest_incident(output)
    record = read_json(review)
    if (record.get("action") != "resume_bs4" or record.get("incident_sha256") != hash_file(path)
            or Path(record.get("study_path", "")).resolve() != Path(output).resolve()
            or not isinstance(record.get("reason"), str) or not record["reason"].strip()
            or record.get("reviewed") is not True):
        raise ValueError("Resume review does not match the latest retained incident")
    for relative, digest in incident["files"].items():
        candidate = (Path(output) / relative).resolve()
        if not candidate.is_relative_to(Path(output).resolve()) or hash_file(candidate) != digest:
            raise ValueError("An incident-bound artifact changed before reviewed resumption")
    return {"path": str(Path(review).resolve()), "sha256": hash_file(review),
            "incident_path": str(path.resolve()), "incident_sha256": hash_file(path)}


def _failure_progress(error):
    """Retain counters from the actual failed engine call without replaying it."""
    current = error.__traceback__
    while current is not None:
        frame = current.tb_frame
        if (Path(frame.f_code.co_filename).resolve() == Path(beat_engine.__file__).resolve()
                and frame.f_code.co_name == "_fit_impl"):
            local = frame.f_locals
            state, scheduler = local.get("state"), local.get("scheduler")
            if isinstance(state, dict):
                steps = state.get("history", {}).get("steps", [])
                last_epoch = getattr(scheduler, "last_epoch", None)
                return {"same_call_traceback": True,
                    "epoch": local.get("epoch"), "step": local.get("step"),
                    "history_registered_steps": len(steps),
                    "scheduler_last_epoch": last_epoch,
                    "completed_epochs_in_memory": state.get("completed_epochs"),
                    "completed_epochs_at_attempt_start": local.get("completed_at_start"),
                    "interpretation": "Scheduler and history counters observed in the failed call; durable latest.json determines the recovery boundary. A failure inside optimizer.step may leave an additional partially executed update unquantified."}
        current = current.tb_next
    return None


def record_incident(output, reason, *, attempt=None, stage="uncaught_interruption", error=None,
                    failure_progress=None):
    output = Path(output).resolve()
    if (output / "study_manifest.json").exists():
        raise ValueError("Completed studies cannot be marked for resumption")
    if not reason or not reason.strip():
        raise ValueError("Incident needs a concrete reason")
    attempts = sorted((output / "attempts").glob("attempt_*_started.json"))
    if not attempts:
        raise ValueError("No started study attempt to retain")
    attempt = attempt or int(attempts[-1].stem.split("_")[1])
    path = output / "incidents" / f"incident_{len(list((output / 'incidents').glob('incident_*.json'))) + 1:04d}.json"
    path.parent.mkdir(exist_ok=True)
    files = inventory(output)
    committed = {}
    for latest in sorted((output / "fits").glob("*/seed*/latest.json")):
        receipt = beat_engine._read_sealed(latest)
        checkpoint = latest.parent / "latest.pt"
        if hash_file(checkpoint) != receipt["file_sha256"]:
            committed[str(latest.parent.relative_to(output))] = {"recovery_checksum": "invalid"}
        else:
            committed[str(latest.parent.relative_to(output))] = {"completed_epochs": receipt["epoch"],
                "committed_updates": receipt["epoch"] * 46}
    value = seal({"kind": "att_fusion_bs4_incident", "created_utc": utc_now(),
        "attempt": attempt, "stage": stage, "reason": reason, "error": error,
        "sources": sources(), "files": files, "committed_fits": committed,
        "same_call_training_progress": failure_progress,
        "uncommitted_updates": "Inspect same-call counters when available; native termination and partially executed optimizer operations may remain unknown. Interrupted partial epochs replay from their last committed boundary.",
        "automatic_retry": False})
    atomic_json(path, value)
    return path


def _study_identity(context, acceptance, preservation):
    return {"kind": "att_fusion_bs4_study", "schema_version": 1,
        "context": context["identity"], "settings": SETTINGS, "sources": sources(),
        "bs3_acceptance_sha256": hash_file(acceptance),
        "preservation_before_sha256": hash_file(preservation)}


def _inputs(context):
    values = {}
    for name in ("train", "validation"):
        part = context["partitions"][name]
        values[name + "_targets"] = context["targets_by_partition"][name]
        values[name + "_ids"] = np.asarray(part.ids, dtype=str)
        values[name + "_subjects"] = np.asarray(part.subjects, dtype=str)
        values[name + "_beat_counts"] = np.asarray([len(value) for value in part.waveforms], dtype=np.int64)
    return values


def _save_inputs(output, context):
    desired = _inputs(context)
    path = output / "inputs.npz"
    record_path = output / "inputs_manifest.json"
    if record_path.exists():
        record = read_sealed(record_path)
        if hash_file(path) != record["sha256_inputs"]:
            raise ValueError("Study input archive checksum differs")
        with np.load(path, allow_pickle=False) as saved:
            if set(saved.files) != set(desired) or any(not np.array_equal(saved[key], value)
                                                       for key, value in desired.items()):
                raise ValueError("Study target, recording or beat coverage inputs differ")
        if hash_file(output / "coverage.json") != record["sha256_coverage"]:
            raise ValueError("Study coverage checksum differs")
        return record
    if path.exists() or (output / "coverage.json").exists():
        raise ValueError("Unreceipted study inputs require separate investigation")
    with path.open("xb") as handle:
        np.savez_compressed(handle, **desired)
    coverage = {}
    for name in ("train", "validation"):
        count = desired[name + "_beat_counts"]
        part = context["partitions"][name]
        coverage[name] = {"rows": len(count), "subjects": len(set(part.subjects)),
            "full": int((count >= 32).sum()), "partial": int(((count > 0) & (count < 32)).sum()),
            "unavailable": int((count == 0).sum()), "all_rows_retained": True,
            "reference_modes": {str(mode): sum(str(meta.get("reference_mode")) == str(mode)
                                               for meta in part.metadata)
                                for mode in sorted({meta.get("reference_mode") for meta in part.metadata}, key=str)}}
    atomic_json(output / "coverage.json", coverage)
    record = seal({"kind": "att_fusion_bs4_saved_inputs", "sha256_inputs": hash_file(path),
        "sha256_coverage": hash_file(output / "coverage.json"),
        "targets": "Original float64 mmHg targets in frozen recording order",
        "context_identity_sha256": hash_json(context["identity"])})
    atomic_json(record_path, record)
    return record


def _canonical(output, context, seed, study_identity):
    path = output / "canonical" / f"seed{seed}.json"
    identity = {"seed": seed, "epochs": EPOCHS, "study_identity_sha256": hash_json(study_identity),
                "training_ids_sha256": hash_json(list(context["partitions"]["train"].ids))}
    if path.exists():
        record = read_sealed(path)
        if any(record.get(key) != value for key, value in identity.items()):
            raise ValueError("Canonical sampled inputs belong to a different study")
    else:
        print(f"Generating canonical input stream: seed={seed}, epochs={EPOCHS}", flush=True)
        hashes = beat_engine.canonical_batch_hashes(context["partitions"]["train"], seed=seed, epochs=EPOCHS)
        record = seal({**identity, "batch_hashes": hashes, "batch_hashes_sha256": hash_json(hashes)})
        path.parent.mkdir(exist_ok=True)
        atomic_json(path, record)
    hashes = record["batch_hashes"]
    if (len(hashes) != STEPS_PER_FIT or hash_json(hashes) != record["batch_hashes_sha256"]
            or any(not isinstance(digest, str) or len(digest) != 64 for digest in hashes)):
        raise ValueError("Canonical stream does not contain the frozen 1472 sampled batches")
    return hashes


def run_study(output, *, preservation_before, prepared=runs.DEFAULT_PREPARED,
              config_path=runs.DEFAULT_CONFIG, acceptance=runs.DEFAULT_ACCEPTANCE,
              device="cuda:0", resume=False, review=None, **locations):
    output, prepared = Path(output).resolve(), Path(prepared).resolve()
    config_path, acceptance = Path(config_path).resolve(), Path(acceptance).resolve()
    preservation_before = Path(preservation_before).resolve()
    _safe_output(output, prepared, config_path, acceptance, preservation_before, locations)
    if (output / "study_manifest.json").exists():
        raise FileExistsError("Refusing to overwrite or resume a completed BS4 study")
    if resume:
        review_record = validate_review(output, review)
    else:
        if review is not None:
            raise ValueError("A review is meaningful only with --resume")
        runs.fresh(output)
        review_record = None
    with output_lock(output):
        if not resume:
            runs.fresh(output)
        output.mkdir(parents=True, exist_ok=True)
        attempt_dir = output / "attempts"
        attempt_dir.mkdir(exist_ok=True)
        attempt = len(list(attempt_dir.glob("attempt_*_started.json"))) + 1
        started = {"attempt": attempt, "created_utc": utc_now(), "resume": resume,
            "review": review_record, "sources": sources(), "settings": SETTINGS,
            "prepared": str(prepared), "configuration_sha256": hash_file(config_path),
            "bs3_acceptance_sha256": hash_file(acceptance),
            "preservation_before_sha256": hash_file(preservation_before),
            "requested_device": device, "numerical_runtime_before_loading": _numerics()}
        atomic_json(attempt_dir / f"attempt_{attempt:04d}_started.json", seal(started))
        stage, started_clock = "input_replay", time.perf_counter()
        try:
            context = load_context_observed(prepared, output / "diagnostics" / f"attempt_{attempt:04d}",
                                            config_path=config_path, device=device, **locations)
            runs.guard_output(output, context, acceptance, preservation_before)
            stage = "bs3_acceptance"
            runs.check_development_acceptance(acceptance, context)
            if context["backend"].get("device_type") != "cuda":
                raise ValueError("BS4 development execution requires the accepted CUDA backend")
            identity = _study_identity(context, acceptance, preservation_before)
            study_path = output / "study.json"
            if study_path.exists():
                study = read_sealed(study_path)
                if study["identity"] != identity:
                    raise ValueError("BS4 study provenance or frozen settings differ")
            else:
                study = seal({"identity": identity, "created_utc": utc_now(),
                    "prepared": str(prepared), "config_path": str(config_path),
                    "acceptance_path": str(acceptance), "preservation_before": str(preservation_before)})
                atomic_json(study_path, study)
            stage = "input_archive"
            _save_inputs(output, context)
            completed = []
            for seed in SEEDS:
                stage = f"canonical_seed{seed}"
                canonical = _canonical(output, context, seed, identity)
                for variant in VARIANTS:
                    stage = f"fit_{variant}_seed{seed}"
                    if sources() != identity["sources"]:
                        raise ValueError("BS4 runner sources changed after the study started")
                    fit_identity = runs._fit_identity(context, variant, seed, "development",
                        context["partitions"]["train"], context["partitions"]["validation"], canonical)
                    fit_identity["study_identity_sha256"] = hash_json(identity)
                    relative = f"fits/{variant}/seed{seed}"
                    fit_path = output / relative
                    print(f"BS4 fit {variant}, seed={seed}, epochs=32", flush=True)
                    manifest = beat_engine.fit_run(fit_path, train=context["partitions"]["train"],
                        validation=context["partitions"]["validation"], targets=context["targets_by_partition"],
                        target_state=context["preprocessing"], variant=variant, seed=seed, max_lr=.002,
                        backend=context["backend"], identity=fit_identity, expected_batch_hashes=canonical,
                        resume=resume, qa=False, epochs=EPOCHS)
                    completed.append({"variant": variant, "seed": seed, "path": relative,
                        "manifest_sha256": hash_file(fit_path / "manifest.json"),
                        "completed_steps": manifest["completed_steps"], "best_epoch": manifest["best_epoch"],
                        "resources": manifest["resources"]})
            if sources() != identity["sources"]:
                raise ValueError("BS4 runner sources changed during execution")
            atomic_json(attempt_dir / f"attempt_{attempt:04d}_finished.json", seal({"status": "complete",
                "created_utc": utc_now(), "elapsed_seconds": time.perf_counter() - started_clock,
                "fits": len(completed), "source_identity": identity["sources"]}))
            result = seal({"kind": "att_fusion_bs4_fit_stage", "status": "complete", "milestone": "BS4",
                "created_utc": utc_now(), "study_sha256": hash_file(study_path), "identity": identity,
                "fits": completed, "fit_count": len(completed), "optimizer_updates": sum(
                    fit["completed_steps"] for fit in completed), "reports_complete": False,
                "test_predictions": False, "files": inventory(output)})
            if result["fit_count"] != 12 or result["optimizer_updates"] != 17664:
                raise ValueError("Completed study differs from the frozen fit budget")
            atomic_json(output / "study_manifest.json", result)
            return result
        except BaseException as error:
            detail = f"{type(error).__name__}: {error}"
            progress = _failure_progress(error)
            atomic_json(attempt_dir / f"attempt_{attempt:04d}_failed.json", seal({"status": "failed",
                "created_utc": utc_now(), "stage": stage, "error": detail,
                "same_call_training_progress": progress,
                "traceback": traceback.format_exc(), "automatic_retry": False}))
            incident = record_incident(output, "Execution stopped; review the retained evidence before any resumption.",
                                       attempt=attempt, stage=stage, error=detail, failure_progress=progress)
            print(f"BS4 stopped; retained incident: {incident}", flush=True)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("study", "record-incident"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prepared", type=Path, default=runs.DEFAULT_PREPARED)
    parser.add_argument("--config", type=Path, default=runs.DEFAULT_CONFIG)
    parser.add_argument("--acceptance", type=Path, default=runs.DEFAULT_ACCEPTANCE)
    parser.add_argument("--preservation-before", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--review", type=Path)
    parser.add_argument("--reason")
    for flag in ("beat-cache", "data-root", "parent-cache", "split-path"):
        parser.add_argument("--" + flag, type=Path)
    args = parser.parse_args(argv)
    if args.command == "record-incident":
        if not args.reason:
            parser.error("record-incident requires --reason")
        with output_lock(args.output):
            print(record_incident(args.output, args.reason))
        return
    if args.preservation_before is None:
        parser.error("study requires --preservation-before")
    result = run_study(args.output, preservation_before=args.preservation_before,
        prepared=args.prepared, config_path=args.config, acceptance=args.acceptance,
        device=args.device, resume=args.resume, review=args.review,
        beat_cache=args.beat_cache, data_root=args.data_root,
        parent_cache=args.parent_cache, split_path=args.split_path)
    print(f"BS4 fit stage complete: {result['fit_count']} fits, {result['optimizer_updates']} updates", flush=True)
