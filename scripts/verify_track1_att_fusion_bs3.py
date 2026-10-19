#!/usr/bin/env python3
"""Bounded, training-only BS3 acceptance; never launch development fits.

CPU: two four-update executions for each arm (32 updates total).
CUDA: uninterrupted, epoch-boundary recovery and monitoring-disabled four-update
executions for each arm (48 updates total). Failures are retained, never retried.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import importlib.metadata
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from bp_monitor_att_fusion import engine
from bp_monitor_att_fusion.beat_data import sample_beat_batch
from bp_monitor_att_fusion.beat_runtime import DEFAULT_CONFIG
from bp_monitor_att_fusion.runtime import (atomic_json, hash_file, hash_json,
                                         output_lock, read_json)


SCIENTIFIC_STEP_KEYS = (
    "step", "epoch", "rows", "weighted_loss_standardized",
    "augmented_training_weighted_mae_mmhg", "learning_rate_used",
    "learning_rate_next", "beta1_used", "gradient_norm_before_clip",
    "all_gradients_finite", "sampled_data_sha256",
)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def fresh_output(path):
    path = Path(path).resolve()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError("Acceptance requires a fresh output; failed attempts are never overwritten")
    return path


def equal_state(left, right):
    """Exact recursive equality, including optimizer and every saved RNG state."""
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        return (isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor)
                and left.dtype == right.dtype and left.shape == right.shape
                and torch.equal(left.cpu(), right.cpu()))
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return (isinstance(left, np.ndarray) and isinstance(right, np.ndarray)
                and left.dtype == right.dtype and left.shape == right.shape
                and np.array_equal(left, right))
    if isinstance(left, dict) or isinstance(right, dict):
        return (isinstance(left, dict) and isinstance(right, dict)
                and left.keys() == right.keys()
                and all(equal_state(left[key], right[key]) for key in left))
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        return (type(left) is type(right) and len(left) == len(right)
                and all(equal_state(a, b) for a, b in zip(left, right)))
    return type(left) is type(right) and left == right


def schedule_formula(step, total_steps=1472, maximum=0.002):
    """Independent two-phase cosine definition, including post-final LR."""
    warm_end = 0.15 * total_steps - 1.0
    if step <= warm_end:
        fraction = step / warm_end
        lr_start, lr_end = maximum / 25.0, maximum
        beta_start, beta_end = 0.95, 0.85
    else:
        fraction = (step - warm_end) / (total_steps - 1.0 - warm_end)
        lr_start, lr_end = maximum, maximum / 25.0 / 10000.0
        beta_start, beta_end = 0.85, 0.95
    coefficient = (math.cos(math.pi * fraction) + 1.0) / 2.0
    return (lr_end + (lr_start - lr_end) * coefficient,
            beta_end + (beta_start - beta_end) * coefficient)


def verify_full_schedule():
    """Check 1,472 used rates and the final next rate, with zero optimizer updates."""
    from bp_monitor_att_fusion import beat_engine as fitting
    model = torch.nn.Linear(1, 1)
    original = {k: v.clone() for k, v in model.state_dict().items()}
    optimizer, scheduler = fitting.build_optimizer(model, max_lr=0.002, total_steps=1472)
    records = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Detected call of `lr_scheduler.step")
        for step in range(1473):
            actual = (optimizer.param_groups[0]["lr"], optimizer.param_groups[0]["betas"][0])
            expected = schedule_formula(step)
            require(all(math.isclose(a, b, rel_tol=1e-13, abs_tol=1e-15)
                        for a, b in zip(actual, expected)), f"Full schedule differs at step {step}")
            records.append([float(actual[0]), float(actual[1])])
            if step < 1472:
                scheduler.step()
    require(equal_state(original, model.state_dict()), "Schedule-only check mutated model")
    require(not optimizer.state, "Schedule-only check created optimizer state")
    return {"used_rates": 1472, "next_rates_checked": 1, "optimizer_updates": 0,
            "independent_cosine_formula_matches": True, "rates_sha256": hash_json(records),
            "first_used_lr": records[0][0], "last_used_lr": records[1471][0],
            "post_final_next_lr": records[1472][0]}


def _clone_batch(batch):
    return {key: value.clone() if isinstance(value, torch.Tensor) else copy.deepcopy(value)
            for key, value in batch.items()}


def _close(left, right, label):
    require(torch.allclose(left, right, rtol=2e-5, atol=2e-6), label)
    return float((left - right).abs().max().cpu())


def semantic_checks(train, device):
    """Independent forward-only tests on fixed training examples: no fitting."""
    from bp_monitor_att_fusion.beat_models import (BeatFusionNet, EXPECTED_PARAMETERS,
                                                 VARIANTS, physical_time_encoding)
    from bp_monitor_att_fusion.models import AttFusionNet
    lengths = [len(pool) for pool in train.waveforms]
    selected = [next(i for i, size in enumerate(lengths) if size >= 32),
                next(i for i, size in enumerate(lengths) if 0 < size < 32),
                next(i for i, size in enumerate(lengths) if size == 0)]
    batch = sample_beat_batch(train, selected, training=False, view=0, device=device)
    models = {variant: BeatFusionNet(variant, seed=0).to(device).eval() for variant in VARIANTS}
    engine.seed_everything(0)
    parent = AttFusionNet("matched_global_v1").to(device).eval()
    parent_state = parent.state_dict()
    counts = {}
    for variant, model in models.items():
        counts[variant] = sum(parameter.numel() for parameter in model.parameters())
        require(counts[variant] == EXPECTED_PARAMETERS[variant], "Parameter count differs")
        own_state = model.state_dict()
        require(all(name in own_state and torch.equal(value, own_state[name])
                    for name, value in parent_state.items()), "Historical shared initialization differs")
    a, b, c, d = [models[variant] for variant in VARIANTS]
    states = [model.state_dict() for model in models.values()]
    common = set.intersection(*(set(state) for state in states))
    require(all(all(torch.equal(states[0][key], other[key]) for other in states[1:])
                for key in common), "Same-seed common tensors differ between arms")
    require(equal_state(c.state_dict(), d.state_dict()), "C/D initial tensors differ")
    time_points = torch.tensor([[0., 0.002, 0.125, 1.0, 13.234, 59.8]], dtype=torch.float64)
    actual_time = physical_time_encoding(time_points)
    periods = np.array([0.5 * 256.0 ** (j / 31.0) for j in range(32)], np.float64)
    angle = 2.0 * np.pi * time_points.numpy()[..., None] / periods
    expected_time = np.empty((1, 6, 64), np.float32)
    expected_time[..., 0::2], expected_time[..., 1::2] = np.sin(angle), np.cos(angle)
    require(actual_time.dtype == torch.float32 and actual_time.device.type == "cpu",
            "Time codes must be CPU float32 after float64 calculation")
    require(np.allclose(actual_time.numpy(), expected_time, atol=2e-7, rtol=2e-7),
            "Physical-time code differs from independent formula")
    checks = {}
    with torch.no_grad():
        for variant, model in models.items():
            baseline = model(batch)
            summary = model.encode_beat_summary(batch)
            require(baseline.shape == (3, 2) and torch.isfinite(baseline).all().item(),
                    "Invalid recording-level predictions")
            tokens, padding, globals_ = model.encode_tokens(batch)
            require(tokens.shape == (3, 7, 64) and padding.shape == (3, 7)
                    and globals_.shape == (3, 5, 64), "Outer fusion shape differs")
            poisoned = _clone_batch(batch)
            invalid = ~batch["beat_valid_mask"] | ~batch["beat_present"][:, None]
            poisoned["beat_waveforms"][invalid] = 123456.0
            poisoned["beat_timestamps"][invalid] = 1000000.0
            _close(model(poisoned), baseline, "Padded or absent beat payload affected output")
            no_beats = _clone_batch(batch)
            no_beats["beat_present"].zero_()
            calls = []
            hook = model.beat_encoder.register_forward_pre_hook(lambda _m, args: calls.append(args[0].shape[0]))
            missing = model.encode_beat_summary(no_beats)
            hook.remove()
            require(not calls and torch.isfinite(missing).all().item(), "Empty branch did not bypass CNN")
            require(torch.equal(missing[0], missing[1]) and torch.equal(missing[1], missing[2]),
                    "All-empty rows must use the same learned missing summary")
            permutation = torch.arange(31, -1, -1, device=device)
            permuted = _clone_batch(batch)
            for key in ("beat_waveforms", "beat_timestamps", "beat_valid_mask"):
                permuted[key] = batch[key][:, permutation]
            max_delta = _close(model.encode_beat_summary(permuted), summary,
                               "Joint beat/time/mask permutation changed summary")
            moved = _clone_batch(batch)
            moved["beat_timestamps"][:, :32] += 0.137
            shifted = model.encode_beat_summary(moved)
            if variant != "timed_beat_attention":
                require(torch.equal(shifted, summary), "Untimed arm used timestamps")
            else:
                require(float((shifted[0] - summary[0]).abs().max()) > 1e-7,
                        "Timed arm did not respond to changed physical time")
            checks[variant] = {"parameter_count": counts[variant], "outer_sequence_length": 7,
                "joint_permutation_max_abs_difference": max_delta,
                "padded_and_absent_payload_excluded": True, "empty_CNN_bypass": True,
                "physical_time_behavior": "sensitive" if variant == VARIANTS[-1] else "invariant"}
        identical = _clone_batch(batch)
        identical["beat_waveforms"][0] = batch["beat_waveforms"][0, 0].expand(32, -1, -1)
        # Only the first fully available row is constrained to identical beats.
        same_delta = _close(a.encode_beat_summary(identical)[0], b.encode_beat_summary(identical)[0],
                            "A/B differ for identical selected beat waveforms")
        paired = _clone_batch(batch)
        paired["beat_timestamps"][0] = batch["beat_timestamps"][0].flip(0)
        paired_delta = float((d.encode_beat_summary(paired)[0] - d.encode_beat_summary(batch)[0]).abs().max())
        require(paired_delta > 1e-8, "D ignored content/time pairing")
    del models, parent
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return {"status": "passed", "optimizer_updates": 0, "arms": checks,
            "all_shared_initial_tensors_match": True, "CD_all_initial_tensors_match": True,
            "physical_time_formula_matches": True, "A_B_identical_beats_max_abs_difference": same_delta,
            "D_changed_time_content_pairing_max_abs_difference": paired_delta}


def compare_completed_runs(paths, *, monitoring_disabled=False):
    """Check scientific state, not bytewise serialization metadata or runtime."""
    payloads = [torch.load(path / "latest.pt", map_location="cpu", weights_only=False) for path in paths]
    for key in ("model_state", "optimizer_state", "scheduler_state", "rng_state"):
        require(all(equal_state(payloads[0][key], other[key]) for other in payloads[1:]),
                f"Repeated/recovered/monitoring-off {key} differs")
    histories = [read_json(path / "history.json") for path in paths]
    steps = [[{key: step[key] for key in SCIENTIFIC_STEP_KEYS} for step in history["steps"]]
             for history in histories]
    require(all(value == steps[0] for value in steps[1:]), "Scientific training-step histories differ")
    require(len(steps[0]) == 4, "QA must contain exactly four updates per execution")
    return {"model_state_exact": True, "optimizer_state_exact": True,
            "scheduler_state_exact": True, "all_rng_states_exact": True,
            "scientific_step_history_exact": True,
            "monitoring_disabled_compared": monitoring_disabled}


def gradient_coverage(history, model):
    expected = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    seen = set()
    positive = set()
    for step in history["steps"]:
        gradients = step["gradients"]
        require(all(np.isfinite(value) and value >= 0 for value in gradients.values()),
                "Nonfinite parameter gradient")
        seen.update(gradients)
        positive.update(name for name, value in gradients.items() if value > 0)
    require(seen == expected, "Some active parameters never received a gradient")
    require(positive == expected, "Some active parameters never received a nonzero gradient")
    return {"active_parameter_tensors": len(expected), "finite_gradient_tensors": len(seen),
            "nonzero_gradient_tensors_over_four_updates": len(positive), "all_intended_paths_train": True}


def replay_check(path, train, monitor, target_state, device):
    from bp_monitor_att_fusion import beat_engine as fitting
    history = read_json(path / "history.json")
    with np.load(path / "predictions.npz", allow_pickle=False) as archive:
        saved = {name: archive[name].copy() for name in ("train", "validation")}
    require(saved["train"].shape == (2, len(train.ids), 2)
            and saved["validation"].shape == (2, len(monitor.ids), 2), "Per-epoch predictions missing")
    best_epoch = read_json(path / "manifest.json")["best_epoch"]
    for checkpoint, epoch in (("final", 2), ("best", best_epoch)):
        model = fitting.load_checkpoint(path / f"{checkpoint}.pt", device=device)
        for name, part in (("train", train), ("validation", monitor)):
            prediction, views = fitting.predict(model, part, target_state, device=device, return_views=True)
            require(np.array_equal(prediction, saved[name][epoch - 1]), "Saved-model prediction replay differs")
            require(views.dtype == np.float32 and views.shape == (5, len(part.ids), 2),
                    "Five standardized context views missing")
            center = np.asarray(target_state["bp_center"], np.float32)
            independent = views.mean(axis=0, dtype=np.float32) * np.float32(12.0) + center
            require(np.array_equal(independent, prediction), "Five-view float32 arithmetic differs")
    return {"final_and_best_saved_predictions_exact": True, "five_view_arithmetic_exact": True,
            "epoch_prediction_arrays": 2, "best_epoch_on_training_monitor_only": best_epoch}


def rejection_checks(path, identity, fit_options):
    """Exercise completed/corrupt/incompatible guards with no new fit."""
    from bp_monitor_att_fusion import beat_engine as fitting
    original = {str(p.relative_to(path)): hash_file(p) for p in path.rglob("*") if p.is_file()}
    try:
        fitting.fit_run(path, **fit_options)
    except FileExistsError:
        pass
    else:
        raise AssertionError("Completed fit could be overwritten")
    try:
        fitting.verify_run(path, identity={**identity, "altered_provenance": True})
    except ValueError:
        pass
    else:
        raise AssertionError("Incompatible completed provenance was accepted")
    with tempfile.TemporaryDirectory(prefix="bs3_corrupt_copy_") as temporary:
        copied = Path(temporary) / "fit"
        shutil.copytree(path, copied)
        with (copied / "final.pt").open("ab") as stream:
            stream.write(b"intentional_checksum_corruption")
        try:
            fitting.verify_run(copied, identity=identity)
        except ValueError:
            pass
        else:
            raise AssertionError("Corrupt saved fit was accepted")
    current = {str(p.relative_to(path)): hash_file(p) for p in path.rglob("*") if p.is_file()}
    require(original == current, "Rejection checks mutated the accepted fit")
    return {"completed_overwrite_rejected": True, "incompatible_identity_rejected": True,
            "corrupt_checkpoint_rejected": True, "accepted_fit_unchanged": True,
            "optimizer_updates": 0}


def preservation(before_path):
    before = read_json(before_path)
    changed = [name for name, digest in before["files"].items()
               if not (ROOT / name).is_file() or hash_file(ROOT / name) != digest]
    require(not changed, f"Protected files changed: {changed[:5]}")
    paths = [entry for entry in sys.path if Path(entry).resolve() != ROOT / "src"]
    packages = {distribution.metadata["Name"]: distribution.version
                for distribution in importlib.metadata.distributions(path=paths)}
    require(packages == before["packages"], "Installed packages changed")
    return {"before_sha256": hash_file(before_path), "protected_files": len(before["files"]),
            "installed_distributions": len(before["packages"]), "all_unchanged": True}


def verify(output, *, prepared=None, config_path=DEFAULT_CONFIG, device="cpu", preservation_before=None):
    from bp_monitor_att_fusion import beat_engine as fitting, beat_model_runs as runs
    from bp_monitor_att_fusion.beat_models import VARIANTS
    output = fresh_output(output)
    if device != "cpu" and not str(device).startswith("cuda"):
        raise ValueError("Explicit cpu or cuda device is required; no automatic backend substitution")
    context = runs.load_context(prepared=prepared or runs.DEFAULT_PREPARED,
                                config_path=config_path, device=device)
    runs.guard_output(output, context)
    source = runs.sources()
    script_hash = hash_file(Path(__file__))
    train, monitor, targets, subset = runs.qa_partitions(context)
    require(train.name == monitor.name == "train" and len(train.ids) == 128 and len(monitor.ids) == 32,
            "QA populations must be the frozen 128/32 training-only subsets")
    require(not (set(train.ids) | set(monitor.ids)) & set(context["partitions"]["validation"].ids),
            "Validation recordings entered acceptance")
    canonical = fitting.canonical_batch_hashes(train, seed=0, epochs=2)
    require(len(canonical) == 4, "QA sampling must contain four batches")
    before = preservation(preservation_before) if preservation_before else None
    with output_lock(output):
        fresh_output(output)
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / "started.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
                    "sources": source, "script_sha256": script_hash, "identity": context["identity"],
                    "backend": context["backend"], "subset": subset, "automatic_retries": False})
        try:
            schedule = verify_full_schedule()
            semantics = semantic_checks(train, device)
            checks = {}
            cuda = context["backend"]["device_type"] == "cuda"
            executions = 3 if cuda else 2
            for variant in VARIANTS:
                print(f"BS3 {device}: {variant}, {executions} bounded executions", flush=True)
                identity = {"context": context["identity"], "variant": variant, "seed": 0,
                            "mode": "smoke", "train_ids": list(train.ids), "validation_ids": list(monitor.ids),
                            "acceptance_scope": "BS3_training_only",
                            "subset": subset, "verification_script_sha256": script_hash}
                options = dict(train=train, validation=monitor, targets=targets,
                    target_state=context["preprocessing"], variant=variant, seed=0, max_lr=0.002,
                    backend=context["backend"], identity=identity, expected_batch_hashes=canonical,
                    qa=True, epochs=2)
                baseline = output / variant / "uninterrupted"
                repeated = output / variant / ("interrupted_then_resumed" if cuda else "repeat")
                started = time.perf_counter()
                if cuda:
                    torch.cuda.reset_peak_memory_stats(device)
                    torch.cuda.synchronize(device)
                fitting.fit_run(baseline, **options)
                if cuda:
                    torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - started
                memory = ({"peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                           "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)} if cuda else None)
                if cuda:
                    try:
                        fitting.fit_run(repeated, qa_stop_after_epoch=1, **options)
                    except fitting.QAEpochStop:
                        pass
                    else:
                        raise AssertionError("Requested epoch-boundary stop did not occur")
                    fitting.fit_run(repeated, resume=True, **options)
                else:
                    fitting.fit_run(repeated, **options)
                paths = [baseline, repeated]
                if cuda:
                    unmonitored = output / variant / "without_monitoring"
                    fitting.fit_run(unmonitored, qa_monitoring_disabled=True, **options)
                    paths.append(unmonitored)
                comparison = compare_completed_runs(paths, monitoring_disabled=cuda)
                for index, path in enumerate(paths):
                    fitting.verify_run(path, identity=identity)
                    expected = ["final.pt", "latest.pt"] if cuda and index == 2 else ["best.pt", "final.pt", "latest.pt"]
                    require(sorted(item.name for item in path.glob("*.pt")) == expected,
                            "Checkpoint storage policy differs")
                replay = replay_check(baseline, train, monitor, context["preprocessing"], device)
                replay_check(repeated, train, monitor, context["preprocessing"], device)
                model = fitting.load_checkpoint(baseline / "final.pt", device=device)
                gradients = gradient_coverage(read_json(baseline / "history.json"), model)
                del model
                rejections = rejection_checks(baseline, identity, options)
                checks[variant] = {"executions": executions, "optimizer_updates": executions * 4,
                    "comparison": comparison, "replay": replay, "gradient_coverage": gradients,
                    "rejection_checks": rejections,
                    "uninterrupted_wall_seconds_including_monitoring_and_checkpoints": elapsed,
                    "cuda_memory": memory,
                    "checkpoint_bytes": {p.name: p.stat().st_size for p in baseline.glob("*.pt")},
                    "shortened_QA_schedule_steps": 4, "epoch_boundary_recovery": cuda}
                atomic_json(output / "progress.json", checks)
            require(runs.sources() == source and hash_file(Path(__file__)) == script_hash,
                    "Sources changed during acceptance")
            after = preservation(preservation_before) if preservation_before else None
            require(before == after, "Preservation receipt changed")
            result = {"schema_version": 1, "status": "passed", "milestone": "BS3",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "backend": context["backend"], "device": str(device), "sources": source,
                "identity": context["identity"], "script_sha256": script_hash,
                "prepared_manifest_sha256": hash_file(context["prepared"] / "manifest.json"),
                "preprocessing_state_sha256": context["preprocessing"]["state_sha256"],
                "training_only": True, "validation_or_test_rows_used": False,
                "development_performance_claimed": False, "total_optimizer_updates": executions * 16,
                "planned_optimizer_updates": 48 if cuda else 32, "technical_retries": 0,
                "canonical_sampled_batches_sha256": hash_json(canonical), "subset": subset,
                "full_schedule": schedule, "semantics": semantics, "checks": checks,
                "preservation": after,
                "files": {str(p.relative_to(output)): hash_file(p) for p in sorted(output.rglob("*")) if p.is_file()}}
            atomic_json(output / "verification.json", result)
            return result
        except BaseException as error:
            committed = {}
            for history_path in sorted(output.glob("*/*/history.json")):
                committed[str(history_path.parent.relative_to(output))] = len(read_json(history_path).get("steps", []))
            atomic_json(output / "failure.json", {"status": "failed", "error_type": type(error).__name__,
                        "message": str(error), "automatic_retries": False,
                        "committed_optimizer_updates_by_execution": committed,
                        "committed_optimizer_updates_total": sum(committed.values()),
                        "uncommitted_updates_must_be_audited_from_retained_attempts": True,
                        "sources": source, "script_sha256": script_hash,
                        "created_utc": datetime.now(timezone.utc).isoformat()})
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--preservation-before", type=Path)
    args = parser.parse_args()
    receipt = verify(args.output, prepared=args.prepared, config_path=args.config,
                     device=args.device, preservation_before=args.preservation_before)
    print(f"BS3 {args.device} acceptance passed: {receipt['total_optimizer_updates']} training-only updates", flush=True)
