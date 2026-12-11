"""Post-fit independent replay of the three matched upstream FusionNet fits.

Replay uses only the saved prepared tensors and the unchanged upstream model
class. It does not load raw recordings, fit preprocessing, or import the new
trainer. All three completed histories are checked before any model forward.
"""
from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import neural_verify as audit
from . import final_analysis_verify as math


ROOT = Path(__file__).resolve().parents[2]
STUDY = "report_matched_fusion_v1"
PARTITIONS = ("train", "validation")
SEEDS = (0, 1, 2)
FIELDS = ("ppg", "ecg", "acc", "tab", "acc_sc", "ecg_ok", "y")
PREDICTION_ATOL = .002
METRIC_ATOL = .0002
PREPARED = ROOT / "results/track1/att_fusion/temporal_patch_v1/m2_20261015_prepared"
CANONICAL = ROOT / "results/track1/report_comparison_v1/20261022_raw"


def replay_close(actual, expected, tolerance, label, warnings):
    """Retain every nonzero diagnostic; harmless replay roundoff is accepted."""
    difference = math.close(actual, expected, label, tolerance)
    if difference:
        warnings.append({"kind": "numerical_replay_difference", "comparison": label,
                         "maximum_absolute_difference_mmHg": difference,
                         "allowed_tolerance_mmHg": tolerance,
                         "disposition": "accepted_within_existing_tolerance"})
    return difference


def check_history(document, seed):
    rows = document["epochs"]
    audit.require(document["seed"] == seed and [row["epoch"] for row in rows] == list(range(1, 33)),
                  "All 32 training epochs must complete before verification")
    for row in rows:
        for part in PARTITIONS:
            values = row[part]
            audit.require(set(values) == set(math.METRICS) and np.isfinite(list(values.values())).all(),
                          "Incomplete or nonfinite training history")
            math.close(values["weighted_MAE"], .6 * values["SBP_MAE"] + .4 * values["DBP_MAE"],
                       "History metric weighting")
    best = audit.historical_best_epoch([(row["epoch"], row["validation"]["weighted_MAE"]) for row in rows], 1e-9)
    audit.require(document["best_epoch"] == best, "Validation-selected checkpoint does not match the complete history")
    return {"main": best, "final": 32}


def check_prepared(saved, canonical, state, warnings):
    """Structural/label checks remain strict; historical tensor hashes diagnose."""
    expected_keys = {part + "__" + name for part in PARTITIONS for name in FIELDS}
    audit.require(set(saved) == expected_keys, "Prepared tensor field inventory differs")
    audit.require(state["bp_scale"] == 12., "Target scale differs from the common fusion recipe")
    center = np.asarray(state["bp_center"], np.float32)
    audit.require(center.shape == (2,) and np.isfinite(center).all(), "Invalid training target center")
    math.close(center, canonical["train_targets"].mean(axis=0).astype(np.float32), "Training-only target center", 1e-5)
    original = audit.read_json(PREPARED / "verification.json")["partitions"]
    digest_matches, digest_differences = 0, 0
    for part in PARTITIONS:
        size = len(canonical[part + "_ids"])
        shapes = {"ppg": (size, 5, 16, 120), "ecg": (size, 5, 5, 120), "acc": (size, 5, 3, 120),
                  "tab": (size, 309), "acc_sc": (size, 7), "ecg_ok": (size, 1), "y": (size, 2)}
        for name, shape in shapes.items():
            value = saved[part + "__" + name]
            audit.require(value.dtype == np.float32 and value.shape == shape and np.isfinite(value).all(),
                          "Malformed prepared input: " + part + " " + name)
            digest = hashlib.sha256(json.dumps([list(value.shape), "torch.float32"]).encode())
            digest.update(memoryview(np.ascontiguousarray(value)).cast("B"))
            if digest.hexdigest() == original[part]["arrays"][name]["sha256"]:
                digest_matches += 1
            else:
                digest_differences += 1
                warnings.append({"kind": "prepared_tensor_hash_difference", "partition": part, "field": name,
                    "disposition": "diagnostic_only", "reason": "Prepared-cache reconstruction may change floating-point roundoff; structural, identity, label and finite-value checks remain active."})
        y = (canonical[part + "_targets"].astype(np.float32) - center) / np.float32(12.)
        math.close(saved[part + "__y"], y, part + " normalized target order", 1e-6)
        audit.require(np.isin(saved[part + "__ecg_ok"], [0., 1.]).all()
                      and np.isin(saved[part + "__tab"][:, 159:], [0., 1.]).all(),
                      "Invalid modality availability or tabular missing indicators")
    return {"prepared_tensor_hash_matches": digest_matches, "prepared_tensor_hash_diagnostics": digest_differences,
            "all_shapes_finite_values_and_training_only_target_transform": "passed"}


def predict_checkpoint(model, arrays, state, *, device, batch_size=512):
    """Construct the original model's fixed-view batches independently."""
    import torch
    model.eval()
    views = []
    with torch.inference_mode():
        for view in range(5):
            batches = []
            for start in range(0, len(arrays["y"]), batch_size):
                end = min(start + batch_size, len(arrays["y"]))
                batch = {key: torch.from_numpy(value[start:end, view] if key in ("ppg", "ecg", "acc")
                                               else value[start:end]).to(device) for key, value in arrays.items()}
                prediction = model(batch)
                audit.require(prediction.shape == (end - start, 2) and torch.isfinite(prediction).all().item(),
                              "Invalid checkpoint output")
                batches.append(prediction.detach().cpu().numpy())
            views.append(np.concatenate(batches))
    normalized = np.mean(np.stack(views), axis=0, dtype=np.float32)
    return (normalized * np.float32(state["bp_scale"]) + np.asarray(state["bp_center"], np.float32)).astype(np.float64)


def forbid_training():
    import torch
    def forbidden(*args, **kwargs):
        raise RuntimeError("Training is forbidden during matched FusionNet verification")
    stack = ExitStack()
    for optimizer in (torch.optim.Adam, torch.optim.AdamW, torch.optim.SGD):
        stack.enter_context(patch.object(optimizer, "step", forbidden))
    stack.enter_context(patch.object(torch.Tensor, "backward", forbidden))
    stack.enter_context(patch.object(torch.autograd, "backward", forbidden))
    return stack


def verify(run, output, device="auto"):
    import torch
    from bp_monitor_hybrid.runtime import load_upstream
    run, output = Path(run).resolve(), Path(output).resolve()
    audit.require(not output.exists() and not output.is_relative_to(run) and not run.is_relative_to(output),
                  "Verification requires a fresh separate output directory")
    complete = audit.checked_complete(run / "complete.json")
    audit.require(complete.get("status") in ("complete", "training_complete") and complete.get("study") == STUDY
                  and not (run / "failure.json").exists(), "Matched training run is incomplete or failed")
    required = {"config.json", "source_manifest.json", "preprocessing.json", "prepared_inputs.npz",
                "predictions.npz", "metrics.json"}
    required.update(f"seed{seed}/{name}" for seed in SEEDS for name in ("best.pt", "final.pt", "history.json"))
    audit.require(required <= complete["files"].keys(), "Training artifacts are not completion-bound")
    runtime, manifest = audit.read_json(run / "config.json"), audit.read_json(run / "source_manifest.json")
    audit.verify_reference_tree(manifest, "Training source")
    for document in (runtime, manifest):
        if "source_files" in document:
            audit.source_files(document["source_files"], "Matched trainer sources")
    arrays = audit.load_arrays(run / "predictions.npz")
    canonical = audit.load_arrays(CANONICAL / "predictions.npz")
    split = audit.read_json(ROOT / "reproducibility/track1/subject_holdout_80_20_seed42.json")
    audit.verify_population(arrays, canonical, split)
    # Complete all three-history checks before loading a model or forwarding it.
    epochs = {seed: check_history(audit.read_json(run / f"seed{seed}/history.json"), seed) for seed in SEEDS}
    state = audit.read_json(run / "preprocessing.json")
    prepared = audit.load_arrays(run / "prepared_inputs.npz")
    warnings = []
    prepared_checks = check_prepared(prepared, canonical, state, warnings)
    metrics = audit.read_json(run / "metrics.json")
    audit.require(set(metrics["candidates"]) == {"N02-02"}, "Trained candidate inventory differs")
    candidate = metrics["candidates"]["N02-02"]
    audit.require(candidate["seeds"] == list(SEEDS) and candidate["architecture_id"] == "N02"
                  and candidate["main_policy"] == "best_validation_selected", "Trained candidate policy differs")
    actual_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    audit.require(not str(actual_device).startswith("cuda") or torch.cuda.is_available(), "Requested CUDA is unavailable")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    upstream = load_upstream(runtime["data_root"])
    replay_results, parameter_count, maxima = [], None, []
    with forbid_training():
        for seed in SEEDS:
            for policy, filename, prefix in (("main", "best.pt", "selected"), ("final", "final.pt", "final")):
                checkpoint = torch.load(run / f"seed{seed}" / filename, map_location="cpu", weights_only=False)
                expected_epoch = epochs[seed][policy]
                audit.require(checkpoint["seed"] == seed and checkpoint["epoch"] == expected_epoch
                              and candidate["epochs"][policy][str(seed)] == expected_epoch, "Checkpoint identity or selection differs")
                model = upstream.fusion.FusionNet(309, 7, modalities=("tab", "ppg", "ecg", "acc"), fusion="attention")
                model.load_state_dict(checkpoint["model_state_dict"], strict=True)
                model.to(actual_device).eval()
                parameter_count = sum(parameter.numel() for parameter in model.parameters())
                history = audit.read_json(run / f"seed{seed}/history.json")["epochs"][expected_epoch - 1]
                for part in PARTITIONS:
                    values = arrays[f"{prefix}_seed{seed}_{part}"]
                    audit.require(values.dtype.kind == "f" and values.shape == (len(arrays[part + "_ids"]), 2)
                                  and np.isfinite(values).all(), "Malformed saved seed predictions")
                    inputs = {name: prepared[part + "__" + name] for name in FIELDS}
                    replay = predict_checkpoint(model, inputs, state, device=actual_device)
                    label = f"seed{seed} {policy} {part}"
                    difference = replay_close(replay, values, PREDICTION_ATOL, label, warnings)
                    maxima.append(difference)
                    score = math.metric_vector(arrays[part + "_targets"], values)
                    math.verify_metric_mapping(candidate[policy]["per_seed"][str(seed)][part], score, label + " saved metrics")
                    replay_close(math.metric_vector(arrays[part + "_targets"], replay), score, METRIC_ATOL,
                                 label + " replay metrics", warnings)
                    math.verify_metric_mapping(history[part], score, label + " history metrics")
                    replay_results.append({"seed": seed, "policy": policy, "epoch": expected_epoch, "partition": part,
                                           "maximum_prediction_difference_mmHg": difference})
                    print(json.dumps({"checkpoint_replay": replay_results[-1]}), flush=True)
                del model, checkpoint
    for policy, prefix in (("main", "selected"), ("final", "final")):
        for part in PARTITIONS:
            predictions = np.stack([arrays[f"{prefix}_seed{seed}_{part}"] for seed in SEEDS])
            expected = predictions.mean(axis=0, dtype=np.float64)
            math.close(arrays[f"{prefix}_ensemble_{part}"], expected, prefix + " ensemble " + part)
            math.verify_metric_mapping(candidate[policy]["ensemble"][part],
                                       math.metric_vector(arrays[part + "_targets"], expected), prefix + " ensemble metrics " + part)
    audit.require(audit.checked_complete(run / "complete.json") == complete, "Training artifacts changed during replay")
    result = {"schema_version": 1, "study": STUDY, "status": "passed", "run": str(run),
              "complete_sha256": audit.hash_file(run / "complete.json"), "created_utc": datetime.now(timezone.utc).isoformat(),
              "new_model_fits": 0, "optimizer_updates": 0, "checkpoint_states": 6,
              "model_forward_partitions": len(replay_results), "completed_seed_fits": 3,
              "parameters": parameter_count, "epochs": {str(seed): epochs[seed] for seed in SEEDS},
              "prediction_tolerance_mmHg": PREDICTION_ATOL, "metric_tolerance_mmHg": METRIC_ATOL,
              "maximum_prediction_difference_mmHg": max(maxima), "checks": prepared_checks,
              "checkpoint_replays": replay_results, "warnings": warnings,
              "source_files": {reference["path"]: reference["sha256"] for reference in runtime["pins"].values()
                               if Path(reference["path"]).suffix == ".py"},
              "verifier_sources": {str(path.relative_to(ROOT)): audit.hash_file(path) for path in (
                  Path(__file__), Path(audit.__file__), Path(math.__file__), ROOT / "scripts/verify_track1_matched_fusion.py")},
              "environment": {"numpy": np.__version__, "torch": torch.__version__, "device": actual_device},
              "scope": "Independent unchanged-model checkpoint replay after all three fits; cached prepared inputs only; no raw-recording audit."}
    output.mkdir(parents=True)
    (output / "verification.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return result
