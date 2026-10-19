#!/usr/bin/env python3
"""M3 acceptance: four short training-only fits, parity and saved-model replay.

The two seed-0 variants are each fitted twice for four updates to test exact
restart determinism. The frozen schedule remains 368 updates. This does not
run M4 development fits, validation prediction/selection or competition test
prediction. Outputs require fresh directories; originals remain read-only.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import importlib.metadata
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_att_fusion import data, engine, model_runs, preparation
from bp_monitor_att_fusion.models import AttFusionNet, VARIANTS, parameter_count
from bp_monitor_att_fusion.runtime import atomic_json, configuration, hash_file, hash_json, read_json
from bp_monitor_att_fusion.sampling import sample_batch
from bp_monitor_hybrid.runtime import load_upstream


STUDY = ROOT / "results/track1/att_fusion/temporal_patch_v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def preservation(before_path):
    before = read_json(before_path)
    changed = [name for name, digest in before["files"].items()
               if not (ROOT / name).is_file() or hash_file(ROOT / name) != digest]
    require(not changed, f"Protected files changed: {changed[:5]}")
    # Match pre-bootstrap environment scope; src egg-info is not an installation.
    paths = [entry for entry in sys.path if Path(entry).resolve() != ROOT / "src"]
    packages = {item.metadata["Name"]: item.version
                for item in importlib.metadata.distributions(path=paths)}
    require(packages == before["packages"], "Installed distributions changed")
    return {"protected_files": len(before["files"]), "installed_distributions": len(packages),
            "all_file_hashes_unchanged": True, "all_package_versions_unchanged": True,
            "before_manifest_sha256": hash_file(before_path)}


def no_fit():
    stack = ExitStack()
    stack.enter_context(patch.object(engine, "fit_model", side_effect=AssertionError("Replay cannot train")))
    for module in (data, preparation):
        stack.enter_context(patch.object(module, "fit_preprocessing",
                                       side_effect=AssertionError("Saved preprocessing cannot refit")))
    return stack


def initial_states():
    records = []
    for seed in (0, 1, 2):
        states = []
        for variant in VARIANTS:
            engine.seed_everything(seed)
            model = AttFusionNet(variant)
            require(parameter_count(model) == 417218, "Instantiated parameter count differs")
            layer0 = model.mixer.layers[0].state_dict()
            layer1 = model.mixer.layers[1].state_dict()
            require(all(torch.equal(layer0[key], layer1[key]) for key in layer0), "Layers were not cloned")
            states.append(engine.state_dict_sha256(model.state_dict()))
        require(states[0] == states[1], "Matched models differ at initialization")
        records.append({"seed": seed, "initial_state_sha256": states[0],
                        "same_state_both_variants": True, "cloned_layer_initialization": True})
    return records


def diagnostic_indices(train):
    usable = train.arrays["ecg_ok"][:, 0].bool()
    zero_acc = (train.arrays["acc"] == 0).flatten(1).all(1)
    groups = {"usable_r": usable & ~zero_acc, "unavailable_pair": ~usable,
              "zero_acc_with_usable_r": usable & zero_acc}
    indices = []
    counts = {}
    for name, flag in groups.items():
        selected = flag.nonzero().flatten()[:4].tolist()
        require(len(selected) == 4, f"Training diagnostic category missing: {name}")
        indices.extend(selected)
        counts[name] = len(selected)
    return indices, counts


def encoder_parity(context, indices):
    reference = load_upstream(context["paths"]["data_root"])
    backend = context["backend"]["device"]
    engine.seed_everything(0)
    model = AttFusionNet("temporal_patch_v1").to(backend).eval()
    reference_net = reference.fusion.FusionNet(309, 7).to(backend).eval()
    reference_net.enc["tab"].load_state_dict(model.enc["tab"].state_dict())
    references = {}
    for stream, channels, width, extras in (
        ("ppg_morph", 16, 48, 0), ("ecg_r", 1, 48, 0),
        ("ppg_r", 4, 48, 0), ("acc", 3, 24, 7),
    ):
        original = reference.fusion.WaveEncoder(channels, n_extra=extras, width=width).to(backend).eval()
        original.load_state_dict({key: value for key, value in model.enc[stream].state_dict().items()
                                 if not key.startswith("local_out.")})
        references[stream] = original
    with torch.no_grad():
        for view in range(5):
            batch = sample_batch(context["partitions"]["train"], indices, training=False,
                                 view=view, device=backend)
            require(torch.equal(model.enc["tab"](batch["tab"]), reference_net.enc["tab"](batch["tab"])),
                    "Tabular encoder differs from reference")
            for stream, original in references.items():
                if stream == "acc":
                    expected = original(batch[stream], batch["acc_sc"])
                    actual = model.enc[stream](batch[stream], batch["acc_sc"])
                else:
                    expected = original(batch[stream])
                    actual = model.enc[stream](batch[stream])
                    if isinstance(actual, tuple):
                        actual = actual[0]
                require(torch.equal(expected, actual), f"Upstream global encoder parity differs: {stream}")
    return {"reference": "untouched pinned upstream encoder routines with identical weights",
            "streams": ["tab", *references], "views": 5, "training_rows_per_view": len(indices),
            "all_global_encoder_outputs_exact": True, "max_absolute_difference": 0.0}


def mask_checks(context, indices):
    device = context["backend"]["device"]
    batch = sample_batch(context["partitions"]["train"], indices, training=False, view=0, device=device)
    records = {}
    for variant in VARIANTS:
        engine.seed_everything(0)
        model = AttFusionNet(variant).to(device).eval()
        with torch.no_grad():
            tokens, mask, globals_ = model.encode_tokens(batch)
            length = 6 if variant == VARIANTS[0] else 64
            require(tuple(tokens.shape) == (len(indices), length, 64), "Token shape differs")
            require(torch.isfinite(model(batch)).all(), "Nonfinite mixed-availability prediction")
            # Explicitly drop all waveform streams while retaining TAB and CLS.
            dropped = dict(batch)
            dropped["present"] = batch["present"].clone()
            dropped["present"][:, 1:] = False
            dropped_tokens, dropped_mask, dropped_globals = model.encode_tokens(dropped)
            require(torch.equal(dropped_globals[:, 1:], model.missing[None, 1:].expand(len(indices), -1, -1)),
                    "Missing global bypass differs from learned vectors")
            expected_masked = 0 if length == 6 else 58
            require(bool((dropped_mask.sum(1) == expected_masked).all()), "Missing key count differs")
            baseline = model.mixer(dropped_tokens, src_key_padding_mask=dropped_mask)[:, 0]
            perturbed = dropped_tokens.clone()
            perturbed[dropped_mask] = 1000.0
            altered = model.mixer(perturbed, src_key_padding_mask=dropped_mask)[:, 0]
            require(torch.equal(baseline, altered), "Masked keys changed CLS")
            require(torch.isfinite(model(dropped)).all(), "All-waveforms-missing prediction is nonfinite")
        records[variant] = {"sequence_length": length, "mixed_availability_finite": True,
                "all_waveforms_missing_finite": True, "padded_keys_when_pair_missing": expected_masked,
                "masked_key_perturbation_cls_exact": True, "global_bypass_missing_vectors_exact": True}
    return records


def run(args):
    model_runs._fresh(args.output)
    require(not args.aggregate.exists(), "Acceptance aggregate already exists")
    _, paths = configuration()
    model_runs._guard_output(args.output.resolve(), {"paths": paths, "prepared": args.prepared.resolve()})
    print("Checking M1/M2 artifacts, source and environment preservation...", flush=True)
    preservation(args.preservation_before)
    with ExitStack() as stack:
        for module in (data, preparation):
            stack.enter_context(patch.object(module, "fit_preprocessing", side_effect=AssertionError("M3 cannot refit M2")))
        # Capture evidence on a failure without changing M2's strict comparison.
        original_verification = preparation._verification
        expected_inputs = read_json(args.prepared / "verification.json")
        input_checks = []

        def observe_verification(*positional, **keywords):
            result, partitions = original_verification(*positional, **keywords)
            input_checks.append({"call": len(input_checks) + 1,
                                 "record_sha256": hash_json(result),
                                 "matches_saved_M2": result == expected_inputs})
            if result != expected_inputs:
                atomic_json(args.output / "input_replay_failure.json", {
                    "call": len(input_checks), "expected": expected_inputs, "actual": result})
            return result, partitions

        stack.enter_context(patch.object(preparation, "_verification", side_effect=observe_verification))
        context = model_runs._context(args.prepared, device=args.device)
        model_runs._guard_output(args.output.resolve(), context)
        args.output.mkdir(parents=True, exist_ok=True)
        train = context["partitions"]["train"]
        indices, categories = diagnostic_indices(train)
        atomic_json(args.output / "training_diagnostic_ids.json", {"partition": "train",
                    "ids": [train.ids[index] for index in indices], "selection": "first four frozen rows per input category"})
        print("Checking parameter/init equality, real-input encoder parity and missing masks...", flush=True)
        initialization = initial_states()
        parity = encoder_parity(context, indices)
        masks = mask_checks(context, indices)
        histories = {}
        stages = {}
        for variant in VARIANTS:
            stages[variant] = {}
            for repetition in ("seed0", "restart_seed0"):
                print(f"Four-update training-only smoke: {variant}/{repetition}", flush=True)
                directory = args.output / variant / repetition
                manifest = model_runs.fit_run(directory, prepared=args.prepared, variant=variant,
                                             seed=0, mode="smoke", device=args.device)
                require(not manifest["final_epoch_checkpoint"], "Smoke was mislabeled as final development")
                histories[variant, repetition] = read_json(directory / "history.json")
                with no_fit():
                    receipt = model_runs.verify_run(directory, args.output / variant / (repetition + "_verify"),
                                                    prepared=args.prepared, device=args.device)
                    resumed = model_runs.fit_run(directory, prepared=args.prepared, variant=variant,
                        seed=0, mode="smoke", device=args.device, resume=True)
                require(resumed == manifest and receipt["prediction_replay_exact"], "Saved replay/resume differs")
                stages[variant][repetition] = {"manifest_sha256": hash_file(directory / "manifest.json"),
                    "history_sha256": hash_file(directory / "history.json"),
                    "completed_updates": manifest["completed_updates"], "checkpoint_replay_exact": True}
            first = histories[variant, "seed0"]
            repeat = histories[variant, "restart_seed0"]
            for field in ("initial_state_sha256", "final_state_sha256", "sampled_data_sha256",
                          "final_data_generator_sha256", "steps", "epochs"):
                require(first[field] == repeat[field], f"Restart deterministic evidence differs: {variant}/{field}")
            for stream in ("ecg_r", "ppg_r"):
                for suffix in ("conv.0.0.weight", "out.1.weight", "local_out.1.weight"):
                    key = f"enc.{stream}.{suffix}"
                    require(any(step["gradient_norms_by_parameter"].get(key, 0) > 0 for step in first["steps"]),
                            f"Paired convolution/global/local gradient absent: {key}")
        first_global = histories[VARIANTS[0], "seed0"]
        first_temporal = histories[VARIANTS[1], "seed0"]
        require(first_global["initial_state_sha256"] == first_temporal["initial_state_sha256"],
                "Same-seed training initialization differs")
        require(first_global["sampled_data_sha256"] == first_temporal["sampled_data_sha256"],
                "Matched variants consumed different augmented batches")
        print("Checking prediction-only export and validation protection...", flush=True)
        selected = args.output / VARIANTS[1] / "seed0"
        with no_fit():
            exported = model_runs.predict_run(selected, args.output / "train_prediction_replay", prepared=args.prepared,
                                               partition="train", device=args.device)
            require(exported["rows"] == 2896, "Training prediction export omitted recordings")
            try:
                model_runs.predict_run(selected, args.output / "forbidden_validation", prepared=args.prepared,
                                       partition="validation", device=args.device)
            except ValueError as error:
                require("Smoke checkpoints" in str(error), "Unexpected validation rejection")
            else:
                raise ValueError("Smoke checkpoint produced validation predictions")
        require(not (args.output / "forbidden_validation").exists(), "Forbidden validation wrote outputs")
    print("Checking final preservation and publishing aggregate evidence...", flush=True)
    preserved = preservation(args.preservation_before)
    summary = {"schema_version": 1, "milestone": "M3", "status": "passed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "training-only model correctness and replay",
        "backend": context["backend"], "parameter_counts": {name: 417218 for name in VARIANTS},
        "initialization_checks": initialization, "encoder_parity": parity, "mask_checks": masks,
        "training_diagnostic_categories": categories,
        "smoke": {"variants": list(VARIANTS), "seed": 0, "fits_per_variant": 2,
                  "updates_per_fit": 4, "total_optimizer_updates": 16, "scheduled_updates_per_full_fit": 368,
                  "full_development_fits": 0, "exact_restart_training": True,
                  "identical_matched_input_batches": True, "paired_global_and_local_gradients_nonzero": True,
                  "histories": {name: {key: histories[name, "seed0"][key] for key in
                        ("initial_state_sha256", "final_state_sha256", "sampled_data_sha256",
                         "elapsed_seconds", "peak_cuda_allocated_bytes")} for name in VARIANTS}},
        "model_stages": stages, "saved_replay": {"preprocessing_fit_blocked": True,
            "training_blocked_during_load_verify_resume_predict": True, "prediction_replay_exact": True,
            "train_export_rows": exported["rows"], "smoke_validation_prediction_refused": True},
        "full_M2_input_replays": input_checks,
        "validation_predictions_produced": False, "validation_selection_performed": False,
        "competition_test_prepared": False, "cls_only_implemented": False,
        "preservation": preserved,
        "provenance": {"acceptance_script_sha256": hash_file(Path(__file__)),
                       "model_sources": model_runs.model_sources(),
                       "m2_manifest_sha256": hash_file(args.prepared / "manifest.json"),
                       "m2_identity": context["prepared_manifest"]["identity"],
                       "preprocessing_state_sha256": context["preprocessing"]["state_sha256"]},
        "local_artifacts": str(args.output.resolve().relative_to(ROOT)),
        "limitations": ["Four updates test correctness, not convergence or BP accuracy.",
                        "Same-backend exact replay does not establish cross-device bitwise equivalence.",
                        "M4 six-fit validation comparison and M5 CLS-only study remain unexecuted."]}
    atomic_json(args.output / "acceptance.json", summary)
    atomic_json(args.aggregate, summary)
    print(f"M3 acceptance passed: {args.output / 'acceptance.json'}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=STUDY / "m2_20261015_prepared")
    parser.add_argument("--output", type=Path, default=STUDY / "m3_20261015_accepted")
    parser.add_argument("--aggregate", type=Path, default=ROOT / "docs/methods/att_fusion/m3_model_verification_accepted.json")
    parser.add_argument("--preservation-before", type=Path, default=STUDY / "m3_preservation_before_20261015.json")
    parser.add_argument("--device", default="auto")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
