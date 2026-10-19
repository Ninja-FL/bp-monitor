"""Isolated M4 learning-rate/duration exploration; frozen M1–M4 stays intact."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import resource
import time

import numpy as np
import pandas as pd
import torch
import yaml

from . import engine, model_runs, study
from . import exploration_analysis as analysis
from . import exploration_engine as fitting
from .models import VARIANTS, AttFusionNet
from .runtime import ROOT, DEFAULT_CONFIG, atomic_json, hash_file, hash_json, read_json, output_lock
from .sampling import epoch_batches, make_data_generator


KIND = "att_fusion_m4_extra_study"
DEFAULT_EXTRA_CONFIG = ROOT / "configs/methods/att_fusion/m4_extra_lr32_v1.yaml"
DEFAULT_PREPARED = ROOT / "results/track1/att_fusion/temporal_patch_v1/m2_20261015_prepared"
RATES = {"lr_0p002": 0.002, "lr_0p004": 0.004, "lr_0p008": 0.008}
SEEDS = (0, 1, 2)
EPOCHS = 32
UPDATES = 1472
M4_SHA256 = "b89adfc63bee865fdb24c186ac4594d591ff9e1b7dcfde10d40582f8c6ac5c02"
CONFIG_SHA256 = "7c8a504c771c93cf6b31c2c7af324ecfc537bce48f1712796b17750454d3e86c"
PROTOCOL_SHA256 = "752fe56b4f6798eb0edc30323658f554ef7747f6bcb6a82f9d5c79598e6da81f"
DEFAULT_EXTRA_ACCEPTANCE = ROOT / "results/track1/att_fusion/m4_extra_lr32_v1/cuda_preflight/verification.json"


def sources():
    names = ("exploration.py", "exploration_engine.py", "exploration_analysis.py")
    paths = [Path(__file__).with_name(name) for name in names]
    paths.append(ROOT / "scripts/run_track1_att_fusion_exploration.py")
    return {str(p.relative_to(ROOT)): hash_file(p) for p in paths}


def now():
    return datetime.now(timezone.utc).isoformat()


def load_configuration(path=DEFAULT_EXTRA_CONFIG):
    path = Path(path).resolve()
    if hash_file(path) != CONFIG_SHA256:
        raise ValueError("Exploration configuration differs from its frozen file identity")
    config = yaml.safe_load(path.read_text())
    if hash_file(ROOT / config["protocol"]) != PROTOCOL_SHA256:
        raise ValueError("Exploration protocol differs from its frozen file identity")
    fixed = {
        "schema_version": 1, "method": "att_fusion", "study": "m4_extra_lr32_v1",
        "variants": list(VARIANTS), "seeds": list(SEEDS),
        "max_learning_rates": list(RATES.values()), "epochs": EPOCHS,
        "batch_size": 64, "updates_per_epoch": 46, "updates_per_fit": UPDATES,
        "development_fits": 18, "device": "cuda:0", "precision": "float32",
        "accepted_m4_manifest_sha256": M4_SHA256,
    }
    if any(config.get(key) != value for key, value in fixed.items()):
        raise ValueError("Configuration differs from the declared M4 extra grid")
    expected_checkpoint = {
        "primary": "final_epoch_32", "secondary": "per_fit_best_validation_weighted_mae",
        "minimum_improvement": 1e-9, "tie": "earliest_epoch",
        "recovery": "one_rolling_full_state_at_completed_epoch_boundaries",
        "keep_all_epoch_model_files": False,
        "save_all_epoch_predictions_and_metrics": True, "early_stopping": False,
    }
    if config.get("checkpoint") != expected_checkpoint:
        raise ValueError("Checkpoint policy differs from the declared exploration")
    reference = yaml.safe_load(DEFAULT_EXTRA_CONFIG.read_text())
    if config != reference:
        raise ValueError("Only the separate fixed exploration configuration is supported")
    return config


def load_context(prepared=DEFAULT_PREPARED, *, config_path=DEFAULT_EXTRA_CONFIG,
                 device="cuda:0", cuda_acceptance=None, base_config_path=DEFAULT_CONFIG,
                 **paths):
    extra = load_configuration(config_path)
    acceptance = Path(cuda_acceptance) if cuda_acceptance is not None else ROOT / extra["cuda_acceptance"]
    context = study._context(prepared, device=device, cuda_acceptance=acceptance,
                             config_path=base_config_path, **paths)
    accepted = ROOT / extra["accepted_m4"]
    if hash_file(accepted / "manifest.json") != M4_SHA256:
        raise ValueError("Accepted M4 control receipt changed")
    prior = study._read_manifest(accepted, context["study_identity"])
    # The new study reuses these fitted training statistics without fitting.
    frame = pd.read_csv(context["paths"]["parent_cache"] / "features.csv",
                        dtype={"ID": str, "pid": str}, float_precision="round_trip").set_index("ID")
    targets = {}
    for name, expected_rows, expected_subjects in (("train", 2896, 720), ("validation", 724, 180)):
        part = context["partitions"][name]
        rows = frame.loc[list(part.ids)]
        values = rows[["sbp", "dbp"]].to_numpy(dtype=np.float64)
        if (len(part.ids) != expected_rows or len(set(part.subjects)) != expected_subjects
                or tuple(rows["pid"]) != part.subjects or not np.isfinite(values).all()):
            raise ValueError("Original targets or frozen partition membership differs")
        standardized = ((values - np.asarray(context["preprocessing"]["bp_center"], dtype=np.float32)) / 12).astype(np.float32)
        if not np.array_equal(standardized, part.arrays["y"].numpy()):
            raise ValueError("Original targets disagree with saved training-only preprocessing")
        targets[name] = values
    if not np.array_equal(targets["validation"], context["targets"]):
        raise ValueError("Validation targets differ from the accepted M4 boundary")
    context["extra_config"] = extra
    context["targets_by_partition"] = targets
    context["accepted_m4"] = accepted
    context["accepted_m4_manifest"] = prior
    context["exploration_identity"] = {
        "kind": KIND, "schema_version": 1,
        "extra_config": extra, "extra_config_sha256": hash_file(Path(config_path)),
        "protocol_sha256": hash_file(ROOT / extra["protocol"]), "sources": sources(),
        "base_study_identity": context["study_identity"],
        "accepted_m4_manifest_sha256": M4_SHA256,
        "targets_sha256": {name: engine.tensor_sha256(torch.from_numpy(values)) for name, values in targets.items()},
    }
    return context


def read_study_manifest(directory, identity=None):
    directory = Path(directory).resolve()
    manifest = read_json(directory / "manifest.json")
    study._check_sealed(manifest)
    if manifest.get("kind") != KIND or manifest.get("status") != "complete":
        raise ValueError("A completed M4 extra study is required")
    if identity is not None and manifest.get("identity") != identity:
        raise ValueError("Exploration source/input/configuration/backend identity changed")
    files = study._files(directory)
    files.pop("manifest.json")
    if files != manifest["files"]:
        raise ValueError("Exploration file inventory/checksums differ")
    return manifest


def _canonical(root, seed, context):
    path = root / "canonical" / f"seed{seed}.json"
    original_stage = context["accepted_m4_manifest"]["stages"][f"matched_global_v1/seed{seed}"]
    original = read_json(context["accepted_m4"] / original_stage["model_path"] / "history.json")
    if path.exists():
        saved = read_json(path)
        study._check_sealed(saved)
        if (saved["seed"] != seed or saved["epochs"] != EPOCHS or saved["updates"] != UPDATES
                or saved["batch_hashes"][:368] != original["sampled_data_sha256"]
                or saved["prepared_identity"] != context["prepared_manifest"]["identity"]
                or not saved["two_replays_exact"] or not saved["first_368_match_accepted_M4"]):
            raise ValueError("Saved canonical input provenance differs")
        return saved
    repeats = []
    states = []
    print(f"Verifying two complete 32-epoch data-only replays for seed {seed}", flush=True)
    for repeat in range(2):
        generator = make_data_generator(seed)
        digests = []
        for epoch in range(EPOCHS):
            for batch in epoch_batches(context["partitions"]["train"], generator=generator, batch_size=64, device="cpu"):
                digest = engine.batch_sha256(batch)
                step = len(digests)
                reference = (original["sampled_data_sha256"][step] if step < 368 else None) if repeat == 0 else repeats[0][step]
                if reference is not None and digest != reference:
                    diagnostic = root / "canonical" / f"failure_seed{seed}_repeat{repeat}_step{step+1}.pt"
                    diagnostic.parent.mkdir(parents=True, exist_ok=True)
                    torch.save({"batch": batch, "generator": generator.get_state(), "expected": reference,
                                "actual": digest, "epoch": epoch + 1, "step": step + 1}, diagnostic)
                    raise ValueError(f"Canonical input mismatch; actual batch retained at {diagnostic}")
                digests.append(digest)
        repeats.append(digests)
        states.append(engine.tensor_sha256(generator.get_state()))
    if repeats[0] != repeats[1] or states[0] != states[1] or len(repeats[0]) != UPDATES:
        raise ValueError("Canonical input replay differs")
    saved = study._sealed({"seed": seed, "epochs": EPOCHS, "updates": UPDATES,
        "batch_hashes": repeats[0], "final_data_generator_sha256": states[0],
        "two_replays_exact": True, "first_368_match_accepted_M4": True,
        "prepared_identity": context["prepared_manifest"]["identity"],
        "prior_history_sha256": hash_file(context["accepted_m4"] / original_stage["model_path"] / "history.json")})
    atomic_json(path, saved)
    return saved


def _write_rows(root, context):
    for name in ("train", "validation"):
        part = context["partitions"][name]
        target = context["targets_by_partition"][name]
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(["ID", "pid", "SBP", "DBP"])
        writer.writerows((rid, subject, float(row[0]), float(row[1]))
                         for rid, subject, row in zip(part.ids, part.subjects, target))
        study._save_bytes(root / f"rows_{name}.csv", stream.getvalue().encode())
        study._save_array(root / f"targets_{name}.npy", target)


def _fit_identity(context, tag, variant, seed, canonical):
    return {"study": context["exploration_identity"], "rate_tag": tag,
            "max_lr": RATES[tag], "variant": variant, "seed": seed,
            "canonical_sha256": hash_json(canonical)}


def run_study(output, *, prepared=DEFAULT_PREPARED, config_path=DEFAULT_EXTRA_CONFIG,
              device="cuda:0", resume=False, extra_acceptance=DEFAULT_EXTRA_ACCEPTANCE, **options):
    root = Path(output).resolve()
    if not resume:
        model_runs._fresh(root)
    context = load_context(prepared, config_path=config_path, device=device, **options)
    acceptance = read_json(Path(extra_acceptance))
    if (acceptance.get("status") != "passed" or acceptance.get("sources") != sources()
            or acceptance.get("backend") != context["backend"]
            or acceptance.get("prepared_manifest_sha256") != hash_file(Path(prepared) / "manifest.json")
            or acceptance.get("preprocessing_state_sha256") != context["preprocessing"]["state_sha256"]
            or acceptance.get("total_training_only_fits") != 6
            or acceptance.get("total_optimizer_updates") != 24
            or acceptance.get("script_sha256") != hash_file(ROOT / "scripts/verify_track1_att_fusion_m4_extra_cuda.py")):
        raise ValueError("Successful monitored/recovered CUDA acceptance for this source/input/backend is required")
    for name, expected in acceptance["files"].items():
        path = (Path(extra_acceptance).parent / name).resolve()
        if not path.is_relative_to(Path(extra_acceptance).parent.resolve()) or hash_file(path) != expected:
            raise ValueError("CUDA prerequisite artifact checksum differs")
    model_runs._guard_output(root, context, context["accepted_m4"])
    allowed = ROOT / "results/track1/att_fusion/m4_extra_lr32_v1"
    if not root.is_relative_to(allowed) or root == allowed:
        raise ValueError("Use a fresh child of the isolated M4 extra results namespace")
    identity = context["exploration_identity"]
    with output_lock(root):
        if (root / "manifest.json").exists():
            if not resume:
                raise ValueError("Completed exploration cannot be overwritten")
            manifest = read_study_manifest(root, identity)
            for value in manifest["fits"].values():
                fitting.verify_run(root / value["path"])
            return manifest
        if root.exists() and any(root.iterdir()):
            if not resume or not (root / "started.json").exists():
                raise ValueError("Existing exploration requires compatible explicit resume")
            started = read_json(root / "started.json")
            study._check_sealed(started)
            if started["identity"] != identity:
                raise ValueError("Exploration provenance changed; resume rejected")
        else:
            root.mkdir(parents=True, exist_ok=True)
            atomic_json(root / "started.json", study._sealed({"created_utc": now(), "identity": identity}))
        study._save_json(root / "config.json", context["extra_config"])
        study._save_json(root / "base_config.json", context["config"])
        study._save_json(root / "preprocessing.json", context["preprocessing"])
        study._save_json(root / "cuda_acceptance.json", acceptance)
        study._save_json(root / "environment.json", {
            "backend": context["backend"], "gpu_inventory": context["study_identity"]["gpu_inventory"],
            "installed_distributions": context["study_identity"]["installed_distributions"]})
        _write_rows(root, context)
        canonicals = {seed: _canonical(root, seed, context) for seed in SEEDS}
        predictions, fits = {}, {}
        initial_states = {}
        for tag, rate in RATES.items():
            predictions[tag] = {}
            for variant in VARIANTS:
                predictions[tag][variant] = {}
                for seed in SEEDS:
                    key = f"{tag}/{variant}/seed{seed}"
                    relative = f"fits/{key}"
                    directory = root / relative
                    print(f"M4 extra fit {key}: 32 epochs, max_lr={rate}", flush=True)
                    begin = time.perf_counter()
                    manifest = fitting.fit_run(directory,
                        train=context["partitions"]["train"], validation=context["partitions"]["validation"],
                        targets=context["targets_by_partition"], target_state=context["preprocessing"],
                        variant=variant, seed=seed, max_lr=rate, backend=context["backend"],
                        identity=_fit_identity(context, tag, variant, seed, canonicals[seed]),
                        expected_batch_hashes=canonicals[seed]["batch_hashes"],
                        resume=resume and directory.exists())
                    history = read_json(directory / "history.json")
                    if history["sampled_data_sha256"] != canonicals[seed]["batch_hashes"]:
                        raise ValueError("Completed fit input digests differ from canonical sequence")
                    first = history["initial_state_sha256"]
                    if seed in initial_states and initial_states[seed] != first:
                        raise ValueError("Same-seed model initialization differs")
                    initial_states[seed] = first
                    with np.load(directory / "predictions.npz", allow_pickle=False) as saved:
                        predictions[tag][variant][seed] = {name: saved[name].copy() for name in ("train", "validation")}
                    fits[key] = {"path": relative, "manifest_sha256": hash_file(directory / "manifest.json"),
                                 "resources": {**manifest["resources"],
                                     "this_invocation_seconds": time.perf_counter() - begin,
                                     "process_cumulative_peak_cpu_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                                     "checkpoint_bytes": {name: (directory / name).stat().st_size for name in ("latest.pt", "best.pt", "final.pt")}}}
                    # Immutable per-fit receipts preserve resource measurements across resume.
                    receipt_path = root / "stages" / f"{tag}_{variant}_seed{seed}.json"
                    if receipt_path.exists():
                        saved_receipt = read_json(receipt_path)
                        study._check_sealed(saved_receipt)
                        if (saved_receipt["path"] != relative or saved_receipt["manifest_sha256"] != fits[key]["manifest_sha256"]):
                            raise ValueError("Completed fit stage binding differs")
                        fits[key] = {k: v for k, v in saved_receipt.items() if k != "sha256"}
                    else:
                        atomic_json(receipt_path, study._sealed(fits[key]))
        print("All 18 fits complete; computing final and validation-selected reports", flush=True)
        summary, arrays = analysis.analyze(predictions, context["targets_by_partition"], context["subjects"])
        for name, value in arrays.items():
            study._save_array(root / name, value)
        study._save_json(root / "metrics.json", summary)
        resources = {"backend": context["backend"], "gpu_inventory": context["study_identity"]["gpu_inventory"],
            "per_fit": {key: value["resources"] for key, value in fits.items()},
            "storage": {"checkpoint_files": 54,
                "checkpoint_bytes": sum(sum(fit["resources"]["checkpoint_bytes"].values()) for fit in fits.values()),
                "epoch_prediction_bytes": sum((root / fit["path"] / "predictions.npz").stat().st_size for fit in fits.values())},
            "scope": "Final and best plus one full rolling recovery checkpoint per fit; CPU RSS is process cumulative. Timing includes monitoring unless separately labelled in histories."}
        study._save_json(root / "resources.json", resources)
        manifest = study._sealed({"kind": KIND, "schema_version": 1, "status": "complete",
            "created_utc": now(), "identity": identity, "fits": fits, "files": study._files(root)})
        atomic_json(root / "manifest.json", manifest)
        return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument("--config", type=Path, default=DEFAULT_EXTRA_CONFIG)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--acceptance", type=Path, default=DEFAULT_EXTRA_ACCEPTANCE)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--split", type=Path)
    args = parser.parse_args()
    result = run_study(args.output, prepared=args.prepared, config_path=args.config,
        device=args.device, resume=args.resume, extra_acceptance=args.acceptance, data_root=args.data_root,
        cache_dir=args.cache, split_path=args.split)
    print(json.dumps({"status": result["status"], "output": str(args.output.resolve())}, indent=2))


if __name__ == "__main__":
    main()
