"""M5 CLS-only study with immutable, provenance-checked M4 controls."""
from __future__ import annotations

import argparse
from pathlib import Path
import resource
import time

import numpy as np
import torch
import yaml

from . import engine, exploration, exploration_engine, model_runs, study
from . import readout_analysis as analysis
from . import readout_engine as fitting
from .models import VARIANTS
from .runtime import ROOT, atomic_json, hash_file, hash_json, output_lock, read_json
from .sampling import epoch_batches, make_data_generator

KIND = "att_fusion_m5_readout_study"
DEFAULT_CONFIG = ROOT / "configs/methods/att_fusion/cls_readout_v1.yaml"
DEFAULT_PREPARED = exploration.DEFAULT_PREPARED
DEFAULT_ACCEPTANCE = ROOT / "results/track1/att_fusion/m5_cls_readout_v1/cuda_preflight/verification.json"
CONFIG_SHA256 = "bc03d69a8b4824a2617f6b418ee9437a1ac3de4d88115f4dcf0379e9d3a56fc8"
PROTOCOL_SHA256 = "f1c66464bb1e55c4c30a2203ebd3342b9bc948578e7b44da8a5124da94692f63"
CONTROL_SHA256 = "2ebfd9fa3a69292e8aad1cc3b854f8e6ec3800b728cf2c34d24fd5f34ce21ef8"
VERIFICATION_SHA256 = "f6a0778ad1322fc560d229b2eac4039e0c19fff1eb4f8d5374ea2d0d1bc41638"
SEEDS = (0, 1, 2)
READOUTS = ("cls_plus_globals", "cls_only")


def sources():
    paths = [Path(__file__).with_name(name) for name in (
        "readout_models.py", "readout_engine.py", "readout_analysis.py", "readout_study.py")]
    paths.append(ROOT / "scripts/run_track1_att_fusion_readout.py")
    return {str(path.relative_to(ROOT)): hash_file(path) for path in paths}


def load_configuration(path=DEFAULT_CONFIG):
    path = Path(path).resolve()
    if hash_file(path) != CONFIG_SHA256:
        raise ValueError("M5 configuration differs from its frozen identity")
    config = yaml.safe_load(path.read_text())
    if hash_file(ROOT / config["protocol"]) != PROTOCOL_SHA256:
        raise ValueError("M5 protocol differs from its frozen identity")
    return config


def load_context(prepared=DEFAULT_PREPARED, *, config_path=DEFAULT_CONFIG,
                 device="cuda:0", control_study=None, control_verification=None, **paths):
    config = load_configuration(config_path)
    context = exploration.load_context(prepared, device=device, **paths)
    control = Path(control_study or ROOT / config["control_study"]).resolve()
    verification_path = Path(control_verification or ROOT / config["control_verification"]).resolve()
    if hash_file(control / "manifest.json") != CONTROL_SHA256 or hash_file(verification_path) != VERIFICATION_SHA256:
        raise ValueError("Accepted M4 control or independent verification identity changed")
    previous = exploration.read_study_manifest(control, context["exploration_identity"])
    verification = read_json(verification_path)
    study._check_sealed(verification)
    if (verification["status"] != "passed" or verification["study_manifest_sha256"] != CONTROL_SHA256
            or verification["backend"] != context["backend"]
            or not verification["all_saved_model_predictions_exact"]
            or not verification["canonical_inputs_and_seed_initialization_exact"]):
        raise ValueError("M4 controls lack matching independent CUDA acceptance")
    for name, digest in verification["files"].items():
        path = (verification_path.parent / name).resolve()
        if not path.is_relative_to(verification_path.parent) or hash_file(path) != digest:
            raise ValueError("Independent control verification artifact changed")
    controls = {}
    for variant in VARIANTS:
        for seed in SEEDS:
            key = f"{variant}/seed{seed}"
            stage = previous["fits"][f"lr_0p002/{key}"]
            directory = (control / stage["path"]).resolve()
            if not directory.is_relative_to(control) or hash_file(directory / "manifest.json") != stage["manifest_sha256"]:
                raise ValueError("Control fit binding differs")
            fit = exploration_engine.verify_run(directory)
            history = read_json(directory / "history.json")
            canonical = read_json(control / "canonical" / f"seed{seed}.json")
            study._check_sealed(canonical)
            if (fit["variant"] != variant or fit["seed"] != seed or fit["max_lr"] != .002
                    or fit["epochs"] != 32 or fit["completed_steps"] != 1472
                    or fit["parameter_count"] != 417218 or fit["backend"] != context["backend"]
                    or fit["qa_training_only"] or history["sampled_data_sha256"] != canonical["batch_hashes"]):
                raise ValueError("Control recipe or input sequence differs")
            controls[key] = {"directory": directory, "manifest": fit,
                "manifest_sha256": stage["manifest_sha256"], "history": history}
    context.update(readout_config=config, control_study=control, control_manifest=previous,
                   control_verification=verification, controls=controls)
    context["readout_identity"] = {
        "kind": KIND, "schema_version": 1, "configuration": config,
        "configuration_sha256": hash_file(Path(config_path)), "protocol_sha256": PROTOCOL_SHA256,
        "sources": sources(), "base_exploration_identity": context["exploration_identity"],
        "control_manifest_sha256": CONTROL_SHA256, "control_verification_sha256": VERIFICATION_SHA256,
        "control_fit_sha256": {key: value["manifest_sha256"] for key, value in controls.items()},
    }
    return context


def read_study_manifest(directory, identity=None):
    directory = Path(directory).resolve()
    manifest = read_json(directory / "manifest.json")
    study._check_sealed(manifest)
    if manifest.get("kind") != KIND or manifest.get("status") != "complete":
        raise ValueError("A completed M5 readout study is required")
    if identity is not None and manifest["identity"] != identity:
        raise ValueError("M5 provenance changed")
    actual = study._files(directory)
    actual.pop("manifest.json")
    if actual != manifest["files"]:
        raise ValueError("M5 artifact inventory/checksum differs")
    return manifest


def canonical_inputs(output, context, seed):
    source = context["control_study"] / "canonical" / f"seed{seed}.json"
    expected = read_json(source)
    path = output / "canonical" / f"seed{seed}.json"
    binding = {"control_canonical_sha256": hash_file(source), "seed": seed,
               "prepared_identity": context["prepared_manifest"]["identity"]}
    if path.exists():
        saved = read_json(path)
        study._check_sealed(saved)
        if (any(saved[key] != value for key, value in binding.items())
                or saved["batch_hashes"] != expected["batch_hashes"]
                or saved["final_data_generator_sha256"] != expected["final_data_generator_sha256"]
                or saved["fresh_replay_exact"] is not True):
            raise ValueError("M5 canonical input resume evidence differs")
        return saved
    print(f"M5 fresh 32-epoch data-only replay, seed {seed}", flush=True)
    generator = make_data_generator(seed)
    digests = []
    for epoch in range(32):
        for batch in epoch_batches(context["partitions"]["train"], generator=generator, batch_size=64):
            digest = engine.batch_sha256(batch)
            if digest != expected["batch_hashes"][len(digests)]:
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"batch": batch, "generator": generator.get_state(), "epoch": epoch + 1,
                            "step": len(digests) + 1, "actual": digest,
                            "expected": expected["batch_hashes"][len(digests)]},
                           path.with_name(f"mismatch_seed{seed}_step{len(digests)+1}.pt"))
                raise ValueError("M5 data replay differs; diagnostic retained")
            digests.append(digest)
    final_rng = engine.tensor_sha256(generator.get_state())
    if len(digests) != 1472 or final_rng != expected["final_data_generator_sha256"]:
        raise ValueError("M5 full replay budget or RNG differs")
    result = study._sealed({**binding, "batch_hashes": digests,
        "final_data_generator_sha256": final_rng, "fresh_replay_exact": True})
    atomic_json(path, result)
    return result


def fit_identity(context, variant, seed, canonical):
    return {"study": context["readout_identity"], "readout": "cls_only", "variant": variant,
            "seed": seed, "max_lr": .002, "canonical_sha256": hash_json(canonical)}


def check_acceptance(path, context, prepared):
    path = Path(path).resolve()
    receipt = read_json(path)
    if (receipt.get("status") != "passed" or receipt.get("sources") != sources()
            or receipt.get("backend") != context["backend"]
            or receipt.get("prepared_manifest_sha256") != hash_file(Path(prepared) / "manifest.json")
            or receipt.get("preprocessing_state_sha256") != context["preprocessing"]["state_sha256"]
            or receipt.get("control_manifest_sha256") != CONTROL_SHA256
            or receipt.get("total_training_only_fits") != 6 or receipt.get("total_optimizer_updates") != 24
            or receipt.get("script_sha256") != hash_file(ROOT / "scripts/verify_track1_att_fusion_m5_cuda.py")):
        raise ValueError("Matching M5 CUDA prerequisite required")
    for name, digest in receipt["files"].items():
        item = (path.parent / name).resolve()
        if not item.is_relative_to(path.parent) or hash_file(item) != digest:
            raise ValueError("M5 CUDA prerequisite artifact differs")
    if set(receipt.get("checks", {})) != set(VARIANTS):
        raise ValueError("M5 CUDA prerequisite requires both architectures")
    for check in receipt["checks"].values():
        if (any(check.get(name) is not True for name in (
                "exact_epoch_boundary_resume", "monitoring_on_off_identical_training",
                "final_and_best_saved_predictions_exact", "shared_initialization_matches_M4"))
                or check.get("parameter_count") != 361794
                or check.get("checkpoint_file_count_each") != 3
                or check.get("completed_training_only_fits") != 3
                or check.get("optimizer_updates") != 12):
            raise ValueError("M5 CUDA prerequisite correctness checks differ")
    return receipt


def run_study(output, *, prepared=DEFAULT_PREPARED, config_path=DEFAULT_CONFIG,
              device="cuda:0", resume=False, acceptance=DEFAULT_ACCEPTANCE, **paths):
    output = Path(output).resolve()
    if not resume:
        model_runs._fresh(output)
    context = load_context(prepared, config_path=config_path, device=device, **paths)
    prerequisite = check_acceptance(acceptance, context, prepared)
    model_runs._guard_output(output, context, context["control_study"])
    allowed = ROOT / "results/track1/att_fusion/m5_cls_readout_v1"
    if not output.is_relative_to(allowed) or output == allowed:
        raise ValueError("Use a separate child of the M5 results namespace")
    identity = context["readout_identity"]
    with output_lock(output):
        if (output / "manifest.json").exists():
            return read_study_manifest(output, identity)
        if output.exists() and any(output.iterdir()):
            if not resume or not (output / "started.json").exists():
                raise ValueError("M5 incomplete output requires explicit compatible resume")
            started = read_json(output / "started.json")
            study._check_sealed(started)
            if started["identity"] != identity:
                raise ValueError("M5 resume provenance differs")
        else:
            output.mkdir(parents=True, exist_ok=True)
            atomic_json(output / "started.json", study._sealed({"created_utc": exploration.now(), "identity": identity}))
        for name, value in (("config.json", context["readout_config"]),
                            ("preprocessing.json", context["preprocessing"]),
                            ("cuda_acceptance.json", prerequisite),
                            ("environment.json", {"backend": context["backend"],
                              "gpu_inventory": context["study_identity"]["gpu_inventory"],
                              "installed_distributions": context["study_identity"]["installed_distributions"]})):
            study._save_json(output / name, value)
        exploration._write_rows(output, context)
        canonicals = {seed: canonical_inputs(output, context, seed) for seed in SEEDS}
        predictions = {readout: {variant: {} for variant in VARIANTS} for readout in READOUTS}
        controls, fits, initial = {}, {}, {}
        for variant in VARIANTS:
            for seed in SEEDS:
                key = f"{variant}/seed{seed}"
                old = context["controls"][key]
                directory = old["directory"]
                relative = f"controls/{key}"
                for name in ("history.json", "predictions.npz"):
                    study._save_bytes(output / relative / name, (directory / name).read_bytes())
                reference = {"readout": "cls_plus_globals", "variant": variant, "seed": seed,
                    "source_directory": str(directory), "manifest_sha256": old["manifest_sha256"],
                    "copied_path": relative, "history_sha256": hash_file(directory / "history.json"),
                    "predictions_sha256": hash_file(directory / "predictions.npz"),
                    "checkpoints": {name: hash_file(directory / name) for name in ("final.pt", "best.pt", "latest.pt")},
                    "resources": old["manifest"]["resources"], "parameter_count": 417218}
                study._save_json(output / relative / "reference.json", reference)
                controls[key] = reference
                with np.load(output / relative / "predictions.npz", allow_pickle=False) as saved:
                    predictions["cls_plus_globals"][variant][seed] = {name: saved[name].copy() for name in ("train", "validation")}
                relative = f"fits/{key}"
                directory = output / relative
                print(f"M5 CLS-only {key}: 32 epochs, max_lr=.002", flush=True)
                started_time = time.perf_counter()
                fit = fitting.fit_run(directory,
                    train=context["partitions"]["train"], validation=context["partitions"]["validation"],
                    targets=context["targets_by_partition"], target_state=context["preprocessing"],
                    variant=variant, seed=seed, max_lr=.002, backend=context["backend"],
                    identity=fit_identity(context, variant, seed, canonicals[seed]),
                    expected_batch_hashes=canonicals[seed]["batch_hashes"],
                    resume=resume and directory.exists())
                history = read_json(directory / "history.json")
                if (fit["initialization"]["fresh_control_state_sha256"] != old["history"]["initial_state_sha256"]
                        or not fit["initialization"]["shared_initialization_matches_fresh_control"]
                        or fit["parameter_count"] != 361794):
                    raise ValueError("New model does not match shared seeded control initialization")
                if history["sampled_data_sha256"] != canonicals[seed]["batch_hashes"]:
                    raise ValueError("M5 completed input sequence differs")
                if seed in initial and initial[seed] != history["initial_state_sha256"]:
                    raise ValueError("M5 same-seed initialization differs between token designs")
                initial[seed] = history["initial_state_sha256"]
                with np.load(directory / "predictions.npz", allow_pickle=False) as saved:
                    predictions["cls_only"][variant][seed] = {name: saved[name].copy() for name in ("train", "validation")}
                stage = {"path": relative, "manifest_sha256": hash_file(directory / "manifest.json"),
                    "resources": {**fit["resources"], "this_invocation_seconds": time.perf_counter() - started_time,
                        "process_cumulative_peak_cpu_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                        "checkpoint_bytes": {name: (directory / name).stat().st_size for name in ("latest.pt", "best.pt", "final.pt")}}}
                receipt_path = output / "stages" / f"{variant}_seed{seed}.json"
                if receipt_path.exists():
                    receipt = read_json(receipt_path)
                    study._check_sealed(receipt)
                    if receipt["path"] != relative or receipt["manifest_sha256"] != stage["manifest_sha256"]:
                        raise ValueError("M5 completed fit stage changed")
                    stage = {k: v for k, v in receipt.items() if k != "sha256"}
                else:
                    atomic_json(receipt_path, study._sealed(stage))
                fits[key] = stage
        summary, arrays = analysis.analyze(predictions, context["targets_by_partition"], context["subjects"])
        for name, array in arrays.items():
            study._save_array(output / name, array)
        study._save_json(output / "metrics.json", summary)
        study._save_json(output / "resources.json", {"backend": context["backend"],
            "new_fits": {key: fit["resources"] for key, fit in fits.items()},
            "reused_controls": {key: value["resources"] for key, value in controls.items()},
            "control_resources_are_historical": True, "new_checkpoint_files": 18,
            "new_checkpoint_bytes": sum(sum(fit["resources"]["checkpoint_bytes"].values()) for fit in fits.values())})
        manifest = study._sealed({"kind": KIND, "schema_version": 1, "status": "complete",
            "created_utc": exploration.now(), "identity": identity, "fits": fits, "controls": controls,
            "files": study._files(output)})
        atomic_json(output / "manifest.json", manifest)
        return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--acceptance", type=Path, default=DEFAULT_ACCEPTANCE)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--control-study", type=Path)
    parser.add_argument("--control-verification", type=Path)
    args = parser.parse_args()
    result = run_study(args.output, prepared=args.prepared, config_path=args.config, device=args.device,
        resume=args.resume, acceptance=args.acceptance, data_root=args.data_root, cache_dir=args.cache,
        split_path=args.split, control_study=args.control_study, control_verification=args.control_verification)
    print(f"M5 study {result['status']}: {args.output.resolve()}", flush=True)
