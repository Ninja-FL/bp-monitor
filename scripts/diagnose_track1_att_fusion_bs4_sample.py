#!/usr/bin/env python3
"""One input-only replay of a retained BS4 sampled-batch rejection.

No network is constructed, no inference or fitting runs, and no retry occurs.
The original context and sampling implementations remain untouched.
"""
from __future__ import annotations

import argparse
import faulthandler
import os
from pathlib import Path
import sys
import traceback

faulthandler.enable(all_threads=True)
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from bp_monitor_att_fusion import beat_engine, beat_study, engine
from bp_monitor_att_fusion.beat_data import epoch_beat_batches, make_beat_generator
from bp_monitor_att_fusion.sampling import make_data_generator
from bp_monitor_att_fusion.runtime import atomic_json, hash_file, hash_json, output_lock


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare_fields(reconstructed, captured):
    result = {}
    for key in sorted(set(reconstructed) | set(captured)):
        if key not in reconstructed or key not in captured:
            result[key] = {"field_present_in_both": False}
            continue
        left, right = reconstructed[key], captured[key]
        if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
            entry = {"field_present_in_both": True, "tensor": True,
                "reconstructed_sha256": engine.tensor_sha256(left),
                "captured_sha256": engine.tensor_sha256(right),
                "reconstructed_shape": list(left.shape), "captured_shape": list(right.shape),
                "reconstructed_dtype": str(left.dtype), "captured_dtype": str(right.dtype)}
            entry["hashes_equal"] = entry["reconstructed_sha256"] == entry["captured_sha256"]
            if left.shape == right.shape and left.dtype == right.dtype:
                a, b = left.detach().cpu().numpy(), right.detach().cpu().numpy()
                finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
                unequal = a != b
                coordinates = np.argwhere(unequal)
                entry.update({"all_values_finite": finite, "different_values": int(unequal.sum()),
                    "max_absolute_difference": float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) if a.size and finite else None,
                    "affected_rows": sorted({int(index[0]) for index in coordinates}) if a.ndim else [],
                    "first_differences": [{"index": index.tolist(),
                        "reconstructed": a[tuple(index)].item() if finite else str(a[tuple(index)]),
                        "captured": b[tuple(index)].item() if finite else str(b[tuple(index)])}
                        for index in coordinates[:32]]})
                a_bytes, b_bytes = np.frombuffer(a.tobytes(), dtype=np.uint8), np.frombuffer(b.tobytes(), dtype=np.uint8)
                byte_indices = np.flatnonzero(a_bytes != b_bytes)
                entry["different_bytes"] = len(byte_indices)
                entry["first_different_byte_offsets"] = byte_indices[:32].tolist()
                entry["affected_recording_ids"] = [reconstructed["ids"][row] for row in entry["affected_rows"]
                    if row < len(reconstructed["ids"])]
            result[key] = entry
        else:
            result[key] = {"field_present_in_both": True, "tensor": False,
                "equal": type(left) is type(right) and left == right,
                "reconstructed": left, "captured": right}
    return result


def diagnose(output, *, study, incident_number=5):
    output, study = Path(output).resolve(), Path(study).resolve()
    require(type(incident_number) is int and incident_number > 0, "Incident number must be positive")
    require(not output.exists(), "Use a fresh diagnostic output directory")
    specification = beat_study.read_sealed(study / "study.json")
    incident_path = study / "incidents" / f"incident_{incident_number:04d}.json"
    incident = beat_study.read_sealed(incident_path)
    progress = incident["same_call_training_progress"]
    step, epoch = progress["step"], progress["epoch"]
    require(step > 0 and epoch == (step - 1) // 46 + 1, "Incident epoch/step disagree")
    candidates = [name for name in incident["files"]
                  if name.endswith(f"_step{step}.pt") and "/mismatch_attempt" in name]
    require(len(candidates) == 1, "Incident does not uniquely identify its rejected batch")
    diagnostic_path = study / candidates[0]
    require(hash_file(diagnostic_path) == incident["files"][candidates[0]], "Diagnostic checksum differs")
    require(incident["sources"] == specification["identity"]["sources"] == beat_study.sources(),
            "Study sources changed")
    prepared, configuration = Path(specification["prepared"]), Path(specification["config_path"])
    beat_study.runs.beat_runtime.separate_output(output, [study, prepared, configuration,
        *[ROOT / name for name in ("src", "scripts", "configs", "docs", "dev_plans", "reproducibility")]])
    recorded = torch.load(diagnostic_path, map_location="cpu", weights_only=False)
    require(recorded["step"] == step and recorded["epoch"] == epoch, "Captured diagnostic counters differ")
    seed = int(diagnostic_path.parent.name.removeprefix("seed"))
    canonical_path = study / "canonical" / f"seed{seed}.json"
    canonical = beat_study.read_sealed(canonical_path)
    require(canonical["batch_hashes"][step - 1] == recorded["expected"], "Canonical expected digest differs")
    identity = {"kind": "att_fusion_bs4_input_only_incident_diagnostic",
        "script_sha256": hash_file(Path(__file__)), "study_sha256": hash_file(study / "study.json"),
        "incident_sha256": hash_file(incident_path), "diagnostic_sha256": hash_file(diagnostic_path),
        "canonical_sha256": hash_file(canonical_path), "study_sources": beat_study.sources(),
        "engine_sources": beat_engine.source_hashes(), "incident_number": incident_number,
        "seed": seed, "epoch": epoch, "step": step, "device": "cpu",
        "model_constructions": 0, "forward_passes": 0, "optimizer_updates": 0}
    with output_lock(output):
        output.mkdir(parents=True, exist_ok=False)
        atomic_json(output / "started.json", beat_study.seal({"identity": identity,
            "created_utc": beat_study.utc_now(), "automatic_retry": False}))
        phase = "single_input_context_load"
        try:
            print("Loading accepted prepared inputs once on CPU", flush=True)
            context = beat_study.load_context_observed(prepared, output / "input_replay_diagnostic",
                                                       config_path=configuration, device="cpu")
            without_backend = lambda value: {key: item for key, item in value.items() if key != "backend"}
            require(without_backend(context["identity"]) == without_backend(specification["identity"]["context"]),
                    "Input/source identity differs beyond the requested CPU diagnostic backend")
            beat_study.runs.guard_output(output, context, study)
            started_fit = beat_engine._read_sealed(diagnostic_path.parent / "started.json")
            train = context["partitions"]["train"]
            require(started_fit["partitions"]["train"]["ids"] == list(train.ids)
                    and started_fit["partitions"]["train"]["subjects"] == list(train.subjects)
                    and started_fit["partitions"]["train"]["inputs_sha256"] == beat_engine.partition_sha256(train),
                    "Original fit training partition differs")
            phase = "single_epoch_prefix_sampling"
            context_generator, beat_generator = make_data_generator(seed), make_beat_generator(seed)
            context_generator.set_state(recorded["generator_epoch_start"].cpu())
            beat_generator.set_state(recorded["beat_generator_epoch_start"].cpu())
            batches = iter(epoch_beat_batches(train, context_generator=context_generator,
                beat_generator=beat_generator, batch_size=64, device="cpu"))
            count = step - (epoch - 1) * 46
            prefix, reconstructed, before_context, before_beats = [], None, None, None
            for index in range(count):
                before_context = context_generator.get_state().clone()
                before_beats = beat_generator.get_state().clone()
                reconstructed = next(batches)
                digest = engine.batch_sha256(reconstructed)
                absolute_step = (epoch - 1) * 46 + index + 1
                prefix.append({"step": absolute_step, "actual_sha256": digest,
                    "expected_sha256": canonical["batch_hashes"][absolute_step - 1],
                    "canonical_exact": digest == canonical["batch_hashes"][absolute_step - 1]})
                print(f"Input-only batch {index + 1}/{count}, step {absolute_step}: canonical_exact={prefix[-1]['canonical_exact']}", flush=True)
            phase = "same_replay_comparison"
            rng_checks = {"context_before": torch.equal(before_context, recorded["generator_before_batch"]),
                "beats_before": torch.equal(before_beats, recorded["beat_generator_before_batch"]),
                "context_after": torch.equal(context_generator.get_state(), recorded["generator_after_batch"]),
                "beats_after": torch.equal(beat_generator.get_state(), recorded["beat_generator_after_batch"])}
            fields = compare_fields(reconstructed, recorded["batch"])
            reconstructed_hash, captured_hash = engine.batch_sha256(reconstructed), engine.batch_sha256(recorded["batch"])
            tensor_path = output / "reconstructed_batch.pt"
            with tensor_path.open("xb") as stream:
                torch.save({"batch": reconstructed, "generator_before_batch": before_context,
                    "beat_generator_before_batch": before_beats,
                    "generator_after_batch": context_generator.get_state().clone(),
                    "beat_generator_after_batch": beat_generator.get_state().clone(), "prefix": prefix}, stream)
            receipt = {"identity": identity, "status": "diagnostic_complete", "created_utc": beat_study.utc_now(),
                "context_identity": context["identity"], "single_context_load": True,
                "generated_batches": count, "prefix": prefix, "rng_matches_captured": rng_checks,
                "expected_sha256": recorded["expected"], "recorded_actual_sha256": recorded["actual"],
                "saved_captured_hash_now": captured_hash, "reconstructed_sha256": reconstructed_hash,
                "reconstructed_matches_canonical": reconstructed_hash == recorded["expected"],
                "reconstructed_matches_saved_capture": reconstructed_hash == captured_hash,
                "ids_match_captured": reconstructed["ids"] == recorded["batch"]["ids"],
                "recording_ids": list(reconstructed["ids"]), "field_comparison": fields,
                "different_fields": [key for key, value in fields.items()
                    if not value.get("field_present_in_both") or not value.get("hashes_equal", value.get("equal", False))],
                "automatic_retry": False, "recovery_decision": None, "root_cause_established": False,
                "limitations": ["This is one CPU input-only replay using saved epoch-start sampling RNGs. It does not recreate the intervening GPU training workload.",
                    "A successful input replay is evidence for comparison, not proof that the intermittent cause is resolved."],
                "files": beat_study.inventory(output)}
            require(identity["script_sha256"] == hash_file(Path(__file__)), "Diagnostic source changed")
            atomic_json(output / "diagnostic.json", beat_study.seal(receipt))
            print(f"Diagnostic complete: different_fields={receipt['different_fields']}, RNG={rng_checks}", flush=True)
            return receipt
        except BaseException as error:
            atomic_json(output / "failure.json", beat_study.seal({"identity": identity, "status": "failed",
                "phase": phase, "created_utc": beat_study.utc_now(), "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(), "automatic_retry": False,
                "files": beat_study.inventory(output)}))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--incident-number", type=int, default=5)
    args = parser.parse_args()
    diagnose(args.output, study=args.study, incident_number=args.incident_number)
