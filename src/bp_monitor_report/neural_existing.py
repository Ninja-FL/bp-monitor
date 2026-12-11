"""Export the fifteen accepted neural conditions without fitting any model.

Historical checkpoints, selection histories, acceptance receipts and prediction
arithmetic are immutable inputs. Only seed aggregation is newly performed in
float64, after original float32 five-view predictions have been reconstructed.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .classical_utils import ROOT, array_hash, hash_file, metrics, read_json, write_json

PROTOCOL = ROOT / "dev_plans/report_comparison_v1"
SPLIT = ROOT / "reproducibility/track1/subject_holdout_80_20_seed42.json"
DEFAULT_OUTPUT = ROOT / "results/track1/report_neural_v1/20261022_existing"
PARENT_CACHE = ROOT / "data/processed/track1/hybrid_upstream/f746ab28e8401e7d538bb82906e7c9b96823f74d1fba91f52c5233b0379d5d72"
DEFAULT_DATA_ROOT = ROOT / "data/bhi-2026-data-challenge-competition-track1"
PARTITIONS = ("train", "validation")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def resolve(path):
    path = Path(path)
    return (path if path.is_absolute() else ROOT / path).resolve()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def earliest_best(scores):
    """The historical improvement tolerance, not a fresh argmin selection."""
    scores = np.asarray(scores, dtype=np.float64)
    require(scores.ndim == 1 and len(scores) > 0 and np.isfinite(scores).all(), "Invalid validation history")
    chosen = 0
    for index in range(1, len(scores)):
        if scores[chosen] - scores[index] > 1e-9:
            chosen = index
    return chosen + 1


def align(values, source_ids, canonical_ids):
    source_ids, canonical_ids = list(map(str, source_ids)), list(map(str, canonical_ids))
    require(len(source_ids) == len(set(source_ids)) and len(canonical_ids) == len(set(canonical_ids)), "Duplicate recording IDs")
    require(set(source_ids) == set(canonical_ids), "Recording population differs")
    values = np.asarray(values)
    require(values.shape == (len(source_ids), 2) and np.isfinite(values).all(), "Invalid prediction/target array")
    lookup = {key: index for index, key in enumerate(source_ids)}
    return values[[lookup[key] for key in canonical_ids]]


def canonical_inputs():
    split = read_json(SPLIT)
    frame = pd.read_csv(PARENT_CACHE / "features.csv", dtype={"ID": str, "pid": str, "med_type": str})
    require(frame.ID.is_unique, "Duplicate source recording IDs")
    indexed = frame.set_index("ID", drop=False)
    result = {}
    for part, count, subjects in (("train", 2896, 720), ("validation", 724, 180)):
        rows = indexed.loc[split[part + "_ids"]]
        result[part] = {"ids": rows.ID.to_numpy(dtype=str), "subjects": rows.pid.to_numpy(dtype=str),
                        "targets": rows[["sbp", "dbp"]].to_numpy(dtype=np.float64)}
        require(len(rows) == count and rows.pid.nunique() == subjects and set(rows.pid) == set(split[part + "_subjects"]), "Frozen split differs")
        require(np.isfinite(result[part]["targets"]).all(), "Nonfinite BP targets")
    for key in ("ids", "subjects"):
        require(not set(result["train"][key]) & set(result["validation"][key]), "Partition overlap")
    return result


class Bindings:
    """Bind files to the frozen Phase 1 audit or an already bound manifest."""
    def __init__(self, audit):
        self.expected = {str(resolve(item["path"])): item["sha256"] for item in audit["files"] if item.get("exists")}
        self.files = {}

    def file(self, path, expected=None):
        path = resolve(path)
        frozen = self.expected.get(str(path), self.files.get(str(path)))
        require(frozen is not None or expected is not None, f"No historical binding for {path}")
        actual = hash_file(path)
        require((frozen is None or actual == frozen) and (expected is None or actual == expected), f"Historical file changed: {path}")
        self.files[str(path)] = actual
        return {"path": str(path), "sha256": actual}

    def manifest(self, path, expected=None):
        ref = self.file(path, expected)
        value = read_json(ref["path"])
        for name, checksum in value.get("files", {}).items():
            if isinstance(checksum, str) and len(checksum) == 64:
                child = (Path(ref["path"]).parent / name).resolve()
                require(child.is_relative_to(Path(ref["path"]).parent), "Unsafe historical manifest file")
                self.expected.setdefault(str(child), checksum)
        self.sources(value)
        return value

    def sources(self, value):
        if isinstance(value, dict):
            for key, child in value.items():
                if isinstance(child, str) and len(child) == 64 and key.startswith(("src/", "scripts/", "configs/", "reproducibility/")):
                    self.file(key, child)
                else:
                    self.sources(child)
        elif isinstance(value, list):
            for child in value:
                self.sources(child)


def _accepted_train(receipt, artifact, checkpoint, epoch, manifest_digest):
    """Require prior independent clean-train replay for this exact fit/policy."""
    path = resolve(artifact["manifest"]).parent
    if "replays" in receipt:  # BS4 binds fit identity inside every replay.
        key = f"{path.parent.name}/{path.name}/{checkpoint.stem}"
        replay = receipt["replays"][key]
        require(replay["status"] == "passed" and replay["epoch"] == epoch
                and replay["final_or_best_predictions_exact"] and replay["five_view_arithmetic_exact"]
                and replay["identity"]["fit_manifest_sha256"] == manifest_digest,
                "Prior BS4 acceptance does not bind this checkpoint")
        return {"key": key, "exact": True, "fit_manifest_sha256": manifest_digest}
    if "m5_cls_readout" in str(path):
        key = f"cls_only/{path.parent.name}/{path.name}"
    else:
        key = "/".join(path.parts[-3:])
    require(receipt["all_saved_model_predictions_exact"]
            and receipt["model_receipts"][key]["manifest_sha256"] == manifest_digest,
            "Prior independent acceptance does not bind this fit")
    replay = receipt["checkpoint_replays"][key][checkpoint.name]["train"]
    require(replay["exact"] and replay["rows"] == 2896, "Prior clean-train replay absent")
    return {"key": key, **replay, "fit_manifest_sha256": manifest_digest}


def preflight(data_root=DEFAULT_DATA_ROOT):
    """Read-only source, checkpoint-policy and population audit; no forwards."""
    inventory = read_json(PROTOCOL / "inventory.json")
    bindings = Bindings(read_json(PROTOCOL / "artifact_audit.json"))
    canonical = canonical_inputs()
    bindings.file(SPLIT)
    cache_manifest = bindings.manifest(PARENT_CACHE / "manifest.json")
    bindings.file(PARENT_CACHE / "features.csv")
    bindings.file(PARENT_CACHE / "templates.npz")
    data_root = resolve(data_root)
    external_inputs = {name: bindings.file(data_root / name, metadata["sha256"])
                       for name, metadata in cache_manifest["identity"]["external_files"].items()}
    projection_path = data_root / "input_view.json"
    projection = None
    if projection_path.exists():
        projection = read_json(projection_path)
        for key in ("live_baseline", "archived_baseline"):
            reference = projection[key]
            bindings.file(reference["path"], reference["sha256"])
        require(projection["projected_baseline_sha256"] == external_inputs["Baseline.py"]["sha256"]
                and projection["raw_data_or_historical_artifacts_mutated"] is False,
                "Input projection identity differs")
    candidates, conditions = {}, {}
    for architecture in inventory["dnn"]["architectures"]:
        if architecture["protocol_row_id"] == "N01":
            continue
        for condition in architecture["conditions"]:
            cid = condition["report_candidate_id"]
            require(cid not in candidates and condition["seeds"] == [0, 1, 2], "Duplicate candidate or seed change")
            conditions[cid] = condition
            acceptance = [bindings.file(path) for path in condition["acceptance"]]
            receipt = read_json(acceptance[-1]["path"])
            require(receipt["status"] == "passed", "Prior independent verification did not pass")
            run = resolve(condition["run"])
            if cid == "N02-01":
                bindings.manifest(run / "development/bundle.json", receipt["bundle_sha256"])
                bindings.manifest(run / "development/models/manifest.json")
                bindings.file(run / "development/models/preprocessing.json")
            elif architecture["protocol_row_id"] in ("N07", "N08", "N09", "N10"):
                bindings.manifest(run / "study_manifest.json", receipt["identity"]["study_manifest_sha256"])
                bindings.manifest(run / "study.json")
            else:
                bindings.manifest(run / "manifest.json", receipt["study_manifest_sha256"])
            for path in condition.get("identity_artifacts", []):
                bindings.file(path)
            bindings.file(condition["config"])
            if condition.get("protocol_config"):
                bindings.file(condition["protocol_config"])
            entry = {"architecture_id": architecture["architecture_id"], "condition_id": condition["condition_id"],
                     "main_policy": condition["new_report_candidate_policy"], "seeds": [0, 1, 2],
                     "acceptance": acceptance, "per_seed": {}}
            for artifact in condition["per_seed_artifacts"]:
                seed = artifact["seed"]
                manifest_path = artifact.get("manifest", artifact["config"])
                manifest = bindings.manifest(manifest_path)
                history_path = artifact.get("history", str(resolve(manifest_path).parent / "history.json"))
                history_ref = bindings.file(history_path)
                history = read_json(history_ref["path"])
                main = condition["new_report_candidate_policy"]
                epochs = {policy: condition["policies"][policy]["epochs_by_seed"][str(seed)] for policy in (main, "final")}
                details = {"manifest": bindings.file(manifest_path), "history": history_ref,
                           "main_epoch": epochs[main], "final_epoch": epochs["final"],
                           "main_checkpoint": bindings.file(artifact["checkpoints"][main]),
                           "final_checkpoint": bindings.file(artifact["checkpoints"]["final"]),
                           "historical_predictions": {}, "accepted_train": {}}
                if main != "final":
                    rows = history["epochs"]
                    require(len(rows) == 32 and [row["epoch"] for row in rows] == list(range(1, 33)), "Incomplete epoch history")
                    chosen = earliest_best([row["validation"]["weighted_mae"] for row in rows])
                    require(chosen == epochs[main] == manifest["best_epoch"], "Historical best checkpoint differs from frozen policy")
                else:
                    rows = history if isinstance(history, list) else history["epochs"]
                    require(len(rows) == 8 and [row["epoch"] for row in rows] == list(range(1, 9)), "Fixed-eight history differs")
                for policy in dict.fromkeys((main, "final")):
                    pred = artifact["predictions"][policy]
                    details["historical_predictions"][policy] = {**pred, **bindings.file(pred["path"])}
                    if pred.get("id_path"):
                        bindings.file(pred["id_path"])
                    if main != "final":
                        details["accepted_train"][policy] = _accepted_train(receipt, artifact,
                            resolve(artifact["checkpoints"][policy]), epochs[policy], details["manifest"]["sha256"])
                entry["per_seed"][str(seed)] = details
            candidates[cid] = entry
    require(len(candidates) == 15, "Expected exactly fifteen existing condition candidates")
    observer_sources = {name: bindings.file(ROOT / "src/bp_monitor_att_fusion" / name)
                        for name in ("beat_study.py", "beat_preparation.py", "beat_model_runs.py")}
    manifest = {"schema_version": 1, "kind": "report_existing_neural_sources", "target_order": ["SBP", "DBP"],
        "protocol": {name: {"path": str(PROTOCOL / name), "sha256": hash_file(PROTOCOL / name)}
                     for name in ("inventory.json", "artifact_audit.json", "01_protocol.md", "verification.json")},
        "split": {"path": str(SPLIT), "sha256": hash_file(SPLIT)},
        "effective_data_root": {"path": str(data_root), "external_files": external_inputs,
            "policy": "Every supplied external file must exactly match the historical extraction manifest; no hash normalization or exception."},
        "input_projection": ({"manifest": {"path": str(projection_path), "sha256": hash_file(projection_path)},
                              "details": projection} if projection else None),
        "input_replay_observer": {"call": "beat_study.load_context_observed", "sources": observer_sources,
            "policy": "One native preparation call. Observe and capture same-call arrays on rejection; no retry, comparison change, or tolerance."},
        "export_sources": {str(path): hash_file(path) for path in (Path(__file__), ROOT / "scripts/export_track1_report_neural.py", Path(__file__).with_name("classical_utils.py"))},
        "candidates": candidates, "historical_files": bindings.files,
        "canonical": {part: {key: array_hash(value) for key, value in values.items()} for part, values in canonical.items()},
        "fitting_performed": False, "optimizer_updates": 0,
        "aggregation": "ascending seeds 0,1,2; float64 mean of historical float32 mmHg predictions"}
    return manifest, conditions, canonical


@contextmanager
def prohibit_updates():
    """Fail closed if an imported path accidentally attempts optimization."""
    import torch
    originals = {cls: cls.step for cls in (torch.optim.Adam, torch.optim.AdamW, torch.optim.SGD)}
    def forbidden(*args, **kwargs):
        raise RuntimeError("Model fitting is prohibited during existing-neural export")
    for cls in originals:
        cls.step = forbidden
    try:
        yield
    finally:
        for cls, method in originals.items():
            cls.step = method


def _context(group, device, data_root=DEFAULT_DATA_ROOT, diagnostic_output=None):
    if group == "upstream":
        from bp_monitor_hybrid import models, runtime
        import torch
        torch.set_num_threads(4)
        run = ROOT / "results/track1/hybrid_upstream/20261012_holdout_v1"
        upstream = runtime.load_upstream(data_root)
        frame = pd.read_csv(PARENT_CACHE / "features.csv", dtype={"pid": str, "med_type": str})
        # Exact deterministic helper columns used by historical common.load_data.
        # Apply locally rather than changing the imported module's CACHE global.
        frame = pd.concat([frame, pd.DataFrame({
            "male": frame["sex"].astype(str).str.startswith("m").astype(int),
            "bmi": frame["weight"] / (frame["height"] / 100) ** 2,
            "med_his_yes": frame["med_his"].astype(str).str.startswith("y").astype(int),
            "med_today_yes": frame["med_today"].astype(str).str.startswith("y").astype(int),
            "med_type_num": pd.to_numeric(frame["med_type"], errors="coerce"),
        }, index=frame.index), pd.DataFrame(np.nan, index=frame.index,
            columns=[name for name in upstream.common.SIGNAL if name not in frame])], axis=1)
        split = read_json(SPLIT)
        state = read_json(run / "development/models/preprocessing.json")
        result = {"upstream": upstream, "preprocessing": state, "partitions": {}, "backend": {"device": "cpu"}}
        with np.load(PARENT_CACHE / "templates.npz", allow_pickle=False) as archive:
            for part in PARTITIONS:
                indices = np.flatnonzero(frame.ID.isin(split[part + "_ids"]).to_numpy())
                rows = frame.iloc[indices]
                result["partitions"][part] = {"ids": rows.ID.tolist(), "subjects": rows.pid.tolist(),
                    "targets": rows[["sbp", "dbp"]].to_numpy(np.float64),
                    "arrays": models._prepare_arrays(upstream, rows,
                        {key: archive[key][indices] for key in ("ppg", "ecg", "acc")}, state)}
        return result
    if group == "template":
        from bp_monitor_att_fusion import exploration
        return exploration.load_context(device=device, data_root=data_root)
    if group == "readout":
        from bp_monitor_att_fusion import readout_study
        return readout_study.load_context(device=device, data_root=data_root)
    from bp_monitor_att_fusion import beat_model_runs, beat_study
    require(diagnostic_output is not None, "Beat input replay requires a same-call diagnostic destination")
    return beat_study.load_context_observed(beat_model_runs.DEFAULT_PREPARED, diagnostic_output,
        device=device, data_root=data_root)


def _group(cid):
    if cid == "N02-01":
        return "upstream"
    if cid[:3] in ("N03", "N04"):
        return "template"
    return "readout" if cid[:3] in ("N05", "N06") else "beat"


def _historical_rows(condition, context, group, canonical):
    rows = {}
    for part in PARTITIONS:
        partition = context["partitions"][part]
        ids = partition["ids"] if group == "upstream" else partition.ids
        subjects = partition["subjects"] if group == "upstream" else partition.subjects
        targets = partition["targets"] if group == "upstream" else context["targets_by_partition"][part]
        require(np.array_equal(align(targets, ids, canonical[part]["ids"]), canonical[part]["targets"]), "Historical target alignment differs")
        mapping = dict(zip(ids, subjects))
        require([mapping[key] for key in canonical[part]["ids"]] == canonical[part]["subjects"].tolist(), "Historical subject alignment differs")
        rows[part] = list(ids)
    run = resolve(condition["run"])
    if group == "beat":
        with np.load(run / "inputs.npz", allow_pickle=False) as saved:
            for part in PARTITIONS:
                require(np.array_equal(saved[part + "_ids"], rows[part]) and np.array_equal(saved[part + "_targets"], context["targets_by_partition"][part]), "Saved beat input identity differs")
    elif condition["epochs"] == 32:
        for part in PARTITIONS:
            table = pd.read_csv(run / f"rows_{part}.csv", dtype={"ID": str, "pid": str}, float_precision="round_trip")
            require(table.ID.tolist() == rows[part] and np.array_equal(table[["SBP", "DBP"]].to_numpy(), context["targets_by_partition"][part]), "Saved monitoring row order differs")
    else:
        file = run / ("development/validation_predictions.csv" if group == "upstream" else "validation_rows.csv")
        table = pd.read_csv(file, dtype={"ID": str, "pid": str}, float_precision="round_trip")
        require(table.ID.tolist() == rows["validation"], "Saved validation row order differs")
    return rows


def _checkpoint_model(path, context, group, cid, seed, epoch, policy, history, manifest):
    import torch
    from bp_monitor_att_fusion import engine
    device = context["backend"]["device"]
    if group == "upstream":
        from bp_monitor_hybrid import models
        upstream = context["upstream"]
        arrays = context["partitions"]["train"]["arrays"]
        model = upstream.fusion.FusionNet(arrays["tab"].shape[1], arrays["acc_sc"].shape[1], models.MODALITIES, "attention")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        return model.eval()
    if epoch == 8 and cid in ("N03-01", "N04-01"):
        from bp_monitor_att_fusion import model_runs
        model, _ = model_runs._read_run(path.parent, context)
        return model
    value = torch.load(path, map_location="cpu", weights_only=False)
    wanted = "final_epoch" if policy == "final" else "best_validation_weighted_mae_earliest_tie"
    require(value["epoch"] == epoch and value["seed"] == seed and value["selection"] == wanted
            and value["target_state"] == context["preprocessing"] and value["identity_sha256"] == manifest["identity_sha256"], "Checkpoint identity or selected epoch differs")
    state_hash = engine.state_dict_sha256(value["state_dict"])
    require(state_hash == history["epochs"][epoch - 1]["model_state_sha256"]
            == manifest[("final" if policy == "final" else "best") + "_state_sha256"], "Checkpoint state does not match its historical epoch")
    require(manifest["backend"] == context["backend"], "Historical forward backend differs")
    if group == "template":
        from bp_monitor_att_fusion import exploration_engine as loader
    elif group == "readout":
        from bp_monitor_att_fusion import readout_engine as loader
    else:
        from bp_monitor_att_fusion import beat_engine as loader
    return loader.load_checkpoint(path, device=device)


def _predict(model, context, group, part):
    if group == "upstream":
        from bp_monitor_hybrid import models
        return models._predict_fusion(context["upstream"], model, context["partitions"][part]["arrays"],
            context["preprocessing"]["bp_center"], device="cpu")
    from bp_monitor_att_fusion import engine, beat_engine
    predictor = beat_engine.predict if group == "beat" else engine.predict
    return predictor(model, context["partitions"][part], context["preprocessing"], device=context["backend"]["device"])


def _prediction_arrays(reference, epoch):
    path = resolve(reference["path"])
    if path.suffix == ".npy":
        return {"validation": np.load(path, allow_pickle=False)}
    with np.load(path, allow_pickle=False) as saved:
        if "train" in saved.files:
            return {part: saved[part][epoch - 1].copy() for part in PARTITIONS}
        return {"validation": saved[reference["array"]][reference["index"]].copy()}


def _atomic_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def export(output=DEFAULT_OUTPUT, *, device="cuda:0", data_root=DEFAULT_DATA_ROOT, resume=False, preflight_only=False):
    started = time.perf_counter()
    sources, conditions, canonical = preflight(data_root)
    if preflight_only:
        return {"status": "passed", "candidates": len(conditions), "checkpoint_states": 81,
                "historical_files": len(sources["historical_files"]), "optimizer_updates": 0}
    output = resolve(output)
    require(output.is_relative_to(ROOT / "results/track1/report_neural_v1"), "Use the new report-neural output namespace")
    require(not output.is_symlink(), "Output may not be a symlink")
    if output.exists() and any(output.iterdir()):
        require(resume and not (output / "complete.json").exists(), "Use a fresh destination or resume an incomplete export")
        require(read_json(output / "source_manifest.json") == sources, "Resume source identity changed")
    else:
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "source_manifest.json", sources)
    all_predictions = {f"{part}_{key}": value for part, values in canonical.items() for key, value in values.items()}
    receipts, result = {}, {}
    context, active_group = None, None
    with prohibit_updates():
        for cid, condition in conditions.items():
            group = _group(cid)
            if group != active_group:
                del context
                gc.collect()
                try:
                    context = _context(group, device, resolve(data_root), output / "input_replay_diagnostic")
                except BaseException as error:
                    write_json(output / "failure.json", {"status": "failed", "stage": group + "_context",
                        "error": f"{type(error).__name__}: {error}", "optimizer_updates": 0,
                        "completed_checkpoint_replays": len(receipts), "automatic_retry": False,
                        "source_manifest_sha256": hash_file(output / "source_manifest.json"),
                        "same_call_input_diagnostics": str(output / "input_replay_diagnostic")})
                    raise
                active_group = group
            historical_ids = _historical_rows(condition, context, group, canonical)
            candidate = sources["candidates"][cid]
            store = {policy: {part: [] for part in PARTITIONS} for policy in ("main", "final")}
            result[cid] = {"seeds": [0, 1, 2], "main_policy": condition["new_report_candidate_policy"],
                           "epochs": {policy: {} for policy in ("main", "final")}, "policies": {}}
            for artifact in condition["per_seed_artifacts"]:
                seed = artifact["seed"]
                detail = candidate["per_seed"][str(seed)]
                history, manifest = read_json(detail["history"]["path"]), read_json(detail["manifest"]["path"])
                by_policy = {}
                for label in ("main", "final"):
                    policy = condition["new_report_candidate_policy"] if label == "main" else "final"
                    epoch = detail[label + "_epoch"]
                    result[cid]["epochs"][label][str(seed)] = epoch
                    if policy in by_policy:
                        arrays = by_policy[policy]
                    else:
                        checkpoint = detail[label + "_checkpoint"]
                        stem = output / "replays" / cid / f"seed{seed}" / policy
                        npz, receipt_path = stem.with_suffix(".npz"), stem.with_suffix(".json")
                        identity = {"source_manifest_sha256": hash_file(output / "source_manifest.json"),
                            "candidate": cid, "seed": seed, "policy": policy, "epoch": epoch, "checkpoint": checkpoint}
                        if receipt_path.exists():
                            receipt = read_json(receipt_path)
                            require(resume and receipt["identity"] == identity and receipt["status"] == "passed"
                                    and receipt["predictions_sha256"] == hash_file(npz), "Resume replay identity differs")
                            with np.load(npz, allow_pickle=False) as saved:
                                arrays = {part: saved[part].copy() for part in PARTITIONS}
                        else:
                            began = time.perf_counter()
                            print(f"Replay {cid} seed{seed} {policy} epoch{epoch} on {context['backend']['device']}", flush=True)
                            model = _checkpoint_model(resolve(checkpoint["path"]), context, group, cid, seed, epoch, policy, history, manifest)
                            saved = _prediction_arrays(artifact["predictions"][policy], epoch)
                            actual = _predict(model, context, group, "validation")
                            require(actual.dtype == np.float32 and np.array_equal(actual, saved["validation"]), f"Historical validation replay differs: {cid}/seed{seed}/{policy}")
                            reused_train = "train" in saved
                            if not reused_train:
                                saved["train"] = _predict(model, context, group, "train")
                            else:
                                require(policy in detail["accepted_train"], "Train predictions lack independent acceptance")
                            arrays = {part: align(saved[part], historical_ids[part], canonical[part]["ids"]) for part in PARTITIONS}
                            require(all(array.dtype == np.float32 for array in arrays.values()), "Historical forward dtype changed")
                            _atomic_npz(npz, arrays)
                            receipt = {"status": "passed", "identity": identity, "validation_replay_exact": True,
                                "clean_train_source": "pinned_independently_replayed_historical_array" if reused_train else "saved_checkpoint_clean_forward",
                                "historical_forward_arithmetic_retained": True, "optimizer_updates": 0,
                                "backend": context["backend"], "elapsed_seconds": time.perf_counter() - began,
                                "historical_ids": historical_ids,
                                "canonical_array_hashes": {part: array_hash(value) for part, value in arrays.items()},
                                "predictions_sha256": hash_file(npz)}
                            write_json(receipt_path, receipt)
                            del model
                        receipts[f"{cid}/seed{seed}/{policy}"] = {"path": str(receipt_path), "sha256": hash_file(receipt_path), **receipt}
                        by_policy[policy] = arrays
                    for part in PARTITIONS:
                        store[label][part].append(np.asarray(arrays[part], dtype=np.float64))
            for label in ("main", "final"):
                result[cid]["policies"][label] = {"per_seed": {}, "ensemble": {}}
                for part in PARTITIONS:
                    per_seed = np.stack(store[label][part])
                    ensemble = per_seed.mean(axis=0, dtype=np.float64)
                    all_predictions[f"{cid}__{label}__per_seed_{part}"] = per_seed
                    all_predictions[f"{cid}__{label}__{part}"] = ensemble
                    result[cid]["policies"][label]["per_seed"][part] = {str(seed): metrics(canonical[part]["targets"], per_seed[seed]) for seed in (0, 1, 2)}
                    result[cid]["policies"][label]["ensemble"][part] = metrics(canonical[part]["targets"], ensemble)
    require(len(receipts) == 81, "Checkpoint replay accounting differs")
    # Recheck every consumed immutable file after all forwards, before accepting.
    for path, expected in sources["historical_files"].items():
        require(hash_file(path) == expected, f"Historical input changed during export: {path}")
    _atomic_npz(output / "predictions.npz", all_predictions)
    write_json(output / "metrics.json", {"schema_version": 1, "target_order": ["SBP", "DBP"], "candidates": result})
    write_json(output / "replay.json", {"status": "passed", "optimizer_updates": 0, "checkpoints": receipts,
        "checkpoint_states": len(receipts), "new_clean_train_forward_states": 9, "historical_clean_train_states_reused": 72})
    complete = {"schema_version": 1, "status": "complete", "run": str(output), "kind": "report_existing_neural_export",
        "candidates": list(conditions), "checkpoint_states": 81, "optimizer_updates": 0,
        "elapsed_seconds": time.perf_counter() - started,
        "files": {name: hash_file(output / name) for name in ("source_manifest.json", "predictions.npz", "metrics.json", "replay.json")}}
    write_json(output / "complete.json", complete)
    verification = {"status": "passed", "run": str(output), "complete_sha256": hash_file(output / "complete.json"),
        "optimizer_updates": 0, "checks": {"all_81_checkpoint_validation_replays_exact": True,
            "historical_checkpoint_selection_preserved": True, "historical_sources_unchanged": True,
            "train_and_validation_canonical_order": True, "float64_seed_ensembles": True,
            "all_15_unique_candidates_including_final_supplements": True}}
    write_json(output / "verification.json", verification)
    return verification


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(export(args.output, device=args.device, data_root=args.data_root,
                            resume=args.resume, preflight_only=args.preflight), indent=2))


if __name__ == "__main__":
    main()
