"""Fresh 32-epoch upstream FusionNet fits under the developed-model recipe.

The original network's parameters and computation are preserved. The shared
M2 sampler supplies modality masks, so dropout is applied once, with the same
data RNG as the developed fusion models. Inference calls the original forward.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from bp_monitor_att_fusion import engine, exploration_engine as recovery
from bp_monitor_att_fusion.data import PreparedPartition, _transform_arrays
from bp_monitor_att_fusion.sampling import epoch_batches, make_data_generator
from bp_monitor_hybrid.runtime import load_upstream
from .classical_utils import ROOT, hash_file, metrics, read_json, write_json
from .neural_comparison import score_policy

PARTITIONS = ("train", "validation")
SEEDS = (0, 1, 2)
DEFAULT_CONFIG = ROOT / "configs/methods/report_matched_training_v1.json"


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hash_file(path)}


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def prepare(config):
    """Reuse accepted training-only statistics and cached waveforms, no MAT IO."""
    upstream = load_upstream(resolve(config["data_root"]))
    state = read_json(resolve(config["preprocessing"]))
    split = read_json(resolve(config["pins"]["split"]["path"]))
    cache = resolve(config["cache"])
    frame = pd.read_csv(cache / "features.csv", dtype={"pid": str, "med_type": str})
    frame = pd.concat([frame, pd.DataFrame({
        "male": frame.sex.astype(str).str.startswith("m").astype(int),
        "bmi": frame.weight / (frame.height / 100) ** 2,
        "med_his_yes": frame.med_his.astype(str).str.startswith("y").astype(int),
        "med_today_yes": frame.med_today.astype(str).str.startswith("y").astype(int),
        "med_type_num": pd.to_numeric(frame.med_type, errors="coerce"),
    }), pd.DataFrame(np.nan, index=frame.index,
        columns=[key for key in upstream.common.SIGNAL if key not in frame])], axis=1)
    if not frame.ID.is_unique:
        raise ValueError("Duplicate cached recording IDs")
    lookup = {rid: i for i, rid in enumerate(frame.ID)}
    partitions, canonical = {}, {}
    with np.load(resolve(config["historical_predictions"]), allow_pickle=False) as accepted:
        for part in PARTITIONS:
            for field in ("ids", "subjects", "targets", "rounds"):
                canonical[part + "_" + field] = accepted[part + "_" + field].copy()
    with np.load(cache / "templates.npz", allow_pickle=False) as templates:
        for part in PARTITIONS:
            ids = split[part + "_ids"]
            index = [lookup[rid] for rid in ids]
            rows = frame.iloc[index].reset_index(drop=True)
            if (ids != canonical[part + "_ids"].tolist()
                    or rows.pid.tolist() != canonical[part + "_subjects"].tolist()
                    or not np.array_equal(rows[["sbp", "dbp"]].to_numpy(), canonical[part + "_targets"])
                    or not np.array_equal(rows["round"].to_numpy(), canonical[part + "_rounds"])):
                raise ValueError("Cache identity/labels differ from accepted split")
            waves = {key: np.asarray(templates[key][index], dtype=np.float32)
                     for key in ("ppg", "ecg", "acc")}
            arrays = _transform_arrays(upstream, rows, waves, state)
            partitions[part] = PreparedPartition(part, tuple(ids), tuple(rows.pid), arrays)
    if set(partitions["train"].subjects) & set(partitions["validation"].subjects):
        raise ValueError("Subject overlap")
    return upstream, state, partitions, canonical


def forward_sampled(model, batch):
    """Original four-token forward with externally sampled availability masks."""
    inputs = {"tab": batch["tab"], "ppg": batch["ppg_morph"],
              "ecg": torch.cat([batch["ecg_r"], batch["ppg_r"]], dim=1), "acc": batch["acc"]}
    tokens = []
    for index, (name, column) in enumerate(zip(model.modalities, (0, 1, 2, 4))):
        token = (model.enc[name](inputs[name], batch["acc_sc"]) if name == "acc"
                 else model.enc[name](inputs[name]))
        present = batch["present"][:, column:column + 1].to(token.dtype)
        tokens.append(present * token + (1 - present) * model.missing[index])
    tokens = torch.stack(tokens, dim=1)
    mixed = model.mixer(torch.cat([model.cls.expand(len(tokens), -1, -1),
                                   tokens + model.type_emb], dim=1))
    return model.head(torch.cat([mixed[:, 0], tokens.flatten(1)], dim=1))


def predict(model, partition, state, device):
    model.eval()
    views = []
    with torch.no_grad():
        for view in range(5):
            values = []
            for start in range(0, len(partition.ids), 512):
                data = partition.arrays
                batch = {key: data[key][start:start + 512].to(device)
                         for key in ("tab", "acc_sc", "ecg_ok")}
                batch.update({key: data[key][start:start + 512, view].to(device)
                              for key in ("ppg", "ecg", "acc")})
                values.append(model(batch).cpu().numpy())
            views.append(np.concatenate(values))
    result = np.mean(np.stack(views), axis=0) * np.float32(12) + np.asarray(state["bp_center"], np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite prediction")
    return result


def fit_seed(seed, output, upstream, state, partitions, canonical, backend, config_hash):
    run = output / f"seed{seed}"
    run.mkdir(exist_ok=True)
    engine.seed_everything(seed)
    device = backend["device"]
    model = upstream.fusion.FusionNet(309, 7).to(device)
    optimizer, scheduler = recovery.build_optimizer(model, max_lr=.002, total_steps=1472)
    generator = make_data_generator(seed)
    history, epoch_predictions, best = [], {}, float("inf")
    best_epoch, start_epoch = 0, 1
    latest = run / "latest.pt"
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=False)
        if saved["config_sha256"] != config_hash:
            raise ValueError("Resume configuration changed")
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history, epoch_predictions = saved["history"], saved["epoch_predictions"]
        best, best_epoch = saved["best_score"], saved["best_epoch"]
        start_epoch = saved["epoch"] + 1
        recovery._restore_rng(saved["rng"], generator)
    for epoch in range(start_epoch, 33):
        started, total, count = time.monotonic(), 0., 0
        model.train()
        for batch in epoch_batches(partitions["train"], generator=generator, batch_size=64, device=device):
            optimizer.zero_grad(set_to_none=True)
            loss = engine.weighted_loss(forward_sampled(model, batch), batch["y"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            scheduler.step()
            n = len(batch["ids"])
            total += float(loss.detach()) * n
            count += n
        predictions = {part: predict(model, partitions[part], state, device) for part in PARTITIONS}
        scores = {part: metrics(canonical[part + "_targets"], predictions[part]) for part in PARTITIONS}
        score = scores["validation"]["weighted_MAE"]
        selected = score < best - 1e-9
        checkpoint = {"model_state_dict": recovery._cpu_state(model), "seed": seed,
                      "epoch": epoch, "config_sha256": config_hash}
        if selected:
            best, best_epoch = score, epoch
            recovery._atomic_torch(run / "best.pt", checkpoint)
        for part in PARTITIONS:
            epoch_predictions[f"epoch{epoch}_{part}"] = predictions[part]
        history.append({"epoch": epoch, "augmented_training_weighted_mae_mmhg": total / count * 12,
                        **scores, "selected": selected, "updates": scheduler.last_epoch,
                        "elapsed_seconds": time.monotonic() - started})
        recovery._atomic_torch(latest, {**checkpoint, "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "rng": recovery._rng_state(generator),
            "history": history, "epoch_predictions": epoch_predictions,
            "best_score": best, "best_epoch": best_epoch})
        write_json(run / "history.json", {"seed": seed, "best_epoch": best_epoch, "epochs": history})
        print(f"seed={seed} epoch={epoch}/32 validation_WMAE={score:.6f} best_epoch={best_epoch} seconds={history[-1]['elapsed_seconds']:.1f}", flush=True)
    final = torch.load(latest, map_location="cpu", weights_only=False)
    recovery._atomic_torch(run / "final.pt", {key: final[key] for key in
                          ("model_state_dict", "seed", "epoch", "config_sha256")})
    np.savez_compressed(run / "epoch_predictions.npz", **epoch_predictions)
    # Saved epoch predictions are the authoritative model-selection outputs.
    # Checkpoint forward replay is deliberately deferred until all three fits.
    return {f"{policy}_seed{seed}_{part}": epoch_predictions[f"epoch{epoch}_{part}"]
            for policy, epoch in (("selected", best_epoch), ("final", 32)) for part in PARTITIONS}, best_epoch


def run(output, config_path=DEFAULT_CONFIG, device="cuda:0"):
    output, config_path = Path(output).resolve(), Path(config_path).resolve()
    if (output / "complete.json").exists():
        raise ValueError("Completed runs are immutable; use verifier or a new output")
    config = read_json(config_path)
    for pin in config["pins"].values():
        if hash_file(resolve(pin["path"])) != pin["sha256"]:
            raise ValueError("Changed pinned input: " + pin["path"])
    output.mkdir(parents=True, exist_ok=True)
    config_hash = hash_file(config_path)
    if (output / "config.json").exists() and read_json(output / "config.json") != config:
        raise ValueError("Run configuration changed")
    write_json(output / "config.json", config)
    backend = engine.configure_backend(device)
    write_json(output / "environment.json", backend)
    upstream, state, partitions, canonical = prepare(config)
    write_json(output / "preprocessing.json", state)
    np.savez(output / "prepared_inputs.npz", **{f"{part}__{key}": value.numpy()
             for part, partition in partitions.items() for key, value in partition.arrays.items()})
    predictions, epochs = dict(canonical), {}
    for seed in SEEDS:
        values, epochs[str(seed)] = fit_seed(seed, output, upstream, state, partitions, canonical, backend, config_hash)
        predictions.update(values)
    candidate = {"name": "Original attention FusionNet (matched 32 epochs)", "architecture_id": "N02",
                 "condition_id": "matched_32epoch_lr0.002", "seeds": list(SEEDS),
                 "main_policy": "best_validation_selected", "epochs": {"main": epochs, "final": {str(s): 32 for s in SEEDS}}}
    for policy, prefix in (("main", "selected"), ("final", "final")):
        values = {part: np.stack([predictions[f"{prefix}_seed{s}_{part}"] for s in SEEDS]) for part in PARTITIONS}
        candidate[policy], means = score_policy(values, SEEDS, {p: canonical[p + "_targets"] for p in PARTITIONS})
        predictions.update({f"{prefix}_ensemble_{part}": means[part] for part in PARTITIONS})
    np.savez_compressed(output / "predictions.npz", **predictions)
    write_json(output / "metrics.json", {"study": config["study"], "candidates": {"N02-02": candidate}})
    write_json(output / "source_manifest.json", {"config": reference(config_path), "pins": config["pins"],
        "per_seed": {str(seed): {key: reference(output / f"seed{seed}" / name) for key, name in
            (("history", "history.json"), ("best", "best.pt"), ("final", "final.pt"))} for seed in SEEDS}})
    write_json(output / "complete.json", {"schema_version": 1, "status": "complete", "study": config["study"],
        "files": {str(path.relative_to(output)): hash_file(path) for path in sorted(output.rglob("*")) if path.is_file()}})
    print(candidate["main"]["ensemble"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run(args.output, args.config, args.device)
