#!/usr/bin/env python3
"""Run the supplied CNN–BiLSTM with progress bars and local experiment records.

Defaults preserve the official model, loss, target constants and training settings.
An optional subject-held-out split is an adapted baseline, not an exact reproduction.
Run with --help for options. Requires the project's bp-monitor Conda environment.
"""

import argparse
import csv
from datetime import datetime
import hashlib
from importlib import metadata
import json
import logging
import math
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
from scipy.io import loadmat
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_ROOT = PROJECT_ROOT / "data/bhi-2026-data-challenge-competition-track1"
LOGGER = logging.getLogger("track1-baseline")


def timestamp():
    return datetime.now(ZoneInfo("Europe/London")).isoformat(timespec="seconds")


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_rows(path, rows, fields):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def split_subjects(subjects, val_fraction, seed):
    """Partition sorted subject IDs before selecting any recordings."""
    subjects = sorted(subjects)
    if not subjects:
        raise ValueError("No training subject files found.")
    if not 0 <= val_fraction < 1:
        raise ValueError("--val-fraction must be in [0, 1).")
    if val_fraction == 0:
        return subjects, []
    count = max(1, math.ceil(len(subjects) * val_fraction))
    if count >= len(subjects):
        raise ValueError("The validation split leaves no training subjects.")
    order = np.random.default_rng(seed).permutation(len(subjects))
    validation = {subjects[i] for i in order[:count]}
    return ([s for s in subjects if s not in validation],
            [s for s in subjects if s in validation])


def target_statistics(paths):
    """Compute record-weighted [DBP, SBP] population statistics from training only."""
    targets = []
    for path in paths:
        cuff = np.asarray(loadmat(path, variable_names=["sbpdbp"])["sbpdbp"], dtype=float)
        cuff = cuff.reshape(-1, 2)
        targets.append(((cuff[:-1] + cuff[1:]) / 2)[:, ::-1])
    values = np.concatenate(targets)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Missing or non-finite training BP targets.")
    std = values.std(axis=0)
    # A tiny diagnostic dataset can have constant targets; avoid a zero output scale.
    return values.mean(axis=0).tolist(), np.where(std > 0, std, 1.0).tolist()


class NonSingletonBatchSampler:
    """Shuffle every record once and merge a trailing singleton into the prior batch.

    The model's demographic BatchNorm cannot train on a single example. No records
    are dropped; only the final batch can be one larger than the requested size.
    """

    def __init__(self, size, batch_size, generator):
        if size < 2 or batch_size < 2:
            raise ValueError("Training requires at least two records and batch size >= 2.")
        self.size, self.batch_size, self.generator = size, batch_size, generator

    def __iter__(self):
        order = torch.randperm(self.size, generator=self.generator).tolist()
        batches = [order[i:i + self.batch_size] for i in range(0, self.size, self.batch_size)]
        if len(batches[-1]) == 1:
            batches[-2].extend(batches.pop())
        yield from batches

    def __len__(self):
        count = math.ceil(self.size / self.batch_size)
        return count - int(self.size % self.batch_size == 1)


class MetricAccumulator:
    """Record-weighted SmoothL1 and MAEs; network coordinates are [DBP, SBP]."""

    def __init__(self):
        self.count = 0
        self.loss_sum = 0.0
        self.absolute_error = np.zeros(2, dtype=float)

    def update(self, predictions, targets, loss):
        count = len(targets)
        self.count += count
        self.loss_sum += float(loss) * count
        self.absolute_error += (predictions.detach() - targets).abs().double().sum(0).cpu().numpy()

    def result(self):
        if self.count == 0:
            raise ValueError("Cannot score an empty dataset.")
        dbp, sbp = (self.absolute_error / self.count).tolist()
        return {"records": self.count, "loss": self.loss_sum / self.count,
                "sbp_mae": sbp, "dbp_mae": dbp, "weighted_mae": 0.6 * sbp + 0.4 * dbp}


def seed_worker(_worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def run_epoch(model, loader, device, epoch, epochs, optimizer, batch_writer,
              batch_handle, progress, log_every):
    training = optimizer is not None
    phase = "train" if training else "val"
    model.train(training)
    metrics, predictions_rows = MetricAccumulator(), []
    start = time.perf_counter()
    with tqdm(loader, desc=f"Epoch {epoch}/{epochs} {phase}", unit="batch",
              dynamic_ncols=True, disable=not progress) as bar:
        with torch.set_grad_enabled(training):
            for batch, (signals, labels, demos, _, ids, _) in enumerate(bar, 1):
                signals, labels, demos = [x.to(device, non_blocking=True)
                                          for x in (signals, labels, demos)]
                if not all(torch.isfinite(x).all().item() for x in (signals, labels, demos)):
                    raise ValueError(f"Non-finite input/target in {phase} batch {batch}.")
                if training:
                    optimizer.zero_grad(set_to_none=True)
                # The supplied basebps are zeros: do not activate personal calibration.
                _, prediction = model(signals, demos=demos)
                loss = torch.nn.functional.smooth_l1_loss(prediction, labels)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError(f"Non-finite loss in {phase} batch {batch}.")
                if training:
                    loss.backward()
                    optimizer.step()
                metrics.update(prediction, labels, loss.item())
                current = metrics.result()
                elapsed = time.perf_counter() - start
                batch_writer.writerow({"epoch": epoch, "phase": phase, "batch": batch,
                                       "batch_records": len(labels), "batch_loss": loss.item(),
                                       **current, "elapsed_seconds": elapsed})
                batch_handle.flush()
                bar.set_postfix(loss=f"{current['loss']:.3f}",
                                wMAE=f"{current['weighted_mae']:.3f}",
                                refresh=False)
                if batch % log_every == 0 or batch == len(loader):
                    LOGGER.info("epoch=%d %s batch=%d/%d records=%d loss=%.4f "
                                "SBP_MAE=%.4f DBP_MAE=%.4f weighted_MAE=%.4f elapsed=%.1fs",
                                epoch, phase, batch, len(loader), current["records"],
                                current["loss"], current["sbp_mae"], current["dbp_mae"],
                                current["weighted_mae"], elapsed)
                if not training:
                    for record_id, pred, target in zip(ids, prediction.detach().cpu().tolist(),
                                                      labels.cpu().tolist()):
                        predictions_rows.append({"ID": record_id, "True_SBP": target[1],
                                                 "True_DBP": target[0], "Predicted_SBP": pred[1],
                                                 "Predicted_DBP": pred[0]})
    return metrics.result(), predictions_rows


def write_submission(path, ids, predictions, sample_submission):
    """Validate ID coverage, preserve sample order, and convert DBP/SBP coordinates."""
    predictions = np.asarray(predictions, dtype=float)
    if predictions.shape != (len(ids), 2) or not np.isfinite(predictions).all():
        raise ValueError("Submission predictions must be finite [DBP, SBP] pairs.")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate prediction IDs.")
    with sample_submission.open(newline="") as handle:
        expected = [row["ID"] for row in csv.DictReader(handle)]
    if len(set(expected)) != len(expected) or set(ids) != set(expected):
        raise ValueError("Prediction IDs do not exactly match Sample_Submission.csv.")
    lookup = dict(zip(ids, predictions))
    rows = [{"ID": record_id, "Predicted_SBP": round(float(lookup[record_id][1]), 1),
             "Predicted_DBP": round(float(lookup[record_id][0]), 1)} for record_id in expected]
    write_rows(path, rows, ["ID", "Predicted_SBP", "Predicted_DBP"])
    return len(rows)


def save_checkpoint(path, model, optimizer, epoch, config, metrics):
    temporary = path.with_suffix(".tmp")
    torch.save({"model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(), "epoch": epoch,
                "config": config, "metrics": metrics,
                "output_order": ["DBP", "SBP"]}, temporary)
    temporary.replace(path)


def plot_history(history, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, metric, label in zip(axes, ["loss", "weighted_mae"],
                                   ["Smooth L1 loss (mmHg inputs)", "Weighted MAE (mmHg)"]):
        axis.plot([r["epoch"] for r in history], [r[f"train_{metric}"] for r in history],
                  marker="o", label="Training (during updates)")
        if history[0][f"val_{metric}"] is not None:
            axis.plot([r["epoch"] for r in history], [r[f"val_{metric}"] for r in history],
                      marker="o", label="Held-out subjects")
        axis.set(xlabel="Epoch", ylabel=label)
        axis.grid(alpha=0.3)
        axis.legend()
    fig.tight_layout()
    fig.savefig(destination, dpi=140)
    plt.close(fig)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=OFFICIAL_ROOT,
                        help="Directory containing train/, test/ and Sample_Submission.csv")
    parser.add_argument("--run-dir", type=Path, help="New output directory; existing directories are refused")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--val-fraction", type=float, default=0.0,
                        help="Fraction of training subjects held out; default 0 preserves full-training baseline")
    parser.add_argument("--skip-predict", action="store_true", help="Do not generate test predictions")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm bars; retain text and CSV logs")
    parser.add_argument("--log-every", type=int, default=25, help="Write a text progress summary every N batches")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 2 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("epochs >= 1, batch-size >= 2, and finite lr > 0 are required")
    if not 0 <= args.val_fraction < 1 or args.num_workers < 0 or args.log_every < 1 or not 0 <= args.seed < 2 ** 63 - 1:
        parser.error("Require val-fraction in [0,1), num-workers >= 0, log-every >= 1, seed in [0, 2**63-1)")
    return args


def run(args, run_dir, summary):
    sys.path.insert(0, str(OFFICIAL_ROOT))
    from Baseline import BiLSTM_BP, BP_MEAN, BP_STD
    from Data_Loader import MISSION1BP_Dataset

    data_root = args.data_root.resolve()
    train_files = sorted((data_root / "train").glob("*.mat"))
    test_files = sorted((data_root / "test").glob("*.mat"))
    if set(p.stem for p in train_files) & set(p.stem for p in test_files):
        raise ValueError("Training and test subject filenames overlap.")
    if not args.skip_predict and (not test_files or not (data_root / "Sample_Submission.csv").is_file()):
        raise ValueError("Test MAT files and Sample_Submission.csv are required unless --skip-predict is set.")
    train_subjects, val_subjects = split_subjects([p.stem for p in train_files], args.val_fraction, args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable. Check GPU access or use --device cpu.")
    random.seed(args.seed)
    np.random.seed(args.seed % (2 ** 32))
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    LOGGER.info("Run directory: %s", run_dir)
    LOGGER.info("Device: %s%s", device,
                f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
    LOGGER.info("Indexing labelled training recordings...")
    dataset = MISSION1BP_Dataset(str(data_root / "train"), with_target=True)
    train_set, val_set = set(train_subjects), set(val_subjects)
    train_indices = [i for i, (p, _) in enumerate(dataset.index) if Path(p).stem in train_set]
    val_indices = [i for i, (p, _) in enumerate(dataset.index) if Path(p).stem in val_set]
    if val_subjects and not val_indices:
        raise ValueError("Held-out subjects contain no labelled recordings.")
    generator = torch.Generator().manual_seed(args.seed)
    sampler = NonSingletonBatchSampler(len(train_indices), args.batch_size, generator)
    loader_options = {"num_workers": args.num_workers, "pin_memory": device.type == "cuda",
                      "worker_init_fn": seed_worker,
                      "generator": torch.Generator().manual_seed(args.seed + 1)}
    if args.num_workers:
        loader_options.update(multiprocessing_context="spawn", persistent_workers=True)
    train_loader = DataLoader(Subset(dataset, train_indices), batch_sampler=sampler, **loader_options)
    val_loader = (DataLoader(Subset(dataset, val_indices), batch_size=args.batch_size,
                             shuffle=False, **loader_options) if val_indices else None)
    mean, std = (target_statistics([data_root / "train" / f"{s}.mat" for s in train_subjects])
                 if val_subjects else (BP_MEAN, BP_STD))
    model = BiLSTM_BP(in_channels=17, demo_dim=4).to(device)
    with torch.no_grad():
        model.bp_mean.copy_(torch.tensor(mean, device=device))
        model.bp_std.copy_(torch.tensor(std, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    source_dir = run_dir / "source"
    source_dir.mkdir()
    source_hashes = {}
    for path in [Path(__file__).resolve(), OFFICIAL_ROOT / "Baseline.py", OFFICIAL_ROOT / "Data_Loader.py"]:
        shutil.copy2(path, source_dir / path.name)
        source_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                              capture_output=True, text=True, check=False)
    config = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "data_root": str(data_root), "run_dir": str(run_dir), "device": str(device),
              "started_at": summary["started_at"], "timezone": "Europe/London",
              "mode": "subject-held-out adapted baseline" if val_subjects else "supplied full-training baseline",
              "optimizer": "Adam", "loss": "SmoothL1Loss (equal target weights, beta=1)",
              "metric": "0.6 * SBP_MAE + 0.4 * DBP_MAE (record weighted)",
              "target_order": ["DBP", "SBP"], "bp_mean": mean, "bp_std": std,
              "normalization": "training-subject targets only" if val_subjects else "supplied constants",
              "train_subjects": len(train_subjects), "val_subjects": len(val_subjects),
              "train_records": len(train_indices), "val_records": len(val_indices),
              "parameters": sum(p.numel() for p in model.parameters()),
              "git_head": git_head.stdout.strip() if git_head.returncode == 0 else None,
              "source_sha256": source_hashes,
              "training_metrics": "Accumulated before each update, with dropout active; not held-out scores",
              "reproducibility": "Seeded run; bitwise equality across hardware/software is not guaranteed"}
    write_json(run_dir / "config.json", config)
    write_json(run_dir / "environment.json", {
        "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "packages": dict(sorted((d.metadata["Name"], d.version) for d in metadata.distributions())),
        "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None})
    write_json(run_dir / "splits.json", {"seed": args.seed, "train": train_subjects,
                                        "val": val_subjects, "test": [p.stem for p in test_files]})
    write_rows(run_dir / "data_manifest.csv", [{"file": str(p.relative_to(data_root)),
                "bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
                for p in train_files + test_files], ["file", "bytes", "mtime_ns"])
    LOGGER.info("%s; train=%d subjects/%d records, val=%d subjects/%d records; seed=%d",
                config["mode"], len(train_subjects), len(train_indices), len(val_subjects), len(val_indices), args.seed)
    LOGGER.info("epochs=%d batch_size=%d lr=%g workers=%d; target order=[DBP, SBP]",
                args.epochs, args.batch_size, args.lr, args.num_workers)
    if not val_subjects:
        LOGGER.info("No validation split: training metrics do not estimate performance on unseen subjects.")
    summary.update({"mode": config["mode"], "train_records": len(train_indices),
                    "val_records": len(val_indices), "best_epoch": None, "best_val_weighted_mae": None})
    history, best = [], math.inf
    metric_names = ["loss", "sbp_mae", "dbp_mae", "weighted_mae"]
    epoch_fields = ["epoch", "learning_rate", "epoch_seconds", "cuda_peak_memory_mb"] + [
        f"{phase}_{name}" for phase in ["train", "val"] for name in ["records"] + metric_names]
    batch_fields = ["epoch", "phase", "batch", "batch_records", "batch_loss", "records"] + metric_names + ["elapsed_seconds"]
    with (run_dir / "batches.csv").open("w", newline="") as batch_handle, \
         (run_dir / "epochs.csv").open("w", newline="") as epoch_handle:
        batch_writer = csv.DictWriter(batch_handle, fieldnames=batch_fields)
        epoch_writer = csv.DictWriter(epoch_handle, fieldnames=epoch_fields)
        batch_writer.writeheader()
        epoch_writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            start = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            train_metrics, _ = run_epoch(model, train_loader, device, epoch, args.epochs, optimizer,
                                         batch_writer, batch_handle, not args.no_progress, args.log_every)
            val_metrics, val_rows = ({name: None for name in ["records"] + metric_names}, [])
            if val_loader is not None:
                val_metrics, val_rows = run_epoch(model, val_loader, device, epoch, args.epochs, None,
                                                  batch_writer, batch_handle, not args.no_progress, args.log_every)
            row = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"],
                   "epoch_seconds": time.perf_counter() - start,
                   "cuda_peak_memory_mb": torch.cuda.max_memory_allocated() / 1024 ** 2 if device.type == "cuda" else None,
                   **{f"train_{k}": v for k, v in train_metrics.items()},
                   **{f"val_{k}": v for k, v in val_metrics.items()}}
            epoch_writer.writerow(row)
            epoch_handle.flush()
            history.append(row)
            save_checkpoint(run_dir / "last.pt", model, optimizer, epoch, config, row)
            if val_loader is not None and val_metrics["weighted_mae"] < best:
                best = val_metrics["weighted_mae"]
                save_checkpoint(run_dir / "best.pt", model, optimizer, epoch, config, row)
                write_rows(run_dir / "best_val_predictions.csv", val_rows,
                           ["ID", "True_SBP", "True_DBP", "Predicted_SBP", "Predicted_DBP"])
                summary.update(best_epoch=epoch, best_val_weighted_mae=best)
                LOGGER.info("New best validation weighted MAE: %.4f mmHg (epoch %d)", best, epoch)
            summary.update(epochs_completed=epoch, last_epoch=row)
            write_json(run_dir / "summary.json", summary)
            LOGGER.info("Epoch %d completed in %.1fs; checkpoint saved", epoch, row["epoch_seconds"])
    plot_history(history, run_dir / "learning_curves.png")

    if not args.skip_predict:
        checkpoint_name = "best.pt" if val_loader is not None else "last.pt"
        checkpoint = torch.load(run_dir / checkpoint_name, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        LOGGER.info("Indexing unlabelled test recordings, then predicting using %s...", checkpoint_name)
        test_dataset = MISSION1BP_Dataset(str(data_root / "test"), with_target=False)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, **loader_options)
        ids, predictions = [], []
        with torch.inference_mode():
            for signals, _, demos, _, record_ids, _ in tqdm(test_loader, desc="Test predictions", unit="batch",
                                                            dynamic_ncols=True, disable=args.no_progress):
                _, prediction = model(signals.to(device, non_blocking=True), demos=demos.to(device, non_blocking=True))
                ids.extend(record_ids)
                predictions.extend(prediction.cpu().tolist())
        count = write_submission(run_dir / "final_submission.csv", ids, predictions,
                                 data_root / "Sample_Submission.csv")
        summary.update(prediction_checkpoint=checkpoint_name, test_predictions=count)
        LOGGER.info("Saved %d test predictions, verified against sample submission IDs. Test MAE is unavailable.", count)


def main(argv=None):
    args = parse_args(argv)
    run_dir = (args.run_dir or PROJECT_ROOT / "runs" / (
        "baseline_" + datetime.now(ZoneInfo("Europe/London")).strftime("%Y%m%d_%H%M%S_%f"))).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    # Log timestamps use London time even if the execution host uses another timezone.
    formatter.converter = lambda seconds: datetime.fromtimestamp(seconds, ZoneInfo("Europe/London")).timetuple()
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False
    handlers = [logging.FileHandler(run_dir / "run.log"), logging.StreamHandler(sys.stderr)]
    for handler in handlers:
        handler.setFormatter(formatter)
        LOGGER.addHandler(handler)
    start = time.perf_counter()
    summary = {"status": "running", "started_at": timestamp(), "epochs_completed": 0}
    write_json(run_dir / "summary.json", summary)
    try:
        with logging_redirect_tqdm(loggers=[LOGGER]):
            run(args, run_dir, summary)
        summary["status"] = "completed"
        LOGGER.info("Finished. Training records: %s", run_dir)
    except BaseException as error:
        summary.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                       error=f"{type(error).__name__}: {error}")
        LOGGER.exception("Run stopped. Completed-epoch checkpoints and flushed metrics remain in %s", run_dir)
        raise
    finally:
        summary.update(finished_at=timestamp(), duration_seconds=time.perf_counter() - start)
        write_json(run_dir / "summary.json", summary)
        for handler in handlers:
            LOGGER.removeHandler(handler)
            handler.close()


if __name__ == "__main__":
    main()
