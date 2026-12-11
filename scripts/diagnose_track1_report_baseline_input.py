#!/usr/bin/env python3
"""Bounded N01 input-only decoding diagnostic; never constructs or fits a model."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset, get_worker_info

from bp_monitor_report import neural_baseline as baseline


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


class AnnotatedDataset(Dataset):
    def __init__(self, dataset, output):
        self.dataset, self.output = dataset, Path(output)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        info = get_worker_info()
        worker = info.id if info else -1
        path, segment = self.dataset.index[index]
        item = {"worker": worker, "dataset_index": index, "path": str(path),
                "record_id": f"subject_{Path(path).stem}_{segment}", "segment": segment,
                "event": "decode_started", "time": time.time()}
        destination = self.output / f"worker_{worker}.jsonl"
        with destination.open("a") as handle:
            handle.write(json.dumps(item) + "\n")
        try:
            value = self.dataset[index]
            item.update(event="decode_completed", time=time.time(),
                        signal_shape=list(value[0].shape), finite=bool(torch.isfinite(value[0]).all()))
            with destination.open("a") as handle:
                handle.write(json.dumps(item) + "\n")
            return value
        except BaseException as error:
            item.update(event="decode_failed", time=time.time(), error=repr(error), traceback=traceback.format_exc(),
                        file_sha256=baseline.hash_file(path))
            with destination.open("a") as handle:
                handle.write(json.dumps(item) + "\n")
            raise RuntimeError(f"Input decode failed: worker={worker} index={index} ID={item['record_id']} path={path}: {error}") from error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(0, 4), default=4)
    parser.add_argument("--single-only", action="store_true")
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    failed = ROOT / "results/track1/report_neural_v1/20261022_baseline"
    source = output / "source"
    shutil.copytree(failed / "seeds/seed43/source", source, ignore=shutil.ignore_patterns("__pycache__"))
    manifest = baseline.read_json(baseline.SPLIT)
    preflight = baseline.read_json(failed / "preflight.json")
    save(output / "diagnostic_configuration.json", {"training": False, "model_construction": False,
         "seed": 43, "batch_size": 16, "max_batches": 32, "workers": args.workers,
         "failed_attempt": str(failed), "failed_attempt_failure": baseline.reference(failed / "failure.json"),
         "source_sha256": baseline.SOURCE_HASHES, "script": baseline.reference(__file__)})
    with baseline.archived_modules(source) as (_, loader_module, runner):
        dataset = loader_module.MISSION1BP_Dataset(str(baseline.DATA_ROOT / "train"), with_target=True)
        indices = baseline.partition_indices(dataset, manifest)["train"]
        batches = list(runner.NonSingletonBatchSampler(len(indices), 16, torch.Generator().manual_seed(43)))[:32]
        inventory = []
        for number, batch in enumerate(batches, 1):
            records = []
            for position in batch:
                index = indices[position]
                path, segment = dataset.index[index]
                records.append({"training_position": position, "dataset_index": index, "path": path,
                                "record_id": f"subject_{Path(path).stem}_{segment}", "segment": segment})
            inventory.append({"batch": number, "expected_worker": (number - 1) % 4, "records": records})
        save(output / "first32_batch_inventory.json", inventory)
        # Explicit fresh-process comparison for the failed batch, not a hidden
        # loader retry. It never changes data, skips a record, or invokes a fit.
        fresh = []
        for record in inventory[25]["records"]:
            path = Path(record["path"])
            expected = preflight["raw_training_file_sha256"]["train/" + path.name]
            current = baseline.hash_file(path)
            item = {**record, "expected_sha256": expected, "actual_sha256": current,
                    "hash_matches": current == expected}
            try:
                values = loader_module.load_subject_segments(str(path), with_target=True)
                sample = values[record["segment"] - 1]
                item.update(status="decoded", segments=len(values), shape=list(sample["signals"].shape),
                            finite=bool(np.isfinite(sample["signals"]).all()),
                            signal_sha256=hashlib.sha256(sample["signals"].tobytes()).hexdigest(),
                            target=sample["labels"].astype(float).tolist())
            except BaseException as error:
                item.update(status="failed", error=repr(error), traceback=traceback.format_exc())
            fresh.append(item)
            save(output / "batch26_fresh_single_decodes.json", fresh)
        if args.single_only:
            result = {"status": "completed", "mode": "fresh_single_batch26", "new_model_fits": 0,
                      "decoded": sum(item["status"] == "decoded" for item in fresh), "records": len(fresh)}
            save(output / "result.json", result)
            print(json.dumps(result), flush=True)
            return
        baseline.seed_everything(43, torch.device("cpu"))
        wrapped = AnnotatedDataset(dataset, output)
        options = {"num_workers": args.workers, "pin_memory": False,
                   "worker_init_fn": runner.seed_worker, "generator": torch.Generator().manual_seed(44)}
        if args.workers:
            options.update(multiprocessing_context="spawn", persistent_workers=True)
        loader = DataLoader(Subset(wrapped, indices), batch_sampler=batches, **options)
        completed = []
        result = {"status": "running", "new_model_fits": 0}
        save(output / "result.json", result)
        try:
            for number, (signals, labels, demos, _, ids, _) in enumerate(loader, 1):
                expected = [record["record_id"] for record in inventory[number - 1]["records"]]
                if list(ids) != expected:
                    raise ValueError("Shuffled batch identity mismatch")
                completed.append({"batch": number, "ids": list(ids), "signals_finite": bool(torch.isfinite(signals).all()),
                                  "targets_finite": bool(torch.isfinite(labels).all()), "demos_finite": bool(torch.isfinite(demos).all())})
                save(output / "completed_batches.json", completed)
                print(f"Input-only batch {number}/32 decoded", flush=True)
            result.update(status="completed", completed_batches=len(completed))
        except BaseException as error:
            result.update(status="failed", completed_batches=len(completed), error=repr(error), traceback=traceback.format_exc())
        finally:
            # No optimizer or model ever exists in this process or its workers.
            del loader
            save(output / "result.json", result)
        print(json.dumps({key: value for key, value in result.items() if key != "traceback"}), flush=True)


if __name__ == "__main__":
    main()
