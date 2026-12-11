#!/usr/bin/env python3
"""Reproduce all five final methods directly from raw test recordings."""
from __future__ import annotations

import argparse
import importlib.metadata
from pathlib import Path
import platform
import time

import numpy as np

from pipeline import classical, neural
from pipeline.common import (PACKAGE, combine, load_config, official_order, sha256,
                             write_json, write_predictions)
from pipeline.preprocessing import extract_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Competition root or directory of test MAT files")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=PACKAGE / "model_weights")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    started = time.perf_counter()
    config = load_config(args.model_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw = extract_dataset(args.data_root, split="test", cache_dir=args.output_dir / "cache")
    if "sbp" in raw.frame or "dbp" in raw.frame:
        raise ValueError("Inference must not receive BP target columns")
    print("Evaluating frozen LightGBM ensemble", flush=True)
    c = classical.predict(raw, args.model_dir)
    print(f"Evaluating frozen five-view FusionNet ensemble on {args.device}", flush=True)
    n = neural.predict(raw, args.model_dir, device=args.device, batch_size=args.batch_size)
    order, order_source = official_order(args.data_root, raw.ids)
    ids = [raw.ids[index] for index in order]
    predictions = combine(c[order], n[order], config)
    files = write_predictions(args.output_dir, ids, predictions)
    # New, unrounded outputs enable transparent numerical checks. They are not
    # inputs to any model and are never read by inference.py on subsequent runs.
    np.savez_compressed(args.output_dir / "predictions.npz", ids=np.asarray(ids), **predictions)
    packages = {name: importlib.metadata.version(name) for name in
                ("numpy", "pandas", "scipy", "torch", "lightgbm", "scikit-learn")}
    report = {"records": len(ids), "subjects": int(raw.frame.pid.nunique()),
              "unavailable_beat_records": raw.provenance["unavailable_beat_records"],
              "device_requested": args.device, "device_used": str(neural.configure_backend(args.device)),
              "batch_size": args.batch_size, "python": platform.python_version(), "packages": packages,
              "elapsed_seconds": time.perf_counter() - started, "id_order": order_source,
              "training_data_read": False, "test_labels_read": False,
              "reference_predictions_read": False, "configuration": config,
              "model_manifests": {name: sha256(args.model_dir / name) for name in
                                  ("pipeline.json", "classical/parameters.json", "neural/manifest.json")},
              "files": files, "final_submission_sha256": sha256(args.output_dir / "final_submission.csv")}
    write_json(args.output_dir / "inference_run.json", report)
    print(f"Wrote all five methods and final_submission.csv for {len(ids)} recordings in {report['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
