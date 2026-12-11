#!/usr/bin/env python3
"""Refit the fixed final recipes on all 900 labelled competition subjects."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from pipeline import classical, neural
from pipeline.common import pipeline_config, sha256, write_json
from pipeline.preprocessing import extract_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory; packaged weights are never overwritten")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda", "auto"])
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Output directory is nonempty; use a new directory")
    neural.configure_backend(args.device)
    started = time.perf_counter()
    raw = extract_dataset(args.data_root, split="train", cache_dir=args.output_dir / "training_cache")
    if len(raw.frame) != 3620 or raw.frame.pid.nunique() != 900:
        raise ValueError("Expected all 900 labelled subjects / 3620 training recordings")
    medians = np.median(raw.frame[["sbp", "dbp"]].to_numpy(np.float64), axis=0)
    if not np.array_equal(medians, [115.0, 74.5]):
        raise ValueError("Training target medians differ from the approved dataset")
    print("Training LightGBM with nested subject-level out-of-fold auxiliary fits", flush=True)
    c = classical.train(raw, args.output_dir)
    print("Training three Mean Beats models: 11 epochs of the fixed 32-epoch schedule", flush=True)
    n = neural.train(raw, args.output_dir, device=args.device)
    write_json(args.output_dir / "pipeline.json", pipeline_config(medians.tolist()))
    manifests = {name: sha256(args.output_dir / name) for name in
                 ("pipeline.json", "classical/parameters.json", "neural/manifest.json")}
    write_json(args.output_dir / "training_run.json", {
        "status": "complete", "training_subjects": 900, "training_recordings": 3620,
        "test_data_read": False, "external_pretraining": False, "model_manifests": manifests,
        "elapsed_seconds": time.perf_counter() - started,
        "lightgbm_manifest": "classical/parameters.json", "neural_manifest": "neural/manifest.json",
        "preprocessing_provenance": "training_cache/manifest.json"})
    print(f"Training complete. Use inference.py --model-dir {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
