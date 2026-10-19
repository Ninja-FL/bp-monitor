#!/usr/bin/env python3
"""Refit the frozen Mean Beats hybrid or reproduce its saved test submissions."""
import argparse
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bp_monitor_att_fusion import mean_beat_final as pipeline


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    study = sub.add_parser("study")
    study.add_argument("--run", type=Path, required=True)
    study.add_argument("--config", type=Path, default=pipeline.CONFIG)
    study.add_argument("--workers", type=int, default=4)
    study.add_argument("--resume", action="store_true")
    study.add_argument("--incident-review", type=Path)
    predict = sub.add_parser("predict")
    predict.add_argument("--run", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--device", default="cuda")
    verify = sub.add_parser("verify")
    verify.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "study":
        result = pipeline.study(args.run, config_path=args.config, workers=args.workers,
                                resume=args.resume, incident_review=args.incident_review)
    elif args.command == "predict":
        result = pipeline.predict(args.run, args.output, device=args.device)
    else:
        result = pipeline.verify_completed(args.run)
    print(f"{args.command}: {result['status']}", flush=True)
