#!/usr/bin/env python3
"""Ordinary Mean Beats training with separate optional numerical diagnostics."""
import argparse
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bp_monitor_att_fusion import mean_beat_final_v2 as pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "train", "finalize", "study"):
        item = sub.add_parser(name)
        item.add_argument("--run", type=Path, required=True)
        item.add_argument("--resume", action="store_true")
        item.add_argument("--device", default="cuda")
    for name in ("predict", "diagnose"):
        item = sub.add_parser(name)
        item.add_argument("--run", type=Path, required=True)
        item.add_argument("--output", type=Path, required=True)
        if name == "predict":
            item.add_argument("--device", default="cuda")
    item = sub.add_parser("verify")
    item.add_argument("--run", type=Path, required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    function = pipeline.verify_completed if command == "verify" else getattr(pipeline, command)
    result = function(**args)
    print(f"{command}: {result['status']}", flush=True)


if __name__ == "__main__":
    main()
