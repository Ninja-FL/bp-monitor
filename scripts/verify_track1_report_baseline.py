#!/usr/bin/env python3
"""Independently replay all selected/final CNN checkpoints without fitting."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_report.neural_baseline_verify import verify


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root", type=Path)
    args = parser.parse_args(argv)
    result = verify(args.run, args.output, device=args.device, data_root=args.data_root)
    print(json.dumps({key: result[key] for key in ("status", "run", "model_forward_passes", "max_prediction_difference",
                                                  "numerical_warning_count", "training_attempt_totals",
                                                  "startup_failures_without_fitting")}, indent=2))


if __name__ == "__main__":
    main()
