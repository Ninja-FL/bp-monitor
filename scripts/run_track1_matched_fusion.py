#!/usr/bin/env python3
"""Train the three matched FusionNet seeds using repository-relative data paths."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bp_monitor_report.matched_fusion import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path,
                        default=ROOT / "configs/methods/report_matched_training_v2.json")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run(args.output, args.config, args.device)


if __name__ == "__main__":
    main()
