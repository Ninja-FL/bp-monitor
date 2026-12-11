#!/usr/bin/env python3
"""Render aggregate tables and PNG/PDF figures from verified Phase 4 analysis."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_report.final_reporting import render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--raw-run", type=Path, default=ROOT / "results/track1/report_comparison_v1/20261022_raw")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = render(args.analysis, args.verification, args.raw_run, args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
