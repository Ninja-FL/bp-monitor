#!/usr/bin/env python3
"""Independently check harmonized raw or final saved-array analysis."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bp_monitor_report.matched_analysis_verify import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("raw", "final"), required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.run, args.output, args.stage), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
