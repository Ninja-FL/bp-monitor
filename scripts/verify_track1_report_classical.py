#!/usr/bin/env python3
"""Independently replay a completed report-classical run without fitting."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_report.classical_verify import verify


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = verify(args.run, args.output)
    print(json.dumps({key: result[key] for key in
                      ("status", "run", "max_prediction_difference", "fit_counts")}, indent=2))


if __name__ == "__main__":
    main()
