#!/usr/bin/env python3
"""Render verified raw classical results for report-comparison Phase 2."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_report.classical_reporting import report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Completed Phase 2 run directory")
    parser.add_argument("--verification", required=True, type=Path,
                        help="Passed independent verification.json for this exact run")
    parser.add_argument("--output", required=True, type=Path, help="New report directory")
    arguments = parser.parse_args()
    print(json.dumps(report(arguments.run, arguments.verification, arguments.output), indent=2))


if __name__ == "__main__":
    main()
