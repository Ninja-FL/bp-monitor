#!/usr/bin/env python3
"""Run frozen Phase4 postprocessing and paired subject bootstrap; no inference."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_report.final_analysis import main

if __name__ == "__main__":
    main()
