#!/usr/bin/env python3
"""Recompute matched-recipe raw selection from accepted prediction exports."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_report.matched_comparison import main

if __name__ == "__main__":
    main()
