#!/usr/bin/env python3
"""Recover N01 seeds43/44 on the frozen split, reusing accepted seed42."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_report.neural_baseline import main

if __name__ == "__main__":
    main()
