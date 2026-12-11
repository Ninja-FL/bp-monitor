#!/usr/bin/env python3
"""Assemble accepted three-seed DNN/classical predictions and raw blends."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bp_monitor_report.neural_comparison import main

if __name__ == "__main__":
    main()
