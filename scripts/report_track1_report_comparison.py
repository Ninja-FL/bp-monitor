#!/usr/bin/env python3
"""Render the independently accepted raw DNN and hybrid comparison."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bp_monitor_report.neural_reporting import main

if __name__ == "__main__":
    main()
