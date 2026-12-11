#!/usr/bin/env python3
"""Run Phase 2 of the three-family report on the frozen development split."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bp_monitor_report.classical_training import main

if __name__ == "__main__":
    main()
