#!/usr/bin/env python3
"""Consolidate/replay accepted neural conditions; never fit models."""
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bp_monitor_report.neural_existing import main

if __name__ == "__main__":
    main()
