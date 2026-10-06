#!/usr/bin/env python3
"""Verify a completed CNN–BiLSTM validation run without modifying it."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bp_monitor.experiments.baseline_validation import main


if __name__ == "__main__":
    main()
