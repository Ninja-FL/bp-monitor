#!/usr/bin/env python3
"""Run the separately identified M5 CLS-only readout comparison."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bp_monitor_att_fusion.readout_study import main

if __name__ == "__main__":
    main()
