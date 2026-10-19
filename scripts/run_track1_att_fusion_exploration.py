#!/usr/bin/env python3
"""Run the separately configured M4 learning-rate and duration exploration."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_att_fusion.exploration import main

if __name__ == "__main__":
    main()
