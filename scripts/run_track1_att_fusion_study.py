#!/usr/bin/env python3
"""Run or verify the frozen six-fit attention-fusion development comparison."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bp_monitor_att_fusion.study import main


if __name__ == "__main__":
    main()
