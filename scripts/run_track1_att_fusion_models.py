#!/usr/bin/env python3
"""Model commands for M3/M4, separate from the immutable M2 preparation CLI."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bp_monitor_att_fusion.model_runs import main


if __name__ == "__main__":
    main()
