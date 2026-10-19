#!/usr/bin/env python3
"""Run BS3 beat models without modifying the accepted BS2 interface."""
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bp_monitor_att_fusion.beat_model_runs import main


if __name__ == "__main__":
    main()
