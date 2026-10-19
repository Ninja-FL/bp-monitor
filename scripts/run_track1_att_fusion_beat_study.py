#!/usr/bin/env python3
"""Execute the fixed BS4 development comparison; no automatic retries."""
import faulthandler
import os
from pathlib import Path
import sys

faulthandler.enable(all_threads=True)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bp_monitor_att_fusion.beat_study import main

if __name__ == "__main__":
    main()
