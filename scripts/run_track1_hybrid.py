#!/usr/bin/env python3
"""Run the isolated upstream hybrid reproduction on the frozen development split."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bp_monitor_hybrid.experiment import main

if __name__ == "__main__":
    raise SystemExit(main())
