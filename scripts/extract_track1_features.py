#!/usr/bin/env python3
"""Extract reproducible Track 1 features from an installed package or checkout."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bp_monitor.experiments.extract import main


if __name__ == "__main__":
    raise SystemExit(main())
