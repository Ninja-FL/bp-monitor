#!/usr/bin/env python3
"""Saved-prediction updated-LightGBM/Mean-Beats comparison; no fitting or inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bp_monitor_att_fusion.updated_gbm_mean_beats import DEFAULT_CONFIG, run, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream-root", type=Path, help="Relocated immutable upstream snapshot directory")
    parser.add_argument("--verify-only", action="store_true", help="Verify saved artifacts without recalculation")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.config, args.output, upstream_root=args.upstream_root)
    print(json.dumps({"status": result["status"], "method": result["method"], "files": len(result["files"])}))


if __name__ == "__main__":
    main()
