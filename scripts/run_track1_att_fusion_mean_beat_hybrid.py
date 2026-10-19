#!/usr/bin/env python3
"""CPU-only M6 saved-prediction pipeline comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bp_monitor_att_fusion.mean_beat_hybrid import DEFAULT_CONFIG, run, verify_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream-run", type=Path)
    parser.add_argument("--beat-study", type=Path)
    parser.add_argument("--beat-report", type=Path)
    parser.add_argument("--verify-only", action="store_true", help="Checksum-verify completed output without rewriting it")
    args = parser.parse_args()
    if args.verify_only:
        value = verify_output(args.output)
        print(json.dumps({"status": value["status"], "files": len(value["files"])}))
    else:
        value = run(args.config, args.output, upstream_run=args.upstream_run,
                    beat_study=args.beat_study, beat_report=args.beat_report)
        print(json.dumps({"method": value["method"], "primary": value["contrasts"]["blend_round_corrected"]}))


if __name__ == "__main__":
    main()
