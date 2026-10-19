#!/usr/bin/env python3
"""Extract, prepare or replay the frozen BS2 individual-beat inputs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))

from bp_monitor_att_fusion.beat_cache import extract_cache
from bp_monitor_att_fusion.beat_preparation import prepare,verify
from bp_monitor_att_fusion.beat_runtime import DEFAULT_CONFIG


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    for command in ("extract","prepare","verify"):
        p = sub.add_parser(command)
        p.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
        p.add_argument("--data-root",type=Path)
        p.add_argument("--parent-cache",type=Path)
        p.add_argument("--split",type=Path)
        p.add_argument("--output",type=Path,required=True)
        p.add_argument("--diagnostic-only",action="store_true",help="Quarantine inputs for verification only; never authorize model training")
        if command == "extract":
            p.add_argument("--pilot-subjects",type=int,default=0)
            p.add_argument("--workers",type=int,default=1)
            p.add_argument("--incident-review",type=Path,help="Checksum-bound technical review of rejected executions; requires --resume")
            p.add_argument("--resume",action="store_true")
        else:
            p.add_argument("--beat-cache",type=Path,required=command=="prepare")
            if command == "prepare":
                p.add_argument("--resume",action="store_true")
            else:
                p.add_argument("--bundle",type=Path,required=True)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(4)
    options = dict(config_path=args.config,data_root=args.data_root,parent_cache=args.parent_cache,split_path=args.split,
                   diagnostic_only=args.diagnostic_only)
    if args.command == "extract":
        result = extract_cache(args.output,resume=args.resume,pilot_subjects=args.pilot_subjects,workers=args.workers,incident_review=args.incident_review,**options)
    elif args.command == "prepare":
        result = prepare(args.output,beat_cache=args.beat_cache,resume=args.resume,**options)
    else:
        result = verify(args.bundle,args.output,beat_cache=args.beat_cache,**options)
    print(json.dumps({"command":args.command,"status":result["status"],"diagnostic_only":args.diagnostic_only,"output":str(args.output.resolve()),
                      "training_performed":False},indent=2))


if __name__ == "__main__":
    main()
