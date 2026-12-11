#!/usr/bin/env python3
"""Measure native prediction independence from order, batch size and other records.

Run from any directory with only this extracted package and the official test
MAT files. No training data, labels, historical caches or reference predictions
are used. Numerical backend drift is reported separately from exact extraction
and elementwise postprocessing checks.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/finalist_mpl")

import numpy as np
import pandas as pd

from pipeline import classical, neural
from pipeline.common import METHODS, combine, load_config, write_json
from pipeline.preprocessing import RawDataset, extract_dataset


def subset(raw, indices):
    """Select only the specified independent records; retain their exact order."""
    indices = np.asarray(indices, dtype=np.int64)
    frame = raw.frame.iloc[indices].copy().reset_index(drop=True)
    return RawDataset(frame, {name: values[indices].copy() for name, values in raw.templates.items()},
                      {rid: raw.beats[rid] for rid in frame.ID},
                      {"verification_subset": True, "record_ids": frame.ID.tolist()})


def comparisons(actual, expected, atol, rtol):
    result = {}
    for key, _, _ in METHODS:
        left, right = np.asarray(actual[key]), np.asarray(expected[key])
        if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError(f"Invalid prediction shape/values for {key}")
        delta = np.abs(left - right)
        allowed = atol + rtol * np.abs(right)
        result[key] = {"exact": bool(np.array_equal(left, right)),
                       "max_abs_difference_mmhg": float(delta.max()),
                       "mean_abs_difference_mmhg": float(delta.mean()),
                       "values_outside_tolerance": int(np.count_nonzero(delta > allowed)),
                       "within_tolerance": bool((delta <= allowed).all())}
    return result


def evaluate(raw, model_dir, config, device, batch_size):
    c = classical.predict(raw, model_dir)
    n = neural.predict(raw, model_dir, device=device, batch_size=batch_size)
    return combine(c, n, config)


def check_raw_equal(single, expected):
    if "sbp" in single.frame or "dbp" in single.frame:
        raise ValueError("Singleton test extraction exposed target columns")
    pd.testing.assert_frame_equal(single.frame, expected.frame, check_dtype=False,
                                  check_exact=True, check_like=True)
    for name in expected.templates:
        if not np.array_equal(single.templates[name], expected.templates[name]):
            raise ValueError(f"Singleton extraction changed {name} templates")
    for rid in expected.ids:
        left, right = single.beats[rid], expected.beats[rid]
        if left.keys() != right.keys():
            raise ValueError("Singleton beat schema changed")
        for name in right:
            equal = (np.array_equal(left[name], right[name], equal_nan=True)
                     if isinstance(right[name], np.ndarray) else left[name] == right[name])
            if not equal:
                raise ValueError(f"Singleton extraction changed {rid}/{name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=PACKAGE / "model_weights")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--cache-dir", type=Path, help="Optional raw-only preprocessing cache")
    parser.add_argument("--output", type=Path, required=True, help="JSON verification report")
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-6)
    parser.add_argument("--require-tolerance", action="store_true",
                        help="Exit nonzero if native batch arithmetic exceeds the stated tolerance")
    args = parser.parse_args()
    if not np.isfinite([args.atol, args.rtol]).all() or min(args.atol, args.rtol) < 0:
        parser.error("Tolerances must be finite and nonnegative")
    started = time.perf_counter()
    device = neural.configure_backend(args.device)
    config = load_config(args.model_dir)
    raw = extract_dataset(args.data_root, "test", cache_dir=args.cache_dir)
    if len(raw.ids) != 401 or "sbp" in raw.frame or "dbp" in raw.frame:
        raise ValueError("This full-test verification requires 401 unlabelled official recordings")
    representatives = {}
    for index, rid in enumerate(raw.ids):
        count = int(np.count_nonzero(raw.beats[rid]["effective_mask"]))
        category = "unavailable" if count == 0 else ("partial" if count < 32 else "full")
        representatives.setdefault(category, {"index": index, "record_id": rid, "effective_beats": count})
    if set(representatives) != {"full", "partial", "unavailable"}:
        raise ValueError("Official test inputs must cover full, partial and unavailable beat cases")
    chosen = [representatives[category]["index"] for category in ("full", "partial", "unavailable")]
    print("Native predictions for all 401 test records, batch size 128", flush=True)
    baseline = evaluate(raw, args.model_dir, config, device, 128)
    print("Native predictions for reversed 401-record order, batch size 128", flush=True)
    reverse = evaluate(subset(raw, np.arange(len(raw.ids) - 1, -1, -1)),
                       args.model_dir, config, device, 128)
    reverse = {name: value[::-1] for name, value in reverse.items()}
    checks = {"reversed_full401": comparisons(reverse, baseline, args.atol, args.rtol)}
    selected = subset(raw, chosen)
    print("Representative full/partial/unavailable records: batch sizes 1 and 128", flush=True)
    small128 = evaluate(selected, args.model_dir, config, device, 128)
    small1 = evaluate(selected, args.model_dir, config, device, 1)
    checks["representative_batch1_vs128"] = comparisons(small1, small128, args.atol, args.rtol)
    checks["representative_subset_vs_full401"] = comparisons(
        small128, {name: value[chosen] for name, value in baseline.items()}, args.atol, args.rtol)
    singleton_rows = {key: [] for key, _, _ in METHODS}
    raw_checks = {}
    for position, category in enumerate(("full", "partial", "unavailable")):
        rid = representatives[category]["record_id"]
        print(f"Independent raw singleton extraction and inference: {category} {rid}", flush=True)
        # No preprocessing cache is supplied: only this record is extracted
        # afresh from its subject's MAT file, with target access disabled.
        single = extract_dataset(args.data_root, "test", record_ids=[rid])
        check_raw_equal(single, subset(selected, [position]))
        raw_checks[category] = {"record_id": rid, "features_templates_beats_exact": True,
                               "records_extracted": len(single.ids), "targets_present": False}
        result = evaluate(single, args.model_dir, config, device, 1)
        for name in singleton_rows:
            singleton_rows[name].append(result[name][0])
    singleton = {name: np.stack(rows) for name, rows in singleton_rows.items()}
    checks["fresh_raw_singletons_vs_selected_batch1"] = comparisons(singleton, small1, args.atol, args.rtol)
    checks["fresh_raw_singletons_vs_full401"] = comparisons(
        singleton, {name: value[chosen] for name, value in baseline.items()}, args.atol, args.rtol)

    # Check every output transformation independently of model arithmetic.
    rowwise = {key: [] for key, _, _ in METHODS}
    for index in range(len(raw.ids)):
        result = combine(baseline["lightgbm"][index:index + 1],
                         baseline["fusionnet"][index:index + 1], config)
        for name in rowwise:
            rowwise[name].append(result[name][0])
    post = comparisons({name: np.stack(values) for name, values in rowwise.items()},
                       baseline, 0.0, 0.0)
    if not all(value["exact"] for value in post.values()):
        raise ValueError("Output transformations depend on other records")
    numeric_passed = all(value["within_tolerance"] for group in checks.values() for value in group.values())
    report = {
        "schema_version": 1, "structural_independence_passed": True,
        "native_numeric_tolerance_passed": numeric_passed,
        "records": len(raw.ids), "device": str(device), "atol": args.atol, "rtol": args.rtol,
        "representatives": representatives, "raw_singleton_extraction": raw_checks,
        "native_prediction_checks": checks, "all_five_postprocessing_singletons_exact": post,
        "training_data_read": False, "test_labels_read": False, "reference_predictions_read": False,
        "elapsed_seconds": time.perf_counter() - started,
        "interpretation": "Raw singleton extraction and rowwise output arithmetic are checked exactly. Native model arithmetic may vary with batch shape and backend; every difference and tolerance failure is reported without prediction replacement.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(json.dumps({"report": str(args.output), "structural_independence_passed": True,
                      "native_numeric_tolerance_passed": numeric_passed,
                      "elapsed_seconds": report["elapsed_seconds"]}, indent=2), flush=True)
    if args.require_tolerance and not numeric_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
