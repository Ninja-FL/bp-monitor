#!/usr/bin/env python3
"""Audit the official Track 1 download; emit aggregate statistics only.

Requires NumPy and SciPy. Test targets are never loaded: test variables are
inventoried with whosmat, and only data/DemoInfo are requested from loadmat.
This describes the data, not model performance or clinical validity.
"""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.io import loadmat, whosmat


PPG = [f"PPG_{colour}_{position}" for colour in ("IR", "R", "G", "B")
       for position in (1, 2, 3, 4)]
SIGNALS = PPG + ["ECG", "Acc_x", "Acc_y", "Acc_z"]
NUMERIC_DEMOS = ("age", "height", "weight", "testCount")
CATEGORICAL_DEMOS = ("sex", "medicationHis", "medicationToday", "medicationType", "testArm")


def fields(value):
    return list(getattr(value, "_fieldnames", []))


def text_value(value):
    if isinstance(value, np.ndarray):
        return "" if value.size == 0 else text_value(value.ravel()[0])
    return str(value).strip()


def summary(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not x.size:
        return {"count": 0}
    q = np.percentile(x, [0, 5, 25, 50, 75, 95, 100])
    return {"count": int(x.size), "mean": float(x.mean()), "std_population": float(x.std()),
            **dict(zip(("min", "p05", "p25", "median", "p75", "p95", "max"), map(float, q)))}


def correlation(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3 or np.std(x[valid]) == 0 or np.std(y[valid]) == 0:
        return None
    return float(np.corrcoef(x[valid], y[valid])[0, 1])


def signal_counter():
    return {"present_records": 0, "missing_records": 0,
            "shapes": Counter(), "dtypes": Counter(), "nonfinite_values": 0,
            "constant_records": 0, "all_zero_records": 0,
            "sample_count": 0, "raw_min": None, "raw_max": None}


def audit_split(root, split):
    paths = sorted((root / split).glob("*.mat"))
    result = {"subject_files": len(paths), "file_bytes": sum(p.stat().st_size for p in paths),
              "top_level_schema_counts": Counter(), "demo_schema_counts": Counter(),
              "rounds_per_subject": Counter(), "round_field_schema_counts": Counter(),
              "round_number_pattern_counts": Counter(), "round_name_style_counts": Counter(),
              "official_sort_disagrees_with_leading_round_order_files": 0,
              "all_acc_axes_zero_records": 0,
              "records": 0, "sbpdbp_variable_present_files": 0,
              "nonconsecutive_leading_round_numbers_files": 0,
              "signals": {k: signal_counter() for k in SIGNALS}}
    demo_types = defaultdict(Counter)
    demo_missing = Counter()
    demo_numeric = defaultdict(list)
    demo_nonnumeric = Counter()
    demo_categories = defaultdict(Counter)
    identifiers = []
    subject_names = set()
    target_values, cuff_values, cuff_changes = [], [], []
    subject_bp, subject_within_std = [], []
    subject_demo_numeric = defaultdict(list)
    subject_demo_categories = defaultdict(list)
    target_shapes = Counter()
    target_dtypes = Counter()
    target_round_mismatches = 0
    target_nonfinite = 0
    for count, path in enumerate(paths, 1):
        schema = whosmat(path)
        names = [name for name, _, _ in schema]
        result["top_level_schema_counts"]["|".join(names)] += 1
        result["sbpdbp_variable_present_files"] += int("sbpdbp" in names)
        # Never request sbpdbp for test files, even if unexpectedly present.
        requested = ["data", "DemoInfo"] + (["sbpdbp"] if split == "train" else [])
        mat = loadmat(path, struct_as_record=False, squeeze_me=True, variable_names=requested)
        demo = mat.get("DemoInfo")
        demo_fields = fields(demo)
        result["demo_schema_counts"]["|".join(demo_fields)] += 1
        for field in demo_fields:
            value = getattr(demo, field)
            demo_types[field][type(value).__name__] += 1
            demo_missing[field] += int(text_value(value) == "")
        current_numeric, current_category = {}, {}
        for field in NUMERIC_DEMOS:
            s = text_value(getattr(demo, field, ""))
            try:
                v = float(s)
            except ValueError:
                v = float("nan")
                if s:
                    demo_nonnumeric[field] += 1
            current_numeric[field] = v
            demo_numeric[field].append(v)
        for field in CATEGORICAL_DEMOS:
            s = text_value(getattr(demo, field, ""))
            demo_categories[field][s if s else "<empty>"] += 1
            current_category[field] = s if s else "<empty>"
        data = mat["data"]
        round_keys = sorted((k for k in fields(data) if k.lower().startswith("round")),
                            key=lambda k: int("".join(c for c in k if c.isdigit())))
        nrounds = len(round_keys)
        result["rounds_per_subject"][str(nrounds)] += 1
        # Suffixes can contain acquisition timestamps. Retain only ordinal/style
        # aggregates; do not copy participant-level timestamps into the report.
        round_numbers = [int(re.match(r"round(\d+)", k, flags=re.I).group(1)) for k in round_keys]
        result["round_number_pattern_counts"]["|".join(map(str, round_numbers))] += 1
        suffix_count = sum(re.fullmatch(r"round\d+", k, flags=re.I) is None for k in round_keys)
        style = "plain" if suffix_count == 0 else ("suffixed" if suffix_count == nrounds else "mixed")
        result["round_name_style_counts"][style] += 1
        result["official_sort_disagrees_with_leading_round_order_files"] += int(round_numbers != sorted(round_numbers))
        result["records"] += nrounds
        result["nonconsecutive_leading_round_numbers_files"] += int(round_numbers != list(range(1, nrounds + 1)))
        subject_names.add(path.stem)
        identifiers.extend(f"subject_{path.stem}_{i}" for i in range(1, nrounds + 1))
        for key in round_keys:
            record = getattr(data, key)
            result["round_field_schema_counts"]["|".join(fields(record))] += 1
            result["all_acc_axes_zero_records"] += int(all(
                channel in fields(record) and np.all(np.asarray(getattr(record, channel)) == 0)
                for channel in ("Acc_x", "Acc_y", "Acc_z")))
            for channel in SIGNALS:
                stats = result["signals"][channel]
                if channel not in fields(record):
                    stats["missing_records"] += 1
                    continue
                signal = np.asarray(getattr(record, channel))
                stats["present_records"] += 1
                stats["shapes"][str(tuple(signal.shape))] += 1
                stats["dtypes"][str(signal.dtype)] += 1
                stats["sample_count"] += int(signal.size)
                # All integer values are finite; avoid needless temporary masks.
                if np.issubdtype(signal.dtype, np.integer):
                    finite = signal.reshape(-1)
                else:
                    mask = np.isfinite(signal)
                    stats["nonfinite_values"] += int(signal.size - mask.sum())
                    finite = signal[mask]
                if finite.size:
                    lo, hi = float(finite.min()), float(finite.max())
                    stats["raw_min"] = lo if stats["raw_min"] is None else min(lo, stats["raw_min"])
                    stats["raw_max"] = hi if stats["raw_max"] is None else max(hi, stats["raw_max"])
                    stats["constant_records"] += int(lo == hi)
                    stats["all_zero_records"] += int(lo == hi == 0)
        if split == "train" and "sbpdbp" in mat:
            original = np.asarray(mat["sbpdbp"])
            target_shapes[str(tuple(original.shape))] += 1
            target_dtypes[str(original.dtype)] += 1
            # Raw cuff order is [SBP, DBP]. Cast before addition: uint8 can overflow.
            cuffs = original.astype(float).reshape(-1, 2)
            target_round_mismatches += int(cuffs.shape[0] != nrounds + 1)
            targets = (cuffs[:-1] + cuffs[1:]) / 2.0
            target_nonfinite += int(np.count_nonzero(~np.isfinite(targets)))
            cuff_values.extend(cuffs.tolist())
            target_values.extend(targets.tolist())
            cuff_changes.extend(np.abs(np.diff(cuffs, axis=0)).tolist())
            subject_bp.append(targets.mean(axis=0).tolist())
            subject_within_std.append(targets.std(axis=0).tolist())
            for field in NUMERIC_DEMOS:
                subject_demo_numeric[field].append(current_numeric[field])
            for field in CATEGORICAL_DEMOS:
                subject_demo_categories[field].append(current_category[field])
        if count % 100 == 0:
            print(f"{split}: audited {count}/{len(paths)} subject files", flush=True)
    result["demographics"] = {
        "raw_types": dict(demo_types), "empty_values_by_present_field": dict(demo_missing),
        "field_presence_subjects": {k: sum(v.values()) for k, v in demo_types.items()},
        "absent_field_subjects": {k: len(paths) - sum(v.values()) for k, v in demo_types.items()},
        "numeric": {k: {**summary(v), "missing_or_nonfinite": int(np.count_nonzero(~np.isfinite(v))),
                         "zero_values": int(np.count_nonzero(np.asarray(v) == 0)),
                         "nonnumeric_nonempty": demo_nonnumeric[k]} for k, v in demo_numeric.items()},
        "categorical_counts": dict(demo_categories),
        "identifier_field_policy": "userName values are not retained or reported; do not treat identifiers as physiological predictors.",
    }
    if split == "train":
        targets = np.asarray(target_values, dtype=float)
        cuffs = np.asarray(cuff_values, dtype=float)
        delta = np.asarray(cuff_changes, dtype=float)
        means = np.asarray(subject_bp, dtype=float)
        within = np.asarray(subject_within_std, dtype=float)
        result["bp"] = {
            "raw_cuff_order": ["SBP", "DBP"], "official_loader_label_order": ["DBP", "SBP"],
            "target_rule": "ordinal i of numerically sorted available round fields = mean of cuff rows i-1 and i, in zero-based cuff indexing; acquisition timestamp/status suffixes do not enter the target or submission ID",
            "raw_cuff_shapes": target_shapes, "raw_cuff_dtypes": target_dtypes,
            "cuff_rows_not_rounds_plus_one_files": target_round_mismatches,
            "nonfinite_target_values": target_nonfinite,
            "targets": {name: summary(targets[:, i]) for i, name in enumerate(("SBP", "DBP"))},
            "cuff_readings": {name: summary(cuffs[:, i]) for i, name in enumerate(("SBP", "DBP"))},
            "absolute_pre_post_cuff_difference": {name: summary(delta[:, i]) for i, name in enumerate(("SBP", "DBP"))},
            "within_subject_target_std": {name: summary(within[:, i]) for i, name in enumerate(("SBP", "DBP"))},
            "target_sbp_not_greater_than_dbp_records": int(np.count_nonzero(targets[:, 0] <= targets[:, 1])),
            "subject_mean_correlations_descriptive_not_causal": {
                field: {name: correlation(values, means[:, i]) for i, name in enumerate(("SBP", "DBP"))}
                for field, values in subject_demo_numeric.items() if field != "testCount"},
            "target_histogram_mmHg": {},
            "subject_mean_group_summaries_descriptive_not_causal": {},
        }
        for i, (name, bins) in enumerate((("SBP", [0, 90, 100, 110, 120, 130, 140, 150, 160, 200, float("inf")]),
                                        ("DBP", [0, 50, 60, 70, 80, 90, 100, 120, float("inf")]))):
            counts, _ = np.histogram(targets[:, i], bins)
            result["bp"]["target_histogram_mmHg"][name] = [
                {"lower_inclusive": low, "upper_exclusive": high if np.isfinite(high) else None, "count": int(n)}
                for low, high, n in zip(bins[:-1], bins[1:], counts)]
        for field in ("sex", "medicationHis", "medicationToday"):
            values = np.asarray(subject_demo_categories[field])
            result["bp"]["subject_mean_group_summaries_descriptive_not_causal"][field] = {
                category: {"subjects": int(np.sum(values == category)),
                           **{name: summary(means[values == category, i]) for i, name in enumerate(("SBP", "DBP"))}}
                for category in sorted(set(values))}
    else:
        result["target_policy"] = "Only target-variable presence inspected; no test target values requested, used, or reported."
    return result, identifiers, subject_names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/bhi-2026-data-challenge-competition-track1"))
    parser.add_argument("--output", type=Path, default=Path("reports/track1_data_profile.json"))
    parser.add_argument("--audit-date", required=True, help="Date to record in YYYY-MM-DD format")
    args = parser.parse_args()
    train, train_ids, train_subjects = audit_split(args.root, "train")
    test, test_ids, test_subjects = audit_split(args.root, "test")
    sample_path = args.root / "Sample_Submission.csv"
    with sample_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames
        sample_ids = [row["ID"] for row in reader]  # Do not inspect prediction placeholder values.
    report = {
        "audit_date": args.audit_date,
        "dataset": str(args.root),
        "audit_scope": "All MAT files; raw shapes, dtypes, finite/constant checks, demographics, training BP aggregates and submission IDs. No training, model tuning, or test-label values.",
        "official_loader_default_channels": PPG + ["ECG"],
        "sampling_rates_from_official_loader_hz": {"PPG_ECG": 500, "accelerometry": 100},
        "sampling_rates_verified_from_signal_timestamps": False,
        "train": train, "test": test,
        "split_integrity": {"overlapping_subject_file_stems": len(train_subjects & test_subjects),
                            "unique_train_record_ids": len(set(train_ids)), "unique_test_record_ids": len(set(test_ids))},
        "sample_submission": {"headers": headers, "rows": len(sample_ids),
                              "duplicate_ids": len(sample_ids) - len(set(sample_ids)),
                              "missing_expected_test_ids": len(set(test_ids) - set(sample_ids)),
                              "unexpected_ids": len(set(sample_ids) - set(test_ids)),
                              "order_matches_official_loader": sample_ids == test_ids},
        "official_file_sha256": {name: hashlib.sha256((args.root / name).read_bytes()).hexdigest()
                                 for name in ("Data_Loader.py", "Baseline.py", "Sample_Submission.csv")},
        "limitations": ["The sampling rates are taken from the official loader, not timestamps.",
                        "Matching subject identifiers do not verify that the organisers' participant identities are distinct.",
                        "Finite signals are not necessarily usable physiological signals; no full signal-quality or calibration audit was performed.",
                        "Demographic/BP associations are descriptive and confounded, not causal or predictive validation.",
                        "Raw sensor counts are not physical units without device calibration metadata."],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "train_subjects": train["subject_files"],
                      "train_records": train["records"], "test_subjects": test["subject_files"],
                      "test_records": test["records"], "sample_submission": report["sample_submission"]}, indent=2))


if __name__ == "__main__":
    main()
