"""Compose the fixed feature bank without ever receiving cuff targets."""

from __future__ import annotations

import math
import time

from bp_monitor.data.track1 import PPG_CHANNELS
from bp_monitor.features import modalities, ppg


def feature_schema():
    """The registry is the single source of truth for feature ordering."""
    fields = []
    for channel in PPG_CHANNELS:
        for entry in ppg.feature_definitions() + modalities.pat_feature_definitions():
            fields.append({**entry, "name": channel.lower() + "__" + entry["name"],
                           "channel": channel, "role": "feature"})
    fields.extend({**entry, "role": "feature"} for entry in modalities.feature_definitions())
    names = [entry["name"] for entry in fields]
    if len(set(names)) != len(names):
        raise ValueError("Feature registry contains duplicate names")
    return {"index_columns": ["ID", "subject_id", "round_index"], "features": fields,
            "feature_count": len(fields), "missing_representation": "empty CSV field",
            "target_columns": ["SBP", "DBP"], "target_units": "mmHg"}


def extract_record(record, scientific, return_debug=False):
    """Return feature row, compact quality diagnostics, and optional plot inputs."""
    started = time.perf_counter()
    cfg = scientific["processing"]
    fs = scientific["sampling_rates"]["ppg_ecg_hz"]
    acc_fs = scientific["sampling_rates"]["accel_hz"]
    values, ecg_diag, ecg_debug = modalities.extract_ecg(
        record["signals"].get("ECG", []), fs, cfg, return_debug=return_debug)
    values.update(modalities.extract_demographics(record["demographics"]))
    motion, motion_diag = modalities.extract_motion(record["signals"], acc_fs, cfg)
    values.update(motion)
    channels, debug = {}, {"ecg": ecg_debug, "ppg": {}}
    for channel in PPG_CHANNELS:
        feats, diag, details = ppg.extract_ppg(record["signals"].get(channel, []), fs, cfg,
                                              return_debug=return_debug)
        pat, pat_diag = modalities.extract_pat(diag["pulses"], ecg_diag["r_peaks"], fs, cfg)
        feats.update(pat)
        values.update({channel.lower() + "__" + key: value for key, value in feats.items()})
        channels[channel] = {key: value for key, value in diag.items() if key != "pulses"}
        channels[channel]["pat"] = pat_diag
        if return_debug:
            debug["ppg"][channel] = {**details, "pulses": diag["pulses"]}
    expected = {entry["name"] for entry in feature_schema()["features"]}
    if set(values) != expected:
        raise ValueError(f"Registry mismatch: missing={expected - set(values)}, extra={set(values) - expected}")
    # Nonfinite estimates have a single missing representation in all exported tables.
    values = {key: float(value) if math.isfinite(float(value)) else None
              for key, value in values.items()}
    row = {"ID": record["id"], "subject_id": record["subject_id"],
           "round_index": record["round_index"], **values}
    quality = {"ID": record["id"], "subject_id": record["subject_id"],
               "channels": channels,
               "ecg": {key: value for key, value in ecg_diag.items() if key != "r_peaks"},
               "motion": motion_diag, "signal_errors": record.get("signal_errors", {}),
               "elapsed_seconds": time.perf_counter() - started}
    if return_debug:
        debug["r_peaks"] = ecg_diag["r_peaks"]
    return row, quality, debug
