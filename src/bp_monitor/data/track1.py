"""Track 1 MAT records, keeping feature inputs separate from cuff targets.

Recording order and identity follow the downloaded Data_Loader.py. Unlike that
loader, this reader never pads/truncates signals or substitutes zero waveforms.
"""

from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

PPG_CHANNELS = [f"PPG_{color}_{index}" for color in ("IR", "R", "G", "B") for index in (1, 2, 3, 4)]
ACC_CHANNELS = ["Acc_x", "Acc_y", "Acc_z"]
SIGNAL_CHANNELS = PPG_CHANNELS + ["ECG"] + ACC_CHANNELS


def _fields(value: Any) -> list[str]:
    return list(getattr(value, "_fieldnames", []))


def _scalar(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if value.size != 1:
            return None
        value = value.reshape(-1)[0]
    return value.item() if isinstance(value, np.generic) else value


def _round_keys(data: Any) -> list[str]:
    keys = [name for name in _fields(data) if name.lower().startswith("round")]
    if not keys:
        raise ValueError("No recording rounds in data")
    try:
        # Deliberately reproduce the supplied loader's all-digits convention.
        numeric_keys = {name: int("".join(c for c in name if c.isdigit())) for name in keys}
    except ValueError as exc:
        raise ValueError("A recording round has no numeric identity") from exc
    if len(set(numeric_keys.values())) != len(keys):
        raise ValueError("Ambiguous round ordering: duplicate numeric round keys")
    return sorted(keys, key=numeric_keys.__getitem__)


def load_subject(path: str | Path) -> list[dict]:
    """Read only waveform and allowed demographic variables from one MAT file.

    Missing/malformed channels have empty float64 arrays and an explicit
    ``signal_errors`` entry. Finite checks belong to modality extractors; native
    sample counts and sample positions are always retained.
    """
    path = Path(path)
    try:
        mat = loadmat(path, squeeze_me=True, struct_as_record=False, variable_names=["data", "DemoInfo"])
    except Exception as exc:
        raise ValueError(f"Cannot read subject {path}: {exc}") from exc
    if "data" not in mat:
        raise ValueError(f"Missing data variable in {path}")
    demo = mat.get("DemoInfo")
    demo_fields = {name.lower(): name for name in _fields(demo)}
    demographics = {
        name: _scalar(getattr(demo, demo_fields[name])) if name in demo_fields else None
        for name in ("age", "sex", "height", "weight")
    }
    records = []
    for index, key in enumerate(_round_keys(mat["data"]), start=1):
        record = getattr(mat["data"], key)
        record_fields = set(_fields(record))
        if not record_fields:
            raise ValueError(f"Recording {key} in {path} is not a signal structure")
        signals, errors = {}, {}
        for name in SIGNAL_CHANNELS:
            if name not in record_fields:
                signals[name] = np.empty(0, dtype=np.float64)
                errors[name] = "missing_channel"
                continue
            try:
                value = np.asarray(getattr(record, name))
                if np.iscomplexobj(value) or value.ndim > 1:
                    raise ValueError("Channel is not a real one-dimensional vector")
                signals[name] = np.asarray(value, dtype=np.float64).reshape(-1)
                if signals[name].size == 0:
                    errors[name] = "empty_channel"
                else:
                    expected_length = 6000 if name in ACC_CHANNELS else 30000
                    if signals[name].size != expected_length:
                        errors[name] = f"unexpected_length: expected {expected_length}, received {signals[name].size}"
            except (TypeError, ValueError):
                signals[name] = np.empty(0, dtype=np.float64)
                errors[name] = "invalid_channel_encoding"
        records.append({
            "id": f"subject_{path.stem}_{index}",
            "subject_id": path.stem,
            "round_index": index,
            "signals": signals,
            "demographics": demographics.copy(),
            "signal_errors": errors,
        })
    return records


def load_targets(path: str | Path, expected_records: int | list[dict]) -> list[dict]:
    """Read cuff labels separately and require one more cuff row than rounds.

    ``expected_records`` may be a record count or the records already loaded by
    ``load_subject``. Input columns are [SBP, DBP]; adjacent cuff readings are
    averaged in float64 to avoid overflow in the supplied unsigned arrays.
    """
    path = Path(path)
    if isinstance(expected_records, int):
        count = expected_records
        ids = [f"subject_{path.stem}_{i}" for i in range(1, count + 1)]
    else:
        count = len(expected_records)
        ids = [record["id"] for record in expected_records]
        if ids != [f"subject_{path.stem}_{i}" for i in range(1, count + 1)]:
            raise ValueError(f"Recording identities do not match {path}")
    if count < 1:
        raise ValueError(f"Empty recording inventory for {path}")
    try:
        mat = loadmat(path, squeeze_me=True, struct_as_record=False, variable_names=["sbpdbp"])
    except Exception as exc:
        raise ValueError(f"Cannot read targets {path}: {exc}") from exc
    if "sbpdbp" not in mat:
        raise ValueError(f"Missing training targets in {path}")
    cuffs = np.asarray(mat["sbpdbp"], dtype=np.float64)
    if cuffs.shape != (count + 1, 2):
        raise ValueError(f"Cuff/record inventory mismatch in {path}: {cuffs.shape}, expected {(count + 1, 2)}")
    if not np.isfinite(cuffs).all():
        raise ValueError(f"Nonfinite cuff target in {path}")
    averages = (cuffs[:-1] + cuffs[1:]) / 2.0
    return [{"id": record_id, "SBP": float(row[0]), "DBP": float(row[1])} for record_id, row in zip(ids, averages)]
