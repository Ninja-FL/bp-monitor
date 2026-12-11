"""Small persistence and numeric helpers for the report's classical study."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def hash_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def array_hash(value):
    array = np.ascontiguousarray(value)
    if array.dtype.hasobject:
        raise ValueError("Object arrays cannot supply reproducible matrix hashes")
    digest = hashlib.sha256(json.dumps([list(array.shape), str(array.dtype)],
                                      separators=(",", ":")).encode())
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def metrics(truth, prediction):
    y, p = np.asarray(truth, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    if y.shape != p.shape or y.ndim != 2 or y.shape[1] != 2 or len(y) == 0:
        raise ValueError("Metrics require matching nonempty (n,2) SBP/DBP arrays")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Nonfinite metric input")
    errors = np.mean(np.abs(y - p), axis=0, dtype=np.float64)
    return {"SBP_MAE": float(errors[0]), "DBP_MAE": float(errors[1]),
            "weighted_MAE": float(0.6 * errors[0] + 0.4 * errors[1])}


def prediction_mean(predictions):
    values = np.stack([np.asarray(p, dtype=np.float64) for p in predictions])
    if values.ndim != 3 or values.shape[0] != 3 or values.shape[2] != 2:
        raise ValueError("The main ensemble requires exactly three (n,2) predictions")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite ensemble input")
    return np.mean(values, axis=0, dtype=np.float64)
