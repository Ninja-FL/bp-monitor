"""Small deterministic storage primitives shared by extraction experiments."""

from __future__ import annotations

import gzip
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import platform
import tempfile

import numpy as np


def plain(value):
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(item) for item in value]
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def canonical(value):
    return json.dumps(plain(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path):
    hashed = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hashed.update(block)
    return hashed.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def environment():
    names = ("numpy", "scipy", "PyYAML", "tqdm", "matplotlib")
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: importlib.metadata.version(name) for name in names}}


def fingerprint(scientific, schema, sources, inputs, env):
    """Paths, scheduling, wall-clock time, and worker count do not define features."""
    return digest({"scientific": scientific, "schema": schema, "sources": sources,
                   "inputs": [{key: item[key] for key in ("split", "subject_id", "sha256")}
                              for item in inputs],
                   "numerical_versions": {key: env["packages"][key] for key in ("numpy", "scipy")}})


def write_shard(path, payload, identity):
    atomic_json(path, {"fingerprint": identity, "payload_sha256": digest(payload), "payload": payload})


def read_shard(path, identity, input_hash):
    with Path(path).open() as stream:
        shard = json.load(stream)
    if shard["fingerprint"] != identity or digest(shard["payload"]) != shard["payload_sha256"]:
        raise ValueError(f"Incompatible or corrupted checkpoint: {path}")
    if shard["payload"]["input_sha256"] != input_hash:
        raise ValueError(f"Input changed since checkpoint: {path}")
    return shard["payload"]


def open_text(path, mode="rt"):
    return gzip.open(path, mode, encoding="utf-8", newline="") if str(path).endswith(".gz") else Path(path).open(mode.replace("t", ""), encoding="utf-8", newline="")


def deterministic_gzip_text(path):
    """Caller closes this stream; an empty header filename also stabilizes bytes."""
    raw = gzip.GzipFile(filename="", mode="wb", fileobj=Path(path).open("wb"), mtime=0)
    # GzipFile does not close passed fileobj; preserve it for the wrapper below.
    return _GzipText(raw)


class _GzipText(io.TextIOWrapper):
    def __init__(self, raw):
        self._disk = raw.fileobj
        super().__init__(raw, encoding="utf-8", newline="")

    def close(self):
        try:
            super().close()
        finally:
            self._disk.close()
