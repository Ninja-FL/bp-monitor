"""Storage, identities and isolated loading for the pinned reference source."""
from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path(__file__).resolve().parent
UPSTREAM = PACKAGE / "upstream"
_LOADED = {}


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(v) for v in value]
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def hash_json(value):
    return hashlib.sha256(json.dumps(plain(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def hash_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(plain(value), handle, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def environment():
    names = ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "torch", "pytorch-lightning", "joblib", "PyYAML"]
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: importlib.metadata.version(name) for name in names}}


def verify_upstream():
    manifest = read_json(UPSTREAM / "manifest.json")
    for name, expected in manifest["files"].items():
        if hash_file(UPSTREAM / name) != expected:
            raise ValueError(f"Pinned upstream source changed: {name}")
    return manifest


def source_manifest():
    verify_upstream()
    paths = [p for p in PACKAGE.rglob("*.py") if "tests" not in p.relative_to(PACKAGE).parts]
    paths += [UPSTREAM / "manifest.json", UPSTREAM / "NOTICE.md"]
    wrapper = ROOT / "scripts/run_track1_hybrid.py"
    if wrapper.exists():
        paths.append(wrapper)
    return {str(p.relative_to(ROOT)): hash_file(p) for p in sorted(paths)}


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_upstream(data_root):
    """Load reference globals without leaving generic imports in sys.modules."""
    verify_upstream()
    data_root = Path(data_root).resolve()
    key = str(data_root)
    if key in _LOADED:
        return _LOADED[key]
    prefix = "_bp_hybrid_" + hashlib.sha256(key.encode()).hexdigest()[:12]
    old = {name: sys.modules.get(name) for name in ("Data_Loader", "t1_common")}
    try:
        loader = _module("Data_Loader", data_root / "Data_Loader.py")
        common = _module("t1_common", UPSTREAM / "t1_common.py")
        extract = _module(prefix + "_extract", UPSTREAM / "01_extract.py")
        fusion = _module(prefix + "_fusion", UPSTREAM / "03_train_fusion.py")
    finally:
        for name, prior in old.items():
            if prior is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prior
    result = SimpleNamespace(common=common, extract=extract, fusion=fusion, loader=loader)
    _LOADED[key] = result
    return result


def resolve_device(value="auto"):
    import torch
    if value == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if value == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if value not in ("cpu", "cuda"):
        raise ValueError("Device must be auto, cpu or cuda")
    return value
