"""Frozen M1 configuration and path-independent adapter provenance."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import importlib.metadata
from pathlib import Path

import yaml

from bp_monitor_hybrid.runtime import atomic_json, environment, hash_file, hash_json, read_json


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/methods/att_fusion/temporal_patch_v1.yaml"
CONFIG_SHA256 = "739b9947a6e62611ee5747a3c0a889c2940d35a7d4c62a787509c83b87fa7b88"
PROTOCOL_SHA256 = "030b2ed323985f313ca0f23d7c23b98f8ba51495238bf233ef77b5cc54aa9bc8"
M1_EVIDENCE_SHA256 = "f71111785f831c81f7d7e43975921c04fce823613ebf2545dc4d1ef4dd4e6096"


def configuration(path=DEFAULT_CONFIG, *, data_root=None, cache_dir=None, split_path=None):
    """Only the frozen recipe is supported; physical input locations may change."""
    path = Path(path).resolve()
    if hash_file(path) != CONFIG_SHA256:
        raise ValueError("Configuration differs from the frozen M1 protocol")
    config = yaml.safe_load(path.read_text())
    protocol = ROOT / config["protocol"]
    if hash_file(protocol) != PROTOCOL_SHA256:
        raise ValueError("Frozen M1 protocol document changed")
    paths = {}
    for key, override in (("data_root", data_root), ("parent_cache", cache_dir),
                          ("split_manifest", split_path)):
        supplied = Path(override) if override is not None else Path(config[key])
        paths[key] = supplied.resolve() if override is not None or supplied.is_absolute() else (ROOT / supplied).resolve()
    return config, paths


def checked_environment():
    """Preserve the numerical versions verified in the accepted M1 audit."""
    path = ROOT / "docs/methods/att_fusion/m1_input_audit_accepted.json"
    if hash_file(path) != M1_EVIDENCE_SHA256:
        raise ValueError("Accepted M1 environment evidence changed")
    expected = read_json(path)["provenance"]["environment"]
    actual = environment()
    if actual["python"] != expected["python"] or actual["packages"] != expected["packages"]:
        raise ValueError("Numerical environment differs from accepted M1 versions")
    return actual


def adapter_sources():
    # Explicit boundary: adding M3 model files does not invalidate M2 data state.
    files = ["__init__.py", "NOTICE.md", "runtime.py", "data.py", "sampling.py", "preparation.py"]
    paths = [Path(__file__).parent / name for name in files]
    paths.append(ROOT / "scripts/run_track1_att_fusion.py")
    return {str(path.relative_to(ROOT)): hash_file(path) for path in paths}


def installed_packages():
    return {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}


@contextmanager
def output_lock(directory):
    directory = Path(directory).resolve()
    directory.parent.mkdir(parents=True, exist_ok=True)
    with (directory.parent / ("." + directory.name + ".lock")).open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another process is using this preparation output") from exc
        try:
            yield directory
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def verify_artifact_files(directory, files):
    directory = Path(directory).resolve()
    actual = {str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file()}
    if actual != set(files) | {"manifest.json"}:
        raise ValueError("Prepared bundle file inventory differs")
    for name, expected in files.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or not path.is_file() or hash_file(path) != expected:
            raise ValueError(f"Prepared artifact checksum mismatch: {name}")
