"""Frozen BS1 scientific contract and isolated BS2 provenance."""
from __future__ import annotations

from pathlib import Path
import yaml

from .runtime import (ROOT, adapter_sources, atomic_json, checked_environment,
                      hash_file, hash_json, installed_packages, output_lock, read_json)

DEFAULT_CONFIG = ROOT / "configs/methods/att_fusion/beat_sequence_v1.yaml"
CONFIG_SHA256 = "375cb8901f38f5b771ef945621eb6ad0b9bae5463189d4b4b5f1d68b23d89dc8"
BS1_DELIVERY_SHA256 = "49d28307801a32789109945d85620a3fc08cb6f21f938972a755de76fd24c3bb"
GATE_PATH = ROOT / "docs/methods/att_fusion/bs2_extraction_acceptance.json"


def configuration(path=DEFAULT_CONFIG, *, data_root=None, parent_cache=None, split_path=None):
    path = Path(path).resolve()
    if hash_file(path) != CONFIG_SHA256:
        raise ValueError("Configuration differs from the frozen BS1 protocol")
    config = yaml.safe_load(path.read_text())
    delivery_path = ROOT / "docs/methods/att_fusion/bs1_delivery.json"
    if hash_file(delivery_path) != BS1_DELIVERY_SHA256:
        raise ValueError("Sealed BS1 delivery identity changed")
    delivery = read_json(delivery_path)
    frozen = {item["path"]: item["sha256"] for item in delivery["delivered_files"]}
    protocol = ROOT / config["protocol"]
    if hash_file(protocol) != frozen[config["protocol"]]:
        raise ValueError("Frozen BS1 protocol changed")
    paths = {}
    for key, override in (("data_root", data_root), ("parent_cache", parent_cache),
                          ("split_manifest", split_path)):
        supplied = Path(override) if override is not None else ROOT / config[key]
        paths[key] = supplied.resolve()
    return config, paths


def sources():
    names = ["beat_runtime.py", "beat_extraction.py", "beat_guard.py", "beat_data.py", "beat_cache.py", "beat_preparation.py"]
    paths = [Path(__file__).parent / name for name in names]
    paths.append(ROOT / "scripts/run_track1_att_fusion_beats.py")
    return {str(path.relative_to(ROOT)): hash_file(path) for path in paths}


def identity_base():
    env = checked_environment()
    return {"schema_version": 1, "configuration_sha256": CONFIG_SHA256,
            "protocol_sha256": hash_file(ROOT / "dev_plans/att_fusion/beat_sequence_v1/01_input_audit_and_protocol.md"),
            "bs1_delivery_sha256": hash_file(ROOT / "docs/methods/att_fusion/bs1_delivery.json"),
            "bs2_sources": sources(), "context_sources": adapter_sources(),
            "numerical_environment": {key: env[key] for key in ("python", "packages")}}


def extraction_acceptance(*, require_pass=True):
    if not GATE_PATH.is_file():
        raise ValueError("BS1 replay acceptance remains open; production beat-cache extraction is gated")
    gate = read_json(GATE_PATH)
    if (gate.get("status") not in (("passed",) if require_pass else ("passed", "open"))
            or gate.get("extraction_source_sha256") != hash_file(Path(__file__).with_name("beat_extraction.py"))):
        raise ValueError("Missing or incompatible extraction acceptance")
    if gate.get("status") == "passed":
        from .beat_guard import GUARD_POLICY
        if (gate.get("guard_policy") != GUARD_POLICY
                or gate.get("guard_source_sha256") != hash_file(Path(__file__).with_name("beat_guard.py"))
                or gate.get("acceptance_scope") != "guarded_cache_data_only"
                or gate.get("underlying_cause_resolved") is not False
                or gate.get("guard_verification_passed") is not True):
            raise ValueError("Missing or incompatible two-load guard acceptance")
    return {"sha256": hash_file(GATE_PATH), "record": gate}


def separate_output(output, paths):
    output = Path(output).resolve()
    for value in paths:
        path = Path(value).resolve()
        if output == path or path.is_relative_to(output) or (path.is_dir() and output.is_relative_to(path)):
            raise ValueError("Output must be separate from immutable inputs")


def seal_manifest(directory, payload, files):
    directory = Path(directory)
    payload = dict(payload, files={name: hash_file(directory / name) for name in sorted(files)})
    payload["manifest_sha256"] = hash_json(payload)
    atomic_json(directory / "manifest.json", payload)
    return payload


def verified_manifest(directory, *, kind):
    directory = Path(directory).resolve()
    manifest = read_json(directory / "manifest.json")
    if (manifest.get("kind") != kind or manifest.get("schema_version") != 1
            or manifest.get("status") != "complete"
            or manifest.get("manifest_sha256") != hash_json({k:v for k,v in manifest.items() if k != "manifest_sha256"})):
        raise ValueError("Invalid or incomplete beat artifact manifest")
    expected = set(manifest["files"]) | {"manifest.json"}
    actual = {str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file()}
    if actual != expected:
        raise ValueError("Beat artifact file inventory differs")
    for name, digest in manifest["files"].items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or not path.is_file() or hash_file(path) != digest:
            raise ValueError(f"Beat artifact checksum mismatch: {name}")
    return manifest
