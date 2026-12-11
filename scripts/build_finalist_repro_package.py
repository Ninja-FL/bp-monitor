#!/usr/bin/env python3
"""Inventory, checksum and archive the standalone finalist package.

Run after validation evidence has been placed in finalist_repro_package/verification.
This helper is a development-time assembler; the delivered package is standalone.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "finalist_repro_package"
sys.path.insert(0, str(PACKAGE))
from pipeline.common import METHODS, pipeline_config


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def included(path):
    return path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"


def main():
    approved = ROOT / "submissions/final900_record_independent_20261031"
    for _, _, filename in METHODS:
        if (PACKAGE / "reference_submissions" / filename).read_bytes() != (approved / filename).read_bytes():
            raise ValueError(f"Reference modified: {filename}")
    if (PACKAGE / "final_submission.csv").read_bytes() != (approved / METHODS[-1][2]).read_bytes():
        raise ValueError("Final submission is not the approved exact copy")
    if (PACKAGE / "final_report.pdf").exists():
        raise ValueError("This preparation stage must exclude final_report.pdf")
    for path in PACKAGE.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Nonportable symlink: {path}")
        if path.suffix == ".mat" or path.name in {"training_cache", "test_cache", "predictions.npz"}:
            raise ValueError(f"Unexpected data/cache in delivery: {path}")
    assets = {}
    for group in ("classical", "neural"):
        assets[group] = [str(path.relative_to(PACKAGE)) for path in sorted((PACKAGE / "model_weights" / group).iterdir())
                         if path.suffix in (".txt", ".pt", ".json") and path.is_file()]
    methods = []
    for index, (key, label, filename) in enumerate(METHODS):
        groups = ["classical"] if index == 0 else ["neural"] if index == 1 else ["classical", "neural"]
        methods.append({"id": key, "label": label, "config": f"configs/{key}.json",
                        "shared_assets": [name for group in groups for name in assets[group]],
                        "reference_csv": f"reference_submissions/{filename}",
                        "reference_sha256": sha(PACKAGE / "reference_submissions" / filename)})
    files = {str(path.relative_to(PACKAGE)): {"sha256": sha(path), "bytes": path.stat().st_size}
             for path in sorted(PACKAGE.rglob("*")) if included(path) and path.name not in ("MANIFEST.json", "SHA256SUMS")}
    manifest = {"schema_version": 1, "assembled_utc": datetime.now(timezone.utc).isoformat(),
                "scope": "five final full900 record-independent pipelines",
                "final_submission_method": "hybrid_stretch_1p7", "methods": methods,
                "training_and_inference_policy": pipeline_config(),
                "external_pretraining": False, "external_pretraining_datasets": [],
                "final_report_pdf": "intentionally omitted; user adds before final submission",
                "excluded": ["raw competition data", "mobile app", "baseline checkpoints", "other report experiments"],
                "files": files}
    (PACKAGE / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    checksums = {**{name: info["sha256"] for name, info in files.items()}, "MANIFEST.json": sha(PACKAGE / "MANIFEST.json")}
    (PACKAGE / "SHA256SUMS").write_text("".join(f"{checksum}  {name}\n" for name, checksum in sorted(checksums.items())))
    archive = ROOT / "finalist_repro_package.zip"
    paths = [path for path in sorted(PACKAGE.rglob("*")) if included(path)]
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as stream:
        for path in paths:
            stream.write(path, str(path.relative_to(ROOT)))
    with zipfile.ZipFile(archive) as stream:
        if stream.testzip() is not None:
            raise ValueError("ZIP integrity check failed")
        for path in paths:
            if stream.read(str(path.relative_to(ROOT))) != path.read_bytes():
                raise ValueError(f"ZIP member differs: {path}")
    digest = sha(archive)
    (ROOT / "finalist_repro_package.zip.sha256").write_text(f"{digest}  {archive.name}\n")
    print(json.dumps({"archive": str(archive), "files": len(paths), "bytes": archive.stat().st_size,
                      "sha256": digest, "zip_integrity": "passed",
                      "final_submission_sha256": sha(PACKAGE / "final_submission.csv")}, indent=2))


if __name__ == "__main__":
    main()
