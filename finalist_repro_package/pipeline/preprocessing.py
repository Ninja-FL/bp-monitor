"""Portable, record-local raw MAT preprocessing for the frozen finalist models.

The original extractor supplies shared measurements, templates and individual
beats. The updated extractor supplies only its ten additional ECG-shape values.
CSV parsing and float16 cache quantization are part of the trained input recipe.
No saved prediction, training cohort, external checkout or historical cache is
read by this module. Input labels are disabled unless ``split='train'``.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .raw_vendor.beat_extraction import extract_recording


VENDOR = Path(__file__).resolve().parent / "raw_vendor"
ECG_SHAPE = (
    "ecg_r_amp_log", "ecg_rs_amp_log", "ecg_q_rel", "ecg_s_rel", "ecg_qrs_ms",
    "ecg_qt_ms", "ecg_qtc", "ecg_t_rel", "ecg_t_peak_ms", "ecg_st_rel",
)
CHANNEL_COUNTS = {"ppg": 16, "ecg": 5, "acc": 3}
BEAT_FIELDS = ("windows", "centers", "quality_scores", "quality_pass", "effective_mask")
RAW_COLUMNS = json.loads((VENDOR / "raw_feature_columns.json").read_text())
CACHE_VERSION = 1
_MODULES = None


@dataclass
class RawDataset:
    frame: pd.DataFrame
    templates: dict[str, np.ndarray]
    beats: dict[str, dict]
    provenance: dict

    @property
    def ids(self) -> list[str]:
        return self.frame.ID.tolist()

    def __getitem__(self, key):
        return getattr(self, key)


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _sources() -> dict[str, str]:
    paths = [Path(__file__), *sorted(VENDOR.glob("*.py")),
             VENDOR / "raw_feature_columns.json", VENDOR / "sources.json"]
    return {str(path.relative_to(Path(__file__).parent)): _sha256(path) for path in paths}


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _extractors():
    global _MODULES
    if _MODULES is None:
        prior = sys.modules.get("Data_Loader")
        try:
            loader = _load_module("Data_Loader", VENDOR / "Data_Loader.py")
            original = _load_module("_finalist_original_extract", VENDOR / "original_extract.py")
            updated = _load_module("_finalist_updated_extract", VENDOR / "updated_extract.py")
        finally:
            if prior is None:
                sys.modules.pop("Data_Loader", None)
            else:
                sys.modules["Data_Loader"] = prior
        _MODULES = loader, original, updated
    return _MODULES


def _metadata(segment: Mapping, subject: str, split: str, number: int, count: int) -> dict:
    return {
        "ID": segment["file_id"], "pid": subject, "split": split,
        "round": number, "n_rounds": count,
        "sbp": segment["sbp"], "dbp": segment["dbp"],
        "age": segment["age"], "height": segment["height"], "weight": segment["weight"],
        "sex": segment["sex"].lower(),
        "med_his": segment["medicationHis"].lower(),
        "med_today": segment["medicationToday"].lower(),
        "med_type": segment["medicationType"].lower(),
    }


def _read_frame(content: str, split: str) -> pd.DataFrame:
    # Shared and ECG-shape values were already parsed separately below. Preserve
    # their exact binary values when reading the combined portable cache.
    frame = pd.read_csv(io.StringIO(content), dtype={"ID": str, "pid": str, "med_type": str},
                        float_precision="round_trip")
    extra = pd.DataFrame({
        "male": frame.sex.astype(str).str.startswith("m").astype(int),
        "bmi": frame.weight / (frame.height / 100) ** 2,
        "med_his_yes": frame.med_his.astype(str).str.startswith("y").astype(int),
        "med_today_yes": frame.med_today.astype(str).str.startswith("y").astype(int),
        "med_type_num": pd.to_numeric(frame.med_type, errors="coerce"),
    })
    frame = pd.concat([frame, extra], axis=1)
    if split == "test":
        frame = frame.drop(columns=["sbp", "dbp"])
    elif not np.isfinite(frame[["sbp", "dbp"]].to_numpy(np.float64)).all():
        raise ValueError("Training MAT inputs must contain finite per-record BP targets")
    return frame


def _beat_mapping(result, record_id: str, subject: str) -> dict:
    return {
        "recording_id": record_id, "subject_id": subject,
        "windows": result.waveforms.copy(), "centers": result.r_samples.copy(),
        "quality_scores": result.quality_scores.copy(),
        "quality_pass": result.quality_mask.copy(), "effective_mask": result.effective_mask.copy(),
        "available": bool(len(result.r_samples)), "reference_mode": result.reference,
        "fallback": result.quality_fallback, "failure_reason": result.failure_reason,
    }


def _write_cache(directory: Path, csv_content: str, templates: dict,
                 beats: dict, manifest: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError(f"Refusing to overwrite an incomplete or different preprocessing cache: {directory}")
    (directory / "features.csv").write_text(csv_content)
    np.savez_compressed(directory / "templates.npz", **templates)
    rows, offsets = [], [0]
    for record in beats.values():
        rows.append({key: value for key, value in record.items() if key not in BEAT_FIELDS})
        offsets.append(offsets[-1] + len(record["windows"]))
    arrays = {name: np.concatenate([row[name] for row in beats.values()], axis=0) for name in BEAT_FIELDS}
    arrays.update(offsets=np.asarray(offsets, np.int64), rows=np.asarray([json.dumps(row) for row in rows]))
    np.savez_compressed(directory / "beats.npz", **arrays)
    manifest = dict(manifest, files={name: _sha256(directory / name)
                                   for name in ("features.csv", "templates.npz", "beats.npz")})
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


def _read_cache(directory: Path, identity: dict) -> RawDataset:
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["identity"] != identity:
        raise ValueError("Preprocessing cache source/input identity differs; use a fresh cache directory")
    for name, checksum in manifest["files"].items():
        if _sha256(directory / name) != checksum:
            raise ValueError(f"Preprocessing cache checksum differs: {name}")
    frame = _read_frame((directory / "features.csv").read_text(), identity["split"])
    with np.load(directory / "templates.npz", allow_pickle=False) as arrays:
        templates = {name: arrays[name].astype(np.float32) for name in CHANNEL_COUNTS}
    beats = {}
    with np.load(directory / "beats.npz", allow_pickle=False) as arrays:
        rows = [json.loads(str(value)) for value in arrays["rows"]]
        offsets = arrays["offsets"]
        # NpzFile decompresses a member on every __getitem__. Read each packed
        # array once, then slice its in-memory value for the individual records.
        packed = {key: arrays[key] for key in BEAT_FIELDS}
        for index, row in enumerate(rows):
            selected = slice(int(offsets[index]), int(offsets[index + 1]))
            beats[row["recording_id"]] = dict(row, **{key: packed[key][selected].copy() for key in BEAT_FIELDS})
    return RawDataset(frame, templates, beats, manifest)


def extract_dataset(data_root, split="test", cache_dir=None,
                    record_ids: Sequence[str] | None = None) -> RawDataset:
    """Extract a raw ``train/`` or ``test/`` directory, optionally selecting IDs.

    ``data_root`` can name the dataset root or the split directory itself.
    Selection changes output order only; every measurement uses one recording.
    Optional caches hold newly extracted signals/features, never predictions.
    Missing usable ECG/PPG beats remain explicit empty pools with reason strings.
    """
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")
    root = Path(data_root).resolve()
    folder = root / split if (root / split).is_dir() else root
    paths = sorted(folder.glob("*.mat"))
    if not paths:
        raise ValueError(f"No subject .mat files found in {folder}")
    requested = list(record_ids) if record_ids is not None else None
    if requested is not None:
        if not requested or len(set(requested)) != len(requested):
            raise ValueError("record_ids must contain unique recording IDs")
        subjects = {value.rsplit("_", 1)[0].removeprefix("subject_") for value in requested}
        paths = [path for path in paths if path.stem in subjects]
        if not paths:
            raise ValueError("Requested recording subjects are absent from raw data")
    identity = {
        "cache_version": CACHE_VERSION, "split": split, "record_ids": requested,
        "sources": _sources(),
        "inputs": [{"file": path.name, "sha256": _sha256(path), "bytes": path.stat().st_size}
                   for path in paths],
        "environment": {"numpy": np.__version__, "pandas": pd.__version__,
                        "scipy": __import__("scipy").__version__},
    }
    cache = Path(cache_dir).resolve() if cache_dir is not None else None
    if cache is not None and (cache / "manifest.json").is_file():
        return _read_cache(cache, identity)
    if cache is not None and cache.exists() and any(cache.iterdir()):
        raise ValueError(f"Use an empty preprocessing cache directory: {cache}")
    loader, original, updated = _extractors()
    selected = set(requested) if requested is not None else None
    rows, shapes, templates, beats = [], [], {name: [] for name in CHANNEL_COUNTS}, {}
    for file_index, path in enumerate(paths):
        segments = loader.load_subject_segments(str(path), channels=original.CHANNELS, with_target=split == "train")
        for number, segment in enumerate(segments, 1):
            rid = segment["file_id"]
            if selected is not None and rid not in selected:
                continue
            if rid in beats:
                raise ValueError(f"Duplicate recording ID: {rid}")
            row = _metadata(segment, path.stem, split, number, len(segments))
            result = extract_recording(original, segment["signal_map"])
            failed = not bool(result.features)
            row.update(result.features, failed=int(failed))
            if failed:
                row["error"] = result.failure_reason
            rows.append(row)
            # The updated source is kept separate so shared values always come
            # from the historical original extractor, including failure policy.
            try:
                updated_features = updated.process_round(segment["signal_map"])[0]
            except (ValueError, IndexError, KeyError, TypeError, FloatingPointError, OverflowError):
                updated_features = {}
            shapes.append({name: updated_features.get(name, np.nan) for name in ECG_SHAPE})
            for name, channels in CHANNEL_COUNTS.items():
                value = result.templates.get(name, np.zeros((5, channels, 120), np.float32))
                templates[name].append(np.asarray(value, np.float32))
            beats[rid] = _beat_mapping(result, rid, path.stem)
        if (file_index + 1) % 10 == 0 or file_index + 1 == len(paths):
            print(f"Preprocessed {file_index + 1}/{len(paths)} {split} subjects ({len(rows)} recordings)", flush=True)
    if not rows:
        raise ValueError("No requested recording IDs were found")
    # Shared and updated values historically passed through separate CSVs.
    shared = pd.DataFrame(rows).reindex(columns=RAW_COLUMNS)
    shared = pd.read_csv(io.StringIO(shared.to_csv(index=False)), dtype={"ID": str, "pid": str, "med_type": str})
    shape_frame = pd.read_csv(io.StringIO(pd.DataFrame(shapes, columns=ECG_SHAPE).to_csv(index=False)))
    raw_frame = pd.concat([shared, shape_frame], axis=1)
    # Keep already parsed numbers intact during the combined storage roundtrip.
    csv_content = raw_frame.to_csv(index=False)
    frame = _read_frame(csv_content, split)
    stored_templates = {name: np.stack(values).astype(np.float16) for name, values in templates.items()}
    if requested is not None:
        indices = {rid: index for index, rid in enumerate(frame.ID)}
        if set(requested) != set(indices):
            raise ValueError(f"Requested IDs absent from raw data: {sorted(set(requested) - set(indices))}")
        order = [indices[rid] for rid in requested]
        frame = frame.iloc[order].reset_index(drop=True)
        raw_frame = raw_frame.iloc[order].reset_index(drop=True)
        stored_templates = {name: value[order] for name, value in stored_templates.items()}
        beats = {rid: beats[rid] for rid in requested}
    manifest = {"identity": identity, "record_ids": frame.ID.tolist(),
                "records": len(frame), "subjects": int(frame.pid.nunique()),
                "failed_records": int(frame.failed.sum()),
                "unavailable_beat_records": sum(not row["available"] for row in beats.values()),
                "feature_precision": "original CSV default parse, updated shape CSV default parse",
                "template_precision": "float32 -> float16 -> float32",
                "beat_precision": "float64 resampled windows -> float16"}
    if cache is not None:
        _write_cache(cache, raw_frame.to_csv(index=False), stored_templates, beats, manifest)
    return RawDataset(frame, {name: value.astype(np.float32) for name, value in stored_templates.items()}, beats, manifest)
