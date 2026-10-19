"""Verified frozen partitions and training-only upstream preprocessing for M2.

The paired five-channel ``ecg`` field is deliberately kept intact here. View
selection and noise precede its separation in the batch adapter. This module
contains no model, fit loop, split generation, or competition-test preparation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from bp_monitor_hybrid.extraction import load_cache
from bp_monitor_hybrid.runtime import hash_file, hash_json, load_upstream, read_json


TARGETS = ("sbp", "dbp")
WAVE_CHANNELS = {"ppg": 16, "ecg": 5, "acc": 3}
STATE_KIND = "att_fusion_training_preprocessing"
STATE_VERSION = 1
PARENT_MANIFEST_SHA256 = "00a2305228d80694d6ed019be1c1f03059e5a66a19370db404178e66ae4f6675"
SPLIT_MANIFEST_SHA256 = "57a84f3927aee0e4c241b004d5d0c4a0204844b65714d0c1ee81b498560d267a"
PARENT_CACHE_FINGERPRINT = "f746ab28e8401e7d538bb82906e7c9b96823f74d1fba91f52c5233b0379d5d72"


@dataclass(frozen=True)
class PreparedPartition:
    name: str
    ids: tuple[str, ...]
    subjects: tuple[str, ...]
    arrays: dict[str, torch.Tensor]


@dataclass(frozen=True)
class VerifiedInputs:
    data_root: Path
    identity: dict[str, Any]
    counts: dict[str, Any]
    _frame: pd.DataFrame = field(repr=False)
    _templates: dict[str, np.ndarray] = field(repr=False)
    _indices: dict[str, np.ndarray] = field(repr=False)

    def partition(self, name: str) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
        """Return independent arrays in exact frozen-ID order, never test rows."""
        if name not in ("train", "validation"):
            raise ValueError("M2 permits train/validation preparation only; test is inventory-only")
        indices = self._indices[name]
        return (self._frame.iloc[indices].copy(deep=True).reset_index(drop=True),
                {key: value[indices].copy() for key, value in self._templates.items()})


def _schemas(upstream) -> dict[str, list[str]]:
    columns = {
        "tab": list(upstream.common.DEMO + upstream.fusion.TAB_SIGNAL),
        "missing_indicators": list(upstream.fusion.TAB_SIGNAL),
        "acc": list(upstream.fusion.ACC_SCALARS),
        "targets": list(TARGETS),
    }
    if ([len(columns[key]) for key in ("tab", "missing_indicators", "acc")]
            != [159, 150, 7] or any(len(value) != len(set(value)) for value in columns.values())):
        raise ValueError("Pinned upstream neural column schema changed")
    return columns


def _check_frame_and_templates(df, templates, columns, *, labelled: bool) -> None:
    required = {"ID", "pid", "ecg_ok", *columns["tab"], *columns["acc"]}
    if labelled:
        required.update(TARGETS)
    if not df.columns.is_unique or not required.issubset(df.columns):
        raise ValueError("Missing or duplicate upstream input columns")
    if not len(df) or df["ID"].isna().any() or not df["ID"].is_unique or df["pid"].isna().any():
        raise ValueError("Recording/subject identities must be nonmissing and recording IDs unique")
    if not all(isinstance(value, str) for value in df["ID"]):
        raise ValueError("Recording IDs must be strings")
    numeric = df[list(dict.fromkeys(columns["tab"] + columns["acc"]))].to_numpy(dtype=float)
    if np.isinf(numeric).any():
        raise ValueError("Infinite tabular/scalar inputs")
    if not df["ecg_ok"].fillna(0).isin((0, 1)).all():
        raise ValueError("ecg_ok must be binary or missing")
    if labelled and not np.isfinite(df[list(TARGETS)].to_numpy(dtype=float)).all():
        raise ValueError("Labelled partitions require finite SBP/DBP targets")
    if set(templates) != set(WAVE_CHANNELS):
        raise ValueError("Unexpected template fields")
    for key, channels in WAVE_CHANNELS.items():
        value = np.asarray(templates[key])
        if value.dtype != np.float32 or value.shape != (len(df), 5, channels, 120):
            raise ValueError(f"Invalid {key} template shape or dtype")
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite {key} templates")


def _partition_indices(df, frozen, expected_counts):
    if frozen.get("schema_version") != 1:
        raise ValueError("Unsupported frozen split schema")
    id_sets, subject_sets, indices = {}, {}, {}
    lookup = {rid: index for index, rid in enumerate(df["ID"])}
    for name in ("train", "validation"):
        ids = frozen.get(f"{name}_ids", [])
        subjects = frozen.get(f"{name}_subjects", [])
        expected = expected_counts[name]
        if (not isinstance(ids, list) or not isinstance(subjects, list)
                or not all(isinstance(value, str) for value in ids + subjects)
                or len(ids) != expected["recordings"] or len(set(ids)) != len(ids)
                or len(subjects) != expected["subjects"] or len(set(subjects)) != len(subjects)):
            raise ValueError(f"Frozen {name} recording/subject inventory differs")
        id_sets[name], subject_sets[name] = set(ids), set(subjects)
        if not set(ids).issubset(lookup):
            raise ValueError(f"Frozen {name} recordings missing from parent cache")
        indices[name] = np.asarray([lookup[rid] for rid in ids], dtype=np.int64)
        selected = df.iloc[indices[name]]
        if set(selected["pid"]) != set(subjects) or not (selected["split"] == "train").all():
            raise ValueError(f"Frozen {name} subject/record membership mismatch")
        # Check every ID/subject pair, rather than merely comparing subject sets.
        if any(rid.rsplit("_", 1)[0] != f"subject_{pid}"
               for rid, pid in zip(selected["ID"], selected["pid"])):
            raise ValueError("Recording identity disagrees with its subject")
    if id_sets["train"] & id_sets["validation"] or subject_sets["train"] & subject_sets["validation"]:
        raise ValueError("Frozen partitions overlap")
    if set(df.loc[df["split"] == "train", "ID"]) != id_sets["train"] | id_sets["validation"]:
        raise ValueError("Labelled cache inventory differs from frozen assignments")
    return indices


def load_verified_inputs(config: dict, *, data_root: Path, cache_dir: Path,
                         split_path: Path) -> VerifiedInputs:
    """Verify the accepted cache before joining its rows to frozen IDs.

    The unchanged parent loader validates raw-file, shard, merged artifact,
    numerical-environment, source and target-column identities. Its extraction
    provenance already binds target values to the independently read cuffs.
    """
    cache_dir, split_path, data_root = map(Path, (cache_dir, split_path, data_root))
    if (config["parent_manifest_sha256"] != PARENT_MANIFEST_SHA256
            or config["split_manifest_sha256"] != SPLIT_MANIFEST_SHA256
            or Path(config["parent_cache"]).name != PARENT_CACHE_FINGERPRINT):
        raise ValueError("Configured identities differ from accepted M1 pins")
    parent_hash = hash_file(cache_dir / "manifest.json")
    split_hash = hash_file(split_path)
    if parent_hash != config["parent_manifest_sha256"]:
        raise ValueError("Parent cache manifest differs from frozen M1 identity")
    if split_hash != config["split_manifest_sha256"]:
        raise ValueError("Frozen split manifest checksum differs")
    frozen = read_json(split_path)
    df, templates, manifest = load_cache(cache_dir, data_root=data_root)
    if manifest.get("pilot") != 0 or manifest["fingerprint"] != Path(config["parent_cache"]).name:
        raise ValueError("M2 requires the accepted complete parent cache")
    if "split" not in df or not df["split"].isin(("train", "test")).all():
        raise ValueError("Unexpected cache partition labels")
    columns = _schemas(load_upstream(data_root))
    _check_frame_and_templates(df, templates, columns, labelled=False)
    labelled = df.loc[df["split"] == "train"]
    test = df.loc[df["split"] == "test"]
    if (not set(TARGETS).issubset(df.columns)
            or not np.isfinite(labelled[list(TARGETS)].to_numpy(dtype=float)).all()
            or not test[list(TARGETS)].isna().all().all()):
        raise ValueError("Labelled/test target availability or SBP/DBP alignment differs")
    if set(test["pid"]) & set(labelled["pid"]):
        raise ValueError("Competition-test subjects overlap labelled subjects")
    indices = _partition_indices(df, frozen, config["partitions"])
    counts = {name: {"recordings": len(value), "subjects": int(df.iloc[value]["pid"].nunique())}
              for name, value in indices.items()}
    train = df.iloc[indices["train"]]
    counts["train"].update(unusable_r=int((train["ecg_ok"].fillna(0) == 0).sum()),
                           extraction_failures=int(train["failed"].sum()))
    counts["test_inventory"] = {"recordings": len(test), "subjects": int(test["pid"].nunique())}
    if (manifest["record_counts"] != {"train": len(labelled), "test": len(test)}
            or manifest["subject_counts"] != {"train": int(labelled["pid"].nunique()),
                                               "test": int(test["pid"].nunique())}):
        raise ValueError("Parent inventory counts differ from verified cache")
    identity = {
        "parent_cache_fingerprint": manifest["fingerprint"],
        "parent_manifest_sha256": parent_hash, "split_manifest_sha256": split_hash,
        "frozen_assignments_sha256": hash_json({key: frozen[key] for key in
            ("train_ids", "train_subjects", "validation_ids", "validation_subjects")}),
        "partition_ids_sha256": {name: hash_json(df.iloc[rows]["ID"].tolist())
                                 for name, rows in indices.items()},
        "cache_ids_sha256": hash_json(df["ID"].tolist()),
        "target_order": list(TARGETS), "test_use": "inventory_integrity_only",
    }
    return VerifiedInputs(data_root.resolve(), identity, counts, df, templates, indices)


def _json_numbers(series) -> list[float | None]:
    return [None if pd.isna(value) else float(value) for value in series]


def _training_identity(inputs: VerifiedInputs) -> dict[str, Any]:
    frame = inputs._frame.iloc[inputs._indices["train"]]
    return {"training_ids_sha256": hash_json(frame["ID"].tolist()),
            "training_rows": len(frame), "training_subjects": int(frame["pid"].nunique())}


def fit_preprocessing(inputs: VerifiedInputs) -> dict[str, Any]:
    """Estimate statistics from the training partition exclusively, once."""
    upstream = load_upstream(inputs.data_root)
    columns = _schemas(upstream)
    frame = inputs._frame.iloc[inputs._indices["train"]]
    if len(frame) < 2:
        raise ValueError("Training preprocessing requires at least two rows")
    stats = {}
    for key in ("tab", "acc"):
        values = frame[columns[key]].astype(float)
        stats[key] = {"columns": columns[key], "mean": _json_numbers(values.mean()),
                      "std_plus_epsilon": _json_numbers(values.std() + 1e-6)}
    state = {
        "schema_version": STATE_VERSION, "kind": STATE_KIND, "identity": inputs.identity,
        "columns": columns, "stats": stats,
        "bp_center": frame[list(TARGETS)].mean().to_numpy(dtype=np.float32).astype(float).tolist(),
        "bp_scale": 12.0, **_training_identity(inputs),
    }
    state["state_sha256"] = hash_json(state)
    _validate_state(inputs, state, columns)
    return state


def _validate_state(inputs, state, columns) -> None:
    expected = {"schema_version", "kind", "identity", "columns", "stats", "bp_center",
                "bp_scale", "training_ids_sha256", "training_rows", "training_subjects", "state_sha256"}
    if not isinstance(state, dict) or set(state) != expected:
        raise ValueError("Invalid preprocessing state fields")
    if (state["schema_version"] != STATE_VERSION or state["kind"] != STATE_KIND
            or state["identity"] != inputs.identity or state["columns"] != columns
            or state["bp_scale"] != 12.0
            or any(state[key] != value for key, value in _training_identity(inputs).items())):
        raise ValueError("Preprocessing identity, columns, training rows or target transformation differs")
    if state["state_sha256"] != hash_json({key: value for key, value in state.items() if key != "state_sha256"}):
        raise ValueError("Preprocessing state checksum mismatch")
    if (not isinstance(state["bp_center"], list) or len(state["bp_center"]) != 2
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not np.isfinite(value) for value in state["bp_center"])):
        raise ValueError("Invalid target means")
    center = np.asarray(state["bp_center"], dtype=np.float64)
    if not np.array_equal(center, center.astype(np.float32).astype(np.float64)):
        raise ValueError("Saved target means must preserve float32 centering")
    if not isinstance(state["stats"], dict) or set(state["stats"]) != {"tab", "acc"}:
        raise ValueError("Invalid preprocessing statistics")
    for key in ("tab", "acc"):
        value = state["stats"][key]
        if (not isinstance(value, dict) or set(value) != {"columns", "mean", "std_plus_epsilon"}
                or value["columns"] != columns[key]):
            raise ValueError("Saved statistic column order differs")
        for field_name in ("mean", "std_plus_epsilon"):
            numbers = value[field_name]
            if not isinstance(numbers, list) or len(numbers) != len(columns[key]):
                raise ValueError("Invalid saved statistic lengths")
            for number in numbers:
                if number is not None and (isinstance(number, bool) or not isinstance(number, (int, float))
                                           or not np.isfinite(number)
                                           or (field_name == "std_plus_epsilon" and number <= 0)):
                    raise ValueError("Invalid saved numerical statistics")
        if any(mean is None and std is not None for mean, std in zip(value["mean"], value["std_plus_epsilon"])):
            raise ValueError("Missing-column statistic inconsistency")


def _transform_arrays(upstream, frame, templates, state):
    stats = {key: tuple(pd.Series(value[field_name], index=value["columns"], dtype=float)
                        for field_name in ("mean", "std_plus_epsilon"))
             for key, value in state["stats"].items()}
    has_targets = all(target in frame for target in TARGETS)
    if any(target in frame for target in TARGETS) and not has_targets:
        raise ValueError("Provide both target columns or neither")
    supplied = frame.copy()
    if not has_targets:
        for target in TARGETS:
            supplied[target] = np.nan
    arrays, _ = upstream.fusion.make_arrays(supplied, templates, stats=stats)
    if has_targets:
        targets = (frame[list(TARGETS)].to_numpy(dtype=float)
                   - np.asarray(state["bp_center"], dtype=np.float32)) / state["bp_scale"]
        arrays["y"] = torch.from_numpy(np.ascontiguousarray(targets, dtype=np.float32))
    else:
        del arrays["y"]
    for key, value in arrays.items():
        if value.dtype != torch.float32 or value.device.type != "cpu" or not torch.isfinite(value).all():
            raise ValueError(f"Invalid prepared {key} values")
    return arrays


def transform_partition(inputs: VerifiedInputs, name: str, state: dict) -> PreparedPartition:
    """Apply persisted statistics without estimating any validation quantities."""
    upstream = load_upstream(inputs.data_root)
    columns = _schemas(upstream)
    _validate_state(inputs, state, columns)
    frame, templates = inputs.partition(name)
    _check_frame_and_templates(frame, templates, columns, labelled=True)
    arrays = _transform_arrays(upstream, frame, templates, state)
    return PreparedPartition(name, tuple(frame["ID"]), tuple(frame["pid"]), arrays)
