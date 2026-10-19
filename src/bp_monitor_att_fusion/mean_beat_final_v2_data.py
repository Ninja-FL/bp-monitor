"""Read the immutable prepared v1 bundle without repeated tensor-byte replay.

No extraction, normalization fitting, or numerical substitution happens here.
File integrity and scientific identities remain mandatory; exact reconstruction
diagnostics remain available through the unchanged v1 loader.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import mean_beat_final_data as reference
from .beat_data import PreparedBeatPartition
from .data import PreparedPartition
from .runtime import ROOT, read_json, hash_json


def load_partition(directory, role):
    metadata = read_json(Path(directory) / f"{role}_metadata.json")
    if (metadata["role"] != role or metadata["partition_name"] != role
            or metadata["sampler_alias"] != ("train" if role == "train" else "validation")):
        raise ValueError("Prepared partition role differs")
    with np.load(Path(directory) / f"{role}.npz", allow_pickle=False) as archive:
        context_keys = {"ppg", "ecg", "acc", "tab", "acc_sc", "ecg_ok"} | ({"y"} if role == "train" else set())
        required = {"ids", "subjects", "offsets", "availability", "waveforms", "centers", "timestamps", "cache_indices"}
        if set(archive.files) != required | {"context__" + k for k in context_keys}:
            raise ValueError("Prepared fields or test target policy differ")
        arrays = {k: archive[k] for k in archive.files}
    ids, subjects = tuple(arrays["ids"].tolist()), tuple(arrays["subjects"].tolist())
    count, offsets, waves = len(ids), arrays["offsets"], arrays["waveforms"]
    if (not count or len(set(ids)) != count or len(subjects) != count
            or any(not isinstance(x, str) or not x for x in ids + subjects)
            or offsets.dtype != np.int64 or offsets.shape != (count + 1,)
            or offsets[0] != 0 or offsets[-1] != len(waves) or (np.diff(offsets) < 0).any()
            or waves.dtype != np.float32 or waves.shape[1:] != (5, 120)
            or not np.isfinite(waves).all()):
        raise ValueError("Invalid prepared identity, offsets, or waveform values")
    shapes = {"ppg": (count, 5, 16, 120), "ecg": (count, 5, 5, 120),
              "acc": (count, 5, 3, 120), "tab": (count, 309),
              "acc_sc": (count, 7), "ecg_ok": (count, 1), "y": (count, 2)}
    context = {}
    for key in context_keys:
        value = arrays["context__" + key]
        if value.shape != shapes[key] or not np.isfinite(value).all():
            raise ValueError(f"Invalid prepared context {key}")
        if value.dtype != np.float32:
            raise ValueError(f"Invalid context dtype {key}")
        if key == "ecg_ok" and not np.isin(value, [0, 1]).all():
            raise ValueError("Invalid ECG availability values")
        context[key] = torch.from_numpy(value.copy())
    pools = []
    for key, dtype in (("waveforms", np.float32), ("centers", np.int64),
                       ("timestamps", np.float64), ("cache_indices", np.int64)):
        packed = arrays[key]
        if packed.dtype != dtype or len(packed) != len(waves) or not np.isfinite(packed).all():
            raise ValueError(f"Invalid prepared pool {key}")
        if key != "waveforms" and packed.shape != (len(waves),):
            raise ValueError(f"Invalid prepared pool shape {key}")
        values = tuple(packed[offsets[i]:offsets[i + 1]].copy() for i in range(count))
        for value in values:
            value.setflags(write=False)
        pools.append(values)
    available = arrays["availability"]
    if (available.dtype != np.bool_ or available.shape != (count,)
            or not np.array_equal(available, np.diff(offsets) > 0)
            or len(metadata["normalization"]) != count or len(metadata["metadata"]) != count):
        raise ValueError("Invalid beat availability or metadata alignment")
    for row, (centers, times, indices) in enumerate(zip(pools[1], pools[2], pools[3])):
        if ((centers < 0).any() or (np.diff(centers) <= 0).any()
                or (indices < 0).any() or (np.diff(indices) <= 0).any()
                or (times < 0).any() or (np.diff(times) <= 0).any()
                or not np.array_equal(np.rint(times * 500), centers)):
            raise ValueError(f"Invalid beat ordering or source-sample time alignment: {ids[row]}")
    return PreparedBeatPartition(PreparedPartition(role, ids, subjects, context), *pools,
        tuple(metadata["normalization"]), torch.from_numpy(available.copy()), tuple(metadata["metadata"]))


def load_prepared(directory):
    directory = Path(directory).resolve()
    manifest = reference._strict_manifest(directory, reference.KIND)
    identity = manifest["identity"]
    if any(identity.get(k) != v for k, v in reference._sources().items()):
        raise ValueError("Prepared source or numerical environment differs")
    if read_json(directory / "provenance.json") != identity:
        raise ValueError("Prepared provenance differs")
    state = read_json(directory / "preprocessing.json")
    if (state["state_sha256"] != hash_json({k: v for k, v in state.items() if k != "state_sha256"})
            or state["state_sha256"] != manifest["preprocessing_state_sha256"]
            or state["identity"] != identity["inputs"] or state["bp_scale"] != 12.0):
        raise ValueError("Invalid fitted preprocessing identity")
    partitions = {role: load_partition(directory, role) for role in ("train", "test")}
    frames = {role: pd.read_csv(directory / f"{role}_frame.csv", dtype={"ID": str, "pid": str},
                               float_precision="round_trip") for role in partitions}
    for role, part in partitions.items():
        if ((len(part.ids), len(set(part.subjects))) != reference.EXPECTED_COUNTS[role]
                or tuple(frames[role].ID) != part.ids or tuple(frames[role].pid) != part.subjects):
            raise ValueError("Prepared population or row alignment differs")
    train, test = partitions["train"], partitions["test"]
    if set(train.subjects) & set(test.subjects) or any(k in frames["test"] for k in reference.TARGETS):
        raise ValueError("Training/test overlap or test targets")
    targets = frames["train"][["sbp", "dbp"]].to_numpy(np.float64)
    center = np.asarray(state["bp_center"], np.float32)
    if (not np.isfinite(targets).all() or not np.array_equal(center, targets.mean(0).astype(np.float32))
            or not np.array_equal(train.context.arrays["y"].numpy(), ((targets - center) / 12).astype(np.float32))
            or state["training_ids_sha256"] != hash_json(list(train.ids))
            or (state["training_rows"], state["training_subjects"]) != (3620, 900)):
        raise ValueError("Full-training targets or fitted centering differ")
    return {**partitions, "train_frame": frames["train"], "test_frame": frames["test"],
            "preprocessing": state, "manifest": manifest}
