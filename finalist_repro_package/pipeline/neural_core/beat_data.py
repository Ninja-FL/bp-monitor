"""Individual-beat input preparation and sampling for the frozen BS1 protocol.

The existing M2 context preprocessing and sampler remain the sole implementation
of context inputs. This module adds only a whole-minute sequence, using its own
CPU generator and the existing paired ECG/PPG dropout decision. It contains no
model, time-position encoder, training loop, or extraction implementation.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .data import PreparedPartition
from .sampling import (_check_generator, _check_partition, _indices_tensor,
                       sample_batch)


MAX_BEATS = 32
SOURCE_RATE_HZ = 500
BEAT_SEED_OFFSET = 40000
NORMALIZATION_EPSILON = 1.0e-6
CHANNEL_ORDER = ("ecg", "infrared", "red", "green", "blue")


@dataclass(frozen=True)
class BeatRecord:
    """One verified cache row, retaining all in-bounds pre-selection windows."""

    recording_id: str
    subject_id: str
    windows: np.ndarray
    centers: np.ndarray
    quality_scores: np.ndarray
    quality_pass: np.ndarray
    effective_mask: np.ndarray
    available: bool
    reference_mode: str
    fallback: bool
    failure_reason: str | None = None


@dataclass(frozen=True)
class PreparedBeatPartition:
    """Normalized variable-length pools joined to untouched prepared context."""

    context: PreparedPartition
    waveforms: tuple[np.ndarray, ...]
    centers: tuple[np.ndarray, ...]
    timestamps: tuple[np.ndarray, ...]
    cache_indices: tuple[np.ndarray, ...]
    normalization: tuple[dict[str, Any], ...]
    availability: torch.Tensor
    metadata: tuple[dict[str, Any], ...]

    @property
    def name(self) -> str:
        return self.context.name

    @property
    def ids(self) -> tuple[str, ...]:
        return self.context.ids

    @property
    def subjects(self) -> tuple[str, ...]:
        return self.context.subjects


def effective_quality_mask(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Preserve strict upstream quality and its all-individual-beat fallback."""
    values = np.asarray(scores)
    if values.ndim != 1 or not np.issubdtype(values.dtype, np.floating):
        raise ValueError("quality scores must be a one-dimensional floating array")
    passed = np.isfinite(values) & (values > 0.7)
    fallback = bool(len(values) > 0 and passed.sum() < 3)
    effective = np.ones(len(values), dtype=bool) if fallback else passed.copy()
    return passed, effective, fallback


def validate_beat_record(record: BeatRecord) -> None:
    """Reject identity/schema/quality contradictions rather than hiding them."""
    if not isinstance(record, BeatRecord):
        raise ValueError("cache record must be a BeatRecord")
    if (not isinstance(record.recording_id, str) or not record.recording_id
            or not isinstance(record.subject_id, str) or not record.subject_id):
        raise ValueError("beat recording and subject identities must be nonempty strings")
    windows = record.windows
    if (not isinstance(windows, np.ndarray) or windows.dtype != np.float16
            or windows.ndim != 3 or windows.shape[1:] != (5, 120)):
        raise ValueError("cached beat windows must be float16 with shape (N, 5, 120)")
    if not np.isfinite(windows).all():
        raise ValueError("cached beat windows must be finite; failed extraction must be an empty record")
    count = len(windows)
    for name, dtype in (("centers", np.int64), ("quality_scores", np.float64),
                        ("quality_pass", np.bool_), ("effective_mask", np.bool_)):
        value = getattr(record, name)
        if not isinstance(value, np.ndarray) or value.dtype != dtype or value.shape != (count,):
            raise ValueError(f"{name} must be {np.dtype(dtype)} with shape (N,)")
    if (record.centers < 0).any() or (np.diff(record.centers) <= 0).any():
        raise ValueError("beat centers must be nonnegative, strictly increasing and unique")
    passed, effective, fallback = effective_quality_mask(record.quality_scores)
    if (not np.array_equal(record.quality_pass, passed)
            or not np.array_equal(record.effective_mask, effective)
            or type(record.fallback) is not bool or record.fallback != fallback):
        raise ValueError("cached quality flags or fallback disagree with the original correlations")
    if type(record.available) is not bool or record.available != bool(count):
        raise ValueError("beat availability must agree with the nonempty finite window pool")
    if record.reference_mode not in ("direct", "guided", "unavailable"):
        raise ValueError("unsupported R-reference provenance")
    if record.available and record.reference_mode == "unavailable":
        raise ValueError("available beats require a direct or guided R-reference")
    if count:
        if record.failure_reason is not None:
            raise ValueError("an available sequence cannot also have a failure reason")
    elif not isinstance(record.failure_reason, str) or not record.failure_reason.strip():
        raise ValueError("an empty sequence must retain its unavailable/failure reason")


# Public cache-facing spelling; kept separate from extraction and loader code.
validate_record = validate_beat_record


def normalize_beat_pool(windows: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Transform a *full effective pool* before K-selection, without population fit.

    Quantization is part of the contract: float16 cache -> float32 load ->
    float64 statistics and transform -> float32 output. Each overlapping crop
    sample counts once for each beat containing it. No clipping or per-beat
    normalization is performed. A zero channel remains valid input.
    """
    if (not isinstance(windows, np.ndarray) or windows.dtype != np.float16
            or windows.ndim != 3 or windows.shape[1:] != (5, 120)):
        raise ValueError("normalization requires a float16 (N, 5, 120) cache pool")
    if not np.isfinite(windows).all():
        raise ValueError("normalization requires finite beat windows")
    count = len(windows)
    stats: dict[str, Any] = {"pool_beats": count, "epsilon": NORMALIZATION_EPSILON}
    if count == 0:
        stats.update(ecg_max_abs=None, ecg_divisor=None, ppg_mean=[None] * 4,
                     ppg_std=[None] * 4, ppg_divisor=[None] * 4)
        return np.empty((0, 5, 120), dtype=np.float32), stats
    loaded = windows.astype(np.float32).astype(np.float64)
    ecg_max = float(np.abs(loaded[:, 0]).max())
    ppg_mean = loaded[:, 1:].mean(axis=(0, 2))
    ppg_std = loaded[:, 1:].std(axis=(0, 2), ddof=0)
    ecg_divisor = ecg_max + NORMALIZATION_EPSILON
    ppg_divisor = ppg_std + NORMALIZATION_EPSILON
    loaded[:, 0] /= ecg_divisor
    loaded[:, 1:] = ((loaded[:, 1:] - ppg_mean[None, :, None])
                     / ppg_divisor[None, :, None])
    normalized = np.ascontiguousarray(loaded, dtype=np.float32)
    if not np.isfinite(normalized).all():
        raise ValueError("full-pool normalization produced nonfinite values")
    stats.update(ecg_max_abs=ecg_max, ecg_divisor=ecg_divisor,
                 ppg_mean=ppg_mean.tolist(), ppg_std=ppg_std.tolist(),
                 ppg_divisor=ppg_divisor.tolist())
    return normalized, stats


def prepare_beat_partition(context: PreparedPartition,
                           records: Mapping[str, BeatRecord]) -> PreparedBeatPartition:
    """Join by exact recording identity and normalize only this partition's pools.

    ``context`` must already have been transformed with persisted M2 statistics
    fitted exclusively on training rows. This function never estimates context
    statistics or target means, and never accesses other partition's waveforms.
    A mapping may contain both labelled partitions; context order is preserved.
    """
    if context.name not in ("train", "validation"):
        raise ValueError("BS2 prepares train/validation only; competition test is inventory-only")
    count = _check_partition(context)
    if (len(set(context.ids)) != count or not isinstance(records, Mapping)
            or not set(context.ids).issubset(records)):
        raise ValueError("beat cache does not uniquely cover the context recording identities")
    quality = context.arrays["ecg_ok"][:, 0]
    if not bool(torch.all((quality == 0) | (quality == 1))):
        raise ValueError("context ecg_ok must contain binary availability values")
    waves, centers, times, cache_indices, statistics, available, metadata = [], [], [], [], [], [], []
    for index, (rid, subject) in enumerate(zip(context.ids, context.subjects)):
        record = records[rid]
        validate_beat_record(record)
        if record.recording_id != rid or record.subject_id != subject:
            raise ValueError("beat recording/subject identity differs from the frozen context row")
        if record.available and not bool(quality[index]):
            raise ValueError("available beat pool contradicts upstream context ecg_ok")
        selected = np.flatnonzero(record.effective_mask).astype(np.int64)
        normalized, stats = normalize_beat_pool(record.windows[selected])
        selected_centers = record.centers[selected].copy()
        timestamps = selected_centers.astype(np.float64) / SOURCE_RATE_HZ
        for value in (normalized, selected_centers, timestamps, selected):
            value.setflags(write=False)
        waves.append(normalized)
        centers.append(selected_centers)
        times.append(timestamps)
        cache_indices.append(selected)
        statistics.append(stats)
        available.append(record.available)
        metadata.append({"reference_mode": record.reference_mode,
                         "fallback": record.fallback, "failure_reason": record.failure_reason,
                         "in_bounds_beats": len(record.windows),
                         "quality_passing_beats": int(record.quality_pass.sum())})
    return PreparedBeatPartition(context, tuple(waves), tuple(centers), tuple(times),
                                 tuple(cache_indices), tuple(statistics),
                                 torch.tensor(available, dtype=torch.bool), tuple(metadata))


def make_beat_generator(seed: int) -> torch.Generator:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("model seed must be a nonnegative integer")
    return torch.Generator(device="cpu").manual_seed(BEAT_SEED_OFFSET + seed)


def selected_beat_indices(count: int, *, uniforms: np.ndarray | None = None) -> np.ndarray:
    """Frozen rank bins; absent uniforms select deterministic evaluation midpoints."""
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 0:
        raise ValueError("beat count must be a nonnegative integer")
    if uniforms is not None:
        if (not isinstance(uniforms, np.ndarray) or uniforms.dtype != np.float64
                or uniforms.shape != (MAX_BEATS,) or not np.isfinite(uniforms).all()
                or (uniforms < 0).any() or (uniforms >= 1).any()):
            raise ValueError("training draws must be 32 finite float64 uniforms in [0, 1)")
    if count <= MAX_BEATS:
        return np.arange(count, dtype=np.int64)
    edges = np.arange(MAX_BEATS + 1, dtype=np.int64) * count // MAX_BEATS
    left, right = edges[:-1], edges[1:]
    if uniforms is None:
        return (left + right - 1) // 2
    return left + np.floor(uniforms * (right - left)).astype(np.int64)


def _check_prepared(partition: PreparedBeatPartition) -> int:
    if not isinstance(partition, PreparedBeatPartition):
        raise ValueError("expected a prepared beat partition")
    count = _check_partition(partition.context)
    if partition.name not in ("train", "validation"):
        raise ValueError("BS2 permits only train/validation inputs")
    if any(len(getattr(partition, key)) != count for key in
           ("waveforms", "centers", "timestamps", "cache_indices", "normalization", "metadata")):
        raise ValueError("prepared beat fields differ from context row count")
    if (not isinstance(partition.availability, torch.Tensor)
            or partition.availability.device.type != "cpu"
            or partition.availability.dtype != torch.bool
            or tuple(partition.availability.shape) != (count,)):
        raise ValueError("prepared beat availability must be a CPU boolean row vector")
    return count


def sample_beat_batch(partition: PreparedBeatPartition,
                     indices: Sequence[int] | torch.Tensor, *, training: bool,
                     context_generator: torch.Generator | None = None,
                     beat_generator: torch.Generator | None = None,
                     view: int | None = None,
                     device: str | torch.device = "cpu") -> dict[str, Any]:
    """Add beat tensors to the unchanged M2 batch, with independent sampling RNG.

    ``beat_valid_mask`` marks actual selected beats, independent of artificial
    modality dropout. The future model must combine it with ``beat_present``
    before encoding/attention. Padding contains zeros; padding indices are -1.
    ``beat_timestamps`` stay float64 at the original 2 ms source resolution.
    No waveform augmentation is applied to this new sequence.
    """
    if not isinstance(training, bool):
        raise ValueError("training must be a boolean")
    count = _check_prepared(partition)
    index = _indices_tensor(indices, count)
    if training:
        _check_generator(context_generator)
        _check_generator(beat_generator)
        if context_generator is beat_generator:
            raise ValueError("context and beat sampling require separate private generators")
    # Context sampling owns all existing view/noise/dropout draws unchanged.
    batch = sample_batch(partition.context, index, training=training,
                         generator=context_generator, view=view, device=device)
    batch_size = len(index)
    draws = (torch.rand((batch_size, MAX_BEATS), dtype=torch.float64,
                        generator=beat_generator).numpy() if training else None)
    waves = np.zeros((batch_size, MAX_BEATS, 5, 120), dtype=np.float32)
    times = np.zeros((batch_size, MAX_BEATS), dtype=np.float64)
    centers = np.full((batch_size, MAX_BEATS), -1, dtype=np.int64)
    pool_indices = np.full((batch_size, MAX_BEATS), -1, dtype=np.int64)
    cache_indices = np.full((batch_size, MAX_BEATS), -1, dtype=np.int64)
    mask = np.zeros((batch_size, MAX_BEATS), dtype=bool)
    for row, source in enumerate(index.tolist()):
        chosen = selected_beat_indices(len(partition.waveforms[source]),
                                       uniforms=None if draws is None else draws[row])
        used = len(chosen)
        waves[row, :used] = partition.waveforms[source][chosen]
        times[row, :used] = partition.timestamps[source][chosen]
        centers[row, :used] = partition.centers[source][chosen]
        pool_indices[row, :used] = chosen
        cache_indices[row, :used] = partition.cache_indices[source][chosen]
        mask[row, :used] = True
    target_device = torch.device(device)
    added = {"beat_waveforms": waves, "beat_timestamps": times, "beat_centers": centers,
             "beat_pool_indices": pool_indices, "beat_cache_indices": cache_indices,
             "beat_valid_mask": mask}
    batch.update({key: torch.from_numpy(value).to(device=target_device)
                  for key, value in added.items()})
    batch["beat_availability"] = partition.availability[index].to(device=target_device)
    batch["beat_dropout_keep"] = batch["dropout_keep"][:, 2].clone()
    batch["beat_present"] = batch["beat_availability"] & batch["beat_dropout_keep"]
    return batch


def epoch_beat_batches(partition: PreparedBeatPartition, *,
                       context_generator: torch.Generator,
                       beat_generator: torch.Generator, batch_size: int = 64,
                       device: str | torch.device = "cpu") -> Iterator[dict[str, Any]]:
    """Preserve M2 epoch order and all context draws while sampling new beats."""
    if partition.name != "train":
        raise ValueError("epoch sampling is permitted only for the train partition")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    _check_generator(context_generator)
    _check_generator(beat_generator)
    if context_generator is beat_generator:
        raise ValueError("context and beat sampling require separate private generators")
    count = _check_prepared(partition)
    order = torch.randperm(count, generator=context_generator)
    for start in range(0, count, batch_size):
        yield sample_beat_batch(partition, order[start:start + batch_size], training=True,
                                context_generator=context_generator,
                                beat_generator=beat_generator, device=device)
