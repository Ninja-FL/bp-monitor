"""Paired, reproducible input sampling for the frozen M1 comparison.

The prepared ECG field stays together through view selection and noise. Only
then is it split into the ECG and R-aligned PPG streams. Availability is data
metadata; replacing missing inputs with learned vectors belongs to the model.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from .data import PreparedPartition


STREAM_ORDER = ("tab", "ppg_morph", "ecg_r", "ppg_r", "acc")
VIEW_ORDER = ("ppg", "ecg", "acc")
NOISE_STD = 0.03
MODALITY_DROPOUT = 0.15
DATA_SEED_OFFSET = 10000


def make_data_generator(seed: int) -> torch.Generator:
    """Create the CPU data RNG, separate from model initialization/dropout."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("model seed must be a nonnegative integer")
    return torch.Generator(device="cpu").manual_seed(DATA_SEED_OFFSET + seed)


def _check_generator(generator: torch.Generator | None) -> torch.Generator:
    if not isinstance(generator, torch.Generator):
        raise ValueError("training requires an explicit CPU data generator")
    if generator.device.type != "cpu":
        raise ValueError("the data generator must use CPU")
    return generator


def _check_partition(partition: PreparedPartition) -> int:
    n = len(partition.ids)
    if len(partition.subjects) != n:
        raise ValueError("recording IDs and subject IDs must have equal length")
    expected = {
        "ppg": (n, 5, 16, 120),
        "ecg": (n, 5, 5, 120),
        "acc": (n, 5, 3, 120),
        "tab": (n, 309),
        "acc_sc": (n, 7),
        "ecg_ok": (n, 1),
    }
    if "y" in partition.arrays:
        expected["y"] = (n, 2)
    for name, shape in expected.items():
        value = partition.arrays.get(name)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
            raise ValueError(f"prepared {name} must have shape {shape}")
        if value.device.type != "cpu" or value.dtype != torch.float32:
            raise ValueError(f"prepared {name} must be a CPU float32 tensor")
    return n


def _indices_tensor(indices: Sequence[int] | torch.Tensor, n: int) -> torch.Tensor:
    index = torch.as_tensor(indices, device="cpu")
    if index.ndim != 1 or index.numel() == 0:
        raise ValueError("batch indices must be a nonempty one-dimensional sequence")
    if index.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("batch indices must be integers")
    index = index.to(dtype=torch.long)
    if bool(torch.any(index < 0)) or bool(torch.any(index >= n)):
        raise ValueError("batch index is outside the prepared partition")
    return index


def sample_batch(
    partition: PreparedPartition,
    indices: Sequence[int] | torch.Tensor,
    *,
    training: bool,
    generator: torch.Generator | None = None,
    view: int | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Return five encoder inputs plus identities, targets and availability.

    ``availability``, ``dropout_keep`` and ``present`` have columns in
    :data:`STREAM_ORDER`; ``view_indices`` has columns in :data:`VIEW_ORDER`.
    ``present = availability & dropout_keep``. Neither genuine missingness nor
    artificial dropout zeros the waveform tensors: M3 applies the masks.

    Training draws views for PPG/combined ECG/ACC, then Gaussian noise in that
    order, then independent PPG/paired/ACC dropout decisions. All draws include
    rows whose signals are actually unavailable. Evaluation uses a fixed view
    for all streams, with no noise, artificial dropout or RNG consumption.
    """
    if not isinstance(training, bool):
        raise ValueError("training must be a boolean")
    if training:
        if partition.name != "train":
            raise ValueError("augmentation is permitted only for the train partition")
        generator = _check_generator(generator)
        if view is not None:
            raise ValueError("training samples its views; do not supply a fixed view")
    elif isinstance(view, bool) or not isinstance(view, int) or not 0 <= view < 5:
        raise ValueError("evaluation requires an integer view from 0 through 4")

    target_device = torch.device(device)
    n = _check_partition(partition)
    index = _indices_tensor(indices, n)
    count = index.numel()
    quality = partition.arrays["ecg_ok"][index, 0]
    if not bool(torch.all((quality == 0) | (quality == 1))):
        raise ValueError("ecg_ok must contain binary availability values")

    if training:
        selections = [torch.randint(5, (count,), generator=generator) for _ in VIEW_ORDER]
        view_indices = torch.stack(selections, dim=1)
    else:
        view_indices = torch.full((count, 3), view, dtype=torch.long)

    # Advanced indexing makes new tensors, preserving the prepared arrays.
    waves = [partition.arrays[key][index, view_indices[:, i]] for i, key in enumerate(VIEW_ORDER)]
    if training:
        waves = [
            wave + torch.randn(wave.shape, generator=generator, dtype=torch.float32) * NOISE_STD
            for wave in waves
        ]
        keep_ppg, keep_pair, keep_acc = [
            torch.rand(count, generator=generator) > MODALITY_DROPOUT for _ in VIEW_ORDER
        ]
    else:
        keep_ppg = keep_pair = keep_acc = torch.ones(count, dtype=torch.bool)

    always = torch.ones(count, dtype=torch.bool)
    usable_r = quality.to(dtype=torch.bool)
    availability = torch.stack((always, always, usable_r, usable_r, usable_r), dim=1)
    dropout_keep = torch.stack((always, keep_ppg, keep_pair, keep_pair, keep_acc), dim=1)
    ppg, paired, acc = waves
    result: dict[str, Any] = {
        "partition": partition.name,
        "indices": index,
        "ids": tuple(partition.ids[i] for i in index.tolist()),
        "subjects": tuple(partition.subjects[i] for i in index.tolist()),
        "tab": partition.arrays["tab"][index],
        "ppg_morph": ppg,
        "ecg_r": paired[:, :1],
        "ppg_r": paired[:, 1:],
        "acc": acc,
        "acc_sc": partition.arrays["acc_sc"][index],
        "view_indices": view_indices,
        "availability": availability,
        "dropout_keep": dropout_keep,
        "present": availability & dropout_keep,
    }
    if "y" in partition.arrays:
        result["y"] = partition.arrays["y"][index]
    return {
        key: value.to(device=target_device) if isinstance(value, torch.Tensor) else value
        for key, value in result.items()
    }


def epoch_batches(
    partition: PreparedPartition,
    *,
    generator: torch.Generator,
    batch_size: int = 64,
    device: str | torch.device = "cpu",
) -> Iterator[dict[str, Any]]:
    """Draw one epoch permutation and yield every training row exactly once.

    The frozen 2,896-row partition yields 46 batches, ending with 16 rows.
    This function does not recreate or reseed the generator between epochs.
    """
    if partition.name != "train":
        raise ValueError("epoch sampling is permitted only for the train partition")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    generator = _check_generator(generator)
    count = _check_partition(partition)
    order = torch.randperm(count, generator=generator)
    for start in range(0, count, batch_size):
        yield sample_batch(
            partition, order[start : start + batch_size], training=True,
            generator=generator, device=device,
        )
