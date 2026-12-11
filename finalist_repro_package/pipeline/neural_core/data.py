"""Portable prepared tensor container for the original samplers."""
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class PreparedPartition:
    name: str
    ids: tuple[str, ...]
    subjects: tuple[str, ...]
    arrays: dict[str, torch.Tensor]
