"""Frozen BS1 individual-beat models, separate from historical M3 models.

The five original context encoders, outer transformer and regression head are
constructed by the untouched M3 ``AttFusionNet``. Only the extra beat branch
is new. Its private CPU initialization scopes leave the global CPU RNG exactly
where constructing a fresh same-seed M3 matched-global model would leave it.
No sampling, preprocessing or population fitting is performed in this module.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from .models import AttFusionNet, DIMENSION, parameter_count


VARIANTS = (
    "average_waveform", "mean_beat_embeddings",
    "unordered_beat_attention", "timed_beat_attention",
)
EXPECTED_PARAMETERS = dict(zip(VARIANTS, (495554, 495554, 529026, 529026)))
MAX_BEATS = 32
_NEW_PREFIXES = ("beat_encoder.", "beat_type", "beat_missing", "beat_attention.")


class JointBeatEncoder(nn.Module):
    """One shared deterministic CNN for jointly R-aligned ECG plus four PPGs."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(10, 48, 7, stride=1, padding=3), nn.GELU(),
            nn.Conv1d(48, 48, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(48, 96, 5, stride=1, padding=2), nn.GELU(),
            nn.Conv1d(96, 96, 3, stride=2, padding=1), nn.GELU(),
        )
        self.out = nn.Sequential(nn.Linear(192, DIMENSION), nn.GELU())

    def feature_map(self, waveforms: torch.Tensor) -> torch.Tensor:
        derivative = 4.0 * torch.diff(
            waveforms, dim=-1, prepend=waveforms[..., :1],
        )
        return self.conv(torch.cat([waveforms, derivative], dim=1))

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        features = self.feature_map(waveforms)
        return self.out(torch.cat([features.mean(dim=2), features.amax(dim=2)], dim=1))


def physical_time_encoding(timestamps: torch.Tensor) -> torch.Tensor:
    """Return CPU float32 codes, calculating fixed physical phases in float64.

Callers pass only valid timestamps, so padding (including nonfinite sentinels)
cannot enter the code. No learned projection or recording-relative rescaling
is applied. The fixed 0.1 scale is applied when adding the code to embeddings.
"""
    times = timestamps.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(times).all()):
        raise ValueError("valid beat timestamps must be finite")
    periods = torch.logspace(
        math.log10(0.5), math.log10(128.0), 32, dtype=torch.float64, device="cpu",
    )
    phases = (2.0 * math.pi * times[..., None]) / periods
    code = torch.empty((*times.shape, DIMENSION), dtype=torch.float64, device="cpu")
    code[..., 0::2] = phases.sin()
    code[..., 1::2] = phases.cos()
    return code.to(dtype=torch.float32)


class BeatFusionNet(AttFusionNet):
    """Seven-token outer fusion with one of four frozen individual-beat arms.

The constructor seeds only the CPU generator for the original context model.
The caller remains responsible for the frozen backend configuration and for
seeding Python, NumPy and CUDA training generators. After parent construction,
new components restore the global CPU state individually. This keeps original
same-seed initialization and the initial training-dropout RNG state unchanged.
"""

    def __init__(self, variant: str, *, seed: int = 0) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 32:
            raise ValueError("model seed must be an integer from 0 through 2**32-1")
        torch.random.default_generator.manual_seed(seed)
        super().__init__("matched_global_v1")
        # Keep the parent's ``variant`` unchanged: its encode_tokens method
        # must continue to use the frozen matched-global paired projections.
        self.beat_variant = variant
        self.model_seed = seed
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(50000 + seed)
            self.beat_encoder = JointBeatEncoder()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(60000 + seed)
            self.beat_type = nn.Parameter(torch.zeros(DIMENSION))
            self.beat_missing = nn.Parameter(torch.zeros(DIMENSION))
            nn.init.normal_(self.beat_type, std=0.02)
        if variant in VARIANTS[2:]:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(70000 + seed)
                self.beat_attention = nn.TransformerEncoderLayer(
                    DIMENSION, nhead=4, dim_feedforward=128, dropout=0.2,
                    batch_first=True, norm_first=True, activation="gelu",
                )

    def _check_beats(self, batch: Mapping[str, Any]) -> torch.Tensor:
        waveforms = batch.get("beat_waveforms")
        if (not isinstance(waveforms, torch.Tensor) or waveforms.ndim != 4
                or tuple(waveforms.shape[1:]) != (MAX_BEATS, 5, 120)
                or waveforms.shape[0] == 0):
            raise ValueError("beat_waveforms must have nonempty shape (B, 32, 5, 120)")
        n = waveforms.shape[0]
        expected = {
            "beat_waveforms": ((n, MAX_BEATS, 5, 120), torch.float32),
            "beat_timestamps": ((n, MAX_BEATS), torch.float64),
            "beat_valid_mask": ((n, MAX_BEATS), torch.bool),
            "beat_present": ((n,), torch.bool),
        }
        for key, (shape, dtype) in expected.items():
            value = batch.get(key)
            if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
                raise ValueError(f"{key} must have shape {shape}")
            if value.dtype != dtype or value.device != self.cls.device:
                raise ValueError(f"{key} must have dtype {dtype} on the model device")
        active = batch["beat_valid_mask"] & batch["beat_present"][:, None]
        if not bool(torch.isfinite(waveforms[active]).all()):
            raise ValueError("valid and present beat waveforms must be finite")
        if not bool(torch.isfinite(batch["beat_timestamps"][active]).all()):
            raise ValueError("valid and present beat timestamps must be finite")
        return active

    def encode_beat_summary(self, batch: Mapping[str, Any]) -> torch.Tensor:
        """Return B-by-64 summaries before adding the new token type vector.

        Invalid/dropped inputs are removed before the CNN. Empty rows bypass
        the inner transformer entirely, so no all-masked softmax can occur.
        Only active entries contribute to any mean, including arm A's waveform
        mean. This also keeps arbitrary NaNs in inactive storage inert.
        """
        active = self._check_beats(batch)
        rows = active.any(dim=1).nonzero(as_tuple=True)[0]
        summaries = self.beat_missing[None, :].expand(active.shape[0], -1).clone()
        if rows.numel() == 0:
            return summaries
        waves = batch["beat_waveforms"][rows]
        valid = active[rows]
        counts = valid.sum(dim=1, keepdim=True).to(dtype=torch.float32)
        if self.beat_variant == "average_waveform":
            selected = torch.where(valid[:, :, None, None], waves, 0.0)
            averaged = selected.sum(dim=1) / counts[:, :, None]
            summary = self.beat_encoder(averaged)
        else:
            encoded = self.beat_encoder(waves[valid])
            if self.beat_variant == "timed_beat_attention":
                code = physical_time_encoding(batch["beat_timestamps"][rows][valid])
                encoded = encoded + 0.1 * code.to(device=encoded.device)
            tokens = encoded.new_zeros((len(rows), MAX_BEATS, DIMENSION))
            tokens[valid] = encoded
            if self.beat_variant in VARIANTS[2:]:
                tokens = self.beat_attention(tokens, src_key_padding_mask=~valid)
            summary = torch.where(valid[:, :, None], tokens, 0.0).sum(dim=1) / counts
        summaries[rows] = summary
        return summaries

    def encode_tokens(
        self, batch: Mapping[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Append one always-valid typed summary to the unchanged six tokens."""
        tokens, padding, globals_ = super().encode_tokens(batch)
        summary = self.encode_beat_summary(batch) + self.beat_type
        if summary.shape[0] != tokens.shape[0]:
            raise ValueError("beat and context batches must have the same number of rows")
        tokens = torch.cat([tokens, summary[:, None, :]], dim=1)
        padding = torch.cat([padding, torch.zeros_like(padding[:, :1])], dim=1)
        return tokens, padding, globals_


def shared_state_dict(model: BeatFusionNet) -> dict[str, torch.Tensor]:
    """Detached clones of exactly the original M3 context/fusion/head state."""
    return {
        name: value.detach().clone()
        for name, value in model.state_dict().items()
        if not name.startswith(_NEW_PREFIXES)
    }


def _state_hash(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        metadata = [name, str(value.dtype), list(value.shape)]
        digest.update(json.dumps(metadata, separators=(",", ":")).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def initialization_record(model: BeatFusionNet) -> dict[str, Any]:
    """Digest the current initial state without consuming randomness.

    Call immediately after construction. This record is evidence of the state
    supplied to fitting, rather than a second hidden model initialization.
    """
    state = model.state_dict()
    return {
        "variant": model.beat_variant, "seed": model.model_seed,
        "parameters": parameter_count(model),
        "expected_parameters": EXPECTED_PARAMETERS[model.beat_variant],
        "shared_state_sha256": _state_hash(shared_state_dict(model)),
        "beat_encoder_sha256": _state_hash(model.beat_encoder.state_dict()),
        "beat_type_missing_sha256": _state_hash({
            "beat_type": model.beat_type, "beat_missing": model.beat_missing,
        }),
        "beat_attention_sha256": (
            _state_hash(model.beat_attention.state_dict())
            if hasattr(model, "beat_attention") else None
        ),
        "full_state_sha256": _state_hash(state),
        "initialization_policy": {
            "context": "fresh_same_seed_M3_matched_global_v1",
            "beat_cnn_cpu_seed": 50000 + model.model_seed,
            "summary_cpu_seed": 60000 + model.model_seed,
            "attention_cpu_seed": 70000 + model.model_seed,
            "new_components_restore_parent_post_initialization_CPU_RNG": True,
        },
    }
