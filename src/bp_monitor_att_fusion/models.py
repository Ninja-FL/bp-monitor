"""Frozen M1 matched global and temporal-token fusion architectures.

The convolutional derivative/backbone, mean/max global projection, tabular
encoder and regression-head mathematics are adapted from Ninja-FL's
Hybrid-model-BP ``03_train_fusion.py`` at commit
``f6b0c58c47bd7a958dab013472b2908128d65020``. The untouched reference and
separate attribution are in ``bp_monitor_hybrid/upstream`` and this package's
``NOTICE.md``. Paired encoders, local projections, fixed positions, two cloned
attention layers and explicit masks implement our frozen M1 adaptation.

Inputs must come from the M2 sampler. This module never selects a view, adds
waveform noise, draws modality dropout, or changes an input tensor in place.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from .sampling import STREAM_ORDER


VARIANTS = ("matched_global_v1", "temporal_patch_v1")
DIMENSION = 64
POSITIONS = 30
EXPECTED_PARAMETERS = 417218


class WaveEncoder(nn.Module):
    """Upstream waveform/derivative CNN with its original global projection."""

    def __init__(self, in_ch: int, n_extra: int = 0, width: int = 48):
        super().__init__()

        def block(i: int, o: int, k: int, s: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv1d(i, o, k, stride=s, padding=k // 2),
                nn.BatchNorm1d(o), nn.GELU(),
            )

        self.conv = nn.Sequential(
            block(2 * in_ch, width, 7, 1), block(width, width, 5, 2),
            block(width, 2 * width, 5, 1), block(2 * width, 2 * width, 3, 2),
        )
        self.out = nn.Sequential(
            nn.Dropout(0.2), nn.Linear(4 * width + n_extra, DIMENSION), nn.GELU(),
        )

    def feature_map(self, x: torch.Tensor) -> torch.Tensor:
        dx = torch.diff(x, dim=-1, prepend=x[..., :1]) * 4.0
        return self.conv(torch.cat([x, dx], dim=1))

    def global_summary(
        self, h: torch.Tensor, extra: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pooled = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        if extra is not None:
            pooled = torch.cat([pooled, extra], dim=1)
        return self.out(pooled)

    def forward(
        self, x: torch.Tensor, extra: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.global_summary(self.feature_map(x), extra)


class PairedWaveEncoder(WaveEncoder):
    """Project one shared feature map into global and position-wise paths."""

    def __init__(self, in_ch: int):
        super().__init__(in_ch)
        self.local_out = nn.Sequential(
            nn.Dropout(0.2), nn.Linear(96, DIMENSION), nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.feature_map(x)
        return self.global_summary(h), self.local_out(h.transpose(1, 2))


def sinusoidal_positions() -> torch.Tensor:
    """Return the shared 30-by-64 fixed encoding with nominal R at index 5."""
    coordinate = torch.arange(POSITIONS, dtype=torch.float32) - 5
    denominator = 10000.0 ** (torch.arange(32, dtype=torch.float32) * (2.0 / DIMENSION))
    phase = coordinate[:, None] / denominator[None, :]
    position = torch.empty(POSITIONS, DIMENSION, dtype=torch.float32)
    position[:, 0::2] = phase.sin()
    position[:, 1::2] = phase.cos()
    return position


class AttFusionNet(nn.Module):
    """Five-stream network returning standardized ``[SBP, DBP]`` outputs.

    Both variants construct exactly the same modules in exactly the same
    order. Their only architectural difference is whether the paired local
    representations are averaged after position encoding and before attention.
    """

    def __init__(self, variant: str):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.variant = variant
        self.enc = nn.ModuleDict({
            "tab": nn.Sequential(
                nn.Linear(309, 96), nn.GELU(), nn.Dropout(0.2),
                nn.Linear(96, DIMENSION), nn.GELU(),
            ),
            "ppg_morph": WaveEncoder(16),
            "ecg_r": PairedWaveEncoder(1),
            "ppg_r": PairedWaveEncoder(4),
            "acc": WaveEncoder(3, n_extra=7, width=24),
        })
        self.type_emb = nn.Parameter(torch.zeros(5, DIMENSION))
        self.missing = nn.Parameter(torch.zeros(5, DIMENSION))
        nn.init.normal_(self.type_emb, std=0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, DIMENSION))
        layer = nn.TransformerEncoderLayer(
            DIMENSION, nhead=4, dim_feedforward=128, dropout=0.2,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.mixer = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.Dropout(0.2), nn.Linear(384, 96), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(96, 2),
        )
        self.register_buffer("position", sinusoidal_positions())

    def _check_batch(self, batch: Mapping[str, Any]) -> torch.Tensor:
        present = batch.get("present")
        if not isinstance(present, torch.Tensor) or present.ndim != 2 or present.shape[1] != 5:
            raise ValueError("present must be a batch-by-5 boolean tensor in stream order")
        if present.dtype != torch.bool or present.shape[0] == 0:
            raise ValueError("present must be boolean with a nonempty batch")
        if present.device != self.cls.device:
            raise ValueError("model and batch must use the same device")
        if not bool(present[:, 0].all()):
            raise ValueError("the tabular stream must always be present")
        if not torch.equal(present[:, 2], present[:, 3]):
            raise ValueError("paired ECG and R-aligned PPG must share presence decisions")
        n = present.shape[0]
        shapes = {
            "tab": (n, 309), "ppg_morph": (n, 16, 120),
            "ecg_r": (n, 1, 120), "ppg_r": (n, 4, 120),
            "acc": (n, 3, 120), "acc_sc": (n, 7),
        }
        for key, shape in shapes.items():
            value = batch.get(key)
            if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
                raise ValueError(f"{key} must have shape {shape}")
            if value.dtype != torch.float32 or value.device != self.cls.device:
                raise ValueError(f"{key} must be float32 on the model device")
        return present

    def encode_tokens(
        self, batch: Mapping[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return attention inputs, masked-key flags and the five bypass vectors.

        Sequence order is CLS, TAB, PPG morphology, ECG, R-PPG, ACC. ``True``
        in the padding mask excludes that key at every attention layer. A
        missing paired stream has one learned, typed token with no position;
        its remaining 29 slots are zero padding in the temporal variant.
        Global bypass vectors have neither positions nor stream identities.
        """
        present = self._check_batch(batch)
        n = present.shape[0]
        attention = [self.cls.expand(n, -1, -1)]
        padding = [torch.zeros(n, 1, dtype=torch.bool, device=present.device)]
        globals_ = []
        for i, stream in enumerate(STREAM_ORDER):
            if stream in ("ecg_r", "ppg_r"):
                global_, local = self.enc[stream](batch[stream])
                token = local + self.position
                if self.variant == "matched_global_v1":
                    token = token.mean(dim=1, keepdim=True)
            elif stream == "acc":
                global_ = self.enc[stream](batch[stream], batch["acc_sc"])
                token = global_[:, None, :]
            else:
                global_ = self.enc[stream](batch[stream])
                token = global_[:, None, :]
            available = present[:, i, None]
            masked_global = torch.where(available, global_, self.missing[i])
            globals_.append(masked_global)
            typed = token + self.type_emb[i]
            missing_first = (self.missing[i] + self.type_emb[i]).expand(n, 1, -1)
            if token.shape[1] > 1:
                missing_token = torch.cat(
                    [missing_first, torch.zeros_like(token[:, 1:])], dim=1,
                )
                key_mask = torch.cat(
                    [torch.zeros_like(available), (~available).expand(-1, POSITIONS - 1)], dim=1,
                )
            else:
                missing_token = missing_first
                key_mask = torch.zeros_like(available)
            attention.append(torch.where(available[:, :, None], typed, missing_token))
            padding.append(key_mask)
        return torch.cat(attention, dim=1), torch.cat(padding, dim=1), torch.stack(globals_, dim=1)

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        tokens, padding, globals_ = self.encode_tokens(batch)
        updated = self.mixer(tokens, src_key_padding_mask=padding)
        return self.head(torch.cat([updated[:, 0], globals_.flatten(1)], dim=1))


def parameter_count(model: nn.Module) -> int:
    """Count trainable parameters, excluding fixed positions and BN buffers."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
