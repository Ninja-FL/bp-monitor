"""Isolated M5 CLS-only readout; accepted M3/M4 implementations stay intact.

Construct the complete frozen model before pruning to preserve every shared
seeded weight. The two paired mean/max projections only supplied the bypass;
their local projections continue to provide both attention token designs.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import torch
from torch import nn

from .models import AttFusionNet, DIMENSION, POSITIONS
from .engine import state_dict_sha256
from .sampling import STREAM_ORDER


EXPECTED_PARAMETERS = 361794
HEAD_SEED_OFFSET = 30000
READOUT = "cls_only"
_READOUT_SPECIFIC_PREFIXES = ("enc.ecg_r.out.", "enc.ppg_r.out.", "head.1.")


def shared_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Shared initialization subset for a frozen control or CLS-only model.

Includes unchanged buffers and the final 96-to-2 regression layer. Excludes
the removed paired bypass projections and the differently shaped first head
layer. Returned tensors follow ``state_dict`` semantics and are not copied.
"""
    return {name: value for name, value in model.state_dict().items()
            if not name.startswith(_READOUT_SPECIFIC_PREFIXES)}


class CLSOnlyFusionNet(AttFusionNet):
    """Predict standardized SBP/DBP from updated CLS64 alone.

The caller must seed the framework with ``seed`` before construction, exactly
as for the frozen control. ``seed`` also determines the independent head
initialization. No constructor call reseeds or consumes a CUDA RNG.
"""

    def __init__(self, variant: str, *, seed: int):
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer between 0 and 2**32-1")
        super().__init__(variant)
        self.readout = READOUT
        self.head_initialization_seed = HEAD_SEED_OFFSET + seed
        self.initialization_record = {
            "model_seed": seed, "head_seed": self.head_initialization_seed,
            "fresh_control_state_sha256": state_dict_sha256(self.state_dict()),
            "fresh_control_shared_state_sha256": state_dict_sha256(shared_state_dict(self)),
        }
        for stream in ("ecg_r", "ppg_r"):
            del self.enc[stream].out

        # Linear's constructor normally advances the global CPU generator.
        # Restore it while drawing the actual new parameters privately. Shared
        # modules and the final head layer retain their frozen initialization.
        with torch.random.fork_rng(devices=[]):
            first = nn.Linear(DIMENSION, 96, device="cpu", dtype=torch.float32)
            generator = torch.Generator(device="cpu").manual_seed(self.head_initialization_seed)
            bound = 1 / math.sqrt(DIMENSION)
            nn.init.uniform_(first.weight, -bound, bound, generator=generator)
            nn.init.uniform_(first.bias, -bound, bound, generator=generator)
        self.head[1] = first

    def encode_tokens(
        self, batch: Mapping[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the unchanged attention inputs/mask without a bypass path."""
        present = self._check_batch(batch)
        n = present.shape[0]
        attention = [self.cls.expand(n, -1, -1)]
        padding = [torch.zeros(n, 1, dtype=torch.bool, device=present.device)]
        for i, stream in enumerate(STREAM_ORDER):
            if stream in ("ecg_r", "ppg_r"):
                encoder = self.enc[stream]
                h = encoder.feature_map(batch[stream])
                token = encoder.local_out(h.transpose(1, 2)) + self.position
                if self.variant == "matched_global_v1":
                    token = token.mean(dim=1, keepdim=True)
            elif stream == "acc":
                token = self.enc[stream](batch[stream], batch["acc_sc"])[:, None, :]
            else:
                token = self.enc[stream](batch[stream])[:, None, :]
            available = present[:, i, None]
            typed = token + self.type_emb[i]
            missing_first = (self.missing[i] + self.type_emb[i]).expand(n, 1, -1)
            if token.shape[1] > 1:
                missing_token = torch.cat([missing_first, torch.zeros_like(token[:, 1:])], dim=1)
                key_mask = torch.cat(
                    [torch.zeros_like(available), (~available).expand(-1, POSITIONS - 1)], dim=1,
                )
            else:
                missing_token = missing_first
                key_mask = torch.zeros_like(available)
            attention.append(torch.where(available[:, :, None], typed, missing_token))
            padding.append(key_mask)
        return torch.cat(attention, dim=1), torch.cat(padding, dim=1)

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        tokens, padding = self.encode_tokens(batch)
        updated = self.mixer(tokens, src_key_padding_mask=padding)
        return self.head(updated[:, 0])
