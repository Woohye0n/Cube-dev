"""Cube encoder + linear head: the last-layer patch tokens of the (S, R, A)-ordered volume, mean-pooled, LayerNorm,
Linear (trunc-normal 0.02, zero bias, fixed seed); every weight trained."""
from __future__ import annotations

import torch
from torch import nn

from finetune.common import EMBED_DIM, build_encoder, encode, to_pretraining_layout


class CubeClassifier(nn.Module):
    def __init__(self, encoder_state: dict | None, crop: int, num_classes: int, seed: int = 42):
        super().__init__()
        self.encoder = build_encoder(encoder_state, crop, 1, seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.head = nn.Sequential(nn.LayerNorm(EMBED_DIM), nn.Linear(EMBED_DIM, num_classes))
            nn.init.trunc_normal_(self.head[1].weight, std=0.02)
            nn.init.zeros_(self.head[1].bias)

    def forward(self, x):                                      # x (B, 1, R, A, S)
        tokens, _ = encode(self.encoder, to_pretraining_layout(x))
        return self.head(tokens.float().mean(1))
