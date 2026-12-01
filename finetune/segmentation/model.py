"""Cube encoder + Primus PatchDecode (no skip connections), every weight trained.

Input and output are RAS (B, C, R, A, S). With permute (mri protocol) the encoder sees the pretraining axis order
(S, R, A); the ct protocol feeds the RAS array as it is. More than one input channel widens the pretrained patch
embedding (common.widen_patch_embed). The decoder upsamples the 8^3-patch token grid, He-initialised with a fixed seed.
"""
from __future__ import annotations

import torch
from torch import nn

from finetune.common import EMBED_DIM, build_encoder, encode, to_pretraining_layout


def build_decoder(out_channels: int, seed: int) -> nn.Module:
    from dynamic_network_architectures.building_blocks.patch_encode_decode import PatchDecode
    from dynamic_network_architectures.initialization.weight_init import InitWeights_He
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        dec = PatchDecode((8, 8, 8), EMBED_DIM, out_channels)
        dec.apply(InitWeights_He(1e-2))
    return dec


class CubeSegmenter(nn.Module):
    def __init__(self, encoder_state: dict | None, crop: int, in_channels: int, out_channels: int, seed: int = 42,
                 permute: bool = True):
        super().__init__()
        self.encoder = build_encoder(encoder_state, crop, in_channels, seed)
        self.decoder = build_decoder(out_channels, seed)
        self.permute = permute

    def forward(self, x):
        if self.permute:
            x = to_pretraining_layout(x)
        tokens, (b, c, d, h, w) = encode(self.encoder, x)
        out = self.decoder(tokens.transpose(1, 2).reshape(b, c, d, h, w))
        return out.permute(0, 1, 3, 4, 2) if self.permute else out
