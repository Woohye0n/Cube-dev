"""Cube encoder (Primus-M, 3D RoPE only): x [B, 1, 160, 160, 160] -> tokens [B, 8000, 864]."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn


def _gather_tokens(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x [B, N, C], idx [B, K] -> [B, K, C]."""
    return torch.gather(x, 1, idx[..., None].expand(-1, -1, x.shape[-1]))


class PrimusEncoder(nn.Module):
    """Primus encoder (Wald et al., arXiv 2503.01835) without its decoder: down_projection + eva."""

    def __init__(
        self,
        *,
        config: str = "M",
        in_channels: int = 1,
        input_size: Sequence[int] = (160, 160, 160),
        patch_size: int = 8,
        drop_path_rate: float = 0.0,
        abs_pos: bool = True,
    ) -> None:
        super().__init__()
        import inspect

        from dynamic_network_architectures.architectures import primus as _primus

        cls = {"S": _primus.PrimusS, "B": _primus.PrimusB, "M": _primus.PrimusM, "L": _primus.PrimusL}[config]
        if abs_pos:
            net = cls(int(in_channels), 1, (int(patch_size),) * 3, tuple(int(s) for s in input_size),
                      drop_path_rate=float(drop_path_rate))
        else:
            sig = inspect.signature(cls.__init__).parameters
            conf = _primus._PRIMUS_CONFIGS[config]
            net = _primus.Primus(
                input_channels=int(in_channels), embed_dim=conf["embed_dim"],
                patch_embed_size=(int(patch_size),) * 3, num_classes=1, eva_depth=conf["eva_depth"],
                eva_numheads=conf["eva_numheads"], input_shape=tuple(int(s) for s in input_size),
                drop_path_rate=float(drop_path_rate), use_abs_pos_embed=False,
                init_values=sig["init_values"].default, scale_attn_inner=sig["scale_attn_inner"].default)
        self.abs_pos = bool(abs_pos)
        self.down_projection = net.down_projection
        self.eva = net.eva
        if self.eva.patch_drop is not None or net.register_tokens is not None:
            raise ValueError("PrimusEncoder expects no patch dropout and no register tokens")
        self.config = config
        self.patch_size = int(patch_size)
        self.grid = tuple(int(s) // self.patch_size for s in input_size)
        self.num_patches = int(np.prod(self.grid))
        self.embed_dim = int(self.eva.embed_dim)

    def forward(self, x: torch.Tensor, keep_idx: torch.Tensor | None = None) -> torch.Tensor:
        """x [B, C, D, H, W] -> tokens [B, N or K, embed_dim] after Eva's final LayerNorm."""
        from timm.layers import apply_keep_indices_nlc

        eva = self.eva
        x = self.down_projection(x).flatten(2).transpose(1, 2)
        rope = eva.rope.get_embed() if eva.rope is not None else None
        if eva.pos_embed is not None:
            x = x + eva.pos_embed
        x = eva.pos_drop(x)
        if keep_idx is not None:
            x = _gather_tokens(x, keep_idx)
            if rope is not None:
                rope = apply_keep_indices_nlc(x, rope.unsqueeze(0), keep_idx)
        for blk in eva.blocks:
            x = blk(x, rope=rope)
        return eva.norm(x)


def build_cube_encoder(weights=None, input_size: Sequence[int] = (160, 160, 160)) -> PrimusEncoder:
    """Cube: Primus-M, 3D RoPE only, drop path 0; weights None, .pt or .safetensors (strict load)."""
    enc = PrimusEncoder(config="M", in_channels=1, input_size=input_size, patch_size=8, drop_path_rate=0.0,
                        abs_pos=False)
    if weights is not None:
        if Path(weights).suffix == ".safetensors":
            from safetensors.torch import load_file
            state = load_file(str(weights), device="cpu")
        else:
            state = torch.load(weights, map_location="cpu", weights_only=True)
        enc.load_state_dict(state, strict=True)
    return enc


__all__ = ["PrimusEncoder", "build_cube_encoder"]
