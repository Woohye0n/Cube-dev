"""The two connectors of Cube-VL's vision path (cube/vlm/cube_vl.py Octo3DVision): the thumbnail's Q-Former
(QFormerProjector3D) and the grid's space-to-depth MLP (FineGridProjector3D)."""
from __future__ import annotations

import torch
import torch.nn as nn


class _QFormerBlock(nn.Module):
    """One BLIP-2-style block: queries talk to each other, then read the volume, then an FFN."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, dropout: float,
                 eps: float) -> None:
        super().__init__()
        self.norm_self = nn.LayerNorm(dim, eps=eps)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_cross = nn.LayerNorm(dim, eps=eps)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_mlp = nn.LayerNorm(dim, eps=eps)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        h = self.norm_self(q)
        q = q + self.self_attn(h, h, h, need_weights=False)[0]
        h = self.norm_cross(q)
        q = q + self.cross_attn(h, kv, kv, need_weights=False)[0]
        return q + self.mlp(self.norm_mlp(q))


class QFormerProjector3D(nn.Module):
    """Learned-query resampler: [B, N_v, C] encoder tokens -> [B, num_queries, out_dim] (octo3d's thumbnail head).

    A learnable positional embedding is added to the volume tokens: cross-attention is permutation-invariant over its
    keys, so without it the flattened grid would arrive as an unordered bag. The output goes through an RMSNorm
    (transformers' Gemma3RMSNorm, weight applied as 1 + w) + a bias-free Linear, so whatever the queries carry enters
    the LLM at the scale its pretrained layers expect.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        num_queries: int = 64,
        num_vision_tokens: int = 512,
        depth: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm

        if in_dim % num_heads:
            raise ValueError(f"in_dim {in_dim} must be divisible by num_heads {num_heads}")
        self.num_queries = int(num_queries)
        self.num_vision_tokens = int(num_vision_tokens)

        self.query = nn.Parameter(torch.empty(1, self.num_queries, in_dim))
        self.vision_pos = nn.Parameter(torch.empty(1, self.num_vision_tokens, in_dim))
        nn.init.trunc_normal_(self.query, std=0.02)
        nn.init.trunc_normal_(self.vision_pos, std=0.02)

        # the volume tokens are normalised once, not per block: the blocks all read the same keys
        self.vision_norm = nn.LayerNorm(in_dim, eps=eps)
        self.blocks = nn.ModuleList(
            _QFormerBlock(in_dim, num_heads, mlp_ratio, dropout, eps) for _ in range(depth)
        )
        self.out_norm = Gemma3RMSNorm(in_dim, eps=eps)
        self.proj = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.shape[1] != self.num_vision_tokens:
            raise ValueError(
                f"positional table was built for {self.num_vision_tokens} volume tokens but got "
                f"{tokens.shape[1]}. Rebuild the projector with num_vision_tokens set from the encoder's token count."
            )
        kv = self.vision_norm(tokens + self.vision_pos.to(tokens.dtype))
        q = self.query.to(tokens.dtype).expand(tokens.shape[0], -1, -1)
        for blk in self.blocks:
            q = blk(q, kv)
        return self.proj(self.out_norm(q))


class FineGridProjector3D(nn.Module):
    """Encoder grid -> LLM tokens by space-to-depth (each merge^3 block folded into the channel axis, lossless and in
    raster order), then an RMSNorm (transformers' Gemma3RMSNorm) + a 2-layer MLP (LLaVA's mlp2x_gelu shape, hidden =
    output width): octo3d's grid head.
    """

    def __init__(self, in_dim: int, out_dim: int, *, merge: int = 2,
                 hidden_dim: int | None = None, eps: float = 1e-6) -> None:
        super().__init__()
        from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm

        self.merge = int(merge)
        merged = int(in_dim) * self.merge ** 3
        hidden = int(hidden_dim or out_dim)
        self.norm = Gemma3RMSNorm(merged, eps=eps)
        self.proj = nn.Sequential(
            nn.Linear(merged, hidden, bias=False),
            nn.GELU(),
            nn.Linear(hidden, out_dim, bias=False),
        )

    def forward(self, grid: torch.Tensor) -> torch.Tensor:     # [B, C, D, H, W]
        b, c, d, h, w = grid.shape
        m = self.merge
        if d % m or h % m or w % m:
            raise ValueError(f"fine grid {tuple(grid.shape[2:])} is not divisible by merge={m}")
        x = grid.reshape(b, c, d // m, m, h // m, m, w // m, m)
        x = x.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(b, (d // m) * (h // m) * (w // m), c * m ** 3)
        return self.proj(self.norm(x))


__all__ = ["QFormerProjector3D", "FineGridProjector3D"]
