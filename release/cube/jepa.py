"""Primus I-JEPA: context / EMA target encoders and a predictor."""

from __future__ import annotations

import copy
import math
import random
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import PrimusEncoder, _gather_tokens


def _sincos_1d(dim: int, pos: torch.Tensor) -> torch.Tensor:
    omega = 1.0 / (10000.0 ** (torch.arange(dim // 2, dtype=torch.float64) / (dim / 2.0)))
    out = pos.to(torch.float64)[:, None] * omega[None]
    return torch.cat([out.sin(), out.cos()], dim=1).float()


def sincos_pos_embed_3d(dim: int, grid: Sequence[int]) -> torch.Tensor:
    """[N, dim] fixed 3D sin-cos embedding, N = d*h*w in row-major (d, h, w) order; dim/3 per axis."""
    if dim % 6:
        raise ValueError(f"embed dim {dim} must be divisible by 6 for a 3D sin-cos embedding")
    d, h, w = (int(g) for g in grid)
    zz, yy, xx = torch.meshgrid(torch.arange(d), torch.arange(h), torch.arange(w), indexing="ij")
    per = dim // 3
    return torch.cat([_sincos_1d(per, zz.flatten()), _sincos_1d(per, yy.flatten()),
                      _sincos_1d(per, xx.flatten())], dim=1)


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, qkv_bias: bool = True) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim {dim} not divisible by num_heads {num_heads}")
        self.num_heads = int(num_heads)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class Block(nn.Module):
    """Pre-norm transformer block with per-sample stochastic depth."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, drop_path: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.drop_path = float(drop_path)

    def _drop(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_path == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_path
        return x * x.new_empty(x.shape[0], 1, 1).bernoulli_(keep) / keep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self._drop(self.attn(self.norm1(x)))
        return x + self._drop(self.mlp(self.norm2(x)))


def _init_vit_weights(module: nn.Module, blocks: nn.ModuleList) -> None:
    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.Conv3d)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
    with torch.no_grad():
        for layer_id, blk in enumerate(blocks, start=1):
            blk.attn.proj.weight.div_(math.sqrt(2.0 * layer_id))
            blk.mlp[2].weight.div_(math.sqrt(2.0 * layer_id))


class ViTPredictor(nn.Module):
    """Narrow ViT mapping context tokens + positional mask tokens to target-token predictions."""

    def __init__(
        self,
        *,
        grid: Sequence[int],
        embed_dim: int = 768,
        pred_dim: int = 384,
        depth: int = 6,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.embed = nn.Linear(embed_dim, pred_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        self.register_buffer("pos_embed", sincos_pos_embed_3d(pred_dim, grid)[None], persistent=False)
        self.blocks = nn.ModuleList(Block(pred_dim, num_heads, mlp_ratio) for _ in range(int(depth)))
        self.norm = nn.LayerNorm(pred_dim, eps=1e-6)
        self.proj = nn.Linear(pred_dim, embed_dim)
        _init_vit_weights(self, self.blocks)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def forward(self, ctx: torch.Tensor, ctx_idx: torch.Tensor, tgt_idx: torch.Tensor) -> torch.Tensor:
        """ctx [B, Nc, embed_dim] at grid positions ctx_idx [B, Nc]; predict tgt_idx [B, Nt]."""
        pos = self.pos_embed.expand(ctx.shape[0], -1, -1)
        x = self.embed(ctx)
        x = x + _gather_tokens(pos, ctx_idx).to(dtype=x.dtype)
        m = self.mask_token.to(dtype=x.dtype) + _gather_tokens(pos, tgt_idx).to(dtype=x.dtype)
        x = torch.cat([x, m], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.proj(self.norm(x[:, ctx.shape[1]:]))


class ViTJEPA(nn.Module):
    """I-JEPA over a 3D ViT: degraded context tokens -> predicted clean target-block features."""

    NUM_SCALES = 0

    def __init__(
        self,
        *,
        in_channels: int = 1,
        input_size: Sequence[int] = (256, 256, 256),
        patch_size: int = 16,
        mlp_ratio: float = 4.0,
        drop_path_rate: float = 0.0,
        pred_embed_dim: int = 384,
        pred_depth: int = 6,
        pred_num_heads: int = 6,
        ema_momentum_start: float = 0.996,
        ema_momentum_end: float = 1.0,
        num_targets: int = 4,
        target_scale: Sequence[float] = (0.15, 0.2),
        target_aspect: Sequence[float] = (0.75, 1.5),
        context_scale: Sequence[float] = (0.85, 1.0),
        min_keep: int = 10,
        encoder_arch: str = "primus",
        primus_config: str = "M",
        crop_size: int | None = None,
        resize_size: int | None = None,
        primus_abs_pos: bool = True,
    ) -> None:
        super().__init__()
        self.encoder_arch = str(encoder_arch)
        self.crop_size = int(crop_size) if crop_size else None
        self.resize_size = int(resize_size) if resize_size else None
        if self.crop_size and self.resize_size:
            raise ValueError("crop_size and resize_size are exclusive")
        if self.crop_size and any(int(s) < self.crop_size for s in input_size):
            raise ValueError(f"crop {self.crop_size} larger than the input {tuple(input_size)}")
        view = self.crop_size or self.resize_size
        enc_size = (view,) * 3 if view else tuple(int(s) for s in input_size)
        self.ema_momentum_start = float(ema_momentum_start)
        self.ema_momentum_end = float(ema_momentum_end)
        self.num_targets = int(num_targets)
        self.target_scale = tuple(float(v) for v in target_scale)
        self.target_aspect = tuple(float(v) for v in target_aspect)
        self.context_scale = tuple(float(v) for v in context_scale)
        self.min_keep = int(min_keep)

        if self.encoder_arch == "primus":
            self.context_encoder = PrimusEncoder(config=primus_config, in_channels=in_channels, input_size=enc_size,
                                                 patch_size=patch_size, drop_path_rate=drop_path_rate,
                                                 abs_pos=bool(primus_abs_pos))
        else:
            raise ValueError(f"encoder_arch {encoder_arch!r}: only 'primus' is supported")
        embed_dim = self.context_encoder.embed_dim
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.grid = self.context_encoder.grid
        self.num_patches = self.context_encoder.num_patches
        self.predictor = ViTPredictor(grid=self.grid, embed_dim=embed_dim, pred_dim=pred_embed_dim,
                                      depth=pred_depth, num_heads=pred_num_heads, mlp_ratio=mlp_ratio)

    def train(self, mode: bool = True):
        super().train(mode)
        self.target_encoder.eval()
        return self

    @torch.no_grad()
    def update_target_encoder(self, momentum: float) -> None:
        """EMA update: target = m * target + (1 - m) * context (the buffers are fixed embeddings)."""
        m = float(momentum)
        tgt = list(self.target_encoder.parameters())
        src = [p.detach() for p in self.context_encoder.parameters()]
        torch._foreach_mul_(tgt, m)
        torch._foreach_add_(tgt, src, alpha=1.0 - m)

    def momentum_at(self, progress: float) -> float:
        """Linear EMA momentum schedule over training progress in [0, 1]."""
        progress = max(0.0, min(1.0, float(progress)))
        return self.ema_momentum_start + progress * (self.ema_momentum_end - self.ema_momentum_start)

    def _block_size(self, scale: Sequence[float], aspect: Sequence[float]) -> tuple[int, int, int]:
        n = random.uniform(*scale) * self.num_patches
        lo, hi = math.log(aspect[0]), math.log(aspect[1])
        a1, a2 = math.exp(random.uniform(lo, hi)), math.exp(random.uniform(lo, hi))
        bh = (n / (a1 * a2)) ** (1.0 / 3.0)
        return tuple(max(1, min(int(round(v)), g)) for v, g in zip((a1 * bh, bh, a2 * bh), self.grid))

    def _place(self, size: Sequence[int]) -> np.ndarray:
        box = np.zeros(self.grid, dtype=bool)
        s = [random.randint(0, g - b) for g, b in zip(self.grid, size)]
        box[s[0]:s[0] + size[0], s[1]:s[1] + size[1], s[2]:s[2] + size[2]] = True
        return box.reshape(-1)

    @torch.no_grad()
    def sample_masks(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """ctx_idx [B, Nc] and tgt_idx [M, B, Nt] (int64, CPU, ascending grid order per row)."""
        t_size = self._block_size(self.target_scale, self.target_aspect)
        c_size = self._block_size(self.context_scale, (1.0, 1.0))
        ctx, tgt = [], []
        for _ in range(int(batch_size)):
            for _try in range(100):
                t = [self._place(t_size) for _ in range(self.num_targets)]
                block = self._place(c_size)
                c = block & ~np.logical_or.reduce(t)
                if c.sum() >= self.min_keep:
                    break
            else:
                c = block & ~t[0]
            ctx.append(np.flatnonzero(c))
            tgt.append([np.flatnonzero(m) for m in t])
        nc = min(len(c) for c in ctx)
        ctx = np.stack([np.sort(np.random.choice(c, nc, replace=False)) if len(c) > nc else c for c in ctx])
        tgt = np.stack([np.stack([tgt[b][m] for b in range(len(tgt))]) for m in range(self.num_targets)])
        return torch.from_numpy(ctx.astype(np.int64)), torch.from_numpy(tgt.astype(np.int64))

    def _view_pair(self, a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r = self.resize_size
        if r:
            if tuple(a.shape[2:]) == (r, r, r):
                return a, b
            size = (r, r, r)
            return (F.interpolate(a.float(), size=size, mode="area"),
                    F.interpolate(b.float(), size=size, mode="area"))
        c = self.crop_size
        if not c or tuple(a.shape[2:]) == (c, c, c):
            return a, b
        starts = [[random.randint(0, s - c) for s in a.shape[2:]] for _ in range(a.shape[0])]
        crop = lambda v: torch.stack([v[i, :, z:z + c, y:y + c, x:x + c] for i, (z, y, x) in enumerate(starts)])
        return crop(a), crop(b)

    def forward(self, degraded: torch.Tensor, clean: torch.Tensor) -> dict[str, torch.Tensor]:
        """degraded / clean [B, 1, D, H, W] -> {'loss', diagnostics}."""
        degraded, clean = self._view_pair(degraded, clean)
        b = degraded.shape[0]
        ctx_idx, tgt_idx = self.sample_masks(b)
        n = float(self.num_patches)
        stats = {"ctx_frac": torch.tensor(ctx_idx.shape[1] / n),
                 "tgt_frac": torch.tensor(torch.unique(tgt_idx[:, 0]).numel() / n)}
        ctx_idx = ctx_idx.to(degraded.device, non_blocking=True)
        tgt_idx = tgt_idx.to(degraded.device, non_blocking=True)
        m, nt = tgt_idx.shape[0], tgt_idx.shape[2]
        tgt_flat = tgt_idx.reshape(m * b, nt)

        with torch.no_grad():
            h = self.target_encoder(clean)
            h = F.layer_norm(h.float(), (h.shape[-1],))
            target = torch.cat([_gather_tokens(h, tgt_idx[j]) for j in range(m)])

        z = self.context_encoder(degraded, keep_idx=ctx_idx)
        pred = self.predictor(z.repeat(m, 1, 1), ctx_idx.repeat(m, 1), tgt_flat).float()
        loss = F.smooth_l1_loss(pred, target)
        return {
            "loss": loss,
            **stats,
            "pred_token_std": pred.detach().std(dim=1).mean(),
            "target_token_std": target.std(dim=1).mean(),
        }

    @torch.no_grad()
    def encode(self, volume: torch.Tensor, use_target: bool = True) -> torch.Tensor:
        """Downstream features [B, C, d, h, w] from the (EMA) target or the context encoder."""
        enc = self.target_encoder if use_target else self.context_encoder
        x = enc(volume)
        return x.transpose(1, 2).reshape(x.shape[0], x.shape[2], *enc.grid)


def build_cube_jepa() -> ViTJEPA:
    """Cube's I-JEPA model: Primus-M context / EMA target encoders and a predictor on 160^3 volumes."""
    return ViTJEPA(
        encoder_arch="primus",
        primus_config="M",
        crop_size=None,
        resize_size=None,
        in_channels=1,
        input_size=(160, 160, 160),
        primus_abs_pos=False,
        patch_size=8,
        mlp_ratio=4.0,
        drop_path_rate=0.2,
        pred_embed_dim=384,
        pred_depth=6,
        pred_num_heads=6,
        ema_momentum_start=0.996,
        ema_momentum_end=0.9999,
        num_targets=4,
        target_scale=(0.15, 0.2),
        target_aspect=(0.75, 1.5),
        context_scale=(0.85, 1.0),
        min_keep=10,
    )


__all__ = ["ViTJEPA", "PrimusEncoder", "ViTPredictor", "sincos_pos_embed_3d", "build_cube_jepa"]
