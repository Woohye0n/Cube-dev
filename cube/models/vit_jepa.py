"""3D ViT / Primus I-JEPA for degradation-invariant 3D representation learning.

A plain ViT counterpart to ``swin_jepa.SwinJEPA``, following I-JEPA (Assran et al., CVPR 2023,
https://github.com/facebookresearch/ijepa) rather than the Swin model's mask-token scheme:

  * encoder: ViT on non-overlapping 3D patches -- either ``ViT3D`` (ViT-B/16 by default: 768 dim, 12
    blocks, 12 heads; 256^3 -> a 16^3 grid of 4096 tokens; fixed 3D sin-cos positions; global attention
    via ``F.scaled_dot_product_attention``) or ``PrimusEncoder``, the official Primus-S/B/M/L encoder
    (Primus-M: 8^3 patches, 864 dim, 16 EVA-02 blocks with SwiGLU, 3D RoPE and LayerScale), optionally on
    a random crop (Primus-M: 160^3 -> 20^3 = 8000 tokens).
  * multi-block masking on the token grid: per batch, M target blocks (scale 0.15-0.2 of the grid
    each, aspect ratios 0.75-1.5) and one context block (scale 0.85-1.0) minus every target token.
    The CONTEXT ENCODER RUNS ON THE CONTEXT TOKENS ONLY (dropped, not replaced by a mask token), so
    it costs ~40% of a full forward.
  * predictor: a narrow ViT (384 dim, 6 blocks) over the projected context tokens plus one learned
    mask token per target position (with that position's embedding), run once per target block.
  * loss: smooth-L1 between the predictions and the target encoder's features at the target tokens,
    layer-normed over the feature dim (I-JEPA's target normalisation).

As in SwinJEPA, the context encoder sees the DEGRADED volume and the EMA target encoder the CLEAN
one, so the predictor must map degraded context onto clean targets. The target encoder is always in
eval mode. ``target_encoder`` / ``context_encoder`` are ``ViT3D`` modules, saved under those keys by
jepa_train like the Swin towers.
"""

from __future__ import annotations

import copy
import math
import random
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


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


def _gather_tokens(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x [B, N, C], idx [B, K] -> [B, K, C]."""
    return torch.gather(x, 1, idx[..., None].expand(-1, -1, x.shape[-1]))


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
        x = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])     # scale 1/sqrt(head_dim)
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
    """I-JEPA init: trunc_normal(0.02) linear/conv weights, zero biases, unit LayerNorm, and the
    residual-branch output projections of block l scaled by 1/sqrt(2 l)."""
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


class ViT3D(nn.Module):
    """3D ViT encoder. ``forward(x, keep_idx)`` runs only the tokens in keep_idx [B, K] (grid order)."""

    def __init__(
        self,
        *,
        in_channels: int = 1,
        input_size: Sequence[int] = (256, 256, 256),
        patch_size: int = 16,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        if any(int(s) % self.patch_size for s in input_size):
            raise ValueError(f"input size {tuple(input_size)} not divisible by patch {patch_size}")
        self.grid = tuple(int(s) // self.patch_size for s in input_size)
        self.num_patches = int(np.prod(self.grid))
        self.embed_dim = int(embed_dim)
        self.patch_embed = nn.Conv3d(in_channels, embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.register_buffer("pos_embed", sincos_pos_embed_3d(embed_dim, self.grid)[None], persistent=False)
        dpr = [float(v) for v in torch.linspace(0, float(drop_path_rate), int(depth))]
        self.blocks = nn.ModuleList(Block(embed_dim, num_heads, mlp_ratio, dpr[i]) for i in range(int(depth)))
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        _init_vit_weights(self, self.blocks)

    def forward(
        self,
        x: torch.Tensor,
        keep_idx: torch.Tensor | None = None,
        return_layers: Sequence[int] = (),
    ):
        """x [B, C, D, H, W] -> tokens [B, N or K, embed_dim] after the final LayerNorm. With
        return_layers (1-based block indices, e.g. (3, 6, 9, 12) for a UNETR decoder) also returns
        the pre-norm outputs of those blocks."""
        x = self.patch_embed(x).flatten(2).transpose(1, 2)              # [B, N, C], grid row-major
        x = x + self.pos_embed.to(dtype=x.dtype)
        if keep_idx is not None:
            x = _gather_tokens(x, keep_idx)
        layers = {int(i) for i in return_layers}
        outs = []
        for i, blk in enumerate(self.blocks, start=1):
            x = blk(x)
            if i in layers:
                outs.append(x)
        x = self.norm(x)
        return (x, outs) if layers else x


class PrimusEncoder(nn.Module):
    """The Primus encoder (Wald et al., "Primus: Enforcing Attention Usage for 3D Medical Image
    Segmentation", arXiv 2503.01835): the official ``dynamic_network_architectures`` PrimusS/B/M/L with
    its patch decoder dropped -- ``down_projection`` (8^3 patch embedding) + ``eva`` (EVA-02 blocks:
    SwiGLU MLP, 3D RoPE, LayerScale, sub-LN in attention, learned absolute positions). The two modules
    keep Primus's names, so a saved encoder state dict loads into ``PrimusM(...)`` with only the
    decoder (``up_projection``) missing. Tokens are flattened ``b c w h d -> b (w h d) c`` as in
    Primus.forward (row-major over the three spatial dims, same order as ViT3D).

    ``forward(x, keep_idx)`` runs only the tokens in keep_idx [B, K], each with its own absolute and
    rotary position (the rotary table is gathered per sample, with a head axis -- see forward)."""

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
            # RoPE only (2026-10-23): the PrimusX wrappers do not expose use_abs_pos_embed, so build the base
            # class with exactly the wrapper's arguments (its config, its init_values / scale_attn_inner
            # defaults -- Primus-M: LayerScale 0.1, post-attention norm) and use_abs_pos_embed=False.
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
        x = self.down_projection(x).flatten(2).transpose(1, 2)        # == rearrange b c w h d -> b (w h d) c
        rope = eva.rope.get_embed() if eva.rope is not None else None
        if eva.pos_embed is not None:
            x = x + eva.pos_embed
        x = eva.pos_drop(x)
        if keep_idx is not None:
            x = _gather_tokens(x, keep_idx)
            if rope is not None:
                # [N, D] -> [B, 1, K, D]: the singleton is the head axis. Gathering the [N, D] table as
                # Eva._pos_embed does gives [B, K, D], which apply_rot_embed_cat broadcasts against
                # q [B, heads, K, d] by aligning B with the HEAD axis -- an error unless B == heads, and
                # silently wrong positions when B == heads (dynamic_network_architectures 0.4.3 / timm
                # 1.0.22; only its patch_drop_rate > 0 path is affected).
                rope = apply_keep_indices_nlc(x, rope.unsqueeze(0), keep_idx)
        for blk in eva.blocks:
            x = blk(x, rope=rope)
        return eva.norm(x)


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
    """I-JEPA over a 3D ViT: degraded context tokens -> predicted clean target-block features.

    encoder_arch "vit" = ViT3D (sizes from embed_dim/depth/num_heads/patch_size); "primus" =
    PrimusEncoder(primus_config, patch_size) -- the official Primus-S/B/M/L encoder. The encoder sees a
    VIEW of the full synthesised pair: resize_size (e.g. 160, Primus-M's input) area-downsamples the whole
    degraded and clean volume -- the same field of view the Swin run saw, on a coarser grid; crop_size
    instead takes one random window per sample at the same place in both. Either is applied AFTER the
    degradation was synthesised on the full volume; the encoder grid is the view's."""

    NUM_SCALES = 0       # one feature level; jepa_train logs only the total loss for it

    def __init__(
        self,
        *,
        in_channels: int = 1,
        input_size: Sequence[int] = (256, 256, 256),
        patch_size: int = 16,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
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
        encoder_arch: str = "vit",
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
        elif self.encoder_arch == "vit":
            self.context_encoder = ViT3D(
                in_channels=in_channels, input_size=enc_size, patch_size=patch_size, embed_dim=embed_dim,
                depth=depth, num_heads=num_heads, mlp_ratio=mlp_ratio, drop_path_rate=drop_path_rate,
            )
        else:
            raise ValueError(f"encoder_arch {encoder_arch!r}: 'vit' or 'primus'")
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
        self.target_encoder.eval()          # deterministic targets whatever drop_path_rate is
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

    # ---- multi-block masks (host side: a handful of numpy ops per sample, one H2D copy) ----------
    def _block_size(self, scale: Sequence[float], aspect: Sequence[float]) -> tuple[int, int, int]:
        """Box with volume ~ U(scale) * N tokens; d/h and w/h log-uniform in aspect, clipped to the grid."""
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
        """ctx_idx [B, Nc] and tgt_idx [M, B, Nt] (int64, CPU, ascending grid order per row).

        As I-JEPA's MaskCollator, the block sizes are drawn once per batch (so every target block has
        the same token count) and the positions per sample; a sample whose context keeps fewer than
        min_keep tokens redraws its positions. Context lengths differ between samples (the targets
        overlap differently); they are equalised by dropping a RANDOM subset down to the shortest,
        where I-JEPA truncates to the lowest grid indices (a spatial bias)."""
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
            else:                           # never seen at the default scales; keep the run alive
                c = block & ~t[0]
            ctx.append(np.flatnonzero(c))
            tgt.append([np.flatnonzero(m) for m in t])
        nc = min(len(c) for c in ctx)
        ctx = np.stack([np.sort(np.random.choice(c, nc, replace=False)) if len(c) > nc else c for c in ctx])
        tgt = np.stack([np.stack([tgt[b][m] for b in range(len(tgt))]) for m in range(self.num_targets)])
        return torch.from_numpy(ctx.astype(np.int64)), torch.from_numpy(tgt.astype(np.int64))

    def _view_pair(self, a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """resize_size: area downsampling of both volumes (box filter, so the 256 -> 160 step does not
        alias). crop_size: one uniform random window per sample, the same for both volumes."""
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
                 "tgt_frac": torch.tensor(torch.unique(tgt_idx[:, 0]).numel() / n)}   # union, sample 0
        ctx_idx = ctx_idx.to(degraded.device, non_blocking=True)
        tgt_idx = tgt_idx.to(degraded.device, non_blocking=True)
        m, nt = tgt_idx.shape[0], tgt_idx.shape[2]
        tgt_flat = tgt_idx.reshape(m * b, nt)                                # block-major

        with torch.no_grad():
            h = self.target_encoder(clean)
            h = F.layer_norm(h.float(), (h.shape[-1],))
            target = torch.cat([_gather_tokens(h, tgt_idx[j]) for j in range(m)])   # [M*B, Nt, C]

        z = self.context_encoder(degraded, keep_idx=ctx_idx)                # [B, Nc, C]
        pred = self.predictor(z.repeat(m, 1, 1), ctx_idx.repeat(m, 1), tgt_flat).float()
        loss = F.smooth_l1_loss(pred, target)
        return {
            "loss": loss,
            **stats,
            # spread of the features across tokens (per channel, averaged): -> 0 under collapse
            "pred_token_std": pred.detach().std(dim=1).mean(),
            "target_token_std": target.std(dim=1).mean(),
        }

    @torch.no_grad()
    def encode(self, volume: torch.Tensor, use_target: bool = True) -> torch.Tensor:
        """Downstream features [B, C, d, h, w] from the (EMA) target or the context encoder."""
        enc = self.target_encoder if use_target else self.context_encoder
        x = enc(volume)
        return x.transpose(1, 2).reshape(x.shape[0], x.shape[2], *enc.grid)


__all__ = ["ViTJEPA", "ViT3D", "PrimusEncoder", "ViTPredictor", "sincos_pos_embed_3d"]
