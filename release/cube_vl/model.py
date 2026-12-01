"""Cube-VL's vision path: Qwen3.5-4B (build_qwen35_3d) with the 3D Primus-M Cube encoder as its vision tower."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_blur_axes(x: torch.Tensor, sigmas: Sequence[float]) -> torch.Tensor:
    """x [C, D, H, W]; separable Gaussian per spatial axis (sigma in voxels, < 0.25 = skip)."""
    for axis, s in enumerate(sigmas):
        if s < 0.25:
            continue
        r = max(1, int(math.ceil(3.0 * s)))
        t = torch.arange(-r, r + 1, dtype=torch.float32, device=x.device)
        k = torch.exp(-0.5 * (t / s) ** 2)
        k = (k / k.sum()).to(x.dtype).view(1, 1, -1)
        xa = x.movedim(1 + axis, -1)
        shp = xa.shape
        y = F.conv1d(F.pad(xa.reshape(-1, 1, shp[-1]), (r, r), mode="replicate"), k)
        x = y.reshape(shp).movedim(-1, 1 + axis)
    return x.contiguous()


def _pool_pow2(x: torch.Tensor, t: np.ndarray, ratios: Sequence[float]) -> tuple[torch.Tensor, np.ndarray]:
    """Average-pool by 2^floor(log2(ratio)) per axis where ratio >= 2, with the pooled grid -> world map."""
    f = [int(2 ** int(math.floor(math.log2(r)))) if r >= 2.0 else 1 for r in ratios]
    f = [ff if x.shape[1 + a] % ff == 0 else 1 for a, ff in enumerate(f)]
    if all(ff == 1 for ff in f):
        return x, t
    x = F.avg_pool3d(x.unsqueeze(0), kernel_size=tuple(f), stride=tuple(f))[0]
    m = np.eye(4)
    for a, ff in enumerate(f):
        m[a, a] = ff
        m[a, 3] = (ff - 1) / 2.0
    return x, t @ m


QWEN35_MODEL = "Qwen/Qwen3.5-4B"
QWEN35_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
TILE = 160
SPACING = 2.0
TILE_MM = TILE * SPACING
PATCH = 8
MERGE = 2
CELLS = TILE // (PATCH * MERGE)
MAX_TILES = 8
NUM_QUERIES = 64
FG_THRESHOLD = 0.05
TILE_RULES = ("round", "ceil")
RASTERS = ("sra", "sar")


def _tiles_for(extent_mm: float, rule: str = "round") -> int:
    n_ceil = max(1, math.ceil(extent_mm / TILE_MM - 1e-9))
    if rule == "ceil":
        return n_ceil
    if rule != "round":
        raise ValueError(f"tile rule {rule!r} not in {TILE_RULES}")
    pad = n_ceil * TILE_MM - extent_mm
    return n_ceil - 1 if (n_ceil > 1 and pad >= TILE_MM / 2) else n_ceil


def foreground_box(vol: torch.Tensor, g2w: np.ndarray, threshold: float = FG_THRESHOLD, stride: int = 4):
    """World (RAS mm) box of the voxels above `threshold`: 0.5 / 99.5 percentiles of their coordinates."""
    v = vol.float()[::stride, ::stride, ::stride]
    idx = (v > threshold).nonzero().double()
    g = np.array(vol.shape, dtype=np.float64)
    if idx.shape[0] < 64:
        corners = np.array([[a, b, c] for a in (0, g[0] - 1) for b in (0, g[1] - 1) for c in (0, g[2] - 1)])
        idx = torch.from_numpy(corners)
    else:
        idx = idx * stride + (stride - 1) / 2.0
    pts = np.c_[idx.numpy(), np.ones(len(idx))] @ np.asarray(g2w, dtype=np.float64).T
    lo, hi = np.percentile(pts[:, :3], 0.5, axis=0), np.percentile(pts[:, :3], 99.5, axis=0)
    return lo, hi


@dataclass
class VolumeLayout:
    centre: np.ndarray
    tiles: tuple[int, int, int]
    thumb_spacing: float
    cells: np.ndarray
    box_mm: tuple[float, float, float] = field(default=(0.0, 0.0, 0.0))
    merge: int = MERGE
    n_queries: int = NUM_QUERIES
    tile_rule: str = "round"
    raster: str = "sra"

    @property
    def num_tokens(self) -> int:
        return self.n_queries + len(self.cells)

    @property
    def canvas_cells(self) -> tuple[int, int, int]:
        return tuple(n * (TILE // (PATCH * self.merge)) for n in self.tiles)

    def to_dict(self) -> dict:
        out = {"centre": self.centre.tolist(), "tiles": list(self.tiles), "thumb_spacing": self.thumb_spacing,
               "cells": self.cells.tolist(), "box_mm": list(self.box_mm)}
        if (self.merge, self.n_queries) != (MERGE, NUM_QUERIES):
            out.update(merge=self.merge, n_queries=self.n_queries)
        if (self.tile_rule, self.raster) != ("round", "sra"):
            out.update(tile_rule=self.tile_rule, raster=self.raster)
        return out


def plan_layout(vol: torch.Tensor, g2w: np.ndarray, max_tiles: int = MAX_TILES, *, merge: int = MERGE,
                thumbnail: bool = True, keep_all_cells: bool = False, tile_rule: str = "round",
                raster: str = "sra") -> VolumeLayout:
    """vol [D, H, W] (scan grid, 0-1) and its grid -> world map -> VolumeLayout; "ceil" over max_tiles raises."""
    lo, hi = foreground_box(vol, g2w)
    ext = hi - lo
    ext_sra = (float(ext[2]), float(ext[0]), float(ext[1]))
    n = [_tiles_for(e, tile_rule) for e in ext_sra]
    if tile_rule == "ceil" and int(np.prod(n)) > max_tiles:
        raise ValueError(f"ceil layout needs {n[0]} x {n[1]} x {n[2]} tiles (foreground {ext_sra[0]:.0f} x "
                         f"{ext_sra[1]:.0f} x {ext_sra[2]:.0f} mm, S x R x A) > max_tiles {max_tiles}")
    while int(np.prod(n)) > max_tiles:
        order = sorted(range(3), key=lambda a: (-n[a], a))
        n[order[0]] -= 1
    centre = (lo + hi) / 2.0
    thumb = max(SPACING, max(ext_sra) / TILE)
    cells = _kept_cells(vol.shape, g2w, centre, tuple(n), merge=merge, keep_all=keep_all_cells, raster=raster)
    return VolumeLayout(centre=centre, tiles=tuple(n), thumb_spacing=float(thumb), cells=cells, box_mm=ext_sra,
                        merge=int(merge), n_queries=NUM_QUERIES if thumbnail else 0, tile_rule=tile_rule,
                        raster=raster)


def thumbnail_is_tile(layout: VolumeLayout) -> bool:
    """One tile and thumbnail spacing 2 mm: the thumbnail and the canvas are the same tensor."""
    return tuple(layout.tiles) == (1, 1, 1) and float(layout.thumb_spacing) == SPACING


def canvas_to_world(centre: np.ndarray, shape_sra, spacing: float) -> np.ndarray:
    """4x4: canvas index (d, h, w) = (S, R, A) -> world (x, y, z), centred on `centre`."""
    c = [(s - 1) / 2.0 for s in shape_sra]
    m = np.zeros((4, 4))
    m[0, 1] = spacing; m[1, 2] = spacing; m[2, 0] = spacing
    m[:3, 3] = np.asarray(centre, dtype=np.float64) - spacing * np.array([c[1], c[2], c[0]])
    m[3, 3] = 1.0
    return m


def _kept_cells(grid_shape, g2w, centre, tiles, merge: int = MERGE, keep_all: bool = False,
                raster: str = "sra") -> np.ndarray:
    """Kept cell coordinates [M, 3] (s, r, a) on the canvas, in raster order."""
    if raster not in RASTERS:
        raise ValueError(f"raster {raster!r} not in {RASTERS}")
    shape = tuple(t * TILE for t in tiles)
    c2w = canvas_to_world(centre, shape, SPACING)
    w2g = np.linalg.inv(np.asarray(g2w, dtype=np.float64))
    cv = PATCH * merge
    nc = [t * (TILE // cv) for t in tiles]
    sub = (np.arange(3) + 0.5) * cv / 3 - 0.5
    s, r, a = np.meshgrid(*[np.arange(k) for k in nc], indexing="ij")
    cells = np.stack([s, r, a], -1).reshape(-1, 3)
    if not keep_all:
        base = cells * cv
        off = np.stack(np.meshgrid(sub, sub, sub, indexing="ij"), -1).reshape(-1, 3)
        pts = (base[:, None, :] + off[None]).reshape(-1, 3)
        world = np.c_[pts, np.ones(len(pts))] @ c2w.T
        gi = world @ w2g.T
        g = np.array(grid_shape, dtype=np.float64)
        cells = cells[np.all((gi[:, :3] >= -0.5) & (gi[:, :3] <= g - 0.5), axis=1).reshape(-1, 27).any(1)]
    if raster == "sar":
        cells = cells[np.lexsort((cells[:, 1], cells[:, 2], cells[:, 0]))]
    return cells.astype(np.int64)


def sample_grid(vol: torch.Tensor, g2w: np.ndarray, centre, shape_sra, spacing: float) -> torch.Tensor:
    """vol [C, D, H, W] on the scan grid -> [C, *shape_sra] on the RAS canvas (anti-aliased trilinear, fp32)."""
    with torch.autocast(vol.device.type, enabled=False):
        return _sample_grid_fp32(vol, g2w, centre, shape_sra, spacing)


def _sample_grid_fp32(vol: torch.Tensor, g2w: np.ndarray, centre, shape_sra, spacing: float) -> torch.Tensor:
    t = np.asarray(g2w, dtype=np.float64)
    x = vol.float()
    src_sp = np.sqrt((t[:3, :3] ** 2).sum(0))
    x, t = _pool_pow2(x, t, [spacing / float(s) for s in src_sp])
    g = x.shape[1:]
    src_sp = np.sqrt((t[:3, :3] ** 2).sum(0))
    sig = [max(0.0, (spacing / float(s) - 1.0) / 2.0) for s in src_sp]
    if any(s >= 0.25 for s in sig):
        x = _gaussian_blur_axes(x, sig)
    o2g = np.linalg.inv(t) @ canvas_to_world(centre, shape_sra, spacing)
    norm = np.diag([2.0 / g[2], 2.0 / g[1], 2.0 / g[0], 1.0])
    perm = np.zeros((4, 4)); perm[0, 2] = perm[1, 1] = perm[2, 0] = perm[3, 3] = 1.0
    off = np.eye(4); off[:3, 3] = [1.0 / g[2] - 1.0, 1.0 / g[1] - 1.0, 1.0 / g[0] - 1.0]
    m = torch.from_numpy((off @ norm @ perm @ o2g)[:3]).float().to(x.device)
    axes = [torch.arange(n, dtype=torch.float32, device=x.device) for n in shape_sra]
    dd, hh, ww = torch.meshgrid(*axes, indexing="ij")
    coords = torch.stack([dd, hh, ww, torch.ones_like(dd)], dim=-1)
    grid = (coords @ m.T).unsqueeze(0)
    return F.grid_sample(x.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]


class _QFormerBlock(nn.Module):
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
    """Learned-query resampler: [B, N_v, C] encoder tokens -> [B, num_queries, out_dim] (the thumbnail head)."""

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
    """Encoder grid -> LLM tokens: merge^3 space-to-depth, then RMSNorm + a 2-layer MLP (the grid head)."""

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

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = grid.shape
        m = self.merge
        if d % m or h % m or w % m:
            raise ValueError(f"fine grid {tuple(grid.shape[2:])} is not divisible by merge={m}")
        x = grid.reshape(b, c, d // m, m, h // m, m, w // m, m)
        x = x.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(b, (d // m) * (h // m) * (w // m), c * m ** 3)
        return self.proj(self.norm(x))


def state_dict_file(path) -> dict:
    """A state dict from a .safetensors or a torch .pt file."""
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(str(path))
    return torch.load(path, map_location="cpu", weights_only=True)


def build_primus_encoder(encoder_ckpt: str | None) -> nn.ModuleDict:
    """The Cube encoder: Primus-M (8^3 patches, 864, 16 EVA blocks, RoPE only, LayerScale 0.1), drop path 0."""
    from dynamic_network_architectures.architectures.primus import Primus
    backbone = Primus(input_channels=1, embed_dim=864, patch_embed_size=(PATCH,) * 3, num_classes=1, eva_depth=16,
                      eva_numheads=12, input_shape=(TILE,) * 3, use_abs_pos_embed=False, use_rot_pos_emb=True,
                      drop_path_rate=0.0, init_values=0.1, scale_attn_inner=True, num_register_tokens=0)
    enc = nn.ModuleDict({"down_projection": backbone.down_projection, "eva": backbone.eva})
    if encoder_ckpt:
        enc.load_state_dict(state_dict_file(encoder_ckpt), strict=True)
    return enc


class Vision3D(nn.Module):
    """(scan volumes, grid->world maps, layouts) -> per-sample LLM embeddings [64 + M_i, out_dim]."""

    def __init__(self, out_dim: int, encoder_ckpt: str | None = None, *, qformer_depth: int = 4,
                 qformer_heads: int = 8, grad_checkpointing: bool = True, grid_merge: int = MERGE,
                 thumbnail: bool = True, thumb_from_tile: bool = False):
        super().__init__()
        self.encoder = build_primus_encoder(encoder_ckpt)
        self.grad_checkpointing = bool(grad_checkpointing)
        g = TILE // PATCH
        self.grid_merge, self.thumbnail = int(grid_merge), bool(thumbnail)
        self.thumb_from_tile = bool(thumb_from_tile)
        self.ckpt_max_tiles = 0
        if self.thumbnail:
            self.thumb_projector = QFormerProjector3D(864, out_dim, num_queries=NUM_QUERIES, num_vision_tokens=g ** 3,
                                                      depth=qformer_depth, num_heads=qformer_heads)
        self.grid_projector = FineGridProjector3D(864, out_dim, merge=self.grid_merge)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        from torch.utils.checkpoint import checkpoint
        if not any(p.requires_grad for p in self.encoder.parameters()):
            with torch.no_grad():
                return self._encode(x, checkpoint, False)
        big = self.ckpt_max_tiles <= 0 or x.shape[0] > self.ckpt_max_tiles
        return self._encode(x, checkpoint, self.grad_checkpointing and self.training and big)

    def _encode(self, x, checkpoint, ckpt: bool) -> torch.Tensor:
        eva = self.encoder["eva"]
        z = self.encoder["down_projection"](x)
        h, rope, keep = eva._pos_embed(z.flatten(2).transpose(1, 2))
        if keep is not None:
            raise RuntimeError("patch dropout must be off")
        for blk in eva.blocks:
            if ckpt and torch.is_grad_enabled():
                h = checkpoint(blk, h, rope, use_reentrant=False)
            else:
                h = blk(h, rope=rope)
        return eva.norm(h)

    def forward(self, volumes: torch.Tensor, g2w: list, layouts: list) -> list[torch.Tensor]:
        dt = next(self.grid_projector.parameters()).dtype
        nq = NUM_QUERIES if self.thumbnail else 0
        cps = TILE // (PATCH * self.grid_merge)
        thumbs, tiles, owner, src = [], [], [], []
        for b, lay in enumerate(layouts):
            if (lay.merge, lay.n_queries) != (self.grid_merge, nq):
                raise ValueError(f"layout (merge {lay.merge}, {lay.n_queries} queries) != vision module "
                                 f"(merge {self.grid_merge}, {nq} queries)")
            vol = volumes[b].reshape(1, *volumes.shape[-3:])
            if self.thumbnail and self.thumb_from_tile and thumbnail_is_tile(lay):
                src.append((True, len(tiles)))
            elif self.thumbnail:
                src.append((False, len(thumbs)))
                thumbs.append(sample_grid(vol, g2w[b], lay.centre, (TILE,) * 3, lay.thumb_spacing))
            shape = tuple(n * TILE for n in lay.tiles)
            canvas = sample_grid(vol, g2w[b], lay.centre, shape, SPACING)[0]
            for i in range(lay.tiles[0]):
                for j in range(lay.tiles[1]):
                    for k in range(lay.tiles[2]):
                        tiles.append(canvas[i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE, k * TILE:(k + 1) * TILE])
                        owner.append((b, i, j, k))
        g = TILE // PATCH
        reuse = len(thumbs) < len(src)
        if not reuse:
            q = self.thumb_projector(self.encode(torch.stack(thumbs).to(dt))) if self.thumbnail else None
        th = self.encode(torch.stack(thumbs).to(dt)) if reuse and thumbs else None
        tok = self.encode(torch.stack(tiles).unsqueeze(1).to(dt))
        if reuse:
            enc = tok if th is None else torch.cat([th, tok])
            rows = torch.as_tensor([i + len(thumbs) if t else i for t, i in src], device=enc.device)
            q = self.thumb_projector(enc[rows])
        grid = self.grid_projector(tok.transpose(1, 2).reshape(len(tiles), 864, g, g, g))
        out = []
        for b, lay in enumerate(layouts):
            ns, nr, na = lay.canvas_cells
            full = grid.new_zeros(ns, nr, na, grid.shape[-1])
            for t, (bb, i, j, k) in enumerate(owner):
                if bb == b:
                    full[i * cps:(i + 1) * cps, j * cps:(j + 1) * cps, k * cps:(k + 1) * cps] = \
                        grid[t].reshape(cps, cps, cps, -1)
            c = torch.as_tensor(lay.cells, device=grid.device)
            cells = full[c[:, 0], c[:, 1], c[:, 2]]
            out.append(torch.cat([q[b], cells], 0) if self.thumbnail else cells)
        return out


def vision_position_ids(layout: VolumeLayout, start: int, device=None) -> tuple[torch.Tensor, int]:
    """(3, n_queries + M) MRoPE ids (t, h, w) for one image block + the next text position."""
    q = torch.arange(layout.n_queries, device=device).view(1, -1).expand(3, -1) + start
    c = torch.as_tensor(layout.cells, device=device)
    g0 = start + layout.n_queries
    grid = torch.stack([c[:, 0], c[:, 2], c[:, 1]], 0) + g0
    return torch.cat([q, grid], 1), g0 + max(layout.canvas_cells)


def build_qwen35_3d(model_id: str = QWEN35_MODEL, *, encoder_ckpt: str | None = None,
                    dtype: torch.dtype = torch.bfloat16, attn_implementation: str | None = None,
                    grad_checkpointing: bool = True, grid_merge: int = MERGE, thumbnail: bool = True,
                    thumb_from_tile: bool = False):
    """Qwen3.5-4B with Vision3D as its vision tower -> (model, processor); set_volume_context before forward.

    The hub id QWEN35_MODEL is pinned to QWEN35_REVISION; another hub id or a local snapshot is used as given."""
    pin_fla_blackwell()
    import types

    from transformers import AutoProcessor
    from transformers import Qwen3_5ForConditionalGeneration as cls
    from transformers.modeling_outputs import BaseModelOutputWithPooling

    def features(embeds):
        return BaseModelOutputWithPooling(pooler_output=tuple(embeds))

    hub = {"revision": QWEN35_REVISION} if model_id == QWEN35_MODEL else {}
    kw = {"dtype": dtype, **hub}
    if attn_implementation:
        kw["attn_implementation"] = attn_implementation
    model = cls.from_pretrained(model_id, **kw)
    processor = AutoProcessor.from_pretrained(model_id, **hub)
    inner = model.model
    del inner.visual
    inner.vision3d = Vision3D(model.config.text_config.hidden_size, encoder_ckpt,
                              grad_checkpointing=grad_checkpointing, grid_merge=grid_merge,
                              thumbnail=thumbnail, thumb_from_tile=thumb_from_tile).to(dtype)
    inner.vision_ctx = None

    def get_image_features(self, pixel_values, image_grid_thw=None, **kwargs):
        ctx = self.vision_ctx
        if ctx is None:
            raise RuntimeError("set_volume_context() was not called before forward / generate")
        return features(self.vision3d(ctx["volumes"], ctx["g2w"], ctx["layouts"]))

    def get_rope_index(self, input_ids, mm_token_type_ids, image_grid_thw=None, video_grid_thw=None,
                       attention_mask=None, **kwargs):
        layouts = self.vision_ctx["layouts"]
        position_ids = torch.zeros(3, *input_ids.shape, dtype=input_ids.dtype, device=input_ids.device)
        deltas, img = [], 0
        for b in range(input_ids.shape[0]):
            keep = attention_mask[b].bool() if attention_mask is not None else torch.ones_like(input_ids[b], dtype=torch.bool)
            types_ = mm_token_type_ids[b][keep].tolist()
            parts, cur, i = [], 0, 0
            while i < len(types_):
                j = i
                while j < len(types_) and types_[j] == types_[i]:
                    j += 1
                if types_[i] == 0:
                    parts.append(torch.arange(j - i, device=input_ids.device).view(1, -1).expand(3, -1) + cur)
                    cur += j - i
                else:
                    lay = layouts[img]
                    img += 1
                    if j - i != lay.num_tokens:
                        raise ValueError(f"image block of {j - i} tokens, layout expects {lay.num_tokens}")
                    ids, cur = vision_position_ids(lay, cur, device=input_ids.device)
                    parts.append(ids)
                i = j
            pos = torch.cat(parts, 1)
            position_ids[:, b, keep] = pos.to(position_ids.dtype)
            deltas.append(int(pos.max()) + 1 - int(keep.sum()))
        return position_ids, torch.tensor(deltas, device=input_ids.device).unsqueeze(1)

    inner.get_image_features = types.MethodType(get_image_features, inner)
    inner.get_rope_index = types.MethodType(get_rope_index, inner)
    return model, processor


def pin_fla_blackwell() -> list | None:
    """On Blackwell, restrict FLA's DeltaNet backward state kernel to num_warps 2; None without FLA or off Blackwell."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        return None
    try:
        from fla.ops.common import chunk_delta_h
    except ImportError:
        return None
    k = chunk_delta_h.chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64
    while not hasattr(k, "configs") and hasattr(k, "fn"):
        k = k.fn
    keep = [c for c in k.configs if c.num_warps == 2]
    if keep and len(keep) < len(k.configs):
        k.configs = keep
    return [str(c) for c in k.configs]


def set_volume_context(model, volumes: torch.Tensor, g2w: list, layouts: list) -> None:
    m = model.module if hasattr(model, "module") else model
    while not hasattr(m, "vision3d") and hasattr(m, "model"):
        m = m.model
    m.vision_ctx = {"volumes": volumes, "g2w": [np.asarray(t) for t in g2w], "layouts": layouts}
    m.rope_deltas = None


__all__ = ["QWEN35_MODEL", "QWEN35_REVISION", "TILE_RULES", "RASTERS", "VolumeLayout", "plan_layout",
           "thumbnail_is_tile", "sample_grid", "QFormerProjector3D", "FineGridProjector3D", "state_dict_file",
           "build_primus_encoder", "Vision3D", "vision_position_ids", "build_qwen35_3d", "set_volume_context"]
