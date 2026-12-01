"""Cube-VL's vision path: Qwen3.5-4B (build_qwen35_3d) with our 3D Primus-M JEPA encoder in place of a 2D vision tower.

Per volume a THUMBNAIL (the whole volume resized into one 160^3) through the encoder + a 64-query Q-Former, and the
fine detail as a 2 mm GRID of 2x2x2 space-to-depth tokens over 320 mm tiles (tile rule and cell order: Layout options).

Volume -> LLM, per sample (all on the encoder's pretraining grid: RAS+, output arrays (S, R, A), the loader's 0-1
normalisation of the whole stored volume):

  layout (CPU, `plan_layout`): foreground box in world mm (robust percentiles of voxels > FG_THRESHOLD on the
      loader grid); per axis n = round(E / 320 mm) tiles (>= 1; exactly half a tile -> crop), canvas n x 320 mm
      centred on the box (centre padding or centre cropping), at most MAX_TILES tiles (the axis with most tiles
      gives up one first, S on ties); 32 mm grid cells lying wholly outside the scan are dropped ("unpad");
      thumbnail = the box resized isotropically into 160^3 at spacing max(2 mm, longest box side / 160).
  vision (GPU, `Octo3DVision`): canvas + thumbnail sampled from the loader volume (anti-aliased trilinear, the
      geometry_reformat rule) -> encoder (16 mm tokens, 20^3 per 160^3) ->
        thumbnail tokens [8000, 864] -> Q-Former (64 queries) -> 64 x LLM width
        tile tokens [20^3, 864] -> 2x2x2 space-to-depth + RMSNorm + MLP -> 10^3 x LLM width -> kept cells
  LLM input: <|vision_start|> [64 Q-Former tokens][M grid tokens] <|vision_end|>.
  Options (opt-in): grid_merge 1 (16 mm grid cells, one per encoder token: 20^3 per tile), thumbnail False (no
      Q-Former tokens: [M grid tokens] only), plan_layout(keep_all_cells=True) (no unpad: every cell of the canvas),
      with max_tiles 1 = one centre-cropped 320 mm tile -> exactly 8000 tokens per volume.
      thumb_from_tile True (review E1, 2026-11-02): a 1-tile layout at 2 mm thumbnail spacing (box <= 320 mm: ~99.4 %
      of MR series) IS its tile voxel for voxel (`thumbnail_is_tile`), so the Q-Former reads that tile's encoder
      tokens instead of a second sample + encode of the same 160^3 (forward, recompute and backward in SFT): the same
      outputs up to bf16 batch effects, the same gradients in exact arithmetic (one pass gets both heads' sum).
  MRoPE (t, h, w): Q-Former tokens 1D like text; grid tokens start + (s, a, r) cell coordinates on the canvas;
      text after the block resumes at start + 64 + the longest canvas side in cells. Qwen3.5-4B has no DeepStack;
      MRoPE acts on its 8 full-attention layers, its 24 Gated DeltaNet layers take no positions.
  Layout options (docs/qwen35_port_review.md; the defaults keep the first layout, Cube-VL passes ceil + sar):
      tile_rule "ceil" (user: "기존에 반올림으로 crop/padding 하던걸, 전부 ceiling 후 패딩하도록 해줘"): n = ceil(E / 320 mm)
      per axis, the canvas only pads, never cuts the foreground box (a layout over max_tiles raises instead of
      cropping); raster "sar": the kept cells in (s, a, r) order, r fastest = the MRoPE (t, h, w) order and Qwen's own
      w-fastest flattening, for the order-sensitive DeltaNet layers (the encoder input is unchanged: only the order in
      which the LLM reads the cells moves).
      single_tile "crop" / "resize" (an evaluation ablation, eval.py --single-tile): one 160^3 tile centred on the
      foreground box in place of the tiled canvas, "crop" at 2 mm (a 320 mm centre crop of a larger box) or "resize" at
      the thumbnail's spacing max(2 mm, longest box side / 160) (the whole box); the canvas spacing is
      VolumeLayout.spacing (2 mm in every other layout).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cube.data.geometry_reformat import _gaussian_blur_axes, _pool_pow2

QWEN35_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_ENCODER = "checkpoints/brats_cmp_assets/ours_final_step55495_target_encoder.pt"
TILE = 160                 # voxels per tile side (the pretraining input)
SPACING = 2.0              # mm
TILE_MM = TILE * SPACING   # 320 mm
PATCH = 8                  # encoder patch (voxels) -> 16 mm tokens, 20 per tile side
MERGE = 2                  # space-to-depth factor -> 32 mm cells, 10 per tile side
CELLS = TILE // (PATCH * MERGE)
MAX_TILES = 8
NUM_QUERIES = 64
FG_THRESHOLD = 0.05
TILE_RULES = ("round", "ceil")      # tiles per axis: round(E / 320 mm) (every run up to 2026-11-08) or ceil (pad only)
RASTERS = ("sra", "sar")            # kept-cell order: (s, r, a) with a fastest (every run up to 2026-11-08) or r fastest
SINGLE_TILE = ("crop", "resize")    # plan_layout(single_tile=...): one tile at 2 mm, or the whole box resized


# ----------------------------------------------------------------------------------------------- layout (CPU)
def _tiles_for(extent_mm: float, rule: str = "round") -> int:
    """"round": round(E / 320 mm) with exactly half a tile rounded down (pad >= 160 mm -> one tile fewer, crop), >= 1;
    "ceil": the fewest tiles that hold E (the canvas pads, never crops), >= 1."""
    n_ceil = max(1, math.ceil(extent_mm / TILE_MM - 1e-9))
    if rule == "ceil":
        return n_ceil
    if rule != "round":
        raise ValueError(f"tile rule {rule!r} not in {TILE_RULES}")
    pad = n_ceil * TILE_MM - extent_mm
    return n_ceil - 1 if (n_ceil > 1 and pad >= TILE_MM / 2) else n_ceil


def foreground_box(vol: torch.Tensor, g2w: np.ndarray, threshold: float = FG_THRESHOLD, stride: int = 4):
    """World (RAS mm, x = R, y = A, z = S) box of the voxels above `threshold` on the loader grid [D, H, W]:
    0.5 / 99.5 percentiles of their coordinates (robust to stray voxels); the whole grid if almost none."""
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
    return lo, hi                                                     # (x, y, z) each


@dataclass
class VolumeLayout:
    centre: np.ndarray                       # world (x, y, z) of the canvas / thumbnail centre
    tiles: tuple[int, int, int]              # (nS, nR, nA)
    thumb_spacing: float
    cells: np.ndarray                        # [M, 3] kept cell coordinates (s, r, a) on the canvas, raster order
    box_mm: tuple[float, float, float] = field(default=(0.0, 0.0, 0.0))   # foreground extent (S, R, A)
    merge: int = MERGE                       # grid cell = PATCH x merge voxels (2: 32 mm, 1: 16 mm)
    n_queries: int = NUM_QUERIES             # thumbnail Q-Former tokens in front of the grid (0: no thumbnail)
    tile_rule: str = "round"                 # how `tiles` was chosen (TILE_RULES)
    raster: str = "sra"                      # the order of `cells` (RASTERS)
    spacing: float = SPACING                 # canvas voxel (mm): 2 mm, the thumbnail's in a single_tile "resize" layout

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
        if self.spacing != SPACING:
            out.update(spacing=self.spacing)
        return out


def plan_layout(vol: torch.Tensor, g2w: np.ndarray, max_tiles: int = MAX_TILES, *, merge: int = MERGE,
                thumbnail: bool = True, keep_all_cells: bool = False, tile_rule: str = "round",
                raster: str = "sra", single_tile: str | None = None) -> VolumeLayout:
    """vol [D, H, W] (loader grid, 0-1), g2w its loader index -> world map (geometry_reformat.loader_grid_to_world).
    merge / thumbnail / keep_all_cells / tile_rule / raster / single_tile: the options in the module docstring
    (defaults = the trained layout). tile_rule "round" over max_tiles gives up a tile (crops); "ceil" never crops:
    ValueError, so the dataset skips the volume and counts it (raise max_tiles). single_tile ignores max_tiles and
    tile_rule."""
    lo, hi = foreground_box(vol, g2w)
    ext = hi - lo                                                     # (x=R, y=A, z=S)
    ext_sra = (float(ext[2]), float(ext[0]), float(ext[1]))
    centre = (lo + hi) / 2.0
    thumb = max(SPACING, max(ext_sra) / TILE)
    spacing = SPACING
    if single_tile is not None:
        if single_tile not in SINGLE_TILE:
            raise ValueError(f"single_tile {single_tile!r} not in {SINGLE_TILE}")
        n = [1, 1, 1]
        spacing = SPACING if single_tile == "crop" else thumb
    else:
        n = [_tiles_for(e, tile_rule) for e in ext_sra]
        if tile_rule == "ceil" and int(np.prod(n)) > max_tiles:
            raise ValueError(f"ceil layout needs {n[0]} x {n[1]} x {n[2]} tiles (foreground {ext_sra[0]:.0f} x "
                             f"{ext_sra[1]:.0f} x {ext_sra[2]:.0f} mm, S x R x A) > max_tiles {max_tiles}")
        while int(np.prod(n)) > max_tiles:                            # give up a tile on the axis with most (S first)
            order = sorted(range(3), key=lambda a: (-n[a], a))
            n[order[0]] -= 1
    cells = _kept_cells(vol.shape, g2w, centre, tuple(n), merge=merge, keep_all=keep_all_cells, raster=raster,
                        spacing=spacing)
    return VolumeLayout(centre=centre, tiles=tuple(n), thumb_spacing=float(thumb), cells=cells, box_mm=ext_sra,
                        merge=int(merge), n_queries=NUM_QUERIES if thumbnail else 0, tile_rule=tile_rule,
                        raster=raster, spacing=float(spacing))


def thumbnail_is_tile(layout: VolumeLayout) -> bool:
    """One tile at the thumbnail's spacing: Octo3DVision samples the thumbnail and the canvas with the same arguments
    (centre, 160^3, spacing), so both are the same tensor (thumb_from_tile encodes it once)."""
    return tuple(layout.tiles) == (1, 1, 1) and float(layout.thumb_spacing) == float(layout.spacing)


def canvas_to_world(centre: np.ndarray, shape_sra, spacing: float) -> np.ndarray:
    """4x4: canvas index (d, h, w) = (S, R, A) -> world (x, y, z), centred on `centre`."""
    c = [(s - 1) / 2.0 for s in shape_sra]
    m = np.zeros((4, 4))
    m[0, 1] = spacing; m[1, 2] = spacing; m[2, 0] = spacing                  # x <- h (R), y <- w (A), z <- d (S)
    m[:3, 3] = np.asarray(centre, dtype=np.float64) - spacing * np.array([c[1], c[2], c[0]])
    m[3, 3] = 1.0
    return m


def _kept_cells(grid_shape, g2w, centre, tiles, merge: int = MERGE, keep_all: bool = False,
                raster: str = "sra", spacing: float = SPACING) -> np.ndarray:
    """Cells (PATCH x merge voxels: 32 mm at merge 2 and 2 mm) with any of 3^3 sample points inside the scan's field
    of view, as (s, r, a) coordinates in raster order "sra" (a fastest) or "sar" (r fastest); keep_all: every cell of
    the canvas."""
    if raster not in RASTERS:
        raise ValueError(f"raster {raster!r} not in {RASTERS}")
    shape = tuple(t * TILE for t in tiles)
    c2w = canvas_to_world(centre, shape, spacing)
    w2g = np.linalg.inv(np.asarray(g2w, dtype=np.float64))
    cv = PATCH * merge                                                # voxels per cell side
    nc = [t * (TILE // cv) for t in tiles]
    sub = (np.arange(3) + 0.5) * cv / 3 - 0.5                         # 3 sample offsets within a cell
    s, r, a = np.meshgrid(*[np.arange(k) for k in nc], indexing="ij")
    cells = np.stack([s, r, a], -1).reshape(-1, 3)
    if not keep_all:
        base = cells * cv                                             # [Ncell, 3] first voxel index
        off = np.stack(np.meshgrid(sub, sub, sub, indexing="ij"), -1).reshape(-1, 3)   # [27, 3]
        pts = (base[:, None, :] + off[None]).reshape(-1, 3)
        world = np.c_[pts, np.ones(len(pts))] @ c2w.T
        gi = world @ w2g.T
        g = np.array(grid_shape, dtype=np.float64)
        cells = cells[np.all((gi[:, :3] >= -0.5) & (gi[:, :3] <= g - 0.5), axis=1).reshape(-1, 27).any(1)]
    if raster == "sar":                                               # sort by s, then a, then r (r fastest)
        cells = cells[np.lexsort((cells[:, 1], cells[:, 2], cells[:, 0]))]
    return cells.astype(np.int64)


# --------------------------------------------------------------------------------------- resampling (GPU)
def sample_grid(vol: torch.Tensor, g2w: np.ndarray, centre, shape_sra, spacing: float) -> torch.Tensor:
    """vol [C, D, H, W] on the loader grid -> [C, *shape_sra] on the RAS canvas (anti-aliased trilinear; outside
    the scan = 0, the normalised background), the geometry_reformat.reformat_to_ras rule with a free centre /
    shape / spacing. Always fp32, also inside a bf16 autocast: there the grid matmul (and the blur's conv) ran in
    bf16, moving sample points by up to ~0.9 source voxel (codex_review.md, 2026-10-28)."""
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
    o2g = np.linalg.inv(t) @ canvas_to_world(centre, shape_sra, spacing)   # canvas index -> loader index
    norm = np.diag([2.0 / g[2], 2.0 / g[1], 2.0 / g[0], 1.0])
    perm = np.zeros((4, 4)); perm[0, 2] = perm[1, 1] = perm[2, 0] = perm[3, 3] = 1.0
    off = np.eye(4); off[:3, 3] = [1.0 / g[2] - 1.0, 1.0 / g[1] - 1.0, 1.0 / g[0] - 1.0]
    m = torch.from_numpy((off @ norm @ perm @ o2g)[:3]).float().to(x.device)
    axes = [torch.arange(n, dtype=torch.float32, device=x.device) for n in shape_sra]
    dd, hh, ww = torch.meshgrid(*axes, indexing="ij")
    coords = torch.stack([dd, hh, ww, torch.ones_like(dd)], dim=-1)
    grid = (coords @ m.T).unsqueeze(0)
    return F.grid_sample(x.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]


# ------------------------------------------------------------------------------------------- vision module
def build_primus_encoder(encoder_ckpt: str | None) -> nn.ModuleDict:
    """Primus-M (8^3 patches, 864, 16 EVA blocks, RoPE only, LayerScale 0.1) = our JEPA target encoder; drop path 0."""
    from dynamic_network_architectures.architectures.primus import Primus
    backbone = Primus(input_channels=1, embed_dim=864, patch_embed_size=(PATCH,) * 3, num_classes=1, eva_depth=16,
                      eva_numheads=12, input_shape=(TILE,) * 3, use_abs_pos_embed=False, use_rot_pos_emb=True,
                      drop_path_rate=0.0, init_values=0.1, scale_attn_inner=True, num_register_tokens=0)
    enc = nn.ModuleDict({"down_projection": backbone.down_projection, "eva": backbone.eva})
    if encoder_ckpt:
        enc.load_state_dict(torch.load(encoder_ckpt, map_location="cpu", weights_only=True), strict=True)
    return enc


class Octo3DVision(nn.Module):
    """(loader volumes, grid->world maps, layouts) -> per-sample LLM embeddings [64 + M_i, out_dim]."""

    def __init__(self, out_dim: int, encoder_ckpt: str | None = DEFAULT_ENCODER, *, qformer_depth: int = 4,
                 qformer_heads: int = 8, grad_checkpointing: bool = True, grid_merge: int = MERGE,
                 thumbnail: bool = True, thumb_from_tile: bool = False):
        super().__init__()
        from .projectors import FineGridProjector3D, QFormerProjector3D
        self.encoder = build_primus_encoder(encoder_ckpt)
        self.grad_checkpointing = bool(grad_checkpointing)    # per block, here: Eva's own passes rope= as a keyword,
                                                              # which torch.utils.checkpoint refuses without use_reentrant
        g = TILE // PATCH
        self.grid_merge, self.thumbnail = int(grid_merge), bool(thumbnail)
        self.thumb_from_tile = bool(thumb_from_tile)          # no parameters: any checkpoint loads either way
        self.ckpt_max_tiles = 0                               # >0: checkpoint only encoder batches of more tiles
        if self.thumbnail:                                    # (no thumb_projector at all without it)
            self.thumb_projector = QFormerProjector3D(864, out_dim, num_queries=NUM_QUERIES, num_vision_tokens=g ** 3,
                                                      depth=qformer_depth, num_heads=qformer_heads)
        self.grid_projector = FineGridProjector3D(864, out_dim, merge=self.grid_merge)

    def encode(self, x: torch.Tensor) -> torch.Tensor:           # [N, 1, 160, 160, 160] (S, R, A) -> [N, 8000, 864]
        from torch.utils.checkpoint import checkpoint
        if not any(p.requires_grad for p in self.encoder.parameters()):     # align: frozen encoder, no graph
            with torch.no_grad():
                return self._encode(x, checkpoint, False)
        big = self.ckpt_max_tiles <= 0 or x.shape[0] > self.ckpt_max_tiles       # train.py --encoder-ckpt-max-tiles
        return self._encode(x, checkpoint, self.grad_checkpointing and self.training and big)

    def _encode(self, x, checkpoint, ckpt: bool) -> torch.Tensor:
        eva = self.encoder["eva"]
        z = self.encoder["down_projection"](x)
        h, rope, keep = eva._pos_embed(z.flatten(2).transpose(1, 2))      # = Eva.forward_features, unrolled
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
        cps = TILE // (PATCH * self.grid_merge)                       # grid cells per tile side
        thumbs, tiles, owner, src = [], [], [], []                    # src[b]: (from a tile?, row) of b's thumbnail
        for b, lay in enumerate(layouts):
            if (lay.merge, lay.n_queries) != (self.grid_merge, nq):
                raise ValueError(f"layout (merge {lay.merge}, {lay.n_queries} queries) != vision module "
                                 f"(merge {self.grid_merge}, {nq} queries)")
            vol = volumes[b].reshape(1, *volumes.shape[-3:])
            if self.thumbnail and self.thumb_from_tile and thumbnail_is_tile(lay):
                src.append((True, len(tiles)))                        # = its only tile (appended below), encoded once
            elif self.thumbnail:
                src.append((False, len(thumbs)))
                thumbs.append(sample_grid(vol, g2w[b], lay.centre, (TILE,) * 3, lay.thumb_spacing))
            shape = tuple(n * TILE for n in lay.tiles)
            canvas = sample_grid(vol, g2w[b], lay.centre, shape, lay.spacing)[0]
            for i in range(lay.tiles[0]):
                for j in range(lay.tiles[1]):
                    for k in range(lay.tiles[2]):
                        tiles.append(canvas[i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE, k * TILE:(k + 1) * TILE])
                        owner.append((b, i, j, k))
        g = TILE // PATCH
        reuse = len(thumbs) < len(src)                                # thumb_from_tile took >= 1 thumbnail from a tile
        if not reuse:                                                 # (always without thumb_from_tile)
            q = self.thumb_projector(self.encode(torch.stack(thumbs).to(dt))) if self.thumbnail else None   # [B, 64, D]
        th = self.encode(torch.stack(thumbs).to(dt)) if reuse and thumbs else None              # [B', 8000, 864]
        tok = self.encode(torch.stack(tiles).unsqueeze(1).to(dt))                                   # [T, 8000, 864]
        if reuse:                                                     # Q-Former input: b's row of [thumbnails; tiles]
            enc = tok if th is None else torch.cat([th, tok])
            rows = torch.as_tensor([i + len(thumbs) if t else i for t, i in src], device=enc.device)
            q = self.thumb_projector(enc[rows])                                                     # [B, 64, D]
        grid = self.grid_projector(tok.transpose(1, 2).reshape(len(tiles), 864, g, g, g))          # [T, cps^3, D]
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
    grid = torch.stack([c[:, 0], c[:, 2], c[:, 1]], 0) + g0                  # (t, h, w) = (s, a, r)
    return torch.cat([q, grid], 1), g0 + max(layout.canvas_cells)


# ------------------------------------------------------------------------------------- Qwen3.5 integration
def build_qwen35_3d(model_id: str = QWEN35_MODEL, *, encoder_ckpt: str | None = DEFAULT_ENCODER,
                    dtype: torch.dtype = torch.bfloat16, attn_implementation: str | None = None,
                    grad_checkpointing: bool = True, grid_merge: int = MERGE, thumbnail: bool = True,
                    thumb_from_tile: bool = False):
    """Load Qwen3.5-4B (Qwen3_5ForConditionalGeneration), drop its native vision tower, attach Octo3DVision; returns
    (model, processor). On Blackwell, FLA's backward state kernel is pinned to num_warps 2 first (pin_fla_blackwell).

    Before every forward / generate: `set_volume_context(model, volumes, g2w, layouts)`; the image placeholder
    count per sample must equal layout.num_tokens (collator), mm_token_type_ids = 1 on those placeholders and
    image_grid_thw (any [n_images, 3] tensor; it only switches on the 3D position path) must be passed. The model
    calls two hooks: get_image_features (-> .pooler_output only) and get_rope_index."""
    pin_fla_blackwell()
    import types

    from transformers import AutoProcessor
    from transformers import Qwen3_5ForConditionalGeneration as cls
    from transformers.modeling_outputs import BaseModelOutputWithPooling

    def features(embeds):                                          # Qwen3.5 has no DeepStack
        return BaseModelOutputWithPooling(pooler_output=tuple(embeds))

    kw = {"dtype": dtype}
    if attn_implementation:
        kw["attn_implementation"] = attn_implementation
    model = cls.from_pretrained(model_id, **kw)
    processor = AutoProcessor.from_pretrained(model_id)
    inner = model.model
    del inner.visual                                               # the native tower (+ its merger)
    inner.octo3d = Octo3DVision(model.config.text_config.hidden_size, encoder_ckpt,
                                grad_checkpointing=grad_checkpointing, grid_merge=grid_merge,
                                thumbnail=thumbnail, thumb_from_tile=thumb_from_tile).to(dtype)
    inner.octo_ctx = None

    def get_image_features(self, pixel_values, image_grid_thw=None, **kwargs):
        ctx = self.octo_ctx
        if ctx is None:
            raise RuntimeError("set_volume_context() was not called before forward / generate")
        return features(self.octo3d(ctx["volumes"], ctx["g2w"], ctx["layouts"]))

    def get_rope_index(self, input_ids, mm_token_type_ids, image_grid_thw=None, video_grid_thw=None,
                       attention_mask=None, **kwargs):
        layouts = self.octo_ctx["layouts"]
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
    """On Blackwell, restrict FLA's DeltaNet backward state kernel (chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64)
    to num_warps 2, as FLA itself does for the forward state kernel there ("a Blackwell tl.dot recurrence race", FLA
    #790; fla/ops/common/chunk_delta_h.py): its autotuner picked num_warps 4 / num_stages 2 on B200 (gate G3,
    logs/qwen35/gates/g3_autotune.txt), the pattern #790 found racy in the forward. Before the first call (per process);
    returns the kept configs, None without FLA or off Blackwell."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        return None
    try:
        from fla.ops.common import chunk_delta_h
    except ImportError:
        return None
    k = chunk_delta_h.chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64
    while not hasattr(k, "configs") and hasattr(k, "fn"):                # @triton.heuristics -> the autotuner
        k = k.fn
    keep = [c for c in k.configs if c.num_warps == 2]
    if keep and len(keep) < len(k.configs):
        k.configs = keep
    return [str(c) for c in k.configs]


def set_volume_context(model, volumes: torch.Tensor, g2w: list, layouts: list) -> None:
    m = model.module if hasattr(model, "module") else model
    while not hasattr(m, "octo3d") and hasattr(m, "model"):
        m = m.model
    m.octo_ctx = {"volumes": volumes, "g2w": [np.asarray(t) for t in g2w], "layouts": layouts}
    m.rope_deltas = None


__all__ = ["QWEN35_MODEL", "DEFAULT_ENCODER", "TILE_RULES", "RASTERS", "SINGLE_TILE", "VolumeLayout",
           "plan_layout", "thumbnail_is_tile", "sample_grid", "Octo3DVision", "vision_position_ids",
           "build_qwen35_3d", "set_volume_context"]
