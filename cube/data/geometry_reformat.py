"""Reformat a loaded volume to one physical grid: RAS+ orientation, isotropic spacing, centre crop / pad.

User, 2026-10-23: "영상 방향은 RAS+로 통일하고, 2mm spacing에 center crop을 해. 입력 크기는 160×160×160".
The corpus loader (volume_preprocessing.load_and_preprocess_volume) squeezes every volume whole into a
fixed cube in its STORED orientation, so a voxel means a different number of millimetres -- and a
different direction -- in every volume. This module takes that loader's output (and, with the same
transform, a cached degraded copy of it) and resamples it onto

    output (D, H, W) = (S, R, A): world z, x, y of the RAS+ frame, each index increasing toward
    superior / right / anterior, `spacing_mm` per voxel, `size` voxels per axis, centred on the
    centre of the volume's field of view; outside the volume = 0 (air / background after the
    loader's 0-1 normalisation).

That is the canonical RAS+ array (nibabel.as_closest_canonical) with z moved to the front -- the same
axis convention as the rest of the corpus (np.moveaxis(xyz, 2, 0)), so the slice-thickness task keeps
acting along D, now always the superior-inferior axis.

Geometry. The loader's grid^3 array has D = source k, H = source i, W = source j, resized with
F.interpolate(align_corners=False) (ct_anatomy.src_to_npy is the same map), so with the source NIfTI
affine A and matrix (nx, ny, nz) a loader voxel (d, h, w) sits at world A @ [i, j, k, 1] with
i = (h + 0.5) nx / G - 0.5 etc. MRI NIfTIs bring A in the loader's meta; the CT .npy corpus no longer has
its NIfTIs, so A and the matrix come from the anatomy records (datasets/anatomy/*.jsonl: affine_src,
shape_src), which exist for CT-RATE train and AbdomenAtlas3.

Downsampling (e.g. MRI loader grid ~0.9 mm -> 2 mm) is anti-aliased: average pooling by the largest power
of two <= the ratio, then a separable Gaussian with sigma = (remaining ratio - 1) / 2 voxels per axis
(skimage's rule), skipped below 0.25.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F


def loader_grid_to_world(affine_src, shape_src_xyz: Sequence[int], grid: Sequence[int]) -> np.ndarray:
    """4x4 map: homogeneous loader index (d, h, w, 1) -> world mm (the source affine's frame, RAS+)."""
    a = np.asarray(affine_src, dtype=np.float64)
    nx, ny, nz = (float(v) for v in shape_src_xyz[:3])
    gd, gh, gw = (float(v) for v in grid)
    m = np.zeros((4, 4), dtype=np.float64)
    m[0, 1], m[0, 3] = nx / gh, 0.5 * nx / gh - 0.5        # i from h
    m[1, 2], m[1, 3] = ny / gw, 0.5 * ny / gw - 0.5        # j from w
    m[2, 0], m[2, 3] = nz / gd, 0.5 * nz / gd - 0.5        # k from d
    m[3, 3] = 1.0
    return a @ m


def _gaussian_blur_axes(x: torch.Tensor, sigmas: Sequence[float]) -> torch.Tensor:
    """x [C, D, H, W]; separable Gaussian per spatial axis (sigma in voxels, < 0.25 = skip), as conv1d
    over the flattened other axes (several times faster on CPU than conv3d with a k x 1 x 1 kernel)."""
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
    """Average-pool by 2^floor(log2(ratio)) per axis where ratio >= 2 (cheap anti-aliasing for large
    downsampling) and return the pooled volumes with their grid->world map."""
    f = [int(2 ** int(math.floor(math.log2(r)))) if r >= 2.0 else 1 for r in ratios]
    f = [ff if x.shape[1 + a] % ff == 0 else 1 for a, ff in enumerate(f)]
    if all(ff == 1 for ff in f):
        return x, t
    x = F.avg_pool3d(x.unsqueeze(0), kernel_size=tuple(f), stride=tuple(f))[0]
    m = np.eye(4)
    for a, ff in enumerate(f):                       # pooled index i' covers old indices f*i' .. f*i'+f-1
        m[a, a] = ff
        m[a, 3] = (ff - 1) / 2.0
    return x, t @ m


def reformat_to_ras(vols: torch.Tensor, grid_to_world: np.ndarray, *, spacing_mm: float, size: int,
                    affine_src=None) -> tuple[torch.Tensor, list[int]]:
    """Resample loader-grid volumes onto the RAS+ (S, R, A) grid described in the module docstring.

    vols [C, D, H, W] (all channels share the geometry: the clean volume and a cached degraded copy).
    Returns ([C, size, size, size], native_shape) where native_shape[a] is how many SOURCE voxels the
    acquisition has across the output field of view along output axis a (capped at `size`) -- the
    matrix the Gibbs task truncates (gibbs_ringing.native_shape).
    """
    if vols.dim() != 4:
        raise ValueError(f"expected [C, D, H, W], got {tuple(vols.shape)}")
    t = np.asarray(grid_to_world, dtype=np.float64)
    g = vols.shape[1:]
    n = int(size)
    sp = float(spacing_mm)
    # anti-alias on the loader grid: loader voxel size along its own axes = column norms of t
    centre = t @ np.array([(g[0] - 1) / 2.0, (g[1] - 1) / 2.0, (g[2] - 1) / 2.0, 1.0])
    x = vols.float()
    src_sp = np.sqrt((t[:3, :3] ** 2).sum(0))
    x, t = _pool_pow2(x, t, [sp / float(s) for s in src_sp])
    g = x.shape[1:]
    src_sp = np.sqrt((t[:3, :3] ** 2).sum(0))
    sig = [max(0.0, (sp / float(s) - 1.0) / 2.0) for s in src_sp]
    if any(s >= 0.25 for s in sig):
        x = _gaussian_blur_axes(x, sig)
    # output index (d, h, w) -> world (x, y, z) = centre + sp * (h - c, w - c, d - c)
    c = (n - 1) / 2.0
    o2w = np.zeros((4, 4), dtype=np.float64)
    o2w[0, 1] = sp; o2w[1, 2] = sp; o2w[2, 0] = sp
    o2w[:3, 3] = centre[:3] - sp * c
    o2w[3, 3] = 1.0
    o2g = np.linalg.inv(t) @ o2w                              # output index -> loader index
    # grid_sample wants, per output voxel, (x->W, y->H, z->D) normalised with align_corners=False
    norm = np.diag([2.0 / g[2], 2.0 / g[1], 2.0 / g[0], 1.0])
    perm = np.zeros((4, 4)); perm[0, 2] = perm[1, 1] = perm[2, 0] = perm[3, 3] = 1.0   # (d,h,w)->(w,h,d)
    off = np.eye(4); off[:3, 3] = [1.0 / g[2] - 1.0, 1.0 / g[1] - 1.0, 1.0 / g[0] - 1.0]
    m = torch.from_numpy((off @ norm @ perm @ o2g)[:3]).float().to(x.device)   # [3, 4]: (d,h,w,1) -> (x,y,z)
    ar = torch.arange(n, dtype=torch.float32, device=x.device)
    dd, hh, ww = torch.meshgrid(ar, ar, ar, indexing="ij")
    coords = torch.stack([dd, hh, ww, torch.ones_like(dd)], dim=-1)      # [n, n, n, 4]
    grid = (coords @ m.T).unsqueeze(0)                                   # [1, n, n, n, 3]
    out = F.grid_sample(x.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros",
                        align_corners=False)[0]
    native = [n, n, n]
    if affine_src is not None:
        a_inv = np.linalg.inv(np.asarray(affine_src, dtype=np.float64)[:3, :3])
        for ax, e in enumerate(((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))):   # D=z, H=x, W=y
            per_mm = float(np.linalg.norm(a_inv @ np.asarray(e)))                         # source voxels / mm
            native[ax] = int(max(8, min(n, round(n * sp * per_mm))))
    return out.to(vols.dtype), native


def native_shape_on_grid(affine_src, *, spacing_mm: float, size: int) -> list[int]:
    """Source voxels across the output field of view along output axes (D=z, H=x, W=y), capped at size."""
    a_inv = np.linalg.inv(np.asarray(affine_src, dtype=np.float64)[:3, :3])
    n, sp = int(size), float(spacing_mm)
    return [int(max(8, min(n, round(n * sp * float(np.linalg.norm(a_inv @ np.asarray(e)))))))
            for e in ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))]


def reformat_batch_(batch: dict, device, *, spacing_mm: float, size: int) -> bool:
    """In place, on `device`: reformat batch["volume"] [B, 1, G, G, G] and the cache hits of
    batch["cached_observed"] with each sample's loader-grid -> world map batch["reformat_t"] [B, 4, 4]
    (set by the dataset). Done here rather than in the loader workers because the anti-aliasing blur of a
    256^3 CT pair costs 1.5-4 s on two CPU threads and milliseconds on the GPU. False = nothing to do."""
    if "reformat_t" not in batch:
        return False
    vols = batch["volume"].to(device, non_blocking=True)
    cached = batch.get("cached_observed")
    mask = batch.get("cached_observed_mask")
    if cached is not None:
        cached = cached.to(device, non_blocking=True)
    ts = batch["reformat_t"].cpu().numpy()
    n = int(size)
    out_v = vols.new_empty((vols.shape[0], *vols.shape[1:-3], n, n, n))
    out_c = None if cached is None else cached.new_zeros((cached.shape[0], *cached.shape[1:-3], n, n, n))
    for b in range(vols.shape[0]):
        grid = tuple(int(v) for v in vols.shape[-3:])
        stack = vols[b].reshape(1, *grid)
        hit = cached is not None and mask is not None and bool(mask[b])
        if hit:
            stack = torch.cat([stack, cached[b].reshape(1, *grid).to(stack.dtype)], 0)
        o, _ = reformat_to_ras(stack, ts[b], spacing_mm=spacing_mm, size=n)
        out_v[b] = o[0].reshape(out_v.shape[1:])
        if hit:
            out_c[b] = o[1].reshape(out_c.shape[1:]).to(out_c.dtype)
    batch["volume"] = out_v
    if cached is not None:
        batch["cached_observed"] = out_c
    return True


__all__ = ["loader_grid_to_world", "native_shape_on_grid", "reformat_batch_", "reformat_to_ras"]
