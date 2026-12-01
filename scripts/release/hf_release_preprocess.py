"""CT / MRI preprocessing for Cube and Cube-VL: NIfTI -> the model input."""
from __future__ import annotations

import argparse
import math
from typing import Any, Sequence

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

SCAN_GRID = (256, 256, 256)


def load_nifti_volume_dhw(path) -> tuple[np.ndarray, dict[str, Any]]:
    """The stored volume with its z axis moved to the front: array (k, i, j); 4D files keep their first volume."""
    img = nib.load(str(path), keep_file_open=False)
    vol = np.asanyarray(img.dataobj)
    if vol.ndim == 4:
        vol = vol[..., 0]
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D (or 4D with channel), got {vol.shape}")
    orig_shape_xyz = tuple(int(s) for s in vol.shape)
    vol = np.moveaxis(vol, 2, 0).astype(np.float32, copy=False)
    return vol, {"orig_shape_xyz": orig_shape_xyz, "affine": img.affine.copy()}


def normalize_volume_01(vol: np.ndarray, percentile_low: float = 0.5, percentile_high: float = 99.5,
                        eps: float = 1e-6, floor: float | None = -1024.0) -> tuple[np.ndarray, float, float]:
    """Clip at `floor` (air in HU; only binds on CT field-of-view padding), then percentile-clip to [0, 1]."""
    vol = vol.astype(np.float32, copy=False)
    finite = np.isfinite(vol)
    if not finite.any():
        return np.zeros_like(vol, dtype=np.float32), 0.0, 1.0
    if floor is not None:
        vol = np.maximum(vol, np.float32(floor))
    vals = vol[finite]
    lo = float(np.percentile(vals, percentile_low))
    hi = float(np.percentile(vals, percentile_high))
    if hi <= lo:
        lo = float(vals.min())
        hi = float(vals.max()) + float(eps)
    vol = np.clip(vol, lo, hi)
    vol = (vol - lo) / (hi - lo + eps)
    vol[~finite] = 0.0
    return vol.astype(np.float32, copy=False), lo, hi


def scan_grid_to_world(affine_src, shape_src_xyz: Sequence[int], grid: Sequence[int]) -> np.ndarray:
    """4x4 map: homogeneous scan-grid index (d, h, w, 1) -> world mm (the source affine's frame, RAS+)."""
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


def reformat_to_ras(vols: torch.Tensor, grid_to_world: np.ndarray, *, spacing_mm: float, size: int) -> torch.Tensor:
    """Scan-grid volumes [C, D, H, W] -> the centred RAS+ (S, R, A) grid, anti-aliased: [C, size, size, size]."""
    if vols.dim() != 4:
        raise ValueError(f"expected [C, D, H, W], got {tuple(vols.shape)}")
    t = np.asarray(grid_to_world, dtype=np.float64)
    g = vols.shape[1:]
    n = int(size)
    sp = float(spacing_mm)
    centre = t @ np.array([(g[0] - 1) / 2.0, (g[1] - 1) / 2.0, (g[2] - 1) / 2.0, 1.0])
    x = vols.float()
    src_sp = np.sqrt((t[:3, :3] ** 2).sum(0))
    x, t = _pool_pow2(x, t, [sp / float(s) for s in src_sp])
    g = x.shape[1:]
    src_sp = np.sqrt((t[:3, :3] ** 2).sum(0))
    sig = [max(0.0, (sp / float(s) - 1.0) / 2.0) for s in src_sp]
    if any(s >= 0.25 for s in sig):
        x = _gaussian_blur_axes(x, sig)
    c = (n - 1) / 2.0
    o2w = np.zeros((4, 4), dtype=np.float64)
    o2w[0, 1] = sp; o2w[1, 2] = sp; o2w[2, 0] = sp
    o2w[:3, 3] = centre[:3] - sp * c
    o2w[3, 3] = 1.0
    o2g = np.linalg.inv(t) @ o2w
    norm = np.diag([2.0 / g[2], 2.0 / g[1], 2.0 / g[0], 1.0])
    perm = np.zeros((4, 4)); perm[0, 2] = perm[1, 1] = perm[2, 0] = perm[3, 3] = 1.0
    off = np.eye(4); off[:3, 3] = [1.0 / g[2] - 1.0, 1.0 / g[1] - 1.0, 1.0 / g[0] - 1.0]
    m = torch.from_numpy((off @ norm @ perm @ o2g)[:3]).float().to(x.device)
    ar = torch.arange(n, dtype=torch.float32, device=x.device)
    dd, hh, ww = torch.meshgrid(ar, ar, ar, indexing="ij")
    coords = torch.stack([dd, hh, ww, torch.ones_like(dd)], dim=-1)
    grid = (coords @ m.T).unsqueeze(0)
    out = F.grid_sample(x.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
    return out.to(vols.dtype)


def scan_volume(path) -> tuple[torch.Tensor, np.ndarray]:
    """The normalised volume on the 256^3 scan grid [256, 256, 256] float32 and its grid -> world map."""
    vol, meta = load_nifti_volume_dhw(path)
    vol, _, _ = normalize_volume_01(vol)
    x = F.interpolate(torch.from_numpy(vol).unsqueeze(0).unsqueeze(0).float(), size=SCAN_GRID, mode="trilinear",
                      align_corners=False)[0, 0]
    return x, scan_grid_to_world(meta["affine"], meta["orig_shape_xyz"], SCAN_GRID)


def cube_input(path, spacing_mm: float = 2.0, size: int = 160) -> torch.Tensor:
    """Cube's input: [1, 1, size, size, size] float32, RAS+ at spacing_mm, array axes (S, R, A)."""
    x, g2w = scan_volume(path)
    return reformat_to_ras(x.unsqueeze(0), g2w, spacing_mm=spacing_mm, size=size).unsqueeze(0)


def cube_vl_input(path) -> tuple[torch.Tensor, np.ndarray]:
    """Cube-VL's input: the scan volume [256, 256, 256] (cast to bf16 for the model) and its grid -> world map."""
    return scan_volume(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("nifti")
    ap.add_argument("--vl", action="store_true",
                    help="Cube-VL's input (the 256^3 scan volume and its grid -> world map) instead of Cube's")
    ap.add_argument("--spacing-mm", type=float, default=2.0)
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.vl:
        v, g2w = cube_vl_input(a.nifti)
        torch.save({"volume": v, "g2w": torch.from_numpy(g2w)}, a.out)
        print(f"{a.out}: volume {tuple(v.shape)}, g2w\n{np.round(g2w, 3)}")
    else:
        x = cube_input(a.nifti, a.spacing_mm, a.size)
        torch.save(x, a.out)
        print(f"{a.out}: {tuple(x.shape)}, range [{float(x.min()):.3f}, {float(x.max()):.3f}]")


if __name__ == "__main__":
    main()
