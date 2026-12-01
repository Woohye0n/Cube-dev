"""Parallel-beam Radon transform with a per-view rigid pose, ramp filter and filtered back-projection (torch)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _affine(x: torch.Tensor, rot: float, tx: float, ty: float) -> torch.Tensor:
    """Rotate [B,H,W] by ``rot`` (rad) about the centre, translate by (tx, ty) in [-1, 1] coordinates."""
    B, H, W = x.shape
    c, s = math.cos(rot), math.sin(rot)
    theta = torch.tensor([[c, -s, tx], [s, c, ty]], dtype=x.dtype, device=x.device)[None].expand(B, 2, 3)
    grid = F.affine_grid(theta, (B, 1, H, W), align_corners=False)
    return F.grid_sample(x[:, None], grid, align_corners=False, padding_mode="zeros")[:, 0]


def _ramp_filter(proj: torch.Tensor) -> torch.Tensor:
    """Apply the ramp (Ram-Lak) filter along the detector axis of [B, A, W]."""
    W = proj.shape[-1]
    n = 1
    while n < 2 * W:
        n *= 2
    freqs = torch.fft.rfftfreq(n, device=proj.device)
    ramp = (2.0 * freqs).to(proj.dtype)
    P = torch.fft.rfft(proj, n=n, dim=-1)
    filt = torch.fft.irfft(P * ramp, n=n, dim=-1)[..., :W]
    return filt


def _radon_motion(img: torch.Tensor, angles: torch.Tensor, poses) -> torch.Tensor:
    """Forward projection of img [B,H,W] with per-view poses (A,3) = (rot rad, tx, ty) -> [B,A,W]."""
    rows = []
    for a in range(angles.shape[0]):
        th = float(angles[a]); phi, tx, ty = (float(v) for v in poses[a])
        r = _affine(img, th + phi, tx, ty)
        rows.append(r.sum(dim=1))
    return torch.stack(rows, dim=1)


def _fbp(sino: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Filtered back-projection of [B,A,W] over parallel-beam ``angles`` -> [B,H,W] (H=W)."""
    B, A, W = sino.shape
    filt = _ramp_filter(sino)
    recon = sino.new_zeros(B, W, W)
    for a in range(A):
        th = float(angles[a])
        smear = filt[:, a, :][:, None, :].expand(B, W, W)
        recon = recon + _affine(smear, -th, 0.0, 0.0)
    return recon * (math.pi / (2.0 * A))
