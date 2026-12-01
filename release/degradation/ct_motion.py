"""CT motion-artifact synthesis in the sinogram domain (rigid in-plane pose per gantry view, FBP residual)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from ._ct_projection import _fbp, _radon_motion


@dataclass
class CTMotionConfig:
    n_angles: int = 128
    rotation_std_deg: float = 1.2
    translation_frac_std: float = 0.008
    n_traj_components: int = 4
    n_events: int = 0
    event_rotation_std_deg: float = 1.5
    event_translation_frac_std: float = 0.012
    motion_onset_frac: float = 0.4


def _sample_trajectory(cfg: CTMotionConfig, rng=np.random):
    """Per-view rigid pose (rot[rad], tx, ty) over n_angles, gated by motion onset."""
    A = cfg.n_angles
    t = np.linspace(0.0, 1.0, A)
    active = np.clip((t - cfg.motion_onset_frac) / max(1e-6, 1.0 - cfg.motion_onset_frac), 0.0, 1.0)

    def smooth(amp):
        sig = np.zeros(A)
        for k in range(1, cfg.n_traj_components + 1):
            sig += rng.normal(0, 1) / k * np.sin(2 * np.pi * k * t + rng.uniform(0, 2 * np.pi))
        sig -= sig[0]
        sd = sig.std()
        return (sig / sd * amp if sd > 1e-8 else sig)

    def events(amp):
        out = np.zeros(A)
        for _ in range(cfg.n_events):
            out += rng.normal(0, amp) * (t >= rng.uniform(0.1, 0.95))
        return out

    rot = (smooth(math.radians(cfg.rotation_std_deg)) + events(math.radians(cfg.event_rotation_std_deg))) * active
    tx = (smooth(cfg.translation_frac_std) + events(cfg.event_translation_frac_std)) * active
    ty = (smooth(cfg.translation_frac_std) + events(cfg.event_translation_frac_std)) * active
    return np.stack([rot, tx, ty], axis=1)


@torch.no_grad()
def apply_ct_motion(vol: torch.Tensor, cfg: CTMotionConfig = CTMotionConfig(), rng=np.random) -> torch.Tensor:
    """Corrupt one [D,H,W] CT volume with sinogram-domain motion; returns [D,H,W] in [0,1]."""
    if vol.ndim != 3:
        raise ValueError(f"expected [D,H,W], got {tuple(vol.shape)}")
    D, H, W = vol.shape
    if H != W:
        side = max(H, W)
        ph, pw = side - H, side - W
        pad_vol = torch.nn.functional.pad(vol[:, None], (0, pw, 0, ph), mode="replicate")[:, 0]
        return apply_ct_motion(pad_vol, cfg, rng)[:, :H, :W]
    angles = torch.linspace(0.0, math.pi, cfg.n_angles, device=vol.device)
    poses = _sample_trajectory(cfg, rng)
    static = np.zeros((cfg.n_angles, 3))
    img = vol.float()
    clean_recon = _fbp(_radon_motion(img, angles, static), angles)
    motion_recon = _fbp(_radon_motion(img, angles, poses), angles)
    residual = motion_recon - clean_recon
    return (img + residual).clamp_(0.0, 1.0)


@torch.no_grad()
def build_ct_motion_observation_batch(dense_vol: torch.Tensor, cfg: CTMotionConfig = CTMotionConfig()) -> torch.Tensor:
    """CT motion artifacts on a [B,1,D,H,W] batch, one trajectory per item; returns the degraded batch."""
    observed = torch.empty_like(dense_vol)
    for b in range(dense_vol.shape[0]):
        observed[b, 0] = apply_ct_motion(dense_vol[b, 0], cfg)
    return observed
