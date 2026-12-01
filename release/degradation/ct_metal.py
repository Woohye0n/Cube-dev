"""Physics-based sinogram-domain CT metal-artifact synthesis (beam hardening, photon starvation, FBP residual)."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Sequence, Tuple

import numpy as np
import torch

from ._ct_anatomy import parse_record
from ._ct_projection import _fbp, _radon_motion
from ._metal_devices import (CATHETER_BRIGHTNESS_RANGE, CATHETER_MU_RANGE, MATERIAL_CATHETER, MATERIAL_METAL,
                             choose_device, generate_implant)


@dataclass
class MetalConfig:
    n_angles: int = 360
    mu_scale: float = 0.012
    mu_metal: float = 0.18
    photon_count: float = 1.0e6
    beam_hardening: float = 0.85
    add_poisson: bool = True
    electronic_std: float = 0.0
    metal_brightness: float = 1.0
    residual_gain: float = 1.0
    material_mu_range: Tuple[float, float] | None = None
    implant_types: Sequence[str] | None = None
    implant_weights: Sequence[float] | None = None
    implant_size_scale: float = 1.0


def _project(mu: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Static parallel-beam forward projection of [B,H,W] -> [B,A,W]."""
    A = angles.shape[0]
    static = np.zeros((A, 3))
    return _radon_motion(mu, angles, static)


@torch.no_grad()
def apply_metal_artifact(
    vol: torch.Tensor,
    metal_mask: torch.Tensor,
    cfg: MetalConfig = MetalConfig(),
    rng: torch.Generator | None = None,
    metal_mu: torch.Tensor | None = None,
    brightness_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Corrupt one clean [D,H,W] CT volume in [0,1] given a 0/1 metal mask [D,H,W]; returns [D,H,W]."""
    if vol.ndim != 3:
        raise ValueError(f"expected [D,H,W], got {tuple(vol.shape)}")
    D, H, W = vol.shape
    if H != W:
        side = max(H, W)
        ph, pw = side - H, side - W
        pad_vol = torch.nn.functional.pad(vol[:, None], (0, pw, 0, ph), mode="replicate")[:, 0]
        pad_mask = torch.nn.functional.pad(metal_mask[:, None], (0, pw, 0, ph), value=0)[:, 0]
        pad_mu = (None if metal_mu is None
                  else torch.nn.functional.pad(metal_mu[:, None], (0, pw, 0, ph), value=0)[:, 0])
        pad_br = (None if brightness_map is None
                  else torch.nn.functional.pad(brightness_map[:, None], (0, pw, 0, ph), value=0)[:, 0])
        out = apply_metal_artifact(pad_vol, pad_mask, cfg, rng, pad_mu, pad_br)
        return out[:, :H, :W]
    device = vol.device
    img = vol.float()
    mask = metal_mask.float().to(device)
    if metal_mu is None:
        metal_mu = mask * cfg.mu_metal
    metal_mu = metal_mu.float().to(device)

    slice_has_metal = mask.flatten(1).sum(dim=1) > 0
    if not bool(slice_has_metal.any()):
        return img.clamp(0.0, 1.0)
    z_idx = torch.nonzero(slice_has_metal, as_tuple=False).flatten()
    sub_img = img[z_idx]
    sub_mask = mask[z_idx]
    sub_mu = metal_mu[z_idx]
    angles = torch.linspace(0.0, math.pi, cfg.n_angles, device=device)

    img_full = img
    img = sub_img
    mask = sub_mask
    mu_tissue = img * cfg.mu_scale
    mu_total = mu_tissue + sub_mu

    P_clean = _project(mu_tissue, angles)
    P_metal_trace = _project(sub_mu, angles)
    P_full = _project(mu_total, angles)

    P_bh = P_full - cfg.beam_hardening * (P_metal_trace ** 2)
    P_bh = P_bh.clamp_min(0.0)

    if cfg.add_poisson:
        I0 = cfg.photon_count
        I = I0 * torch.exp(-P_bh)
        if rng is not None:
            I = torch.poisson(I.clamp_min(0.0), generator=rng)
        else:
            I = torch.poisson(I.clamp_min(0.0))
        if cfg.electronic_std > 0:
            I = I + torch.randn(I.shape, device=device, generator=rng) * cfg.electronic_std
        I = I.clamp_min(1.0)
        P_noisy = -torch.log(I / I0)
    else:
        P_noisy = P_bh

    clean_recon = _fbp(P_clean, angles)
    metal_recon = _fbp(P_noisy, angles)
    residual = (metal_recon - clean_recon) / max(cfg.mu_scale, 1e-6)

    observed_sub = img + cfg.residual_gain * residual
    bright = (cfg.metal_brightness if brightness_map is None
              else brightness_map.float().to(device)[z_idx])
    observed_sub = observed_sub * (1.0 - mask) + bright * mask
    observed_sub = observed_sub.clamp(0.0, 1.0)

    observed = img_full.clone()
    observed[z_idx] = observed_sub
    return observed.clamp(0.0, 1.0)


@torch.no_grad()
def build_metal_artifact_observation_batch(
    dense_vol: torch.Tensor,
    *,
    cfg: MetalConfig | None = None,
    anatomies: Sequence | None = None,
) -> torch.Tensor:
    """Metal artifacts on a [B,1,D,H,W] batch, one device per item from its anatomy record; returns the degraded batch."""
    if dense_vol.ndim == 4:
        dense_vol = dense_vol.unsqueeze(1)
    B = dense_vol.shape[0]
    device = dense_vol.device
    if cfg is None:
        cfg = MetalConfig()

    observed = torch.zeros_like(dense_vol)

    _, _, D, H, W = dense_vol.shape
    for b in range(B):
        if not cfg.implant_types:
            raise ValueError("the metal task draws named devices only: set cfg.implant_types (e.g. ('auto',))")
        anat = parse_record(anatomies[b]) if anatomies is not None else None
        name = choose_device(cfg.implant_types, cfg.implant_weights, anat) if anat else None
        if name is None:
            raise ValueError(f"batch item {b}: no anatomy record with an eligible device (see _ct_anatomy.py)")
        mk, mat, _info = generate_implant((D, H, W), name, anat,
                                          size_scale=cfg.implant_size_scale, device=device)
        hard = mk[0]
        obj_mu = (float(np.random.uniform(*cfg.material_mu_range))
                  if cfg.material_mu_range is not None else float(cfg.mu_metal))
        metal_mu = torch.where(mat == MATERIAL_METAL, torch.full_like(hard, obj_mu),
                               torch.zeros_like(hard))
        bright = torch.full_like(hard, float(cfg.metal_brightness))
        cath = mat == MATERIAL_CATHETER
        if bool(cath.any()):
            metal_mu = torch.where(cath, torch.full_like(hard, float(np.random.uniform(
                *CATHETER_MU_RANGE))), metal_mu)
            bright = torch.where(cath, torch.full_like(hard, float(np.random.uniform(
                *CATHETER_BRIGHTNESS_RANGE))), bright)
        observed[b, 0] = apply_metal_artifact(dense_vol[b, 0], hard, cfg, metal_mu=metal_mu,
                                              brightness_map=bright)
    return observed


_U = np.random.uniform
_LU = lambda a, b: float(np.exp(_U(np.log(a), np.log(b))))


def _sample_cfg() -> MetalConfig:
    return MetalConfig(
        residual_gain=1.0,
        photon_count=_LU(3.0e5, 9.0e5),
        beam_hardening=float(_U(0.8, 1.3)),
        mu_metal=float(_U(0.16, 0.26)),
        metal_brightness=1.0,
    )


def sample_metal_artifact_batch(dense_vol: torch.Tensor, *, anatomies: Sequence | None = None,
                                implant_types: Sequence[str] | None = None,
                                implant_size_scale: float = 1.0) -> torch.Tensor:
    """Metal artifacts with scanner parameters drawn once for the batch (see build_metal_artifact_observation_batch)."""
    cfg = _sample_cfg()
    if implant_types:
        cfg = replace(cfg, implant_types=tuple(implant_types), implant_size_scale=float(implant_size_scale))
    return build_metal_artifact_observation_batch(dense_vol, cfg=cfg, anatomies=anatomies)
