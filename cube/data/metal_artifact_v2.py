"""Physics-based sinogram-domain CT metal-artifact synthesis (v2).

The original `metal_artifact.py` (v1) inserts a bright metal object directly in
the IMAGE domain and paints simple streaks. A model trained on it does **not**
remove real beam-hardening / photon-starvation streaks (verified on AAPM CT-MAR).

v2 reproduces the real physics in the SINOGRAM domain, following the standard
MAR simulation protocol (Zhang & Yu, CNNMAR, IEEE TMI 2018):

  1. forward-project the clean attenuation map  ->  monochromatic sinogram
  2. add a high-attenuation metal trace
  3. polychromatic **beam hardening** (nonlinear under-estimation of metal paths
     -> dark bands between implants)
  4. **photon starvation**: I = N0 exp(-P); Poisson on the photon count makes the
     near-opaque metal rays explode in relative noise -> bright/dark streaks
  5. FBP -> streaky reconstruction

Only the artifact *residual* (FBP(corrupted) - FBP(clean)) is added to the true
clean volume, so non-streak pixels stay exact (same trick as ct_motion_artifact).

API mirrors v1 `build_metal_artifact_observation_batch` so it is a drop-in for
the finetune pipeline (monkeypatch).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np
import torch

from .ct_motion_artifact import _radon_motion, _fbp
from .metal_artifact import (
    generate_metal_mask_v2,
    apply_metal_boundary_ambiguity,
    _DEFAULT_GEOMETRY_TYPES,
    _DEFAULT_GEOMETRY_WEIGHTS,
)


@dataclass
class MetalV2Config:
    # Defaults = calibrated "config A" (closest residual match to real AAPM
    # Baseline at 256^3): radiating streaks + beam-hardening dark bands + photon
    # starvation, with clean soft-tissue background.
    n_angles: int = 360             # parallel-beam views over 180 deg
    mu_scale: float = 0.012         # tissue attenuation scale: P_body ~ a few
    mu_metal: float = 0.18          # extra attenuation inside metal (>> tissue)
    photon_count: float = 1.0e6     # incident photons N0 (lower -> stronger starvation)
    beam_hardening: float = 0.85    # 2nd-order BH coefficient on the metal trace
    add_poisson: bool = True
    electronic_std: float = 0.0     # additive read noise on photon count
    metal_brightness: float = 1.0   # metal pixel value written back into the image
    residual_gain: float = 1.0      # scale the artifact residual (calibration knob)
    # metal geometry sampling (forwarded to generate_metal_mask_v2)
    diameter_range: Tuple[float, float] = (4.0, 16.0)
    position_jitter: float = 12.0
    n_objects_range: Tuple[int, int] = (1, 1)  # multiple implants -> inter-metal dark bands
    material_mu_range: Tuple[float, float] | None = None  # per-object mu spread (multi-material). None -> all use mu_metal
    geometry_types: Sequence[str] = _DEFAULT_GEOMETRY_TYPES
    geometry_weights: Sequence[float] = _DEFAULT_GEOMETRY_WEIGHTS
    # v4: named clinical devices (cube/data/metal_implants_v4.py). When set, these REPLACE the
    # abstract sphere/rod/disk/screw/blob draw: the device carries its own millimetre dimensions,
    # object count and long-axis convention, so `diameter_range` and `n_objects_range` are not
    # consulted. The v3 review asked for exactly this ("실제 임플란트들의 종류를 가정하고 해당
    # 모양을 모사"): abstract shapes were landing on 8-11 axial slices whatever their tag, because
    # the long axis was drawn from a random 3-D direction and fell in-plane.
    implant_types: Sequence[str] | None = None
    implant_weights: Sequence[float] | None = None
    # Named devices per volume. (1, 1) = one device, the v4.1 path (unchanged). The 2026-10-21 strong
    # profile (METAL_VARIANT=clinical_strong) draws (1, 3): distinct devices, one physics pass on their union.
    n_devices_range: Tuple[int, int] = (1, 1)
    implant_size_scale: float = 1.0     # the one knob a size sweep varies
    mm_per_voxel: float = 1.31          # measured on CT-RATE; see metal_implants_v4


_NO_ANATOMY_WARNED = False


def _project(mu: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Static parallel-beam forward projection of [B,H,W] -> [B,A,W]."""
    A = angles.shape[0]
    static = np.zeros((A, 3))
    return _radon_motion(mu, angles, static)


@torch.no_grad()
def apply_metal_artifact_v2(
    vol: torch.Tensor,
    metal_mask: torch.Tensor,
    cfg: MetalV2Config = MetalV2Config(),
    rng: torch.Generator | None = None,
    metal_mu: torch.Tensor | None = None,
    brightness_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Corrupt a single clean [D,H,W] CT volume (in [0,1]) with a 0/1 metal
    mask [D,H,W]. Returns corrupted [D,H,W].

    metal_mu: optional [D,H,W] per-voxel metal attenuation map (for multi-material
    diversity). When None, uses mask * cfg.mu_metal (single material).
    brightness_map: optional [D,H,W] value written back inside the mask. When None every implant
    voxel gets cfg.metal_brightness (metal saturates the scale); a catheter is shown dimmer."""
    if vol.ndim != 3:
        raise ValueError(f"expected [D,H,W], got {tuple(vol.shape)}")
    D, H, W = vol.shape
    if H != W:
        # The Radon/FBP pair needs a square grid. Pretraining volumes are 256^3 so this never
        # fired there, but downstream eval runs at each dataset's native median spacing, which is
        # rarely square. Pad to a square FOV, simulate, crop back: the artifact residual inside the
        # original extent is unchanged, and padding the volume by edge replication (rather than a
        # constant) avoids a hard border that would radiate streaks of its own. Mask/mu pad with 0
        # so no metal is invented outside the real field of view.
        side = max(H, W)
        ph, pw = side - H, side - W
        pad_vol = torch.nn.functional.pad(vol[:, None], (0, pw, 0, ph), mode="replicate")[:, 0]
        pad_mask = torch.nn.functional.pad(metal_mask[:, None], (0, pw, 0, ph), value=0)[:, 0]
        pad_mu = (None if metal_mu is None
                  else torch.nn.functional.pad(metal_mu[:, None], (0, pw, 0, ph), value=0)[:, 0])
        pad_br = (None if brightness_map is None
                  else torch.nn.functional.pad(brightness_map[:, None], (0, pw, 0, ph), value=0)[:, 0])
        out = apply_metal_artifact_v2(pad_vol, pad_mask, cfg, rng, pad_mu, pad_br)
        return out[:, :H, :W]
    device = vol.device
    img = vol.float()
    mask = metal_mask.float().to(device)
    if metal_mu is None:
        metal_mu = mask * cfg.mu_metal
    metal_mu = metal_mu.float().to(device)

    # Only slices that actually contain metal develop artifacts; project just
    # those (real metal streaks are confined to metal-bearing slices, and this
    # keeps non-metal slices exactly clean + gives a large speedup).
    slice_has_metal = mask.flatten(1).sum(dim=1) > 0  # [D]
    if not bool(slice_has_metal.any()):
        return img.clamp(0.0, 1.0)
    z_idx = torch.nonzero(slice_has_metal, as_tuple=False).flatten()
    sub_img = img[z_idx]            # [d,H,W]
    sub_mask = mask[z_idx]
    sub_mu = metal_mu[z_idx]
    angles = torch.linspace(0.0, math.pi, cfg.n_angles, device=device)

    img_full = img
    img = sub_img
    mask = sub_mask
    # attenuation maps (tissue, and tissue+metal)
    mu_tissue = img * cfg.mu_scale
    mu_total = mu_tissue + sub_mu

    # monochromatic projections
    P_clean = _project(mu_tissue, angles)                 # [D,A,W]
    P_metal_trace = _project(sub_mu, angles)              # metal-only path length
    P_full = _project(mu_total, angles)

    # (3) beam hardening: polychromatic metal paths under-attenuate -> subtract a
    # 2nd-order cross term proportional to the metal trace (creates dark bands).
    P_bh = P_full - cfg.beam_hardening * (P_metal_trace ** 2)
    P_bh = P_bh.clamp_min(0.0)

    # (4) photon starvation: Poisson on the detected photons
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

    # (5) FBP both, add only the residual to the true clean image
    clean_recon = _fbp(P_clean, angles)
    metal_recon = _fbp(P_noisy, angles)
    residual = (metal_recon - clean_recon) / max(cfg.mu_scale, 1e-6)  # back to [0,1] units

    observed_sub = img + cfg.residual_gain * residual
    # write the bright metal back (real metal saturates the CT scale)
    bright = (cfg.metal_brightness if brightness_map is None
              else brightness_map.float().to(device)[z_idx])
    observed_sub = observed_sub * (1.0 - mask) + bright * mask
    observed_sub = observed_sub.clamp(0.0, 1.0)

    # scatter corrupted metal slices back into the (otherwise clean) volume
    observed = img_full.clone()
    observed[z_idx] = observed_sub
    return observed.clamp(0.0, 1.0)


@torch.no_grad()
def build_metal_artifact_observation_batch_v2(
    dense_vol: torch.Tensor,
    metal_diameter_range: Tuple[float, float] = (4.0, 16.0),
    metal_intensity_range: Tuple[float, float] = (0.5, 1.0),
    position_jitter: float = 12.0,
    *,
    geometry_types: Sequence[str] = _DEFAULT_GEOMETRY_TYPES,
    geometry_weights: Sequence[float] = _DEFAULT_GEOMETRY_WEIGHTS,
    boundary_blur_sigma_range: Tuple[float, float] = (0.5, 2.0),
    boundary_threshold_drift: float = 0.15,
    cfg: MetalV2Config | None = None,
    anatomies: Sequence | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Drop-in replacement for v1 build_metal_artifact_observation_batch.

    ``anatomies``: one anatomy record (dict or its JSON line, '' / None when absent) per batch
    item -- see cube/data/ct_anatomy.py. Named devices (``cfg.implant_types``, or ``("auto",)``
    for whatever the volume's anatomy supports) are only drawn where a record exists.

    Returns:
        observed:       [B,1,D,H,W] physics-corrupted volume
        condition_mask: [B,1,D,H,W] soft (boundary-ambiguous) conditioning mask
        true_mask:      [B,1,D,H,W] hard implant mask
    """
    if dense_vol.ndim == 4:
        dense_vol = dense_vol.unsqueeze(1)
    B = dense_vol.shape[0]
    device = dense_vol.device
    if cfg is None:
        cfg = MetalV2Config(diameter_range=metal_diameter_range, position_jitter=position_jitter,
                            geometry_types=geometry_types, geometry_weights=geometry_weights)

    observed = torch.zeros_like(dense_vol)
    condition_mask = torch.zeros_like(dense_vol)
    true_mask = torch.zeros_like(dense_vol)

    _, _, D, H, W = dense_vol.shape
    for b in range(B):
        if cfg.implant_types:
            # v4.1: a named device placed from THIS volume's anatomy record (vertebrae, femurs,
            # pelvic sites, aortic root, vein path). The v4 density-anchored placement this
            # replaces is what put the review's pedicle screws in the heart and its hip stem in the
            # neck; it is no longer reachable from here.
            from .ct_anatomy import parse_record
            from .metal_implants_v4 import (CATHETER_BRIGHTNESS_RANGE, CATHETER_MU_RANGE,
                                            MATERIAL_CATHETER, MATERIAL_METAL, choose_device,
                                            generate_implant_v41)
            anat = parse_record(anatomies[b]) if anatomies is not None else None
            if tuple(cfg.n_devices_range) != (1, 1):
                from .metal_implants_v4 import choose_devices
                n_dev = int(np.random.randint(cfg.n_devices_range[0], cfg.n_devices_range[1] + 1))
                names = choose_devices(cfg.implant_types, cfg.implant_weights, anat, n_dev) if anat else []
                if names:
                    hard = mk_u = metal_mu = metal_any = cath_any = None
                    cath_bright = None
                    for nm in names:
                        mk, mat, _info = generate_implant_v41((D, H, W), nm, anat,
                                                              size_scale=cfg.implant_size_scale, device=device)
                        h = mk[0]
                        obj_mu = (float(np.random.uniform(*cfg.material_mu_range))
                                  if cfg.material_mu_range is not None else float(cfg.mu_metal))
                        mu_k = torch.where(mat == MATERIAL_METAL, torch.full_like(h, obj_mu), torch.zeros_like(h))
                        cath = mat == MATERIAL_CATHETER
                        if bool(cath.any()):
                            mu_k = torch.where(cath, torch.full_like(h, float(np.random.uniform(
                                *CATHETER_MU_RANGE))), mu_k)
                            cath_bright = float(np.random.uniform(*CATHETER_BRIGHTNESS_RANGE))
                            cath_any = cath if cath_any is None else (cath_any | cath)
                        met = mat == MATERIAL_METAL
                        metal_any = met if metal_any is None else (metal_any | met)
                        hard = h if hard is None else torch.maximum(hard, h)
                        mk_u = mk if mk_u is None else torch.maximum(mk_u, mk)
                        metal_mu = mu_k if metal_mu is None else torch.maximum(metal_mu, mu_k)
                    bright = torch.full_like(hard, float(cfg.metal_brightness))
                    if cath_any is not None:   # catheter shown below saturation unless metal overlaps it
                        bright = torch.where(cath_any & ~metal_any, torch.full_like(hard, cath_bright), bright)
                    obs = apply_metal_artifact_v2(dense_vol[b, 0], hard, cfg, metal_mu=metal_mu,
                                                  brightness_map=bright)
                    blur_sigma = float(np.random.uniform(*boundary_blur_sigma_range))
                    drift = float(np.random.uniform(-boundary_threshold_drift, boundary_threshold_drift))
                    cond = apply_metal_boundary_ambiguity(mk_u, blur_sigma, drift)
                    observed[b, 0] = obs
                    true_mask[b, 0] = hard
                    condition_mask[b] = cond if cond.ndim == 4 else cond.unsqueeze(0)
                    continue
                name = None
            else:
                name = choose_device(cfg.implant_types, cfg.implant_weights, anat) if anat else None
            if name is not None:
                mk, mat, _info = generate_implant_v41((D, H, W), name, anat,
                                                      size_scale=cfg.implant_size_scale, device=device)
                hard = mk[0]
                obj_mu = (float(np.random.uniform(*cfg.material_mu_range))
                          if cfg.material_mu_range is not None else float(cfg.mu_metal))
                metal_mu = torch.where(mat == MATERIAL_METAL, torch.full_like(hard, obj_mu),
                                       torch.zeros_like(hard))
                bright = torch.full_like(hard, float(cfg.metal_brightness))
                cath = mat == MATERIAL_CATHETER
                if bool(cath.any()):
                    # a catheter is a weak attenuator shown below saturation: thin, faint streaks
                    metal_mu = torch.where(cath, torch.full_like(hard, float(np.random.uniform(
                        *CATHETER_MU_RANGE))), metal_mu)
                    bright = torch.where(cath, torch.full_like(hard, float(np.random.uniform(
                        *CATHETER_BRIGHTNESS_RANGE))), bright)
                obs = apply_metal_artifact_v2(dense_vol[b, 0], hard, cfg, metal_mu=metal_mu,
                                              brightness_map=bright)
                blur_sigma = float(np.random.uniform(*boundary_blur_sigma_range))
                drift = float(np.random.uniform(-boundary_threshold_drift, boundary_threshold_drift))
                cond = apply_metal_boundary_ambiguity(mk, blur_sigma, drift)
                observed[b, 0] = obs
                true_mask[b, 0] = hard
                condition_mask[b] = cond if cond.ndim == 4 else cond.unsqueeze(0)
                continue
            global _NO_ANATOMY_WARNED
            if not _NO_ANATOMY_WARNED:
                print("[metal-v2] named implants requested for a volume with no usable anatomy "
                      "record -- drawing the abstract geometry instead (warned once)", flush=True)
                _NO_ANATOMY_WARNED = True
        n_obj = int(np.random.randint(cfg.n_objects_range[0], cfg.n_objects_range[1] + 1))
        mask = None
        metal_mu = None  # per-voxel attenuation (multi-material)
        for _ in range(max(1, n_obj)):
            radius = float(np.random.uniform(*cfg.diameter_range)) * 0.5
            mk, _geom = generate_metal_mask_v2(
                (D, H, W), radius=radius, jitter=cfg.position_jitter,
                geometry_types=cfg.geometry_types, geometry_weights=cfg.geometry_weights,
                device=device, dtype=torch.float32,
            )
            # per-object attenuation: different real materials (Ti..amalgam) have
            # different density -> different streak strength. Sample mu per object.
            if cfg.material_mu_range is not None:
                obj_mu = float(np.random.uniform(*cfg.material_mu_range))
            else:
                obj_mu = cfg.mu_metal
            mu_k = mk[0] * obj_mu
            mask = mk if mask is None else torch.clamp(mask + mk, 0.0, 1.0)
            metal_mu = mu_k if metal_mu is None else torch.maximum(metal_mu, mu_k)
        hard = mask[0]  # [D,H,W] (union of implants)
        obs = apply_metal_artifact_v2(dense_vol[b, 0], hard, cfg, metal_mu=metal_mu)
        blur_sigma = float(np.random.uniform(*boundary_blur_sigma_range))
        drift = float(np.random.uniform(-boundary_threshold_drift, boundary_threshold_drift))
        cond = apply_metal_boundary_ambiguity(mask, blur_sigma, drift)  # [1,D,H,W]
        observed[b, 0] = obs
        true_mask[b, 0] = hard
        condition_mask[b] = cond if cond.ndim == 4 else cond.unsqueeze(0)
    return observed, condition_mask, true_mask
