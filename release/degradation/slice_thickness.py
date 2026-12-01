"""Thick-slice synthesis: z slice-profile convolution -> sampling at thickness + gap -> nearest upsampling."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn.functional as F


def _normalise_modality(modality: str) -> str:
    value = str(modality).strip().lower()
    if value in {"ct", "computed_tomography", "computed-tomography"}:
        return "ct"
    if value in {"mr", "mri", "magnetic_resonance", "magnetic-resonance"}:
        return "mr"
    raise ValueError(f"slice modality must be 'ct' or 'mr', got {modality!r}")


def ct_slice_sensitivity_profile(
    thickness_vox: float,
    *,
    plateau_fraction: float = 0.60,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Unit-sum trapezoidal CT SSP sampled on the source z grid."""
    thickness = float(thickness_vox)
    if thickness <= 0.0:
        raise ValueError(f"thickness_vox must be positive, got {thickness_vox}")
    if not (0.0 <= float(plateau_fraction) < 1.0):
        raise ValueError(f"plateau_fraction must be in [0,1), got {plateau_fraction}")
    if thickness <= 1.0:
        return torch.ones(1, device=device, dtype=dtype)

    half = thickness / 2.0
    plateau_half = half * float(plateau_fraction)
    radius = max(1, int(math.ceil(half + 0.5)) - 1)
    centers = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    sub = (torch.arange(64, device=device, dtype=dtype) + 0.5) / 64.0 - 0.5
    z = (centers[:, None] + sub[None, :]).abs()
    ramp = (half - z) / max(half - plateau_half, 1e-6)
    values = torch.where(z <= plateau_half, torch.ones_like(z), ramp.clamp(0.0, 1.0))
    weights = values.mean(dim=1)
    if not bool((weights > 0).any()):
        weights[radius] = 1.0
    return weights / weights.sum()


def mr_rf_slice_profile(
    thickness_vox: float,
    *,
    truncate_sigma: float = 3.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Unit-sum Gaussian RF slice profile whose FWHM is ``thickness_vox``."""
    thickness = float(thickness_vox)
    if thickness <= 0.0:
        raise ValueError(f"thickness_vox must be positive, got {thickness_vox}")
    if thickness <= 1.0:
        return torch.ones(1, device=device, dtype=dtype)
    sigma = thickness / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    radius = max(1, int(math.ceil(float(truncate_sigma) * sigma)))
    z = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    weights = torch.exp(-0.5 * (z / sigma).square())
    return weights / weights.sum()


def build_slice_profile(
    modality: str,
    thickness_vox: float,
    *,
    ct_plateau_fraction: float = 0.60,
    mr_truncate_sigma: float = 3.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return the acquisition profile for one CT or MRI sample."""
    mod = _normalise_modality(modality)
    if mod == "ct":
        return ct_slice_sensitivity_profile(
            thickness_vox,
            plateau_fraction=ct_plateau_fraction,
            device=device,
            dtype=dtype,
        )
    return mr_rf_slice_profile(
        thickness_vox,
        truncate_sigma=mr_truncate_sigma,
        device=device,
        dtype=dtype,
    )


def convolve_slice_profile(volume: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Convolve ``[1,C,D,H,W]`` along z with replicate boundary handling."""
    if volume.ndim != 5 or volume.shape[0] != 1:
        raise ValueError(f"expected one volume [1,C,D,H,W], got {tuple(volume.shape)}")
    if kernel.ndim != 1 or kernel.numel() % 2 != 1:
        raise ValueError(f"kernel must be odd-length 1D, got {tuple(kernel.shape)}")
    channels = int(volume.shape[1])
    work = volume.float()
    k = kernel.to(device=work.device, dtype=work.dtype)
    weight = k.view(1, 1, -1, 1, 1).expand(channels, 1, -1, 1, 1).contiguous()
    pad = int(k.numel() // 2)
    work = F.pad(work, (0, 0, 0, 0, pad, pad), mode="replicate")
    return F.conv3d(work, weight, groups=channels).to(volume.dtype)


def build_profiled_slice_observation_batch(
    dense_vol: torch.Tensor,
    thicknesses_vox: torch.Tensor,
    spacings_vox: torch.Tensor,
    offsets: torch.Tensor,
    *,
    modalities: Sequence[str],
    ct_plateau_fraction: float = 0.60,
    mr_truncate_sigma: float = 3.0,
) -> torch.Tensor:
    """Profile, sample and upsample (nearest) to a dense stack; returns the degraded batch."""
    if dense_vol.ndim != 5:
        raise ValueError(f"expected [B,C,D,H,W], got {tuple(dense_vol.shape)}")
    batch, _, depth, height, width = dense_vol.shape
    if len(modalities) != batch:
        raise ValueError(f"expected {batch} modalities, got {len(modalities)}")
    for name, value in (("thicknesses", thicknesses_vox), ("spacings", spacings_vox),
                        ("offsets", offsets)):
        if value.numel() != batch:
            raise ValueError(f"expected {batch} {name}, got {value.numel()}")

    observed = torch.zeros_like(dense_vol)
    for i in range(batch):
        thickness = float(thicknesses_vox[i].item())
        spacing = max(1, int(spacings_vox[i].item()))
        offset = int(offsets[i].item()) % spacing
        kernel = build_slice_profile(
            modalities[i],
            thickness,
            ct_plateau_fraction=ct_plateau_fraction,
            mr_truncate_sigma=mr_truncate_sigma,
            device=dense_vol.device,
            dtype=torch.float32,
        )
        integrated = convolve_slice_profile(dense_vol[i : i + 1], kernel)
        sampled = integrated[:, :, offset::spacing, :, :]
        up = F.interpolate(sampled.float(), size=(depth, height, width), mode="nearest")
        observed[i] = up[0].to(dense_vol.dtype)
    return observed.contiguous()


def sample_profiled_slice_pattern(
    batch_size: int,
    thickness_levels: tuple[int, ...],
    device: torch.device,
    *,
    thickness_weights: Optional[tuple[float, ...]] = None,
    gap_vox_range: tuple[float, float] = (0.0, 0.0),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample thickness, centre-to-centre spacing, and acquisition offset."""
    if not thickness_levels or any(int(v) <= 0 for v in thickness_levels):
        raise ValueError(f"thickness_levels must contain positive values, got {thickness_levels}")
    levels = torch.tensor(thickness_levels, device=device, dtype=torch.long)
    if thickness_weights is None:
        idx = torch.randint(levels.numel(), (int(batch_size),), device=device)
    else:
        if len(thickness_weights) != len(thickness_levels):
            raise ValueError("thickness_weights must match thickness_levels")
        weights = torch.tensor(thickness_weights, device=device, dtype=torch.float32)
        if bool((weights < 0).any()) or float(weights.sum()) <= 0.0:
            raise ValueError("thickness_weights must be non-negative with positive sum")
        idx = torch.multinomial(weights, int(batch_size), replacement=True)
    thicknesses = levels[idx]

    gap_min, gap_max = sorted(float(v) for v in gap_vox_range)
    if gap_min < 0.0:
        raise ValueError(f"gap_vox_range must be non-negative, got {gap_vox_range}")
    gaps = torch.empty(int(batch_size), device=device).uniform_(gap_min, gap_max)
    spacings = (thicknesses.float() + gaps).round().long().clamp_min(1)
    offsets = torch.empty(int(batch_size), device=device, dtype=torch.long)
    for spacing in spacings.unique().tolist():
        selector = spacings == int(spacing)
        offsets[selector] = torch.randint(
            0, int(spacing), (int(selector.sum().item()),), device=device
        )
    return thicknesses, spacings, offsets


def build_random_profiled_slice_observation(
    dense_vol: torch.Tensor,
    *,
    thickness_levels: tuple[int, ...],
    modalities: Sequence[str],
    thickness_weights: Optional[tuple[float, ...]] = None,
    gap_vox_range: tuple[float, float] = (0.0, 0.0),
    ct_plateau_fraction: float = 0.60,
    mr_truncate_sigma: float = 3.0,
) -> torch.Tensor:
    """Thick slices with a thickness and offset drawn per item; returns the degraded batch."""
    thicknesses, spacings, offsets = sample_profiled_slice_pattern(
        dense_vol.shape[0],
        thickness_levels,
        dense_vol.device,
        thickness_weights=thickness_weights,
        gap_vox_range=gap_vox_range,
    )
    observed = build_profiled_slice_observation_batch(
        dense_vol,
        thicknesses,
        spacings,
        offsets,
        modalities=modalities,
        ct_plateau_fraction=ct_plateau_fraction,
        mr_truncate_sigma=mr_truncate_sigma,
    )
    return observed


__all__ = [
    "build_profiled_slice_observation_batch",
    "build_random_profiled_slice_observation",
    "build_slice_profile",
    "convolve_slice_profile",
    "ct_slice_sensitivity_profile",
    "mr_rf_slice_profile",
    "sample_profiled_slice_pattern",
]
