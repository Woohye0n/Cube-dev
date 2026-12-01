"""Slice-profile based thick-slice synthesis.

The legacy implementation keeps every Nth axial slice and interpolates the
survivors.  That is z-decimation, not an acquisition with finite slice
thickness: it has no partial-volume integration and preserves the original
noise variance.

This module separates the two acquisition parameters and applies the slice
profile *before* sampling:

``clean -> z-profile convolution -> sample at thickness + gap -> optional upsample``

CT uses a trapezoidal approximation to the reconstructed slice-sensitivity
profile (SSP).  MRI uses a Gaussian approximation to the RF slice profile,
with the requested thickness interpreted as its FWHM.  Both kernels have unit
DC gain, so they preserve a constant signal while reducing independent noise
according to ``sqrt(sum(kernel**2))`` and producing partial volume at edges.
"""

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
    """Unit-sum trapezoidal CT SSP sampled on the source z grid.

    ``plateau_fraction`` is the fraction of the nominal full width occupied by
    the flat top.  The remaining support is split between the two linear ramps.
    A one-voxel slice reduces exactly to a delta kernel.
    """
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
    # Integrate the continuous SSP over each source-voxel bin.  Point-sampling
    # makes a nominal even width (for example four voxels) collapse to three
    # non-zero taps because the outer sample centres lie exactly at zero-valued
    # profile endpoints.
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
    densify: bool = True,
    densify_mode: str = "nearest",
    ct_plateau_fraction: float = 0.60,
    mr_truncate_sigma: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the profile, sample it, and optionally reconstruct a dense stack.

    ``mask`` always marks the acquired slice centres on the original grid.  It
    is intentionally independent of ``densify`` so downstream code can report
    which physical samples were acquired even when it feeds a dense volume to
    an encoder.
    """
    if dense_vol.ndim != 5:
        raise ValueError(f"expected [B,C,D,H,W], got {tuple(dense_vol.shape)}")
    batch, _, depth, height, width = dense_vol.shape
    if len(modalities) != batch:
        raise ValueError(f"expected {batch} modalities, got {len(modalities)}")
    for name, value in (("thicknesses", thicknesses_vox), ("spacings", spacings_vox),
                        ("offsets", offsets)):
        if value.numel() != batch:
            raise ValueError(f"expected {batch} {name}, got {value.numel()}")
    if densify_mode not in {"nearest", "trilinear", "linear"}:
        raise ValueError(f"densify_mode must be nearest, trilinear or linear, got {densify_mode!r}")

    observed = torch.zeros_like(dense_vol)
    mask = torch.zeros_like(dense_vol)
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
        mask[i, :, offset::spacing, :, :] = 1.0
        if densify and densify_mode == "linear":
            observed[i] = _linear_densify_aligned(sampled, offset, spacing, depth)[0].to(dense_vol.dtype)
        elif densify:
            kwargs = {"mode": densify_mode}
            if densify_mode == "trilinear":
                kwargs["align_corners"] = False
            up = F.interpolate(sampled.float(), size=(depth, height, width), **kwargs)
            observed[i] = up[0].to(dense_vol.dtype)
        else:
            observed[i] = integrated[0] * mask[i]
    return observed.contiguous(), mask.contiguous()


def _linear_densify_aligned(sampled: torch.Tensor, offset: int, spacing: int, depth: int) -> torch.Tensor:
    """Linear interpolation along D with acquired slice i at its TRUE position offset + i * spacing.

    F.interpolate ("nearest" / "trilinear") puts slice i at the centre of block i, up to (spacing - 1) / 2
    voxels from where it was acquired, so the thick-slice input was shifted against the clean target.
    This is the resampling a thick-slice series gets in a viewer or Cornucopia LowResSlice: linear
    between slices, constant beyond the first / last. sampled: [1, C, n, H, W] -> [1, C, depth, H, W].
    (2026-10-21, opt-in: densify_mode="linear"; the defaults are unchanged.)"""
    n = int(sampled.shape[2])
    s = sampled.float()
    if n == 1:
        return s.expand(-1, -1, depth, -1, -1).clone()
    z = torch.arange(depth, device=s.device, dtype=torch.float32)
    pos = ((z - float(offset)) / float(spacing)).clamp(0.0, float(n - 1))
    i0 = pos.floor().long().clamp(0, n - 2)
    w = (pos - i0.float()).view(1, 1, depth, 1, 1)
    return s[:, :, i0] * (1.0 - w) + s[:, :, i0 + 1] * w


def sample_profiled_slice_pattern(
    batch_size: int,
    thickness_levels: tuple[int, ...],
    device: torch.device,
    *,
    thickness_weights: Optional[tuple[float, ...]] = None,
    gap_vox_range: tuple[float, float] = (0.0, 0.0),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample thickness, centre-to-centre spacing, and acquisition offset.

    Thickness and spacing are distinct.  With the default zero gap, spacing is
    equal to thickness and reproduces the legacy parameterisation.  A 5 mm
    acquisition with a 1 mm gap is represented as thickness=5, spacing=6.
    """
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
    densify: bool = True,
    densify_mode: str = "nearest",
    ct_plateau_fraction: float = 0.60,
    mr_truncate_sigma: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    thicknesses, spacings, offsets = sample_profiled_slice_pattern(
        dense_vol.shape[0],
        thickness_levels,
        dense_vol.device,
        thickness_weights=thickness_weights,
        gap_vox_range=gap_vox_range,
    )
    observed, mask = build_profiled_slice_observation_batch(
        dense_vol,
        thicknesses,
        spacings,
        offsets,
        modalities=modalities,
        densify=densify,
        densify_mode=densify_mode,
        ct_plateau_fraction=ct_plateau_fraction,
        mr_truncate_sigma=mr_truncate_sigma,
    )
    return observed, mask, thicknesses, spacings, offsets


__all__ = [
    "build_profiled_slice_observation_batch",
    "build_random_profiled_slice_observation",
    "build_slice_profile",
    "convolve_slice_profile",
    "ct_slice_sensitivity_profile",
    "mr_rf_slice_profile",
    "sample_profiled_slice_pattern",
]
