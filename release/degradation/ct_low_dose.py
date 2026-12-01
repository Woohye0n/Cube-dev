"""Projection-domain low-dose CT: image -> attenuation -> Radon -> Poisson / electronic noise -> -log -> FBP."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from ._ct_projection import _fbp, _radon_motion


DEFAULT_HU_RANGE: tuple[float, float] = (-1000.0, 3000.0)
DEFAULT_ELECTRONIC_NOISE_STD: float = 3.0
DEFAULT_DETECTOR_CROSS_TALK: float = 0.02
DEFAULT_DARK_CURRENT_COUNTS: float = 0.0
DEFAULT_MIN_TRANSMISSION: float = 1e-6
DEFAULT_MAX_TRANSMISSION: float = 1.5


def _sorted_pair(values: tuple[float, float], name: str) -> tuple[float, float]:
    if len(values) != 2:
        raise ValueError(f"Expected {name} to contain two values, got {values}")
    lo, hi = (float(v) for v in values)
    if lo > hi:
        lo, hi = hi, lo
    return lo, hi


def _positive_range(values: tuple[float, float], name: str) -> tuple[float, float]:
    lo, hi = _sorted_pair(values, name)
    if lo <= 0.0 or hi <= 0.0:
        raise ValueError(f"{name} values must be positive, got {values}")
    return lo, hi


def intensity_to_hu(
    intensity: torch.Tensor,
    hu_range: tuple[float, float] = DEFAULT_HU_RANGE,
) -> torch.Tensor:
    """Map normalized CT intensity in [0, 1] to pseudo-HU values."""
    hu_min, hu_max = _sorted_pair(hu_range, "hu_range")
    return intensity * (hu_max - hu_min) + hu_min


def hu_to_relative_attenuation(hu: torch.Tensor) -> torch.Tensor:
    """Convert HU to water-relative attenuation, clamping air/background to 0."""
    return (hu / 1000.0 + 1.0).clamp_min_(0.0)


def sample_low_dose_factors(
    batch_size: int,
    dose_fraction_range: tuple[float, float],
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sample per-volume dose fractions relative to the configured full dose."""
    if int(batch_size) <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    dose_min, dose_max = _positive_range(dose_fraction_range, "dose_fraction_range")
    if dose_min == dose_max:
        return torch.full((int(batch_size),), dose_min, device=device, dtype=dtype)
    return torch.empty((int(batch_size),), device=device, dtype=dtype).uniform_(dose_min, dose_max)


DEFAULT_DOSE_FRACTION_RANGE: tuple[float, float] = (0.05, 0.25)
DEFAULT_SINOGRAM_ANGLES: int = 384
DEFAULT_FULL_DOSE_PHOTONS: float = 1e7

DEFAULT_AEC_REFERENCE_LINE_INTEGRAL: float = 5.0
DEFAULT_AEC_STRENGTH: float = 0.65
DEFAULT_AEC_GAIN_RANGE: tuple[float, float] = (0.5, 8.0)


@dataclass(frozen=True)
class LowDoseSinogramConfig:
    n_angles: int = DEFAULT_SINOGRAM_ANGLES
    mu_scale: float = 0.012
    full_dose_photons: float = DEFAULT_FULL_DOSE_PHOTONS
    aec_enabled: bool = True
    aec_strength: float = DEFAULT_AEC_STRENGTH
    aec_reference_line_integral: float = DEFAULT_AEC_REFERENCE_LINE_INTEGRAL
    aec_detector_quantile: float = 0.90
    aec_gain_range: tuple[float, float] = DEFAULT_AEC_GAIN_RANGE
    electronic_noise_std: float = DEFAULT_ELECTRONIC_NOISE_STD
    detector_cross_talk: float = DEFAULT_DETECTOR_CROSS_TALK
    dark_current_counts: float = DEFAULT_DARK_CURRENT_COUNTS
    detector_gain_variation: float = 0.0
    detector_gain_kernel_size: int = 17
    simulate_noisy_calibration: bool = False
    min_transmission: float = DEFAULT_MIN_TRANSMISSION
    max_transmission: float = DEFAULT_MAX_TRANSMISSION
    residual_gain: float = 1.0
    slice_chunk: int = 256


def _project(image: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    static_motion = np.zeros((int(angles.numel()), 3), dtype=np.float32)
    return _radon_motion(image, angles, static_motion)


def _smooth_detector_vector(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    k = max(1, int(kernel_size))
    if k <= 1:
        return x
    if k % 2 == 0:
        k += 1
    pad = k // 2
    return F.avg_pool1d(F.pad(x, (pad, pad), mode="replicate"), k, stride=1)


def _detector_gain(width: int, cfg: LowDoseSinogramConfig, device: torch.device) -> torch.Tensor:
    if cfg.detector_gain_variation <= 0.0:
        return torch.ones((1, 1, width), device=device, dtype=torch.float32)
    noise = torch.randn((1, 1, width), device=device, dtype=torch.float32)
    noise = _smooth_detector_vector(noise, cfg.detector_gain_kernel_size)
    noise = (noise - noise.mean()) / noise.std().clamp_min(1e-6)
    return (1.0 + noise * float(cfg.detector_gain_variation)).clamp_min(0.1)


def _detector_crosstalk(counts: torch.Tensor, amount: float) -> torch.Tensor:
    alpha = float(amount)
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"detector_cross_talk must be in [0,1], got {amount}")
    if alpha == 0.0:
        return counts
    flat = counts.reshape(-1, 1, counts.shape[-1])
    local = _smooth_detector_vector(flat, 3).reshape_as(counts)
    return torch.lerp(counts, local, alpha)


def _aec_tube_current_gain(
    clean_sino: torch.Tensor,
    cfg: LowDoseSinogramConfig,
) -> torch.Tensor:
    shape = (*clean_sino.shape[:-1], 1)
    if not cfg.aec_enabled:
        return torch.ones(shape, device=clean_sino.device, dtype=clean_sino.dtype)
    q = float(cfg.aec_detector_quantile)
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"aec_detector_quantile must be in [0,1], got {q}")
    gain_min, gain_max = sorted(float(v) for v in cfg.aec_gain_range)
    if gain_min <= 0.0 or gain_max <= 0.0:
        raise ValueError(f"aec_gain_range must be positive, got {cfg.aec_gain_range}")
    attenuation = torch.quantile(clean_sino.float(), q, dim=-1, keepdim=True)
    exponent = float(cfg.aec_strength) * (
        attenuation - float(cfg.aec_reference_line_integral)
    )
    return torch.exp(exponent).clamp(gain_min, gain_max).to(clean_sino.dtype)


def _measure_sinogram(
    clean_sino: torch.Tensor,
    dose_fraction: float,
    cfg: LowDoseSinogramConfig,
) -> torch.Tensor:
    """Noisy line integrals of one measurement at this dose fraction."""
    photons = max(float(cfg.full_dose_photons) * float(dose_fraction), 1.0)
    detector_gain = _detector_gain(clean_sino.shape[-1], cfg, clean_sino.device)
    tube_current_gain = _aec_tube_current_gain(clean_sino, cfg)
    flat_signal = photons * tube_current_gain * detector_gain
    expected = flat_signal * torch.exp(-clean_sino)
    dark = float(cfg.dark_current_counts)

    measured = torch.poisson(expected.clamp_min(0.0)) + dark
    if cfg.electronic_noise_std > 0.0:
        measured = measured + torch.randn_like(measured) * float(cfg.electronic_noise_std)
    measured = _detector_crosstalk(measured, cfg.detector_cross_talk)

    if cfg.simulate_noisy_calibration:
        flat = torch.poisson(flat_signal.expand_as(clean_sino).clamp_min(0.0)) + dark
        dark_frame = torch.poisson(torch.full_like(clean_sino, dark))
        if cfg.electronic_noise_std > 0.0:
            flat = flat + torch.randn_like(flat) * float(cfg.electronic_noise_std)
            dark_frame = dark_frame + torch.randn_like(dark_frame) * float(cfg.electronic_noise_std)
    else:
        flat = flat_signal.expand_as(clean_sino) + dark
        dark_frame = torch.full_like(clean_sino, dark)
    flat = _detector_crosstalk(flat, cfg.detector_cross_talk)
    dark_frame = _detector_crosstalk(dark_frame, cfg.detector_cross_talk)

    transmission = ((measured - dark_frame) / (flat - dark_frame).clamp_min(1.0)).clamp(
        float(cfg.min_transmission), float(cfg.max_transmission)
    )
    noisy_sino = -torch.log(transmission)
    return noisy_sino.contiguous()


def _simulate_square_volume(
    volume: torch.Tensor,
    dose_fraction: float,
    cfg: LowDoseSinogramConfig,
    hu_range: tuple[float, float],
) -> torch.Tensor:
    depth, height, width = volume.shape
    if height != width:
        raise ValueError("_simulate_square_volume requires H == W")
    angles = torch.linspace(0.0, math.pi, int(cfg.n_angles), device=volume.device)
    observed = torch.empty_like(volume, dtype=torch.float32)
    chunk = max(1, int(cfg.slice_chunk))

    for start in range(0, depth, chunk):
        stop = min(start + chunk, depth)
        clean = volume[start:stop].float().clamp(0.0, 1.0)
        hu = intensity_to_hu(clean, hu_range=hu_range)
        relative_mu = hu_to_relative_attenuation(hu)
        clean_sino = _project(relative_mu * float(cfg.mu_scale), angles)
        noisy_sino = _measure_sinogram(clean_sino, dose_fraction, cfg)

        clean_recon = _fbp(clean_sino, angles)
        noisy_recon = _fbp(noisy_sino, angles)
        residual = (noisy_recon - clean_recon) / max(float(cfg.mu_scale), 1e-8)
        observed[start:stop] = (clean + float(cfg.residual_gain) * residual).clamp(0.0, 1.0)
    return observed


@torch.no_grad()
def apply_low_dose_forward_model(
    volume: torch.Tensor,
    dose_fraction: float,
    *,
    cfg: LowDoseSinogramConfig = LowDoseSinogramConfig(),
    hu_range: tuple[float, float] = DEFAULT_HU_RANGE,
) -> torch.Tensor:
    """Projection-domain corruption of one ``[D,H,W]`` CT volume; returns [D,H,W]."""
    if volume.ndim != 3:
        raise ValueError(f"expected [D,H,W], got {tuple(volume.shape)}")
    if not (0.0 < float(dose_fraction) <= 1.0):
        raise ValueError(f"dose_fraction must be in (0,1], got {dose_fraction}")
    if (
        cfg.n_angles < 2
        or cfg.mu_scale <= 0.0
        or cfg.full_dose_photons <= 0.0
        or cfg.aec_strength < 0.0
    ):
        raise ValueError(f"invalid sinogram config: {cfg}")

    original_dtype = volume.dtype
    depth, height, width = volume.shape
    if height != width:
        side = max(height, width)
        pad_h, pad_w = side - height, side - width
        padded = F.pad(volume[:, None], (0, pad_w, 0, pad_h), mode="replicate")[:, 0]
        obs = _simulate_square_volume(padded, dose_fraction, cfg, hu_range)
        return obs[:, :height, :width].to(original_dtype)
    obs = _simulate_square_volume(volume, dose_fraction, cfg, hu_range)
    return obs.to(original_dtype).contiguous()


@torch.no_grad()
def build_low_dose_observation_batch(
    dense_vol: torch.Tensor,
    dose_fraction_range: tuple[float, float] = DEFAULT_DOSE_FRACTION_RANGE,
    full_dose_photons: float | None = None,
    hu_range: tuple[float, float] = DEFAULT_HU_RANGE,
    electronic_noise_std: float = DEFAULT_ELECTRONIC_NOISE_STD,
    detector_cross_talk: float = DEFAULT_DETECTOR_CROSS_TALK,
    dark_current_counts: float = DEFAULT_DARK_CURRENT_COUNTS,
    detector_gain_variation: float = 0.0,
    detector_gain_kernel_size: int = 17,
    simulate_noisy_calibration: bool = False,
    *,
    cfg: LowDoseSinogramConfig | None = None,
) -> torch.Tensor:
    """Low-dose corruption of a [B,1,D,H,W] batch, a dose fraction drawn per item; returns the degraded batch."""
    if dense_vol.ndim != 5:
        raise ValueError(f"expected [B,C,D,H,W], got {tuple(dense_vol.shape)}")
    if dense_vol.shape[1] != 1:
        raise ValueError("projection-domain low-dose currently supports one CT channel")
    base = cfg or LowDoseSinogramConfig()
    if full_dose_photons is None:
        full_dose_photons = base.full_dose_photons
    base = replace(
        base,
        full_dose_photons=float(full_dose_photons),
        electronic_noise_std=float(electronic_noise_std),
        detector_cross_talk=float(detector_cross_talk),
        dark_current_counts=float(dark_current_counts),
        detector_gain_variation=float(detector_gain_variation),
        detector_gain_kernel_size=int(detector_gain_kernel_size),
        simulate_noisy_calibration=bool(simulate_noisy_calibration),
    )
    dose_fractions = sample_low_dose_factors(
        dense_vol.shape[0], dose_fraction_range, dense_vol.device, torch.float32
    )
    observed = torch.empty_like(dense_vol)
    for i in range(dense_vol.shape[0]):
        observed[i, 0] = apply_low_dose_forward_model(
            dense_vol[i, 0], float(dose_fractions[i].item()), cfg=base, hu_range=hu_range
        )
    return observed


__all__ = [
    "LowDoseSinogramConfig",
    "apply_low_dose_forward_model",
    "build_low_dose_observation_batch",
]
