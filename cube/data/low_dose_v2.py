"""Projection-domain low-dose CT synthesis.

The legacy low-dose path treats every reconstructed voxel as an independent
detector measurement.  Real quantum noise is sampled on the sinogram and is
shaped by the ramp filter during reconstruction.  This version follows the
measurement order directly:

``image -> attenuation -> Radon -> Poisson/electronic noise -> -log -> FBP``

As in the CT-motion and metal-v2 simulators, only the reconstruction residual
``FBP(noisy) - FBP(clean)`` is added to the original clean image.  That removes
the discretisation error of the approximate parallel-beam projector from the
training target while retaining the directional, spatially correlated noise
created by FBP.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from .ct_motion_artifact import _fbp, _radon_motion
from .low_dose import (
    DEFAULT_DARK_CURRENT_COUNTS,
    DEFAULT_DETECTOR_CROSS_TALK,
    DEFAULT_DOSE_FRACTION_RANGE,
    DEFAULT_ELECTRONIC_NOISE_STD,
    DEFAULT_FULL_DOSE_PHOTONS,
    DEFAULT_HU_RANGE,
    DEFAULT_MAX_TRANSMISSION,
    DEFAULT_MIN_TRANSMISSION,
    hu_to_relative_attenuation,
    intensity_to_hu,
    sample_low_dose_factors,
)


# Calibrated 2026-08-27 with controlled same-volume dose sweeps.  The inherited 128 angles / 1e5
# photons gave 1,075 HU at dose 0.25 — far beyond a usable low-dose regime. Two causes were fixed:
#   photons  1e5 per detector per view through a 2.7%-transmitting body leaves 680 counts, i.e.
#            3.8% projection noise, and the ramp filter turns that into ~1000 HU. mu_scale itself
#            is fine: 2.7% median transmission is what a head-sized water path really gives.
#   angles   128 undersamples a 256 grid (proper sampling needs ~pi/2*256 = 400), so the missing
#            views add streaks that have nothing to do with dose. 384 fixes the sampling and cuts
#            noise by sqrt(384/128) at the same photon count.
#
# Fixed-I0 projection also made noise depend too strongly on body size. The bounded virtual AEC
# below reduced soft-tissue noise on eight high-attenuation BDMAP_00000003 slices from
# 97.8/153.7/345.0 HU to 35.3/55.6/123.7 HU at 25/10/2% dose. The final same-volume review sweep
# on BDMAP_00000001 measures 21.1/32.6/72.0 HU. These are simulation sanity checks, not a claim of
# scanner-specific calibration; real scout, bow-tie, protocol, and paired-dose data are absent.
# Dose is expressed as a FRACTION OF FULL DOSE and acts by scaling I0:
#     photons = full_dose_photons * dose_fraction        (_measure_sinogram)
# so dose_fraction=0.02 is a 50x dose reduction, not an I0 in counts. I0 itself is
# DEFAULT_FULL_DOSE_PHOTONS_V2 below, in photons per view per detector element.
#
# Clinical anchors, from the review: Mayo/AAPM LDCT Challenge = 1/4 dose; screening LDCT ~ 1/5 of
# standard; ultra-low-dose 1/20-1/50. A useful sweep is therefore 1/4, 1/10, 1/20 — which is what
# the (0.05, 0.25) default range spans. The JEPA launchers had been pinning 0.01-0.0333
# (1/100-1/30), i.e. only beyond-clinical doses, so the model never saw the ordinary case.
#
# CAVEAT worth carrying: real low-dose CT is reconstructed with iterative or DL methods, not FBP.
# Their noise texture differs and is kernel-dependent, so matching FBP noise is a lower bound on
# realism, not the finish line.
# v1's DEFAULT_DOSE_FRACTION_RANGE is (0.02, 0.25) and stays that way so legacy runs reproduce.
# v2 uses the range the clinical review recommended -- 1/20 to 1/4 -- because 0.02 is a 1/50 dose,
# which the review placed at the far end of ultra-low-dose rather than among the doses to train the
# ordinary case on. reconstruction_tasks passes this explicitly, so this constant is the fallback
# for direct callers; it was left at v1's value at first, which contradicted the comment above it.
DEFAULT_DOSE_FRACTION_RANGE_V2: tuple[float, float] = (0.05, 0.25)
DEFAULT_SINOGRAM_ANGLES: int = 384
# RECALIBRATED 2026-09-07: 1e8 -> 1e7.
#
# The 2026-08-27 calibration above recorded 21.1/32.6/72.0 HU at 25/10/2% dose and concluded the
# amplitude was acceptable. Those HU figures were ~2.2x too high, because the normalised-unit ->
# HU scale they used was wrong. The scale is fixed by normalize_volume_01: air is floored at
# -1024 HU and the window runs to the volume's 99.5th percentile, so one normalised unit is
# (p99.5 + 1024) HU. Measured on three CT-RATE source volumes: 1586 / 1732 / 2151 HU, mean 1823 --
# not the ~4000 the old numbers imply. Re-measured with the correct scale, 1e8 delivers
# 9.9/14.5/20.0 HU at 1/4, 1/10, 1/20 dose: a 1/20-dose scan as quiet as a routine-dose one.
#
# Clinical soft-tissue noise is roughly 20-30 HU at 1/4, 30-45 at 1/10, 45-70 at 1/20. Sweeping
# I0 on train_1_a_1 (scale 1586 HU/unit, noise = sd of (observed - clean) over tissue > 0.25):
#     1e8 ->  9.9 / 14.5 / 20.0      3e7 -> 16.6 / 25.6 / 35.8
#     1e7 -> 27.9 / 43.7 / 61.6   <-- inside all three target bands
# so 1e7 it is. Noise scales as 1/sqrt(I0) only approximately here: the bounded AEC and the
# electronic-noise floor both bend it, which is why this was measured rather than derived.
DEFAULT_FULL_DOSE_PHOTONS_V2: float = 1e7

# Scanner-independent approximation of angular tube-current modulation.  The
# reference line integral is the 90th detector percentile of a medium-size
# AbdomenAtlas slice; the 8x ceiling prevents a large patient from turning a
# nominal low-dose draw back into a routine-dose scan.  ``1e8`` remains the
# photons/view/detector value at the reference attenuation.
DEFAULT_AEC_REFERENCE_LINE_INTEGRAL: float = 5.0
DEFAULT_AEC_STRENGTH: float = 0.65
DEFAULT_AEC_GAIN_RANGE: tuple[float, float] = (0.5, 8.0)


@dataclass(frozen=True)
class LowDoseSinogramConfig:
    n_angles: int = DEFAULT_SINOGRAM_ANGLES
    # Scale from water-relative attenuation to the discrete projector.  The
    # image-domain v1 value (0.35 per voxel) cannot be used here: summing it
    # through a 256-pixel body would make every ray opaque.  This value matches
    # the scale already used by metal_artifact_v2.
    mu_scale: float = 0.012
    full_dose_photons: float = DEFAULT_FULL_DOSE_PHOTONS_V2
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
    max_intensity_noise_std: float = 0.20
    # Slices per Radon/FBP call. This is a pure throughput knob — chunking only changes how the
    # noise draw is batched, not its distribution (measured: identical residual std 0.01346 at
    # chunk 16 and 256, differing only in the random realisation). It was 16, which spent most of
    # the time in kernel-launch overhead across 16 sequential python iterations:
    #
    #     chunk      8     16     32     64    128    256
    #     s/volume  105.9  55.2   18.3   11.0   10.0   6.1     (256^3, one B200, 384 angles)
    #
    # 256 processes the volume in one call and is 9x faster than the old default. The cost is a
    # larger transient sinogram, which is affordable because this path is used to PRE-GENERATE a
    # cache rather than inline in a training step — at 6 s/volume it is far too slow to run online
    # regardless of chunking (a JEPA step budget is ~1.1 s/volume). Drop to 64 if a caller ever
    # does need to run it beside a model on the same card.
    slice_chunk: int = 256


def _project(image: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Static parallel-beam projection through the shared CT projector."""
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
    """Share counts between neighbouring detector cells, never between views."""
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
    """Return bounded per-slice/per-view virtual tube-current modulation.

    Clinical CT AEC changes mA with patient attenuation instead of exposing
    every angle with one fixed incident count.  Scanner bow-tie and scout data
    are unavailable here, so use a deliberately simple attenuation statistic:
    the high detector-percentile line integral for each projection.  Gain is
    constant across detector cells within a view, as tube current is.
    """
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return noisy line integrals and their first-order standard deviation."""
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

    # Delta-method uncertainty of -log(I/I0).  This is computed from expected
    # detector counts and then passed through FBP to form a deployable severity
    # map, rather than conditioning on the unknown clean/noisy residual itself.
    safe = expected.clamp_min(1.0)
    sigma_sino = (safe + float(cfg.electronic_noise_std) ** 2).sqrt() / safe
    return noisy_sino.contiguous(), sigma_sino.contiguous()


def _simulate_square_volume(
    volume: torch.Tensor,
    dose_fraction: float,
    cfg: LowDoseSinogramConfig,
    hu_range: tuple[float, float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate one square ``[D,H,W]`` volume in bounded slice chunks."""
    depth, height, width = volume.shape
    if height != width:
        raise ValueError("_simulate_square_volume requires H == W")
    angles = torch.linspace(0.0, math.pi, int(cfg.n_angles), device=volume.device)
    observed = torch.empty_like(volume, dtype=torch.float32)
    condition = torch.empty_like(volume, dtype=torch.float32)
    chunk = max(1, int(cfg.slice_chunk))

    for start in range(0, depth, chunk):
        stop = min(start + chunk, depth)
        clean = volume[start:stop].float().clamp(0.0, 1.0)
        hu = intensity_to_hu(clean, hu_range=hu_range)
        relative_mu = hu_to_relative_attenuation(hu)
        clean_sino = _project(relative_mu * float(cfg.mu_scale), angles)
        noisy_sino, sigma_sino = _measure_sinogram(clean_sino, dose_fraction, cfg)

        clean_recon = _fbp(clean_sino, angles)
        noisy_recon = _fbp(noisy_sino, angles)
        residual = (noisy_recon - clean_recon) / max(float(cfg.mu_scale), 1e-8)
        observed[start:stop] = (clean + float(cfg.residual_gain) * residual).clamp(0.0, 1.0)

        # FBP shapes the uncertainty into the same directional texture as the
        # image noise.  A small local average stabilises the signed ramp-filter
        # response before normalisation.
        sigma_img = (_fbp(sigma_sino, angles).abs() / max(float(cfg.mu_scale), 1e-8))
        sigma_img = F.avg_pool2d(sigma_img[:, None], 3, stride=1, padding=1)[:, 0]
        condition[start:stop] = (
            sigma_img / max(float(cfg.max_intensity_noise_std), 1e-8)
        ).clamp(0.0, 1.0)
    return observed, condition


@torch.no_grad()
def apply_low_dose_forward_model_v2(
    volume: torch.Tensor,
    dose_fraction: float,
    *,
    cfg: LowDoseSinogramConfig = LowDoseSinogramConfig(),
    hu_range: tuple[float, float] = DEFAULT_HU_RANGE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Projection-domain corruption of one ``[D,H,W]`` CT volume."""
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
        obs, cond = _simulate_square_volume(padded, dose_fraction, cfg, hu_range)
        return obs[:, :height, :width].to(original_dtype), cond[:, :height, :width].to(original_dtype)
    obs, cond = _simulate_square_volume(volume, dose_fraction, cfg, hu_range)
    return obs.to(original_dtype).contiguous(), cond.to(original_dtype).contiguous()


@torch.no_grad()
def build_low_dose_observation_batch_v2(
    dense_vol: torch.Tensor,
    dose_fraction_range: tuple[float, float] = DEFAULT_DOSE_FRACTION_RANGE_V2,
    full_dose_photons: float | None = None,
    hu_range: tuple[float, float] = DEFAULT_HU_RANGE,
    electronic_noise_std: float = DEFAULT_ELECTRONIC_NOISE_STD,
    detector_cross_talk: float = DEFAULT_DETECTOR_CROSS_TALK,
    dark_current_counts: float = DEFAULT_DARK_CURRENT_COUNTS,
    detector_gain_variation: float = 0.0,
    detector_gain_kernel_size: int = 17,
    simulate_noisy_calibration: bool = False,
    max_intensity_noise_std: float = 0.20,
    *,
    cfg: LowDoseSinogramConfig | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batch API matching ``low_dose.build_low_dose_observation_batch``."""
    if dense_vol.ndim != 5:
        raise ValueError(f"expected [B,C,D,H,W], got {tuple(dense_vol.shape)}")
    if dense_vol.shape[1] != 1:
        raise ValueError("projection-domain low-dose currently supports one CT channel")
    # NOTE: every keyword below overrides cfg, including when the caller left it at its default.
    # Passing cfg=LowDoseSinogramConfig(full_dose_photons=X) therefore had NO effect -- the
    # replace() immediately put DEFAULT_FULL_DOSE_PHOTONS_V2 back. A photon sweep through cfg
    # returned byte-identical noise across a 25x change in I0 before this was understood. The
    # explicit arguments still win (reconstruction_tasks passes them from _RECON_DEFAULTS); the
    # sentinel below just stops a defaulted argument from silently clobbering the config.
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
        max_intensity_noise_std=float(max_intensity_noise_std),
    )
    dose_fractions = sample_low_dose_factors(
        dense_vol.shape[0], dose_fraction_range, dense_vol.device, torch.float32
    )
    observed = torch.empty_like(dense_vol)
    condition = torch.empty_like(dense_vol)
    for i in range(dense_vol.shape[0]):
        obs_i, cond_i = apply_low_dose_forward_model_v2(
            dense_vol[i, 0], float(dose_fractions[i].item()), cfg=base, hu_range=hu_range
        )
        observed[i, 0] = obs_i
        condition[i, 0] = cond_i
    return observed, condition, dose_fractions


__all__ = [
    "LowDoseSinogramConfig",
    "apply_low_dose_forward_model_v2",
    "build_low_dose_observation_batch_v2",
]
