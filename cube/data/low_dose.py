"""Low-dose CT synthesis utilities.

This module follows the detector-noise pipeline used by "Learned denoising with
simulated and experimental low-dose CT data" (Scientific Reports, 2025) as
closely as possible without requiring raw scanner projections:

    clean attenuation -> beam intensity loss image (ILI)
    -> low-dose detector photon counts
    -> Poisson quantum noise + electronic Gaussian noise
    -> optional detector cross-talk
    -> dark/flat-field correction
    -> negative log line integral
    -> normalized CT image

The high-level volume API still accepts normalized reconstructed CT volumes, so
the "projection" is an image-domain line-integral proxy.  If real sinograms or a
forward projector are available, use ``simulate_low_dose_detector_pipeline`` on
the clean ILI/projection tensor, then reconstruct the returned noisy line
integrals with the same FBP/FDK pipeline used for the target data.
"""

from __future__ import annotations

from typing import Union

import torch
import torch.nn.functional as F


NumberOrTensor = Union[float, int, torch.Tensor]

DEFAULT_HU_RANGE: tuple[float, float] = (-1000.0, 3000.0)
DEFAULT_DOSE_FRACTION_RANGE: tuple[float, float] = (0.02, 0.25)
DEFAULT_FULL_DOSE_PHOTONS: float = 100_000.0
DEFAULT_ATTENUATION_SCALE: float = 0.35
DEFAULT_ELECTRONIC_NOISE_STD: float = 3.0
DEFAULT_DETECTOR_CROSS_TALK: float = 0.02
DEFAULT_DARK_CURRENT_COUNTS: float = 0.0
DEFAULT_MIN_TRANSMISSION: float = 1e-6
DEFAULT_MAX_TRANSMISSION: float = 1.5


def _validate_5d_volume(vol: torch.Tensor, name: str = "vol") -> None:
    if vol.ndim != 5:
        raise ValueError(f"Expected {name} to be [B, C, D, H, W], got shape {tuple(vol.shape)}")
    if vol.shape[0] <= 0 or vol.shape[1] <= 0:
        raise ValueError(f"Expected non-empty batch/channel dimensions, got shape {tuple(vol.shape)}")


def _validate_3d_volume(vol: torch.Tensor, name: str = "vol") -> None:
    if vol.ndim != 3:
        raise ValueError(f"Expected {name} to be [D, H, W], got shape {tuple(vol.shape)}")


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


def _as_batch_vector(
    value: NumberOrTensor,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    name: str,
) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        tensor = value.to(device=device, dtype=dtype)
    else:
        tensor = torch.tensor(value, device=device, dtype=dtype)
    tensor = tensor.reshape(-1)
    if tensor.numel() == 1:
        tensor = tensor.expand(int(batch_size))
    if tensor.numel() != int(batch_size):
        raise ValueError(f"Expected {name} to have 1 or {batch_size} values, got {tensor.numel()}")
    return tensor


def _make_odd_kernel_size(kernel_size: int, name: str) -> int:
    kernel_size = int(kernel_size)
    if kernel_size <= 1:
        return 1
    if kernel_size % 2 == 0:
        raise ValueError(f"{name} must be odd so padding preserves shape, got {kernel_size}")
    return kernel_size


def _standardize_per_sample(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dims = tuple(range(2, x.ndim))
    x = x - x.mean(dim=dims, keepdim=True)
    std = x.std(dim=dims, keepdim=True, unbiased=False).clamp_min(float(eps))
    return x / std


def _avg_blur3d(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    kernel_size = _make_odd_kernel_size(kernel_size, "kernel_size")
    max_kernel_size = min(int(v) for v in x.shape[-3:])
    if kernel_size > max_kernel_size:
        kernel_size = max_kernel_size if max_kernel_size % 2 == 1 else max_kernel_size - 1
    if kernel_size <= 1:
        return x
    pad = kernel_size // 2
    return F.avg_pool3d(
        x,
        kernel_size=kernel_size,
        stride=1,
        padding=pad,
        count_include_pad=False,
    )


def make_correlated_noise_like(
    reference: torch.Tensor,
    kernel_size: int = 5,
) -> torch.Tensor:
    """Return unit-variance correlated Gaussian noise with ``reference`` shape."""
    _validate_5d_volume(reference, name="reference")
    noise = torch.randn_like(reference, dtype=torch.float32)
    kernel_size = _make_odd_kernel_size(kernel_size, "kernel_size")
    if kernel_size > 1:
        noise = _avg_blur3d(noise, kernel_size=kernel_size)
    return _standardize_per_sample(noise).to(dtype=reference.dtype)


def make_detector_gain_map(
    reference: torch.Tensor,
    variation_std: float = 0.0,
    kernel_size: int = 17,
) -> torch.Tensor:
    """Create a smooth detector gain map for flat-field variation."""
    _validate_5d_volume(reference, name="reference")
    if float(variation_std) < 0.0:
        raise ValueError(f"variation_std must be non-negative, got {variation_std}")
    if float(variation_std) == 0.0:
        return torch.ones_like(reference, dtype=torch.float32)
    field = make_correlated_noise_like(reference.to(dtype=torch.float32), kernel_size=kernel_size)
    return (1.0 + field * float(variation_std)).clamp_min_(0.05)


def apply_detector_cross_talk(
    measurement: torch.Tensor,
    cross_talk: float = DEFAULT_DETECTOR_CROSS_TALK,
    kernel_size: int = 3,
) -> torch.Tensor:
    """Blend detector counts with local neighbors to approximate cross-talk."""
    _validate_5d_volume(measurement, name="measurement")
    alpha = float(cross_talk)
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"cross_talk must be in [0, 1], got {cross_talk}")
    if alpha == 0.0:
        return measurement
    local_mean = _avg_blur3d(measurement, kernel_size=kernel_size)
    return torch.lerp(measurement, local_mean, alpha)


def intensity_to_hu(
    intensity: torch.Tensor,
    hu_range: tuple[float, float] = DEFAULT_HU_RANGE,
) -> torch.Tensor:
    """Map normalized CT intensity in [0, 1] to pseudo-HU values."""
    hu_min, hu_max = _sorted_pair(hu_range, "hu_range")
    return intensity * (hu_max - hu_min) + hu_min


def hu_to_intensity(
    hu: torch.Tensor,
    hu_range: tuple[float, float] = DEFAULT_HU_RANGE,
) -> torch.Tensor:
    """Map pseudo-HU values back to normalized CT intensity in [0, 1]."""
    hu_min, hu_max = _sorted_pair(hu_range, "hu_range")
    span = max(hu_max - hu_min, 1e-6)
    return ((hu - hu_min) / span).clamp_(0.0, 1.0)


def hu_to_relative_attenuation(hu: torch.Tensor) -> torch.Tensor:
    """Convert HU to water-relative attenuation, clamping air/background to 0."""
    return (hu / 1000.0 + 1.0).clamp_min_(0.0)


def intensity_to_line_integral(
    intensity: torch.Tensor,
    hu_range: tuple[float, float] = DEFAULT_HU_RANGE,
    attenuation_scale: float = DEFAULT_ATTENUATION_SCALE,
) -> torch.Tensor:
    """Map normalized CT intensity to a pseudo CT line integral."""
    if float(attenuation_scale) <= 0.0:
        raise ValueError(f"attenuation_scale must be positive, got {attenuation_scale}")
    hu = intensity_to_hu(intensity, hu_range=hu_range)
    return hu_to_relative_attenuation(hu) * float(attenuation_scale)


def line_integral_to_intensity(
    line_integral: torch.Tensor,
    hu_range: tuple[float, float] = DEFAULT_HU_RANGE,
    attenuation_scale: float = DEFAULT_ATTENUATION_SCALE,
) -> torch.Tensor:
    """Map a pseudo CT line integral back to normalized CT intensity."""
    if float(attenuation_scale) <= 0.0:
        raise ValueError(f"attenuation_scale must be positive, got {attenuation_scale}")
    relative_mu = line_integral / float(attenuation_scale)
    hu = (relative_mu - 1.0) * 1000.0
    return hu_to_intensity(hu, hu_range=hu_range)


def sample_low_dose_factors(
    batch_size: int,
    dose_fraction_range: tuple[float, float] = DEFAULT_DOSE_FRACTION_RANGE,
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


def make_dose_condition_map(
    reference: torch.Tensor,
    dose_fractions: NumberOrTensor,
) -> torch.Tensor:
    """Create a [B, C, D, H, W] map where larger values mean lower dose."""
    _validate_5d_volume(reference, name="reference")
    dose = _as_batch_vector(
        dose_fractions,
        batch_size=reference.shape[0],
        device=reference.device,
        dtype=torch.float32,
        name="dose_fractions",
    )
    dose_condition = (1.0 - dose.clamp(0.0, 1.0)).view(-1, 1, 1, 1, 1)
    return dose_condition.expand_as(reference).to(dtype=reference.dtype)


def estimate_low_dose_noise_condition(
    expected_counts: torch.Tensor,
    attenuation_scale: float = DEFAULT_ATTENUATION_SCALE,
    hu_range: tuple[float, float] = DEFAULT_HU_RANGE,
    electronic_noise_std: float = DEFAULT_ELECTRONIC_NOISE_STD,
    max_intensity_noise_std: float = 0.20,
) -> torch.Tensor:
    """Estimate normalized local noise severity from expected photon counts.

    The returned map is in [0, 1].  It is intended as a conditioning channel for
    the reconstruction network rather than as an exact uncertainty estimate.
    """
    if float(attenuation_scale) <= 0.0:
        raise ValueError(f"attenuation_scale must be positive, got {attenuation_scale}")
    if float(max_intensity_noise_std) <= 0.0:
        raise ValueError(f"max_intensity_noise_std must be positive, got {max_intensity_noise_std}")
    if float(electronic_noise_std) < 0.0:
        raise ValueError(f"electronic_noise_std must be non-negative, got {electronic_noise_std}")

    hu_min, hu_max = _sorted_pair(hu_range, "hu_range")
    hu_span = max(hu_max - hu_min, 1e-6)
    safe_counts = expected_counts.clamp_min(1.0)
    count_std = (safe_counts + float(electronic_noise_std) ** 2).sqrt()
    line_integral_std = count_std / safe_counts
    relative_mu_std = line_integral_std / float(attenuation_scale)
    intensity_std = relative_mu_std * (1000.0 / hu_span)
    return (intensity_std / float(max_intensity_noise_std)).clamp_(0.0, 1.0)


def _sample_detector_measurement(
    expected_signal_photons: torch.Tensor,
    dark_field: torch.Tensor,
    electronic_noise_std: float,
) -> torch.Tensor:
    measurement = torch.poisson(expected_signal_photons.clamp_min(0.0)) + dark_field
    if float(electronic_noise_std) > 0.0:
        measurement = measurement + torch.randn_like(measurement) * float(electronic_noise_std)
    return measurement


def simulate_low_dose_detector_pipeline(
    clean_ili: torch.Tensor,
    dose_fractions: NumberOrTensor,
    full_dose_photons: float = DEFAULT_FULL_DOSE_PHOTONS,
    electronic_noise_std: float = DEFAULT_ELECTRONIC_NOISE_STD,
    detector_cross_talk: float = DEFAULT_DETECTOR_CROSS_TALK,
    dark_current_counts: float = DEFAULT_DARK_CURRENT_COUNTS,
    detector_gain_variation: float = 0.0,
    detector_gain_kernel_size: int = 17,
    simulate_noisy_calibration: bool = False,
    min_transmission: float = DEFAULT_MIN_TRANSMISSION,
    max_transmission: float = DEFAULT_MAX_TRANSMISSION,
    attenuation_scale: float = DEFAULT_ATTENUATION_SCALE,
    hu_range: tuple[float, float] = DEFAULT_HU_RANGE,
    max_intensity_noise_std: float = 0.20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Simulate low-dose detector measurements from clean ILI/transmission data.

    ``clean_ili`` is the beam intensity loss image before the negative log:
    ``ILI = exp(-line_integral)``.  The simplified detector model follows the
    paper's Eq. 4-5: photon counts are sampled with Poisson noise, electronic
    Gaussian noise is added, and detector cross-talk shares signal locally.

    Returns:
        noisy_ili: Dark/flat-field corrected transmission image.
        noisy_line_integral: ``-log(noisy_ili)``.
        noise_condition: Approximate [0, 1] local image-domain noise severity.
    """
    _validate_5d_volume(clean_ili, name="clean_ili")
    if float(full_dose_photons) <= 0.0:
        raise ValueError(f"full_dose_photons must be positive, got {full_dose_photons}")
    if float(electronic_noise_std) < 0.0:
        raise ValueError(f"electronic_noise_std must be non-negative, got {electronic_noise_std}")
    if float(dark_current_counts) < 0.0:
        raise ValueError(f"dark_current_counts must be non-negative, got {dark_current_counts}")
    if float(min_transmission) <= 0.0:
        raise ValueError(f"min_transmission must be positive, got {min_transmission}")
    if float(max_transmission) <= float(min_transmission):
        raise ValueError(
            f"max_transmission must be greater than min_transmission, got "
            f"{max_transmission} <= {min_transmission}"
        )

    clean_ili = clean_ili.to(dtype=torch.float32).clamp(float(min_transmission), float(max_transmission))
    dose = _as_batch_vector(
        dose_fractions,
        batch_size=clean_ili.shape[0],
        device=clean_ili.device,
        dtype=clean_ili.dtype,
        name="dose_fractions",
    ).clamp_min(1e-6)
    photons = (dose * float(full_dose_photons)).view(-1, 1, 1, 1, 1).clamp_min(1.0)
    gain = make_detector_gain_map(
        clean_ili,
        variation_std=detector_gain_variation,
        kernel_size=detector_gain_kernel_size,
    )
    flat_signal = photons * gain
    dark_field = torch.full_like(clean_ili, float(dark_current_counts))
    sample_signal = flat_signal * clean_ili

    sample_measurement = _sample_detector_measurement(
        expected_signal_photons=sample_signal,
        dark_field=dark_field,
        electronic_noise_std=electronic_noise_std,
    )
    sample_measurement = apply_detector_cross_talk(sample_measurement, cross_talk=detector_cross_talk)

    if bool(simulate_noisy_calibration):
        flat_calibration = _sample_detector_measurement(
            expected_signal_photons=flat_signal,
            dark_field=dark_field,
            electronic_noise_std=electronic_noise_std,
        )
        dark_calibration = _sample_detector_measurement(
            expected_signal_photons=torch.zeros_like(flat_signal),
            dark_field=dark_field,
            electronic_noise_std=electronic_noise_std,
        )
    else:
        flat_calibration = flat_signal + dark_field
        dark_calibration = dark_field

    flat_calibration = apply_detector_cross_talk(flat_calibration, cross_talk=detector_cross_talk)
    dark_calibration = apply_detector_cross_talk(dark_calibration, cross_talk=detector_cross_talk)
    denominator = (flat_calibration - dark_calibration).clamp_min(1.0)
    noisy_ili = ((sample_measurement - dark_calibration) / denominator).clamp(
        float(min_transmission),
        float(max_transmission),
    )
    noisy_line_integral = -torch.log(noisy_ili)

    noise_condition = estimate_low_dose_noise_condition(
        expected_counts=sample_signal,
        attenuation_scale=attenuation_scale,
        hu_range=hu_range,
        electronic_noise_std=electronic_noise_std,
        max_intensity_noise_std=max_intensity_noise_std,
    )
    return noisy_ili.contiguous(), noisy_line_integral.contiguous(), noise_condition.contiguous()


def apply_low_dose_forward_model(
    dense_vol: torch.Tensor,
    dose_fractions: NumberOrTensor,
    full_dose_photons: float = DEFAULT_FULL_DOSE_PHOTONS,
    hu_range: tuple[float, float] = DEFAULT_HU_RANGE,
    attenuation_scale: float = DEFAULT_ATTENUATION_SCALE,
    electronic_noise_std: float = DEFAULT_ELECTRONIC_NOISE_STD,
    detector_cross_talk: float = DEFAULT_DETECTOR_CROSS_TALK,
    dark_current_counts: float = DEFAULT_DARK_CURRENT_COUNTS,
    detector_gain_variation: float = 0.0,
    detector_gain_kernel_size: int = 17,
    simulate_noisy_calibration: bool = False,
    min_transmission: float = DEFAULT_MIN_TRANSMISSION,
    max_transmission: float = DEFAULT_MAX_TRANSMISSION,
    correlated_noise_std: float = 0.0,
    correlated_noise_kernel_size: int = 5,
    reconstruction_blur_strength: float = 0.0,
    reconstruction_blur_kernel_size: int = 3,
    max_intensity_noise_std: float = 0.20,
    clamp_input: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply low-dose CT noise to a normalized normal-dose volume batch.

    Args:
        dense_vol: Clean target volume, shaped [B, C, D, H, W], usually in [0, 1].
        dose_fractions: Scalar or [B] tensor relative to ``full_dose_photons``.
        full_dose_photons: Incident photons per voxel-equivalent at dose 1.0.
        hu_range: Pseudo-HU range represented by normalized intensities.
        attenuation_scale: Converts water-relative attenuation to line integral.
        electronic_noise_std: Additive detector noise standard deviation in counts.
        detector_cross_talk: Fraction of detector signal locally shared with neighbors.
        dark_current_counts: Additive dark-field offset in detector counts.
        detector_gain_variation: Smooth flat-field gain variation standard deviation.
        simulate_noisy_calibration: If true, sample noisy dark/flat calibration frames.
        min_transmission: Lower clamp for corrected ILI before ``-log``.
        max_transmission: Upper clamp for corrected ILI before ``-log``.
        correlated_noise_std: Optional extra reconstruction texture amplitude.
        correlated_noise_kernel_size: Odd blur kernel for correlated texture.
        reconstruction_blur_strength: Optional blend toward local-average blur.
        reconstruction_blur_kernel_size: Odd kernel for the blur component.
        max_intensity_noise_std: Normalizer for the returned condition map.
        clamp_input: Clamp clean input to [0, 1] before pseudo-HU conversion.

    Returns:
        observed: Synthetic low-dose observation with the same shape/dtype as input.
        noise_condition: [0, 1] local noise severity map with the same shape/dtype.
    """
    _validate_5d_volume(dense_vol, name="dense_vol")
    if float(full_dose_photons) <= 0.0:
        raise ValueError(f"full_dose_photons must be positive, got {full_dose_photons}")
    if float(attenuation_scale) <= 0.0:
        raise ValueError(f"attenuation_scale must be positive, got {attenuation_scale}")
    if float(electronic_noise_std) < 0.0:
        raise ValueError(f"electronic_noise_std must be non-negative, got {electronic_noise_std}")
    if float(correlated_noise_std) < 0.0:
        raise ValueError(f"correlated_noise_std must be non-negative, got {correlated_noise_std}")
    if not (0.0 <= float(reconstruction_blur_strength) <= 1.0):
        raise ValueError(
            f"reconstruction_blur_strength must be in [0, 1], got {reconstruction_blur_strength}"
        )

    original_dtype = dense_vol.dtype
    work = dense_vol.to(dtype=torch.float32)
    if clamp_input:
        work = work.clamp(0.0, 1.0)

    clean_line_integral = intensity_to_line_integral(
        work,
        hu_range=hu_range,
        attenuation_scale=attenuation_scale,
    )
    clean_ili = torch.exp(-clean_line_integral)
    _, noisy_line_integral, noise_condition = simulate_low_dose_detector_pipeline(
        clean_ili=clean_ili,
        dose_fractions=dose_fractions,
        full_dose_photons=full_dose_photons,
        electronic_noise_std=electronic_noise_std,
        detector_cross_talk=detector_cross_talk,
        dark_current_counts=dark_current_counts,
        detector_gain_variation=detector_gain_variation,
        detector_gain_kernel_size=detector_gain_kernel_size,
        simulate_noisy_calibration=simulate_noisy_calibration,
        min_transmission=min_transmission,
        max_transmission=max_transmission,
        attenuation_scale=attenuation_scale,
        hu_range=hu_range,
        max_intensity_noise_std=max_intensity_noise_std,
    )
    observed = line_integral_to_intensity(
        noisy_line_integral,
        hu_range=hu_range,
        attenuation_scale=attenuation_scale,
    )

    if float(correlated_noise_std) > 0.0:
        texture = make_correlated_noise_like(observed, kernel_size=correlated_noise_kernel_size)
        observed = observed + texture.to(dtype=observed.dtype) * noise_condition * float(correlated_noise_std)

    if float(reconstruction_blur_strength) > 0.0:
        blurred = _avg_blur3d(observed, kernel_size=reconstruction_blur_kernel_size)
        observed = torch.lerp(observed, blurred, float(reconstruction_blur_strength))

    observed = observed.clamp_(0.0, 1.0).to(dtype=original_dtype)
    noise_condition = noise_condition.to(dtype=original_dtype)
    return observed.contiguous(), noise_condition.contiguous()


def sample_low_dose_cache(
    vol: torch.Tensor,
    dose_fraction_range: tuple[float, float] = DEFAULT_DOSE_FRACTION_RANGE,
    full_dose_photons: float = DEFAULT_FULL_DOSE_PHOTONS,
    hu_range: tuple[float, float] = DEFAULT_HU_RANGE,
    attenuation_scale: float = DEFAULT_ATTENUATION_SCALE,
    electronic_noise_std: float = DEFAULT_ELECTRONIC_NOISE_STD,
    detector_cross_talk: float = DEFAULT_DETECTOR_CROSS_TALK,
    dark_current_counts: float = DEFAULT_DARK_CURRENT_COUNTS,
    detector_gain_variation: float = 0.0,
    detector_gain_kernel_size: int = 17,
    simulate_noisy_calibration: bool = False,
    min_transmission: float = DEFAULT_MIN_TRANSMISSION,
    max_transmission: float = DEFAULT_MAX_TRANSMISSION,
    correlated_noise_std: float = 0.0,
    correlated_noise_kernel_size: int = 5,
    reconstruction_blur_strength: float = 0.0,
    reconstruction_blur_kernel_size: int = 3,
    max_intensity_noise_std: float = 0.20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create a low-dose observation for one [D, H, W] volume."""
    _validate_3d_volume(vol)
    dose_fraction = sample_low_dose_factors(
        batch_size=1,
        dose_fraction_range=dose_fraction_range,
        device=vol.device,
        dtype=torch.float32,
    )
    observed, condition = apply_low_dose_forward_model(
        vol.unsqueeze(0).unsqueeze(0),
        dose_fractions=dose_fraction,
        full_dose_photons=full_dose_photons,
        hu_range=hu_range,
        attenuation_scale=attenuation_scale,
        electronic_noise_std=electronic_noise_std,
        detector_cross_talk=detector_cross_talk,
        dark_current_counts=dark_current_counts,
        detector_gain_variation=detector_gain_variation,
        detector_gain_kernel_size=detector_gain_kernel_size,
        simulate_noisy_calibration=simulate_noisy_calibration,
        min_transmission=min_transmission,
        max_transmission=max_transmission,
        correlated_noise_std=correlated_noise_std,
        correlated_noise_kernel_size=correlated_noise_kernel_size,
        reconstruction_blur_strength=reconstruction_blur_strength,
        reconstruction_blur_kernel_size=reconstruction_blur_kernel_size,
        max_intensity_noise_std=max_intensity_noise_std,
    )
    return observed[0, 0], condition[0, 0], dose_fraction[0].to(device=vol.device)


def build_low_dose_observation_batch(
    dense_vol: torch.Tensor,
    dose_fraction_range: tuple[float, float] = DEFAULT_DOSE_FRACTION_RANGE,
    full_dose_photons: float = DEFAULT_FULL_DOSE_PHOTONS,
    hu_range: tuple[float, float] = DEFAULT_HU_RANGE,
    attenuation_scale: float = DEFAULT_ATTENUATION_SCALE,
    electronic_noise_std: float = DEFAULT_ELECTRONIC_NOISE_STD,
    detector_cross_talk: float = DEFAULT_DETECTOR_CROSS_TALK,
    dark_current_counts: float = DEFAULT_DARK_CURRENT_COUNTS,
    detector_gain_variation: float = 0.0,
    detector_gain_kernel_size: int = 17,
    simulate_noisy_calibration: bool = False,
    min_transmission: float = DEFAULT_MIN_TRANSMISSION,
    max_transmission: float = DEFAULT_MAX_TRANSMISSION,
    correlated_noise_std: float = 0.0,
    correlated_noise_kernel_size: int = 5,
    reconstruction_blur_strength: float = 0.0,
    reconstruction_blur_kernel_size: int = 3,
    max_intensity_noise_std: float = 0.20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batch-level low-dose CT synthesis.

    Args:
        dense_vol: Clean target batch [B, C, D, H, W].
        dose_fraction_range: Random low-dose range relative to full dose.

    Returns:
        observed: Low-dose corrupted volume [B, C, D, H, W].
        noise_condition: Local noise severity map [B, C, D, H, W].
        dose_fractions: Per-sample dose fractions [B].
    """
    _validate_5d_volume(dense_vol, name="dense_vol")
    dose_fractions = sample_low_dose_factors(
        batch_size=dense_vol.shape[0],
        dose_fraction_range=dose_fraction_range,
        device=dense_vol.device,
        dtype=torch.float32,
    )
    observed, noise_condition = apply_low_dose_forward_model(
        dense_vol=dense_vol,
        dose_fractions=dose_fractions,
        full_dose_photons=full_dose_photons,
        hu_range=hu_range,
        attenuation_scale=attenuation_scale,
        electronic_noise_std=electronic_noise_std,
        detector_cross_talk=detector_cross_talk,
        dark_current_counts=dark_current_counts,
        detector_gain_variation=detector_gain_variation,
        detector_gain_kernel_size=detector_gain_kernel_size,
        simulate_noisy_calibration=simulate_noisy_calibration,
        min_transmission=min_transmission,
        max_transmission=max_transmission,
        correlated_noise_std=correlated_noise_std,
        correlated_noise_kernel_size=correlated_noise_kernel_size,
        reconstruction_blur_strength=reconstruction_blur_strength,
        reconstruction_blur_kernel_size=reconstruction_blur_kernel_size,
        max_intensity_noise_std=max_intensity_noise_std,
    )
    return observed, noise_condition, dose_fractions


__all__ = [
    "DEFAULT_ATTENUATION_SCALE",
    "DEFAULT_DARK_CURRENT_COUNTS",
    "DEFAULT_DETECTOR_CROSS_TALK",
    "DEFAULT_DOSE_FRACTION_RANGE",
    "DEFAULT_ELECTRONIC_NOISE_STD",
    "DEFAULT_FULL_DOSE_PHOTONS",
    "DEFAULT_HU_RANGE",
    "DEFAULT_MAX_TRANSMISSION",
    "DEFAULT_MIN_TRANSMISSION",
    "apply_detector_cross_talk",
    "apply_low_dose_forward_model",
    "build_low_dose_observation_batch",
    "estimate_low_dose_noise_condition",
    "hu_to_intensity",
    "hu_to_relative_attenuation",
    "intensity_to_hu",
    "intensity_to_line_integral",
    "make_correlated_noise_like",
    "make_detector_gain_map",
    "make_dose_condition_map",
    "sample_low_dose_cache",
    "sample_low_dose_factors",
    "simulate_low_dose_detector_pipeline",
    "line_integral_to_intensity",
]
