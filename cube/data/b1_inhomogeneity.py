import torch
import torch.nn.functional as F


def _smooth_volume(vol: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Box-blur a 3D volume with the given odd kernel size."""
    k = max(int(kernel_size), 1)
    if k <= 1:
        return vol
    if k % 2 == 0:
        k += 1
    pad = k // 2
    x = vol.unsqueeze(0).unsqueeze(0)
    x = F.avg_pool3d(x, kernel_size=k, stride=1, padding=pad)
    return x[0, 0]


def _make_low_frequency_noise(
    vol_shape: tuple[int, int, int],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    coarse_shape = tuple(max(3, int(v) // 16) for v in vol_shape)
    coarse = torch.randn((1, 1, *coarse_shape), device=device, dtype=dtype)
    field = F.interpolate(coarse, size=vol_shape, mode="trilinear", align_corners=True)[0, 0]
    return field


def _make_radial_basis(
    vol_shape: tuple[int, int, int],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    depth, height, width = (int(v) for v in vol_shape)
    z = torch.linspace(-1.0, 1.0, depth, device=device, dtype=dtype).view(depth, 1, 1)
    y = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype).view(1, height, 1)
    x = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype).view(1, 1, width)
    zz = z.expand(depth, height, width)
    yy = y.expand(depth, height, width)
    xx = x.expand(depth, height, width)
    radial = (xx.square() + yy.square() + zz.square()) / 3.0
    return 1.0 - radial


def sample_b1_inhomogeneity_cache(
    vol: torch.Tensor,
    bias_range: tuple[float, float],
    *,
    estimation_error_enabled: bool = True,
    estimation_smoothing_kernel: int = 7,
    estimation_iid_scale: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume [D, H, W], got shape {tuple(vol.shape)}")

    bias_min, bias_max = (float(v) for v in bias_range)
    if bias_min <= 0 or bias_max <= 0:
        raise ValueError(f"bias_range values must be positive, got {bias_range}")
    if bias_min > bias_max:
        bias_min, bias_max = bias_max, bias_min

    field = _make_low_frequency_noise(
        vol_shape=tuple(int(v) for v in vol.shape),
        device=vol.device,
        dtype=vol.dtype,
    )
    radial = _make_radial_basis(
        vol_shape=tuple(int(v) for v in vol.shape),
        device=vol.device,
        dtype=vol.dtype,
    )
    radial_weight = torch.empty((), device=vol.device, dtype=vol.dtype).uniform_(0.25, 0.75)
    field = field + radial_weight * radial
    field = field - field.mean()
    max_abs = field.abs().amax().clamp_min(torch.finfo(vol.dtype).eps)
    field_normalized = field / max_abs

    center = 0.5 * (bias_min + bias_max)
    amplitude = 0.5 * (bias_max - bias_min)
    bias_field = center + amplitude * field_normalized
    observed = (vol * bias_field).clamp_(0.0, 1.0)

    # Conditioning map mimics a realistic prescan-calibrated B1 estimate:
    # the true field passed through extra spatial smoothing (real SENSE/GRAPPA
    # maps are polynomial/spline fits and miss high-frequency content) plus a
    # small i.i.d. measurement noise term.
    if estimation_error_enabled:
        estimated_field = _smooth_volume(bias_field, kernel_size=int(estimation_smoothing_kernel))
        if estimation_iid_scale > 0.0:
            estimated_field = estimated_field + torch.randn_like(estimated_field) * float(amplitude) * float(estimation_iid_scale)
    else:
        estimated_field = bias_field

    if amplitude > 0:
        bias_condition = ((estimated_field - center) / amplitude).clamp_(-1.0, 1.0)
    else:
        bias_condition = torch.zeros_like(bias_field)

    return observed.contiguous(), bias_condition.contiguous(), bias_field.contiguous()


def build_b1_inhomogeneity_observation_batch(
    dense_vol: torch.Tensor,
    bias_range: tuple[float, float],
    *,
    estimation_error_enabled: bool = True,
    estimation_smoothing_kernel: int = 7,
    estimation_iid_scale: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    observed = torch.empty_like(dense_vol)
    bias_condition = torch.empty_like(dense_vol)
    bias_field = torch.empty_like(dense_vol)
    for batch_idx in range(dense_vol.shape[0]):
        observed_i, condition_i, field_i = sample_b1_inhomogeneity_cache(
            vol=dense_vol[batch_idx, 0],
            bias_range=bias_range,
            estimation_error_enabled=estimation_error_enabled,
            estimation_smoothing_kernel=estimation_smoothing_kernel,
            estimation_iid_scale=estimation_iid_scale,
        )
        observed[batch_idx, 0] = observed_i
        bias_condition[batch_idx, 0] = condition_i
        bias_field[batch_idx, 0] = field_i
    return observed, bias_condition, bias_field


__all__ = [
    "build_b1_inhomogeneity_observation_batch",
    "sample_b1_inhomogeneity_cache",
]
