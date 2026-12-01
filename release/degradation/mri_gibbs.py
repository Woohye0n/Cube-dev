"""MRI Gibbs-ringing synthesis by finite Cartesian k-space acquisition (hard centred support, zero-filled)."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

import torch

from ._kspace import fft3_centered, ifft3_centered


DEFAULT_GIBBS_RETAINED_FRACTION_RANGE = (0.62, 0.84)
DEFAULT_GIBBS_ACQUISITION_AXES = ((1,), (2,))


@dataclass(frozen=True)
class GibbsRingingConfig:
    retained_fraction_range: tuple[float, float] = DEFAULT_GIBBS_RETAINED_FRACTION_RANGE
    acquisition_axes: tuple[tuple[int, ...], ...] = DEFAULT_GIBBS_ACQUISITION_AXES


def _validate_axes(axes: Sequence[int]) -> tuple[int, ...]:
    out = tuple(int(axis) for axis in axes)
    if not out or len(set(out)) != len(out) or any(axis not in (0, 1, 2) for axis in out):
        raise ValueError(f"acquisition axes must be unique spatial axes in (0, 1, 2), got {out}")
    return out


def _odd_support_size(size: int, fraction: float) -> int:
    if not 0.0 < float(fraction) <= 1.0:
        raise ValueError(f"retained fraction must be in (0, 1], got {fraction}")
    if float(fraction) >= 1.0:
        return int(size)
    keep = min(max(int(round(int(size) * float(fraction))), 1), int(size) - 1)
    if keep % 2 == 0:
        keep = keep - 1 if keep > 1 else min(3, int(size) - 1)
    return max(1, keep)


def centered_cartesian_support(
    shape: Sequence[int],
    retained_fraction: float,
    acquisition_axes: Sequence[int],
    *,
    native_shape: Sequence[int] | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Centred hard k-space mask [D, H, W]; the fraction is of ``native_shape`` (acquired matrix) when given."""
    spatial_shape = tuple(int(v) for v in shape)
    if len(spatial_shape) != 3 or any(v <= 0 for v in spatial_shape):
        raise ValueError(f"expected a positive 3D shape, got {spatial_shape}")
    axes = _validate_axes(acquisition_axes)
    support = torch.ones(spatial_shape, device=device, dtype=dtype)
    for axis in axes:
        size = spatial_shape[axis]
        size_eff = size if native_shape is None else max(int(min(size, native_shape[axis])), 8)
        keep = _odd_support_size(size_eff, retained_fraction)
        if keep == size:
            continue
        centre = size // 2
        half = keep // 2
        line = torch.zeros(size, device=device, dtype=dtype)
        line[centre - half:centre + half + 1] = 1.0
        view = [1, 1, 1]
        view[axis] = size
        support = support * line.view(view)
    return support


def apply_gibbs_ringing(
    volume: torch.Tensor,
    retained_fraction: float,
    acquisition_axes: Sequence[int] = (1, 2),
    native_shape: Sequence[int] | None = None,
) -> torch.Tensor:
    """Finite Cartesian k-space sampling of one [D,H,W] volume; returns the magnitude image [D,H,W]."""
    if volume.ndim != 3:
        raise ValueError(f"expected volume [D,H,W], got {tuple(volume.shape)}")
    support = centered_cartesian_support(
        volume.shape,
        retained_fraction,
        acquisition_axes,
        native_shape=native_shape,
        device=volume.device,
        dtype=volume.dtype,
    )
    full_kspace = fft3_centered(volume).to(torch.complex64)
    acquired_kspace = full_kspace * support.to(full_kspace.dtype)
    return ifft3_centered(acquired_kspace).abs().to(volume.dtype).clamp_(0.0, 1.0)


def build_gibbs_ringing_observation_batch(
    dense_vol: torch.Tensor,
    retained_fraction_range: tuple[float, float] | None = None,
    acquisition_axes: tuple[tuple[int, ...], ...] | None = None,
    *,
    native_shapes: Sequence[Sequence[int]] | None = None,
    cfg: GibbsRingingConfig | None = None,
) -> torch.Tensor:
    """Gibbs ringing on a ``[B,1,D,H,W]`` MRI batch (explicit arguments override ``cfg``); returns the degraded batch."""
    if dense_vol.ndim != 5 or dense_vol.shape[1] != 1:
        raise ValueError(f"expected dense_vol [B,1,D,H,W], got {tuple(dense_vol.shape)}")
    base = cfg or GibbsRingingConfig()
    if retained_fraction_range is None:
        retained_fraction_range = base.retained_fraction_range
    if acquisition_axes is None:
        acquisition_axes = base.acquisition_axes
    low, high = (float(v) for v in retained_fraction_range)
    if low > high:
        low, high = high, low
    if not 0.0 < low <= high <= 1.0:
        raise ValueError(
            f"retained_fraction_range must satisfy 0 < low <= high <= 1, got {(low, high)}"
        )
    axis_options = tuple(_validate_axes(axes) for axes in acquisition_axes)
    if not axis_options:
        raise ValueError("acquisition_axes must contain at least one axis tuple")

    observed = torch.empty_like(dense_vol)
    for batch_idx in range(dense_vol.shape[0]):
        fraction = random.uniform(low, high)
        axes = random.choice(axis_options)
        observed[batch_idx, 0] = apply_gibbs_ringing(
            dense_vol[batch_idx, 0],
            retained_fraction=fraction,
            acquisition_axes=axes,
            native_shape=(None if native_shapes is None else native_shapes[batch_idx]),
        )
    return observed


__all__ = [
    "DEFAULT_GIBBS_ACQUISITION_AXES",
    "DEFAULT_GIBBS_RETAINED_FRACTION_RANGE",
    "GibbsRingingConfig",
    "apply_gibbs_ringing",
    "build_gibbs_ringing_observation_batch",
    "centered_cartesian_support",
]
