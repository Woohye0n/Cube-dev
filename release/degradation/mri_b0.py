"""Anatomy-conditioned B0 inhomogeneity synthesis (susceptibility sources at air/tissue interfaces, NUFFT)."""

from __future__ import annotations

import random
from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

import torch
import torch.nn.functional as F

try:
    import torchkbnufft as tkbn
except ImportError:
    tkbn = None


def _wrap_nufft_coords(coords: torch.Tensor) -> torch.Tensor:
    pi = torch.as_tensor(torch.pi, device=coords.device, dtype=coords.dtype)
    return torch.remainder(coords + pi, 2.0 * pi) - pi


def _build_centered_spatial_coordinate_grids_torch(
    vol_shape: tuple[int, int, int],
    displacement_map_vox: torch.Tensor,
    phase_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if int(phase_dim) not in {0, 1, 2}:
        raise ValueError(f"phase_dim must be one of 0, 1, 2. Got {phase_dim}")
    device = displacement_map_vox.device
    dtype = displacement_map_vox.dtype
    base_coords = [
        (torch.arange(int(size), device=device, dtype=dtype) - (int(size) // 2))
        * (2.0 * torch.pi / float(size))
        for size in vol_shape
    ]
    coord_grids = [grid.contiguous() for grid in torch.meshgrid(*base_coords, indexing="ij")]
    coord_grids[int(phase_dim)] = coord_grids[int(phase_dim)] + (
        displacement_map_vox * (2.0 * torch.pi / float(vol_shape[int(phase_dim)]))
    )
    return tuple(_wrap_nufft_coords(grid) for grid in coord_grids)


def _ifft3_centered_torch(x: torch.Tensor) -> torch.Tensor:
    dims = (-3, -2, -1)
    return torch.fft.fftshift(torch.fft.ifftn(torch.fft.ifftshift(x, dim=dims), dim=dims), dim=dims)


@lru_cache(maxsize=16)
def _get_torchkbnufft_adjoint(
    vol_shape: tuple[int, int, int],
    device_type: str,
    device_index: int,
):
    if tkbn is None:
        raise ImportError("torchkbnufft is required for B0 k-space simulation but is not installed.")
    device = torch.device(device_type) if int(device_index) < 0 else torch.device(device_type, int(device_index))
    return tkbn.KbNufftAdjoint(im_size=tuple(int(v) for v in vol_shape), dtype=torch.float32, device=device)


def _get_device_cache_key(device: torch.device) -> tuple[str, int]:
    return device.type, -1 if device.index is None else int(device.index)


def forward_b0_inhomogeneity_kspace_torch(
    vol: torch.Tensor,
    displacement_map_vox: torch.Tensor,
    phase_dim: int,
) -> torch.Tensor:
    if tkbn is None:
        raise ImportError("torchkbnufft is required for B0 k-space simulation but is not installed.")
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume [D, H, W], got shape {tuple(vol.shape)}")
    if displacement_map_vox.shape != vol.shape:
        raise ValueError(
            f"displacement_map_vox shape must match volume shape, got "
            f"{tuple(displacement_map_vox.shape)} vs {tuple(vol.shape)}"
        )

    vol_shape = tuple(int(v) for v in vol.shape)
    work_device = vol.device
    coord0, coord1, coord2 = _build_centered_spatial_coordinate_grids_torch(
        vol_shape=vol_shape,
        displacement_map_vox=displacement_map_vox,
        phase_dim=phase_dim,
    )

    omega = -torch.stack(
        [
            coord0.reshape(-1),
            coord1.reshape(-1),
            coord2.reshape(-1),
        ],
        dim=0,
    ).to(device=work_device, dtype=torch.float32).contiguous()
    source = vol.to(device=work_device, dtype=torch.complex64).reshape(1, 1, -1).contiguous()
    device_type, device_index = _get_device_cache_key(work_device)
    adjoint = _get_torchkbnufft_adjoint(vol_shape, device_type, device_index)
    kspace = adjoint(source, omega, norm=None)[0, 0]
    return kspace.contiguous()


def apply_b0_inhomogeneity_forward_model(
    vol: torch.Tensor,
    displacement_map_vox: torch.Tensor,
    phase_dim: int,
) -> torch.Tensor:
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume [D, H, W], got shape {tuple(vol.shape)}")
    if displacement_map_vox.shape != vol.shape:
        raise ValueError(
            f"displacement_map_vox shape must match volume shape, got {tuple(displacement_map_vox.shape)} "
            f"vs {tuple(vol.shape)}"
        )

    corrupted_kspace = forward_b0_inhomogeneity_kspace_torch(
        vol=vol.to(dtype=torch.float32),
        displacement_map_vox=displacement_map_vox.to(dtype=torch.float32),
        phase_dim=phase_dim,
    )
    observed = _ifft3_centered_torch(corrupted_kspace).abs()
    return observed.to(device=vol.device, dtype=vol.dtype).contiguous()


@dataclass(frozen=True)
class B0AnatomyConfig:
    n_sources_range: tuple[int, int] = (3, 7)
    source_sigma_range: tuple[float, float] = (0.06, 0.18)
    tissue_threshold: float = 0.06
    structural_shift_scale: float = 0.15
    field_smoothing_kernel: int = 5
    global_shim_fraction: float = 0.25
    shim_coarse_divisor: int = 32
    dropout_enabled: bool = True
    dropout_strength: float = 1.5


def _odd_kernel(value: int, shape: tuple[int, int, int]) -> int:
    limit = max(1, min(int(v) for v in shape))
    k = min(max(1, int(value)), limit)
    if k % 2 == 0:
        k = max(1, k - 1)
    return k


def _smooth3d(volume: torch.Tensor, kernel_size: int) -> torch.Tensor:
    k = _odd_kernel(kernel_size, tuple(int(v) for v in volume.shape))
    if k <= 1:
        return volume
    return F.avg_pool3d(
        volume[None, None], kernel_size=k, stride=1, padding=k // 2
    )[0, 0]


def infer_tissue_and_interface(
    volume: torch.Tensor,
    *,
    tissue_threshold: float = 0.06,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Infer soft tissue and air/tissue-interface maps from one volume."""
    if volume.ndim != 3:
        raise ValueError(f"expected [D,H,W], got {tuple(volume.shape)}")
    work = volume.float().clamp(0.0, 1.0)
    smooth = _smooth3d(work, 3)
    threshold = max(float(tissue_threshold), 0.08 * float(smooth.amax().item()))
    tissue = torch.sigmoid((smooth - threshold) / 0.025)

    k = _odd_kernel(9, tuple(int(v) for v in volume.shape))
    dilated = F.max_pool3d(tissue[None, None], k, stride=1, padding=k // 2)[0, 0]
    eroded = -F.max_pool3d((-tissue)[None, None], k, stride=1, padding=k // 2)[0, 0]
    boundary = (dilated - eroded).clamp(0.0, 1.0)
    envelope_k = _odd_kernel(17, tuple(int(v) for v in volume.shape))
    envelope = F.max_pool3d(
        tissue[None, None], envelope_k, stride=1, padding=envelope_k // 2
    )[0, 0]
    internal_air = (1.0 - tissue) * envelope
    interface = boundary * (0.25 + 0.75 * internal_air)
    return tissue.contiguous(), interface.contiguous()


def _coordinate_grids(
    shape: tuple[int, int, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    d, h, w = shape
    z = torch.linspace(-1.0, 1.0, d, device=device).view(d, 1, 1)
    y = torch.linspace(-1.0, 1.0, h, device=device).view(1, h, 1)
    x = torch.linspace(-1.0, 1.0, w, device=device).view(1, 1, w)
    return z, y, x


def _sequence_scale(sequence_type: str, structural_scale: float) -> float:
    seq = str(sequence_type).strip().lower()
    epi_tokens = ("epi", "dwi", "diff", "bold", "fmri", "adc")
    if any(token in seq for token in epi_tokens):
        return 1.0
    if seq == "ct":
        return 0.0
    return max(0.0, float(structural_scale))


def sample_anatomy_conditioned_b0_field(
    volume: torch.Tensor,
    max_shift_vox: float,
    *,
    sequence_type: str = "structural",
    cfg: B0AnatomyConfig = B0AnatomyConfig(),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return displacement in voxels and the inferred soft tissue mask."""
    if volume.ndim != 3:
        raise ValueError(f"expected [D,H,W], got {tuple(volume.shape)}")
    tissue, interface = infer_tissue_and_interface(
        volume, tissue_threshold=cfg.tissue_threshold
    )
    effective_shift = max(0.0, float(max_shift_vox)) * _sequence_scale(
        sequence_type, cfg.structural_shift_scale
    )
    if effective_shift == 0.0:
        return torch.zeros_like(volume), tissue.to(volume.dtype)

    shape = tuple(int(v) for v in volume.shape)
    flat_weights = interface.reshape(-1).float().clamp_min(0.0)
    if float(flat_weights.sum().item()) <= 1e-8:
        flat_weights = (tissue * (1.0 - tissue)).reshape(-1).float().clamp_min(0.0)
    if float(flat_weights.sum().item()) <= 1e-8:
        flat_weights = torch.ones_like(flat_weights)

    n_min, n_max = sorted(int(v) for v in cfg.n_sources_range)
    n_sources = random.randint(max(1, n_min), max(1, n_max))
    indices = torch.multinomial(flat_weights, n_sources, replacement=True)
    zz, yy, xx = _coordinate_grids(shape, volume.device)
    field = torch.zeros(shape, device=volume.device, dtype=torch.float32)
    sigma_min, sigma_max = sorted(float(v) for v in cfg.source_sigma_range)

    h, w = shape[1], shape[2]
    for index in indices.tolist():
        z_idx = index // (h * w)
        rem = index % (h * w)
        y_idx, x_idx = rem // w, rem % w
        cz = -1.0 + 2.0 * z_idx / max(shape[0] - 1, 1)
        cy = -1.0 + 2.0 * y_idx / max(shape[1] - 1, 1)
        cx = -1.0 + 2.0 * x_idx / max(shape[2] - 1, 1)
        sigma = random.uniform(max(sigma_min, 1e-3), max(sigma_max, 1e-3))
        dz, dy, dx = zz - cz, yy - cy, xx - cx
        r2 = dz.square() + dy.square() + dx.square()
        gaussian = torch.exp(-0.5 * r2 / (sigma * sigma))
        direction = torch.randn(3, device=volume.device)
        direction = direction / direction.norm().clamp_min(1e-6)
        lobe = (direction[0] * dz + direction[1] * dy + direction[2] * dx) / sigma
        amplitude = random.uniform(0.6, 1.0) * random.choice((-1.0, 1.0))
        field = field + amplitude * gaussian * (1.0 + 0.45 * lobe)

    field = _smooth3d(field, cfg.field_smoothing_kernel)
    tissue_weight = tissue.float()
    field = field - (field * tissue_weight).sum() / tissue_weight.sum().clamp_min(1e-6)
    inside = field.abs()[tissue_weight > 0.25]
    scale = (
        torch.quantile(inside, 0.99)
        if inside.numel() >= 16
        else field.abs().amax()
    ).clamp_min(1e-6)
    field = (field / scale).clamp(-1.5, 1.5) * effective_shift
    return field.to(volume.dtype).contiguous(), tissue.to(volume.dtype).contiguous()


@torch.no_grad()
def _global_shim_residual(
    shape: tuple[int, int, int],
    amplitude: float,
    cfg: B0AnatomyConfig,
    device: torch.device,
) -> torch.Tensor:
    if amplitude <= 0.0 or cfg.global_shim_fraction <= 0.0:
        return torch.zeros(shape, device=device, dtype=torch.float32)
    div = max(2, int(cfg.shim_coarse_divisor))
    coarse = torch.randn(
        (1, 1, *(max(2, int(v) // div) for v in shape)), device=device, dtype=torch.float32
    )
    field = F.interpolate(coarse, size=tuple(int(v) for v in shape),
                          mode="trilinear", align_corners=False).reshape(shape)
    field = field - field.mean()
    peak = field.abs().amax().clamp_min(1e-6)
    return field / peak * (amplitude * float(cfg.global_shim_fraction))


def _dephasing_dropout(field: torch.Tensor, cfg: B0AnatomyConfig) -> torch.Tensor:
    """Intravoxel-dephasing magnitude multiplier in (0, 1], strong where the field gradient is steep."""
    if not cfg.dropout_enabled or cfg.dropout_strength <= 0.0:
        return torch.ones_like(field)
    g = torch.zeros_like(field)
    for axis in (0, 1, 2):
        d = torch.gradient(field, dim=axis)[0]
        g = g + d * d
    grad = g.sqrt()
    scale = grad.clamp(0.0, 3.0)
    return torch.exp(-float(cfg.dropout_strength) * scale)


def sample_b0_inhomogeneity(
    volume: torch.Tensor,
    shift_range: tuple[float, float],
    phase_encoding_dims: tuple[int, ...],
    *,
    sequence_type: str = "structural",
    cfg: B0AnatomyConfig = B0AnatomyConfig(),
) -> torch.Tensor:
    """One [D,H,W] MRI volume through a random anatomy-conditioned B0 field (shift and phase-encode axis drawn here)."""
    if not phase_encoding_dims:
        raise ValueError("phase_encoding_dims must not be empty")
    shift_min, shift_max = sorted(max(0.0, float(v)) for v in shift_range)
    sampled = random.uniform(shift_min, shift_max)
    phase_dim = int(random.choice(tuple(int(v) for v in phase_encoding_dims)))
    true_field, _ = sample_anatomy_conditioned_b0_field(
        volume, sampled, sequence_type=sequence_type, cfg=cfg
    )
    true_field = true_field + _global_shim_residual(
        tuple(int(v) for v in volume.shape),
        float(true_field.abs().amax().item()),
        cfg,
        volume.device,
    )
    observed = apply_b0_inhomogeneity_forward_model(
        volume, true_field, phase_dim=phase_dim
    ).clamp(0.0, 1.0)
    observed = (observed * _dephasing_dropout(true_field, cfg)).clamp(0.0, 1.0)
    return observed.contiguous()


@torch.no_grad()
def build_b0_inhomogeneity_observation_batch(
    dense_vol: torch.Tensor,
    shift_range: tuple[float, float],
    phase_encoding_dims: tuple[int, ...],
    *,
    sequence_types: Sequence[str] | None = None,
    cfg: B0AnatomyConfig = B0AnatomyConfig(),
) -> torch.Tensor:
    """B0 inhomogeneity on a [B,1,D,H,W] MRI batch, one sequence type per item; returns the degraded batch."""
    if dense_vol.ndim != 5 or dense_vol.shape[1] != 1:
        raise ValueError(f"expected one-channel [B,1,D,H,W], got {tuple(dense_vol.shape)}")
    sequences = list(sequence_types or ("structural",) * dense_vol.shape[0])
    if len(sequences) != dense_vol.shape[0]:
        raise ValueError(f"expected {dense_vol.shape[0]} sequence types, got {len(sequences)}")
    observed = torch.empty_like(dense_vol)
    for i, sequence in enumerate(sequences):
        observed[i, 0] = sample_b0_inhomogeneity(
            dense_vol[i, 0],
            shift_range,
            phase_encoding_dims,
            sequence_type=sequence,
            cfg=cfg,
        )
    return observed


__all__ = [
    "B0AnatomyConfig",
    "build_b0_inhomogeneity_observation_batch",
    "infer_tissue_and_interface",
    "sample_anatomy_conditioned_b0_field",
    "sample_b0_inhomogeneity",
]
