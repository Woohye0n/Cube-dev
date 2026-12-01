"""Shared k-space primitives: centred 3-D FFTs, central k-space masks and the torchkbnufft rigid-motion engine."""
import math
from functools import lru_cache

import numpy as np
import torch

try:
    import torchkbnufft as tkbn
except ImportError:
    tkbn = None


def fft3_centered(x: torch.Tensor) -> torch.Tensor:
    dims = (-3, -2, -1)
    return torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(x, dim=dims), dim=dims), dim=dims)


def ifft3_centered(x: torch.Tensor) -> torch.Tensor:
    dims = (-3, -2, -1)
    return torch.fft.fftshift(torch.fft.ifftn(torch.fft.ifftshift(x, dim=dims), dim=dims), dim=dims)


def get_center_square_mask(shape: tuple[int, int], pct: float) -> np.ndarray:
    """2D mask with 1s in the center square spanning `pct` of each phase axis."""
    if len(shape) != 2:
        raise ValueError(f"Expected 2D shape for center square mask, got {shape}")
    h, w = int(shape[0]), int(shape[1])
    half_pct = float(pct) / 2.0
    mask = np.zeros((h, w), dtype=np.float32)
    cy, cx = h // 2, w // 2
    yh = max(int(math.ceil(h * half_pct)), 1)
    xh = max(int(math.ceil(w * half_pct)), 1)
    mask[max(cy - yh, 0):min(cy + yh, h), max(cx - xh, 0):min(cx + xh, w)] = 1.0
    return mask


def translate_freq_domain_torch(freq_domain: torch.Tensor, translations: torch.Tensor) -> torch.Tensor:
    lin_spaces = [
        torch.linspace(-0.5, 0.5, int(size), device=freq_domain.device, dtype=torch.float32)
        for size in freq_domain.shape
    ]
    meshgrids = torch.meshgrid(*lin_spaces, indexing="ij")
    grid_coords = torch.stack([grid.reshape(-1) for grid in meshgrids], dim=0)
    translations = translations.to(device=freq_domain.device, dtype=torch.float32)
    phase_shift = (grid_coords * translations).sum(dim=0)
    exp_phase_shift = torch.exp((-2j * math.pi * phase_shift).to(dtype=torch.complex64))
    translated = freq_domain.reshape(-1).to(dtype=torch.complex64) * exp_phase_shift
    return translated.reshape(freq_domain.shape)


def _create_rotation_matrix_3d_torch(angles: torch.Tensor) -> torch.Tensor:
    ax, ay, az = angles.unbind(dim=-1)
    zero = torch.zeros_like(ax)
    one = torch.ones_like(ax)

    cos_x, sin_x = torch.cos(ax), torch.sin(ax)
    cos_y, sin_y = torch.cos(ay), torch.sin(ay)
    cos_z, sin_z = torch.cos(az), torch.sin(az)

    mat_x = torch.stack(
        [
            torch.stack([one, zero, zero], dim=-1),
            torch.stack([zero, cos_x, sin_x], dim=-1),
            torch.stack([zero, -sin_x, cos_x], dim=-1),
        ],
        dim=-2,
    )
    mat_y = torch.stack(
        [
            torch.stack([cos_y, zero, -sin_y], dim=-1),
            torch.stack([zero, one, zero], dim=-1),
            torch.stack([sin_y, zero, cos_y], dim=-1),
        ],
        dim=-2,
    )
    mat_z = torch.stack(
        [
            torch.stack([cos_z, sin_z, zero], dim=-1),
            torch.stack([-sin_z, cos_z, zero], dim=-1),
            torch.stack([zero, zero, one], dim=-1),
        ],
        dim=-2,
    )
    return torch.matmul(torch.matmul(mat_x, mat_y), mat_z)


def rotate_frequency_coordinates_torch(
    vol_shape: tuple[int, int, int],
    rotations: np.ndarray | torch.Tensor,
    freq_dim: int,
    phase_shape: tuple[int, int],
    device: torch.device,
    rotations_per_line: bool = False,
) -> torch.Tensor:
    """Rotated k-space coordinates; ``rotations`` is [3, D*H*W], or [3, *phase_shape] with ``rotations_per_line``."""
    center = [math.ceil((dim - 1) / 2) for dim in vol_shape]
    dtype = torch.float32
    grids = torch.meshgrid(
        *[
            torch.arange(int(size), device=device, dtype=dtype) - float(axis_center)
            for size, axis_center in zip(vol_shape, center)
        ],
        indexing="ij",
    )
    grid_coordinates = torch.stack([grid.permute(2, 1, 0).reshape(-1) for grid in grids], dim=0)

    if rotations_per_line:
        per_line_rotations = torch.as_tensor(rotations, device=device, dtype=dtype).reshape(3, -1).T
    else:
        rotations_reshaped = torch.as_tensor(rotations, device=device, dtype=dtype).reshape((3,) + vol_shape)
        selector = [slice(None)] * (len(vol_shape) + 1)
        selector[freq_dim + 1] = 0
        per_line_rotations = rotations_reshaped[tuple(selector)].reshape(3, -1).T

    rotation_matrices = _create_rotation_matrix_3d_torch(per_line_rotations)
    rotation_matrices = rotation_matrices.reshape(phase_shape + (3, 3)).unsqueeze(freq_dim)
    full_shape = tuple(int(v) for v in vol_shape)
    num_samples = int(math.prod(full_shape))
    rotated_rows = []
    for out_dim in range(3):
        row = torch.zeros(num_samples, device=device, dtype=dtype)
        for in_dim in range(3):
            coeff = rotation_matrices[..., out_dim, in_dim].expand(full_shape).reshape(-1)
            row = row + coeff * grid_coordinates[in_dim]
        rotated_rows.append(row)
    new_grid_coords = torch.stack(rotated_rows, dim=0)

    max_vals = grid_coordinates[:, 0].abs().clamp_min(1.0)
    return ((new_grid_coords / max_vals[:, None]) * math.pi).contiguous()


@lru_cache(maxsize=16)
def _get_torchkbnufft_adjoint(
    vol_shape: tuple[int, int, int],
    device_type: str,
    device_index: int,
):
    if tkbn is None:
        raise ImportError("torchkbnufft is required for NUFFT-based motion simulation but is not installed.")
    device = torch.device(device_type) if int(device_index) < 0 else torch.device(device_type, int(device_index))
    return tkbn.KbNufftAdjoint(im_size=tuple(int(v) for v in vol_shape), dtype=torch.float32, device=device)


def _get_device_cache_key(device: torch.device) -> tuple[str, int]:
    return device.type, -1 if device.index is None else int(device.index)


def _flatten_fortran_3d(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 3:
        raise ValueError(f"Expected 3D tensor, got shape {tuple(x.shape)}")
    return x.permute(2, 1, 0).reshape(-1)


def torchkbnufft_motion_corrupt(
    vol: torch.Tensor,
    translations: np.ndarray,
    rotations: np.ndarray,
    freq_dim: int,
    phase_shape: tuple[int, int],
    rotations_per_line: bool = False,
) -> torch.Tensor:
    if tkbn is None:
        raise ImportError("torchkbnufft is required for NUFFT-based motion simulation but is not installed.")
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume [D, H, W], got shape {tuple(vol.shape)}")

    vol_shape = tuple(int(v) for v in vol.shape)
    kspace_orig = fft3_centered(vol).to(dtype=torch.complex64)
    translation_tensor = torch.as_tensor(translations, device=vol.device, dtype=torch.float32)
    translated_kspace = translate_freq_domain_torch(kspace_orig, translation_tensor)
    omega = rotate_frequency_coordinates_torch(
        vol_shape=vol_shape,
        rotations=rotations,
        freq_dim=freq_dim,
        phase_shape=phase_shape,
        device=vol.device,
        rotations_per_line=rotations_per_line,
    )
    source = _flatten_fortran_3d(translated_kspace).reshape(1, 1, -1).contiguous()
    device_type, device_index = _get_device_cache_key(vol.device)
    adjoint = _get_torchkbnufft_adjoint(vol_shape, device_type, device_index)
    corrupted = adjoint(source, omega, norm=None)[0, 0] / float(math.prod(vol_shape))
    return corrupted.abs().to(dtype=vol.dtype).clamp_(0.0, 1.0)
