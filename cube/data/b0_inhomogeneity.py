import random
from functools import lru_cache

import torch

try:
    import torchkbnufft as tkbn
except ImportError:
    tkbn = None


def is_torchkbnufft_available() -> bool:
    return tkbn is not None


def _make_normalized_coordinate_grids(
    vol_shape: tuple[int, int, int],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    depth, height, width = (int(v) for v in vol_shape)
    z = torch.linspace(-1.0, 1.0, depth, device=device, dtype=dtype).view(depth, 1, 1)
    y = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype).view(1, height, 1)
    x = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype).view(1, 1, width)
    zz = z.expand(depth, height, width)
    yy = y.expand(depth, height, width)
    xx = x.expand(depth, height, width)
    return zz, yy, xx


def _sample_random_b0_displacement_map(
    vol_shape: tuple[int, int, int],
    max_shift_vox: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    zz, yy, xx = _make_normalized_coordinate_grids(vol_shape=vol_shape, device=device, dtype=dtype)
    radial = (xx.square() + yy.square() + zz.square()) / 3.0
    basis = [
        xx,
        yy,
        zz,
        xx * yy,
        xx * zz,
        yy * zz,
        xx.square() - yy.square(),
        zz.square() - (1.0 / 3.0),
        xx * yy * zz,
        radial,
    ]
    coeffs = torch.randn(len(basis), device=device, dtype=dtype)
    field = sum(coeff * base for coeff, base in zip(coeffs, basis))
    field = field * (0.35 + 0.65 * radial)
    field = field - field.mean()
    max_abs = field.abs().amax().clamp_min(torch.finfo(dtype).eps)
    polarity = random.choice((-1.0, 1.0))
    return (field / max_abs) * (float(max_shift_vox) * float(polarity))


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
    nufft_eps: float = 1e-6,
) -> torch.Tensor:
    del nufft_eps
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


def forward_b0_inhomogeneity_kspace_numpy(
    vol_np,
    displacement_map_vox,
    phase_dim: int,
    nufft_eps: float = 1e-6,
):
    vol = torch.as_tensor(vol_np, dtype=torch.float32)
    displacement = torch.as_tensor(displacement_map_vox, dtype=torch.float32)
    return (
        forward_b0_inhomogeneity_kspace_torch(
            vol=vol,
            displacement_map_vox=displacement,
            phase_dim=phase_dim,
            nufft_eps=nufft_eps,
        )
        .detach()
        .cpu()
        .numpy()
    )


def apply_b0_inhomogeneity_forward_model(
    vol: torch.Tensor,
    displacement_map_vox: torch.Tensor,
    phase_dim: int,
    nufft_eps: float = 1e-6,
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
        nufft_eps=nufft_eps,
    )
    observed = _ifft3_centered_torch(corrupted_kspace).abs()
    return observed.to(device=vol.device, dtype=vol.dtype).contiguous()


def _add_b0_estimation_error(
    true_displacement_vox: torch.Tensor,
    sampled_max_shift: float,
    *,
    low_freq_scale: float,
    iid_scale: float,
    patch_prob: float,
    patch_magnitude_scale: float,
) -> torch.Tensor:
    """Return an estimated displacement map = true field + realistic estimator noise.

    Real B0 maps come from dual-echo phase-difference acquisitions with finite
    SNR and possible unwrapping failures. The error has three regimes:

    - **Low-frequency bias** (smooth misregistration of the global field).
    - **i.i.d. measurement noise** (per-voxel SNR limit).
    - **Patch failure** (occasional large regional errors near susceptibility
      sources where phase unwrapping breaks).

    All scales are relative to ``sampled_max_shift`` so the noise level tracks
    the simulated field magnitude.
    """
    device = true_displacement_vox.device
    dtype = true_displacement_vox.dtype
    vol_shape = tuple(int(v) for v in true_displacement_vox.shape)
    estimated = true_displacement_vox.clone()

    if low_freq_scale > 0.0:
        low_freq_mag = float(sampled_max_shift) * float(low_freq_scale) * random.uniform(0.5, 1.0)
        if low_freq_mag > 0.0:
            low_freq_err = _sample_random_b0_displacement_map(
                vol_shape=vol_shape,
                max_shift_vox=low_freq_mag,
                device=device,
                dtype=dtype,
            )
            estimated = estimated + low_freq_err
    if iid_scale > 0.0:
        estimated = estimated + torch.randn_like(estimated) * float(sampled_max_shift) * float(iid_scale)
    if patch_prob > 0.0 and random.random() < float(patch_prob):
        patch_mag = float(sampled_max_shift) * float(patch_magnitude_scale) * random.uniform(0.5, 1.5)
        patch_center = [random.randint(0, int(s) - 1) for s in vol_shape]
        patch_half = [max(int(s) // 8, 2) for s in vol_shape]
        slicer = tuple(
            slice(max(c - h, 0), min(c + h, int(s)))
            for c, h, s in zip(patch_center, patch_half, vol_shape)
        )
        patch_sign = random.choice((-1.0, 1.0))
        estimated[slicer] = estimated[slicer] + patch_mag * patch_sign
    return estimated


def sample_b0_inhomogeneity_cache(
    vol: torch.Tensor,
    shift_range: tuple[float, float],
    phase_encoding_dims: tuple[int, ...],
    nufft_eps: float = 1e-6,
    *,
    estimation_error_enabled: bool = True,
    estimation_low_freq_scale: float = 0.15,
    estimation_iid_scale: float = 0.03,
    estimation_patch_prob: float = 0.2,
    estimation_patch_magnitude_scale: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume [D, H, W], got shape {tuple(vol.shape)}")
    if not phase_encoding_dims:
        raise ValueError("phase_encoding_dims must not be empty")

    shift_min, shift_max = (float(v) for v in shift_range)
    if shift_min > shift_max:
        shift_min, shift_max = shift_max, shift_min
    sampled_max_shift = random.uniform(max(shift_min, 0.0), max(shift_max, 0.0))
    phase_dim = int(random.choice(tuple(int(v) for v in phase_encoding_dims)))

    displacement_map_vox = _sample_random_b0_displacement_map(
        vol_shape=tuple(int(v) for v in vol.shape),
        max_shift_vox=sampled_max_shift,
        device=vol.device,
        dtype=vol.dtype,
    )
    # Forward model uses the true field — the corruption itself is physically exact.
    observed = apply_b0_inhomogeneity_forward_model(
        vol=vol,
        displacement_map_vox=displacement_map_vox,
        phase_dim=phase_dim,
        nufft_eps=nufft_eps,
    ).clamp_(0.0, 1.0)
    # Conditioning channel is the **estimated** field that a real field-map
    # scan would produce: true field + estimator errors. This makes the model
    # robust to imperfect B0 maps at deployment.
    if estimation_error_enabled and sampled_max_shift > 0.0:
        condition_field = _add_b0_estimation_error(
            displacement_map_vox,
            sampled_max_shift=sampled_max_shift,
            low_freq_scale=estimation_low_freq_scale,
            iid_scale=estimation_iid_scale,
            patch_prob=estimation_patch_prob,
            patch_magnitude_scale=estimation_patch_magnitude_scale,
        )
    else:
        condition_field = displacement_map_vox
    normalizer = max(abs(shift_min), abs(shift_max), 1e-6)
    displacement_condition = (condition_field / float(normalizer)).clamp_(-1.0, 1.0)
    return (
        observed,
        displacement_condition.contiguous(),
        torch.tensor(phase_dim, device=vol.device, dtype=torch.long),
    )


def build_b0_inhomogeneity_observation_batch(
    dense_vol: torch.Tensor,
    shift_range: tuple[float, float],
    phase_encoding_dims: tuple[int, ...],
    nufft_eps: float = 1e-6,
    *,
    estimation_error_enabled: bool = True,
    estimation_low_freq_scale: float = 0.15,
    estimation_iid_scale: float = 0.03,
    estimation_patch_prob: float = 0.2,
    estimation_patch_magnitude_scale: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    observed = torch.empty_like(dense_vol)
    displacement_condition = torch.empty_like(dense_vol)
    phase_dims = torch.empty((dense_vol.shape[0],), device=dense_vol.device, dtype=torch.long)
    for batch_idx in range(dense_vol.shape[0]):
        observed_i, displacement_i, phase_dim_i = sample_b0_inhomogeneity_cache(
            vol=dense_vol[batch_idx, 0],
            shift_range=shift_range,
            phase_encoding_dims=phase_encoding_dims,
            nufft_eps=nufft_eps,
            estimation_error_enabled=estimation_error_enabled,
            estimation_low_freq_scale=estimation_low_freq_scale,
            estimation_iid_scale=estimation_iid_scale,
            estimation_patch_prob=estimation_patch_prob,
            estimation_patch_magnitude_scale=estimation_patch_magnitude_scale,
        )
        observed[batch_idx, 0] = observed_i
        displacement_condition[batch_idx, 0] = displacement_i
        phase_dims[batch_idx] = phase_dim_i
    return observed, displacement_condition, phase_dims


__all__ = [
    "apply_b0_inhomogeneity_forward_model",
    "build_b0_inhomogeneity_observation_batch",
    "forward_b0_inhomogeneity_kspace_numpy",
    "forward_b0_inhomogeneity_kspace_torch",
    "is_torchkbnufft_available",
    "sample_b0_inhomogeneity_cache",
]
