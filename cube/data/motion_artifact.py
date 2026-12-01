import math
import random
from functools import lru_cache

import numpy as np
import torch

try:
    import torchkbnufft as tkbn
except ImportError:
    tkbn = None


def is_torchkbnufft_available() -> bool:
    return tkbn is not None


def fft3_centered(x: torch.Tensor) -> torch.Tensor:
    dims = (-3, -2, -1)
    return torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(x, dim=dims), dim=dims), dim=dims)


def ifft3_centered(x: torch.Tensor) -> torch.Tensor:
    dims = (-3, -2, -1)
    return torch.fft.fftshift(torch.fft.ifftn(torch.fft.ifftshift(x, dim=dims), dim=dims), dim=dims)


def get_center_rect_mask(shape: tuple[int, int], pct: float = 0.07, dim: int = 0) -> np.ndarray:
    if len(shape) != 2:
        raise ValueError(f"Expected 2D shape for center mask, got {shape}")
    mask = np.zeros(shape, dtype=np.int64)
    half_pct = float(pct) / 2.0
    center = [int(v / 2) for v in shape]
    mask = np.swapaxes(mask, 0, dim)
    lo = max(int(center[1] - math.ceil(shape[1] * half_pct)), 0)
    hi = min(int(math.ceil(center[1] + shape[1] * half_pct)), shape[1])
    mask[:, lo:hi] = 1
    mask = np.swapaxes(mask, 0, dim)
    return mask


def get_center_square_mask(shape: tuple[int, int], pct: float) -> np.ndarray:
    """2D mask with 1s in the center square spanning `pct` of each phase axis.

    Used as the deployable "reliable k-space" region for motion artifact
    guidance: it represents the central low-frequency region of k-space that
    is always sampled near the start of a typical motion-tolerant acquisition,
    independently of which phase-encoding lines were corrupted by motion.
    """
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


def segment_array_by_locs(shape: int, locations: list[int | None]) -> np.ndarray:
    mask_out = np.zeros(int(shape), dtype=np.int64)
    for i in range(len(locations) - 1):
        start = int(locations[i] or 0)
        end_raw = locations[i + 1]
        end = int(shape) if end_raw is None else int(end_raw)
        mask_out[start:end] = i + 1
    return mask_out


def assign_segments_to_random_indices(length: int, seg_lengths: list[int]) -> np.ndarray:
    seg_mask = np.zeros(int(length), dtype=np.int64)
    total = int(sum(seg_lengths))
    if total <= 0:
        return seg_mask
    random_indices = sorted(np.random.choice(int(length), replace=False, size=total))
    seg_new_indices = [0] + np.cumsum(seg_lengths).tolist()
    for i in range(len(seg_new_indices) - 1):
        lo = int(seg_new_indices[i])
        hi = int(seg_new_indices[i + 1])
        seg_mask[random_indices[lo:hi]] = i + 1
    return seg_mask


def assign_segments_to_random_blocks(length: int, seg_lengths: list[int]) -> np.ndarray:
    length = int(length)
    if length <= 0:
        return np.zeros(0, dtype=np.int64)
    seg_mask = np.zeros(length, dtype=np.int64)

    segments = [(idx, int(seg_len)) for idx, seg_len in enumerate(seg_lengths, start=1) if int(seg_len) > 0]
    if not segments:
        return seg_mask

    total = sum(seg_len for _, seg_len in segments)
    if total > length:
        scale = float(length) / float(total)
        scaled_segments = [(idx, max(1, int(round(seg_len * scale)))) for idx, seg_len in segments]
        while sum(seg_len for _, seg_len in scaled_segments) > length:
            largest_idx = max(range(len(scaled_segments)), key=lambda j: scaled_segments[j][1])
            idx, seg_len = scaled_segments[largest_idx]
            if seg_len <= 1:
                scaled_segments.pop(largest_idx)
                continue
            scaled_segments[largest_idx] = (idx, seg_len - 1)
        segments = [(idx, seg_len) for idx, seg_len in scaled_segments if seg_len > 0]

    order = np.random.permutation(len(segments))
    segments = [segments[int(i)] for i in order]
    total = sum(seg_len for _, seg_len in segments)
    gap_total = max(length - total, 0)
    if gap_total > 0:
        gaps = np.random.multinomial(gap_total, np.full(len(segments) + 1, 1.0 / (len(segments) + 1)))
    else:
        gaps = np.zeros(len(segments) + 1, dtype=np.int64)

    loc = int(gaps[0])
    for i, (segment_id, seg_len) in enumerate(segments):
        end = min(loc + int(seg_len), length)
        seg_mask[loc:end] = int(segment_id)
        loc = end + int(gaps[i + 1])
    return seg_mask


def create_rand_partition(length: int, n_seg: int) -> list[int | None]:
    if n_seg <= 0:
        return [0, None]
    rand_segment_locs = sorted(np.random.randint(int(length), size=int(n_seg) + 1).astype(int).tolist())
    rand_segment_locs[0] = 0
    rand_segment_locs[-1] = None
    return rand_segment_locs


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


def translation_only_motion_corrupt_torch(
    vol: torch.Tensor,
    translations: np.ndarray | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    kspace_orig = fft3_centered(vol).to(dtype=torch.complex64)
    translation_tensor = torch.as_tensor(translations, device=vol.device, dtype=torch.float32)
    translated_kspace = translate_freq_domain_torch(kspace_orig, translation_tensor)
    corrupted = ifft3_centered(translated_kspace)
    corrupted_mag = corrupted.abs().to(dtype=vol.dtype).clamp_(0.0, 1.0)
    return corrupted_mag, kspace_orig


def build_segment_translation_parameters(
    vol_shape: tuple[int, int, int],
    seg_array: np.ndarray,
    freq_dim: int,
    translation_std: float,
) -> np.ndarray:
    max_seg = int(seg_array.max())
    rand_translations = np.random.normal(scale=float(translation_std), size=(max_seg + 1, 3)).astype(np.float64)
    rand_translations[0, :] = 0.0

    translations_pe = [rand_translations[:, dim][seg_array] for dim in range(3)]
    return np.array(
        [np.broadcast_to(np.expand_dims(component, freq_dim), vol_shape) for component in translations_pe],
        dtype=np.float64,
    ).reshape(3, -1)


def build_segment_motion_parameters(
    vol_shape: tuple[int, int, int],
    seg_array: np.ndarray,
    freq_dim: int,
    translation_std: float,
    rotation_std_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    max_seg = int(seg_array.max())
    rand_translations = np.random.normal(scale=float(translation_std), size=(max_seg + 1, 3)).astype(np.float64)
    rand_rotations = np.random.normal(scale=float(rotation_std_deg), size=(max_seg + 1, 3)).astype(np.float64)
    rand_translations[0, :] = 0.0
    rand_rotations[0, :] = 0.0

    translations_pe = [rand_translations[:, dim][seg_array] for dim in range(3)]
    rotations_pe = [rand_rotations[:, dim][seg_array] for dim in range(3)]
    translations = np.array(
        [np.broadcast_to(np.expand_dims(component, freq_dim), vol_shape) for component in translations_pe],
        dtype=np.float64,
    ).reshape(3, -1)
    rotations = np.array(
        [np.broadcast_to(np.expand_dims(component, freq_dim), vol_shape) for component in rotations_pe],
        dtype=np.float64,
    ).reshape(3, -1)
    rotations *= math.pi / 180.0
    return translations, rotations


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
    """``rotations``: [3, D*H*W] (one pose per k-space sample, constant along ``freq_dim``), or
    with ``rotations_per_line`` the [3, *phase_shape] per-phase-line pose that full array was
    broadcast from -- only that slice is read either way, so the two give identical output."""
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
    nufft_eps: float,
    rotations_per_line: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    del nufft_eps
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
    corrupted_mag = corrupted.abs().to(dtype=vol.dtype).clamp_(0.0, 1.0)
    return corrupted_mag, kspace_orig


def sample_motion_segment_array(
    phase_shape: tuple[int, int],
    corruption_pct: float,
    n_seg_min: int,
    n_seg_max: int,
    preserve_center_pct: float,
    scheme: str,
) -> np.ndarray:
    pct = max(float(corruption_pct), 0.0)
    corrupt_matrix_shape = [max(int(v * math.sqrt(pct)), 1) for v in phase_shape]
    if np.prod(corrupt_matrix_shape) == 0:
        corrupt_matrix_shape = [1, 1]

    sampled_n_seg = np.random.randint(int(n_seg_min), int(n_seg_max) + 1)
    n_seg = max(1, min(int(sampled_n_seg), int(np.prod(corrupt_matrix_shape))))
    seg_locs = create_rand_partition(int(np.prod(corrupt_matrix_shape)), n_seg=n_seg)
    rand_segmentation = segment_array_by_locs(int(np.prod(corrupt_matrix_shape)), seg_locs)
    seg_lengths = [int((rand_segmentation == seg_num).sum()) for seg_num in np.unique(rand_segmentation) if seg_num > 0]

    num_phase_lines = int(np.prod(phase_shape))
    if scheme == "piecewise_transient":
        seg_vector = assign_segments_to_random_indices(num_phase_lines, seg_lengths)
    elif scheme == "piecewise_constant":
        seg_vector = assign_segments_to_random_blocks(num_phase_lines, seg_lengths)
    else:
        raise ValueError(f"Unsupported motion sampling scheme: {scheme}")

    reshape_order = np.random.choice(["F", "C"])
    seg_array = seg_vector.reshape(phase_shape, order=reshape_order)
    center_dim = 1 if reshape_order == "C" else 0
    seg_array = seg_array * (get_center_rect_mask(phase_shape, pct=preserve_center_pct, dim=center_dim) == 0)
    return seg_array.astype(np.int64, copy=False)


def build_kspace_line_mask(
    phase_mask_2d: np.ndarray,
    vol_shape: tuple[int, int, int],
    freq_dim: int,
    device: torch.device,
) -> torch.Tensor:
    phase_tensor = torch.from_numpy(np.asarray(phase_mask_2d, dtype=np.float32)).to(device=device)
    return build_kspace_line_mask_from_tensor(
        phase_tensor=phase_tensor,
        vol_shape=vol_shape,
        freq_dim=freq_dim,
    )


def build_kspace_line_mask_from_tensor(
    phase_tensor: torch.Tensor,
    vol_shape: tuple[int, int, int],
    freq_dim: int,
) -> torch.Tensor:
    phase_tensor = phase_tensor.to(dtype=torch.float32)
    expanded = phase_tensor.unsqueeze(0)
    full_shape = [int(v) for v in vol_shape]
    expanded = expanded.expand(full_shape[freq_dim], *phase_tensor.shape)
    perm = [freq_dim] + [dim for dim in range(3) if dim != freq_dim]
    inv_perm = [perm.index(i) for i in range(3)]
    return expanded.permute(*inv_perm).contiguous()


def sample_motion_artifact_cache(
    vol: torch.Tensor,
    corruption_pct_range: tuple[float, float],
    translation_std: float,
    rotation_std_deg: float,
    n_seg_min: int,
    n_seg_max: int,
    preserve_center_pct: float,
    sampling_scheme: str,
    freq_encoding_dims: tuple[int, ...],
    nufft_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume [D, H, W], got shape {tuple(vol.shape)}")
    if not freq_encoding_dims:
        raise ValueError("freq_encoding_dims must not be empty")

    vol_shape = tuple(int(v) for v in vol.shape)
    freq_dim = int(random.choice(freq_encoding_dims))
    phase_dims = tuple(dim for dim in range(3) if dim != freq_dim)
    phase_shape = tuple(vol_shape[dim] for dim in phase_dims)
    pct_min, pct_max = float(corruption_pct_range[0]), float(corruption_pct_range[1])
    if pct_min > pct_max:
        pct_min, pct_max = pct_max, pct_min
    corruption_pct = np.random.uniform(max(pct_min, 0.0) / 100.0, max(pct_max, 0.0) / 100.0)
    seg_array = sample_motion_segment_array(
        phase_shape=phase_shape,
        corruption_pct=corruption_pct,
        n_seg_min=n_seg_min,
        n_seg_max=n_seg_max,
        preserve_center_pct=preserve_center_pct,
        scheme=sampling_scheme,
    )
    if float(rotation_std_deg) > 0.0:
        translations, rotations = build_segment_motion_parameters(
            vol_shape=vol_shape,
            seg_array=seg_array,
            freq_dim=freq_dim,
            translation_std=translation_std,
            rotation_std_deg=rotation_std_deg,
        )
        observed, _ = torchkbnufft_motion_corrupt(
            vol=vol,
            translations=translations,
            rotations=rotations,
            freq_dim=freq_dim,
            phase_shape=phase_shape,
            nufft_eps=nufft_eps,
        )
    else:
        translations = build_segment_translation_parameters(
            vol_shape=vol_shape,
            seg_array=seg_array,
            freq_dim=freq_dim,
            translation_std=translation_std,
        )
        observed, _ = translation_only_motion_corrupt_torch(
            vol=vol,
            translations=translations,
        )
    reliable_phase_mask = torch.from_numpy((seg_array == 0).astype(np.float32, copy=False)).to(
        device=vol.device,
        dtype=vol.dtype,
    )
    freq_dim_tensor = torch.tensor(freq_dim, device=vol.device, dtype=torch.long)
    return observed, reliable_phase_mask, freq_dim_tensor


def apply_segmented_nufft_motion(
    vol: torch.Tensor,
    corruption_pct_range: tuple[float, float],
    translation_std: float,
    rotation_std_deg: float,
    n_seg_min: int,
    n_seg_max: int,
    preserve_center_pct: float,
    sampling_scheme: str,
    freq_encoding_dims: tuple[int, ...],
    nufft_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Simulate motion-corrupted observation and emit a deployable guidance pair.

    The returned ``spectrum_guidance_mask`` marks the **central k-space cube**
    only — the part that is deterministically sampled regardless of which
    phase lines were affected by motion. The returned ``guidance_spectrum`` is
    the FFT of the **corrupted observation** (not the clean target), so the
    same definition applies to real clinical data where the clean reference
    does not exist. This avoids the prior train/infer mismatch and ground-
    truth leakage that the old reliable-line mask + clean-kspace guidance had.
    """
    observed, _reliable_phase_mask, freq_dim_tensor = sample_motion_artifact_cache(
        vol=vol,
        corruption_pct_range=corruption_pct_range,
        translation_std=translation_std,
        rotation_std_deg=rotation_std_deg,
        n_seg_min=n_seg_min,
        n_seg_max=n_seg_max,
        preserve_center_pct=preserve_center_pct,
        sampling_scheme=sampling_scheme,
        freq_encoding_dims=freq_encoding_dims,
        nufft_eps=nufft_eps,
    )
    vol_shape = tuple(int(v) for v in vol.shape)
    freq_dim = int(freq_dim_tensor.item())
    phase_dims_axes = tuple(dim for dim in range(3) if dim != freq_dim)
    phase_shape = (vol_shape[phase_dims_axes[0]], vol_shape[phase_dims_axes[1]])
    center_phase_mask = torch.from_numpy(
        get_center_square_mask(phase_shape, pct=float(preserve_center_pct))
    ).to(device=vol.device, dtype=vol.dtype)
    reliable_mask = build_kspace_line_mask_from_tensor(
        phase_tensor=center_phase_mask,
        vol_shape=vol_shape,
        freq_dim=freq_dim,
    ).to(device=vol.device, dtype=vol.dtype)
    guidance_spectrum = fft3_centered(observed).to(dtype=torch.complex64)
    return observed, reliable_mask, guidance_spectrum


def build_motion_artifact_observation_batch(
    dense_vol: torch.Tensor,
    corruption_pct_range: tuple[float, float],
    translation_std: float,
    rotation_std_deg: float,
    n_seg_min: int,
    n_seg_max: int,
    preserve_center_pct: float,
    sampling_scheme: str,
    freq_encoding_dims: tuple[int, ...],
    nufft_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    observed = torch.empty_like(dense_vol)
    spectrum_guidance_mask = torch.zeros_like(dense_vol)
    guidance_spectrum = torch.zeros(dense_vol.shape, device=dense_vol.device, dtype=torch.complex64)
    for batch_idx in range(dense_vol.shape[0]):
        observed_i, reliable_mask_i, guidance_kspace_i = apply_segmented_nufft_motion(
            dense_vol[batch_idx, 0],
            corruption_pct_range=corruption_pct_range,
            translation_std=translation_std,
            rotation_std_deg=rotation_std_deg,
            n_seg_min=n_seg_min,
            n_seg_max=n_seg_max,
            preserve_center_pct=preserve_center_pct,
            sampling_scheme=sampling_scheme,
            freq_encoding_dims=freq_encoding_dims,
            nufft_eps=nufft_eps,
        )
        observed[batch_idx, 0] = observed_i
        spectrum_guidance_mask[batch_idx, 0] = reliable_mask_i
        guidance_spectrum[batch_idx, 0] = guidance_kspace_i
    return observed, spectrum_guidance_mask, guidance_spectrum


def motion_lowfreq_conditioning(
    spectrum_guidance_mask: torch.Tensor,
    guidance_spectrum: torch.Tensor,
) -> torch.Tensor:
    """Center-k-space (low-frequency) reconstruction used as a motion conditioning channel.

    Reconstructs an image from only the reliable central k-space of the
    corrupted observation (``guidance_spectrum`` == FFT of observed,
    ``spectrum_guidance_mask`` == central cube). The result is a blurry but
    motion-robust volume that tells the model which low-frequency structure to
    trust. It is fully deployable on real motion-corrupted scans (computed from
    the observation alone) and is used in place of the hard x_t k-space
    projection during training/validation.
    """
    masked_kspace = spectrum_guidance_mask.to(dtype=guidance_spectrum.dtype) * guidance_spectrum
    recon = ifft3_centered(masked_kspace).abs().clamp_(0.0, 1.0)
    return recon.to(dtype=spectrum_guidance_mask.dtype)


def project_reliable_spectrum(
    x: torch.Tensor,
    guidance_spectrum: torch.Tensor,
    spectrum_guidance_mask: torch.Tensor,
) -> torch.Tensor:
    """Fourier-domain data-consistency: overwrite x's spectrum with the reliably-measured
    coefficients where the mask is set (via a centered 3D FFT round-trip).

    This is the **MRI k-space** data-consistency path — MRI's native measurement domain is
    k-space, so ``guidance_spectrum`` holds the acquired k-space and enforcing it is physically
    correct (used by MRI slice/motion). For **CT** tasks (metal / low_dose / ct_motion) the
    caller leaves ``spectrum_guidance_mask`` all-zero so this is a **no-op**: CT's native domain
    is the sinogram (no reliable frequency subset in a reconstructed volume), so CT relies on
    image-domain conditioning instead. Kept modality-neutral in name; the round-trip is genuine
    Fourier/k-space when a mask is present.
    """
    if not bool((spectrum_guidance_mask > 0).any().item()):
        return x
    x_kspace = fft3_centered(x)
    weight = spectrum_guidance_mask.to(dtype=x_kspace.real.dtype)
    mixed_kspace = guidance_spectrum.to(dtype=x_kspace.dtype) * weight + x_kspace * (1.0 - weight)
    return ifft3_centered(mixed_kspace).abs().to(dtype=x.dtype).clamp_(0.0, 1.0)
