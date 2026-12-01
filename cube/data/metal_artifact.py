"""
Metal Artifact 합성 모듈

Run.py의 Gecatsim 시뮬레이션을 motion_artifact.py 패턴으로 단순화한 구현
주요 효과:
  1. Beam hardening: Metal에서의 X-ray 흡수 증가
  2. Streak artifact: Kspace 저주파 영역 왜곡

This module also synthesizes diverse implant geometries (sphere / rod /
disk / screw / irregular blob) and produces a soft, boundary-ambiguous
conditioning mask so that the model trains on inputs whose conditioning
matches what a real intra-image metal segmenter would produce on a
beam-hardened CT scan.
"""
from typing import Optional, Sequence, Tuple

import math
import random

import numpy as np
import torch
import torch.nn.functional as F


_DEFAULT_GEOMETRY_TYPES: Tuple[str, ...] = ("sphere", "rod", "disk", "screw", "blob")
_DEFAULT_GEOMETRY_WEIGHTS: Tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0)


def generate_metal_mask(
    shape: Tuple[int, int, int],
    position: Optional[Tuple[float, float, float]] = None,
    radius: float = 5.0,
    jitter: float = 0.0,
) -> torch.Tensor:
    """
    Metal 객체의 binary mask 생성
    
    Args:
        shape: (D, H, W)
        position: (d, h, w) center 좌표, None이면 center
        radius: Metal 반지름 (pixels)
        jitter: 위치 무작위 변동 (pixels)
    
    Returns:
        metal_mask: [1, D, H, W] binary mask
    """
    D, H, W = shape
    mask = np.zeros((D, H, W), dtype=np.float32)
    
    # Metal 중심 결정
    if position is None:
        d_center, h_center, w_center = D // 2, H // 2, W // 2
    else:
        d_center = int(position[0])
        h_center = int(position[1])
        w_center = int(position[2])
    
    # Jitter 추가
    if jitter > 0:
        d_center += np.random.randint(-int(jitter), int(jitter) + 1)
        h_center += np.random.randint(-int(jitter), int(jitter) + 1)
        w_center += np.random.randint(-int(jitter), int(jitter) + 1)
    
    # Sphere 생성 (3D metal object)
    d_idx, h_idx, w_idx = np.ogrid[:D, :H, :W]
    dist = np.sqrt(
        (d_idx - d_center) ** 2
        + (h_idx - h_center) ** 2
        + (w_idx - w_center) ** 2
    )
    mask[dist <= radius] = 1.0
    
    return torch.from_numpy(mask[np.newaxis, :, :, :]).float()


def _random_unit_vector_3d() -> Tuple[float, float, float]:
    v = np.random.randn(3)
    norm = float(np.linalg.norm(v))
    if norm < 1e-6:
        return (1.0, 0.0, 0.0)
    v = v / norm
    return (float(v[0]), float(v[1]), float(v[2]))


def _resolve_center(
    shape: Tuple[int, int, int],
    position: Optional[Tuple[float, float, float]],
    jitter: float,
) -> Tuple[int, int, int]:
    D, H, W = shape
    if position is None:
        dc, hc, wc = D // 2, H // 2, W // 2
    else:
        dc, hc, wc = int(position[0]), int(position[1]), int(position[2])
    if jitter > 0:
        j = int(jitter)
        dc += int(np.random.randint(-j, j + 1))
        hc += int(np.random.randint(-j, j + 1))
        wc += int(np.random.randint(-j, j + 1))
    return dc, hc, wc


def _coord_offsets_torch(
    shape: Tuple[int, int, int],
    center: Tuple[int, int, int],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Broadcastable centered coordinate offsets (float32) on `device`.

    Computed in float32 regardless of the target mask dtype: bf16 cannot
    represent coordinate magnitudes / squared distances at 256^3 precisely,
    which would corrupt the geometry. The boolean mask is cast to the target
    dtype only at the end.
    """
    D, H, W = shape
    dc, hc, wc = center
    od = (torch.arange(D, device=device, dtype=torch.float32) - float(dc)).view(D, 1, 1)
    oh = (torch.arange(H, device=device, dtype=torch.float32) - float(hc)).view(1, H, 1)
    ow = (torch.arange(W, device=device, dtype=torch.float32) - float(wc)).view(1, 1, W)
    return od, oh, ow


def _generate_rod_mask_torch(
    shape: Tuple[int, int, int],
    length: float,
    radius: float,
    axis: Optional[Sequence[float]],
    position: Optional[Tuple[float, float, float]],
    jitter: float,
    device: torch.device,
) -> torch.Tensor:
    """Finite cylinder: voxels within `radius` of an axis segment of length `length`."""
    center = _resolve_center(shape, position, jitter)
    ax = axis if axis is not None else _random_unit_vector_3d()
    a0, a1, a2 = (float(c) for c in ax)
    n = max((a0 * a0 + a1 * a1 + a2 * a2) ** 0.5, 1e-6)
    a0, a1, a2 = a0 / n, a1 / n, a2 / n
    half = float(length) / 2.0

    od, oh, ow = _coord_offsets_torch(shape, center, device)
    t = od * a0 + oh * a1 + ow * a2
    dist_sq = od * od + oh * oh + ow * ow
    perp_sq = (dist_sq - t * t).clamp_min(0.0)
    inside = (perp_sq <= float(radius) ** 2) & (t.abs() <= half)
    return inside


def _generate_disk_mask_torch(
    shape: Tuple[int, int, int],
    radius: float,
    thickness: float,
    normal: Optional[Sequence[float]],
    position: Optional[Tuple[float, float, float]],
    jitter: float,
    device: torch.device,
) -> torch.Tensor:
    """Flat disk: along-normal distance <= thickness/2 and in-plane radius <= radius."""
    center = _resolve_center(shape, position, jitter)
    nm = normal if normal is not None else _random_unit_vector_3d()
    n0, n1, n2 = (float(c) for c in nm)
    nn = max((n0 * n0 + n1 * n1 + n2 * n2) ** 0.5, 1e-6)
    n0, n1, n2 = n0 / nn, n1 / nn, n2 / nn
    half_thickness = float(thickness) / 2.0

    od, oh, ow = _coord_offsets_torch(shape, center, device)
    along = od * n0 + oh * n1 + ow * n2
    dist_sq = od * od + oh * oh + ow * ow
    radial_sq = (dist_sq - along * along).clamp_min(0.0)
    inside = (radial_sq <= float(radius) ** 2) & (along.abs() <= half_thickness)
    return inside


def _generate_screw_mask_torch(
    shape: Tuple[int, int, int],
    shaft_radius: float,
    length: float,
    thread_pitch: float,
    head_radius_scale: float,
    head_height: float,
    axis: Optional[Sequence[float]],
    position: Optional[Tuple[float, float, float]],
    jitter: float,
    device: torch.device,
) -> torch.Tensor:
    """Screw approximated as a shaft cylinder + threaded ridges + flat head disk."""
    center = _resolve_center(shape, position, jitter)
    ax = axis if axis is not None else _random_unit_vector_3d()
    a0, a1, a2 = (float(c) for c in ax)
    n = max((a0 * a0 + a1 * a1 + a2 * a2) ** 0.5, 1e-6)
    a0, a1, a2 = a0 / n, a1 / n, a2 / n
    half = float(length) / 2.0

    od, oh, ow = _coord_offsets_torch(shape, center, device)
    t = od * a0 + oh * a1 + ow * a2
    perp = (od * od + oh * oh + ow * ow - t * t).clamp_min(0.0).sqrt()
    shaft = (perp <= float(shaft_radius)) & (t.abs() <= half)
    if thread_pitch > 0:
        thread_amp = max(float(shaft_radius) * 0.25, 0.5)
        thread_r = float(shaft_radius) + thread_amp * torch.cos(2.0 * math.pi * t / float(thread_pitch))
        threads = (perp <= thread_r) & (t.abs() <= half)
    else:
        threads = shaft
    head_r = float(shaft_radius) * float(head_radius_scale)
    head = (perp <= head_r) & (t >= half) & (t <= half + float(head_height))
    return shaft | threads | head


def _generate_blob_mask_torch(
    shape: Tuple[int, int, int],
    radius: float,
    irregularity: float,
    position: Optional[Tuple[float, float, float]],
    jitter: float,
    device: torch.device,
) -> torch.Tensor:
    """Irregular blob: sphere whose effective radius is perturbed by smooth random noise."""
    D, H, W = shape
    center = _resolve_center(shape, position, jitter)
    od, oh, ow = _coord_offsets_torch(shape, center, device)
    dist = (od * od + oh * oh + ow * ow).sqrt()
    coarse_shape = (max(D // 16, 3), max(H // 16, 3), max(W // 16, 3))
    coarse = torch.randn((1, 1, *coarse_shape), device=device, dtype=torch.float32)
    noise = F.interpolate(coarse, size=(D, H, W), mode="trilinear", align_corners=True)[0, 0]
    noise = noise / noise.abs().amax().clamp_min(1e-6)
    effective_radius = float(radius) * (1.0 + float(irregularity) * noise)
    return dist <= effective_radius


def _generate_sphere_mask_torch(
    shape: Tuple[int, int, int],
    radius: float,
    position: Optional[Tuple[float, float, float]],
    jitter: float,
    device: torch.device,
) -> torch.Tensor:
    center = _resolve_center(shape, position, jitter)
    od, oh, ow = _coord_offsets_torch(shape, center, device)
    dist_sq = od * od + oh * oh + ow * ow
    return dist_sq <= float(radius) ** 2


def generate_metal_mask_v2(
    shape: Tuple[int, int, int],
    position: Optional[Tuple[float, float, float]] = None,
    radius: float = 5.0,
    jitter: float = 0.0,
    geometry: Optional[str] = None,
    geometry_types: Sequence[str] = _DEFAULT_GEOMETRY_TYPES,
    geometry_weights: Sequence[float] = _DEFAULT_GEOMETRY_WEIGHTS,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, str]:
    """Generate a diverse implant binary mask directly on `device` (GPU-native).

    Returns a hard 0/1 mask of shape [1, D, H, W] plus the chosen geometry tag.
    Geometry is built with torch ops on `device` (no CPU/numpy round-trip),
    which removes the CPU bottleneck that dominated data preparation. The hard
    mask feeds the corruption forward model; a separately blurred copy is used
    for the model's conditioning.
    """
    if device is None:
        device = torch.device("cpu")
    if geometry is None:
        if not geometry_types:
            geometry_types = _DEFAULT_GEOMETRY_TYPES
        weights = list(geometry_weights) if geometry_weights else [1.0] * len(geometry_types)
        if len(weights) != len(geometry_types):
            weights = [1.0] * len(geometry_types)
        geometry = random.choices(list(geometry_types), weights=weights, k=1)[0]
    geometry = str(geometry).lower()

    if geometry == "sphere":
        mask = _generate_sphere_mask_torch(shape, radius, position, jitter, device)
    elif geometry == "rod":
        length = float(radius) * float(random.uniform(4.0, 10.0))
        mask = _generate_rod_mask_torch(
            shape, length=length, radius=float(radius) * 0.6,
            axis=None, position=position, jitter=jitter, device=device,
        )
    elif geometry == "disk":
        thickness = float(radius) * float(random.uniform(0.2, 0.6))
        mask = _generate_disk_mask_torch(
            shape, radius=float(radius), thickness=thickness,
            normal=None, position=position, jitter=jitter, device=device,
        )
    elif geometry == "screw":
        shaft_radius = max(float(radius) * 0.4, 1.0)
        length = float(radius) * float(random.uniform(4.0, 8.0))
        thread_pitch = float(random.uniform(2.0, 5.0))
        head_radius_scale = float(random.uniform(1.4, 2.2))
        head_height = max(float(radius) * 0.4, 1.0)
        mask = _generate_screw_mask_torch(
            shape,
            shaft_radius=shaft_radius,
            length=length,
            thread_pitch=thread_pitch,
            head_radius_scale=head_radius_scale,
            head_height=head_height,
            axis=None,
            position=position,
            jitter=jitter,
            device=device,
        )
    elif geometry == "blob":
        irregularity = float(random.uniform(0.15, 0.45))
        mask = _generate_blob_mask_torch(
            shape, radius=float(radius), irregularity=irregularity,
            position=position, jitter=jitter, device=device,
        )
    else:
        raise ValueError(f"Unsupported metal geometry: {geometry!r}")

    return mask.to(dtype).unsqueeze(0), geometry


def apply_metal_boundary_ambiguity(
    metal_mask: torch.Tensor,
    blur_sigma: float,
    threshold_drift: float,
) -> torch.Tensor:
    """Produce a soft conditioning mask that emulates real intra-image metal
    segmentation: a Gaussian-blurred boundary plus a small random threshold
    drift that introduces under/over-segmentation.

    Input/output shape: [..., D, H, W] (last three dims are spatial).
    """
    sigma = max(float(blur_sigma), 1e-3)
    kernel = int(2 * math.ceil(3.0 * sigma) + 1)
    pad = kernel // 2
    # Build a separable Gaussian kernel
    grid = torch.arange(kernel, dtype=torch.float32, device=metal_mask.device) - float(pad)
    weights = torch.exp(-(grid ** 2) / (2.0 * sigma * sigma))
    weights = weights / weights.sum()

    orig_shape = metal_mask.shape
    x = metal_mask.float()
    if x.ndim == 3:
        x = x.unsqueeze(0).unsqueeze(0)
    elif x.ndim == 4:
        x = x.unsqueeze(1)
    elif x.ndim != 5:
        raise ValueError(f"Unsupported metal_mask ndim: {x.ndim}")

    # Apply 1D Gaussian along each spatial axis via separable convolutions.
    # F.pad takes (W_left, W_right, H_left, H_right, D_left, D_right) for 3D inputs.
    for axis in (2, 3, 4):
        kernel_shape = [1, 1, 1, 1, 1]
        kernel_shape[axis] = kernel
        k = weights.view(*kernel_shape)
        pad_dims = [0] * 6
        if axis == 4:
            pad_dims[0] = pad; pad_dims[1] = pad
        elif axis == 3:
            pad_dims[2] = pad; pad_dims[3] = pad
        else:
            pad_dims[4] = pad; pad_dims[5] = pad
        x_padded = F.pad(x, pad_dims, mode="replicate")
        x = F.conv3d(x_padded, k)

    soft = x.clamp(0.0, 1.0)
    if threshold_drift > 0.0:
        drift = float(np.random.uniform(-threshold_drift, threshold_drift))
        soft = (soft + drift).clamp(0.0, 1.0)
    return soft.view(orig_shape).to(dtype=metal_mask.dtype)


def apply_metal_beam_hardening(
    observed: torch.Tensor,
    metal_mask: torch.Tensor,
    intensity_range: Tuple[float, float] = (0.5, 1.0),
) -> torch.Tensor:
    """
    Beam hardening 효과: Metal에서의 X-ray 흡수 증가
    
    Run.py에서: metal이 높은 감쇠를 갖기 때문에 Metal 통과 X-ray 감소
    
    Args:
        observed: [B, 1, D, H, W]
        metal_mask: [B, 1, D, H, W]
        intensity_range: 감쇠 강도 범위
    
    Returns:
        observed_hardened: Beam hardening 적용된 이미지
    """
    intensity = np.random.uniform(*intensity_range)
    
    # Metal 영역에서 signal 감쇠
    # I_hardened = I * exp(-mu * rho * t) ≈ I * (1 - k*mu*rho*t)
    # 여기서는 단순화: I_metal = I * (1 - intensity)
    hardened = observed.clone()
    hardened = hardened * (1 - metal_mask * intensity)
    
    return hardened


def apply_metal_streak_artifact(
    observed: torch.Tensor,
    metal_mask: torch.Tensor,
    intensity: float = 0.3,
    freq_encoding_dim: int = 1,
) -> torch.Tensor:
    """
    Streak artifact: Metal 주변에 방사형 선 모양 오류
    
    Run.py에서: sinogram의 불연속성이 kspace에서 streak으로 나타남
    
    Args:
        observed: [B, 1, D, H, W]
        metal_mask: [B, 1, D, H, W]
        intensity: Streak 강도 (0.0-1.0)
        freq_encoding_dim: 주 방향 (0, 1, 2 → D, H, W)
    
    Returns:
        corrupted: Streak artifact 추가된 이미지
    """
    batch_size = observed.shape[0]
    corrupted = observed.clone()
    
    for b in range(batch_size):
        # 1. Kspace로 변환
        vol = observed[b, 0]
        kspace = torch.fft.fftshift(
            torch.fft.fftn(torch.fft.ifftshift(vol)),
            dim=(0, 1, 2)
        )
        
        # 2. Kspace 중심에 streak 주입 (저주파 영역)
        center = tuple(s // 2 for s in vol.shape)
        
        # Streak을 주파수 인코딩 방향으로 확장
        if freq_encoding_dim == 0:
            kspace[:, center[1], center[2]] *= (1 + intensity)
        elif freq_encoding_dim == 1:
            kspace[center[0], :, center[2]] *= (1 + intensity)
        else:  # freq_encoding_dim == 2
            kspace[center[0], center[1], :] *= (1 + intensity)
        
        # 3. Spatial domain으로 역변환
        corrupted_vol = torch.fft.fftshift(
            torch.fft.ifftn(torch.fft.ifftshift(kspace)),
            dim=(0, 1, 2)
        ).abs().clamp(0, 1)
        
        corrupted[b, 0] = corrupted_vol.real.to(observed.dtype)
    
    return corrupted


def sample_metal_artifact_cache(
    vol: torch.Tensor,
    metal_diameter_range: Tuple[float, float] = (5.0, 20.0),
    metal_intensity_range: Tuple[float, float] = (0.5, 1.0),
    position_jitter: float = 10.0,
    *,
    geometry_types: Sequence[str] = _DEFAULT_GEOMETRY_TYPES,
    geometry_weights: Sequence[float] = _DEFAULT_GEOMETRY_WEIGHTS,
    boundary_blur_sigma_range: Tuple[float, float] = (0.5, 2.0),
    boundary_threshold_drift: float = 0.15,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sample-level metal artifact 캐시 생성 (semi-cache용)

    Args:
        vol: [D, H, W]
        metal_diameter_range: Metal 직경 범위 (pixels)
        metal_intensity_range: Artifact 강도 범위
        position_jitter: Metal 위치 변동 (pixels)
        geometry_types/weights: implant shape catalog and sampling weights.
        boundary_blur_sigma_range: Gaussian sigma sampled for soft conditioning mask.
        boundary_threshold_drift: max absolute drift added to the soft mask
            (emulates under/over-segmentation by a real metal segmenter).

    Returns:
        observed: Corrupted observation [D, H, W] (uses the hard mask).
        condition_mask: Soft, boundary-blurred mask used as model conditioning [D, H, W].
        true_mask: The hard 0/1 implant mask used for the forward corruption [D, H, W].
    """
    diameter = float(np.random.uniform(*metal_diameter_range))
    radius = diameter / 2.0

    intensity = float(np.random.uniform(*metal_intensity_range))

    hard_mask, _geometry = generate_metal_mask_v2(
        tuple(int(s) for s in vol.shape[-3:]),
        position=None,
        radius=radius,
        jitter=position_jitter,
        geometry_types=geometry_types,
        geometry_weights=geometry_weights,
        device=vol.device,
        dtype=vol.dtype,
    )

    hard_mask_expanded = hard_mask
    observed = vol.unsqueeze(0).unsqueeze(0) if vol.ndim == 3 else vol.unsqueeze(0)

    observed = apply_metal_beam_hardening(observed, hard_mask_expanded, (intensity, intensity))
    freq_dim = int(np.random.randint(0, 3))
    observed = apply_metal_streak_artifact(observed, hard_mask_expanded, intensity, freq_dim)

    blur_lo, blur_hi = float(boundary_blur_sigma_range[0]), float(boundary_blur_sigma_range[1])
    if blur_lo > blur_hi:
        blur_lo, blur_hi = blur_hi, blur_lo
    blur_sigma = float(np.random.uniform(max(blur_lo, 0.0), max(blur_hi, 0.0)))
    soft_mask = apply_metal_boundary_ambiguity(
        hard_mask_expanded,
        blur_sigma=blur_sigma,
        threshold_drift=float(boundary_threshold_drift),
    )

    return observed[0, 0], soft_mask[0], hard_mask_expanded[0]


def build_metal_artifact_observation_batch(
    dense_vol: torch.Tensor,
    metal_diameter_range: Tuple[float, float] = (5.0, 20.0),
    metal_intensity_range: Tuple[float, float] = (0.5, 1.0),
    position_jitter: float = 10.0,
    *,
    geometry_types: Sequence[str] = _DEFAULT_GEOMETRY_TYPES,
    geometry_weights: Sequence[float] = _DEFAULT_GEOMETRY_WEIGHTS,
    boundary_blur_sigma_range: Tuple[float, float] = (0.5, 2.0),
    boundary_threshold_drift: float = 0.15,
    # v4: honoured by the v2 path only. Accepted (and ignored) here so a caller does not have to
    # know which builder the v2 monkeypatch installed.
    implant_types=None,
    implant_size_scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Batch-level metal artifact 생성

    Returns:
        observed: [B, 1, D, H, W] corrupted volume
        condition_mask: [B, 1, D, H, W] soft conditioning mask (boundary-ambiguous)
        true_mask: [B, 1, D, H, W] hard implant mask used for corruption (debug/oracle)
    """
    if dense_vol.ndim == 4:
        dense_vol = dense_vol.unsqueeze(1)

    batch_size = dense_vol.shape[0]

    observed = torch.zeros_like(dense_vol)
    condition_mask = torch.zeros_like(dense_vol)
    true_mask = torch.zeros_like(dense_vol)

    for b in range(batch_size):
        obs_b, cond_b, true_b = sample_metal_artifact_cache(
            dense_vol[b, 0],
            metal_diameter_range=metal_diameter_range,
            metal_intensity_range=metal_intensity_range,
            position_jitter=position_jitter,
            geometry_types=geometry_types,
            geometry_weights=geometry_weights,
            boundary_blur_sigma_range=boundary_blur_sigma_range,
            boundary_threshold_drift=boundary_threshold_drift,
        )
        observed[b, 0] = obs_b
        condition_mask[b, 0] = cond_b
        true_mask[b, 0] = true_b

    return observed, condition_mask, true_mask


__all__ = [
    "generate_metal_mask",
    "generate_metal_mask_v2",
    "apply_metal_boundary_ambiguity",
    "apply_metal_beam_hardening",
    "apply_metal_streak_artifact",
    "sample_metal_artifact_cache",
    "build_metal_artifact_observation_batch",
]
