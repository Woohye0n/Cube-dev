"""Anatomy-conditioned B0 inhomogeneity synthesis.

The v1 field is a global random polynomial.  This version places localized
susceptibility sources at air/tissue interfaces inferred from the actual
volume.  EPI-like acquisitions receive the requested distortion, while
structural scans receive only a small residual shift.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F

from .b0_inhomogeneity import apply_b0_inhomogeneity_forward_model


@dataclass(frozen=True)
class B0AnatomyConfig:
    n_sources_range: tuple[int, int] = (3, 7)
    source_sigma_range: tuple[float, float] = (0.06, 0.18)
    tissue_threshold: float = 0.06
    structural_shift_scale: float = 0.15
    field_smoothing_kernel: int = 5
    estimation_smoothing_kernel: int = 7
    estimation_low_freq_scale: float = 0.12
    estimation_iid_scale: float = 0.025
    estimation_patch_prob: float = 0.15
    estimation_patch_magnitude_scale: float = 0.35
    # v3, from clinical review: "distortion LOCATION now looks right, but the overall impression
    # still differs — maybe a weak global component from imperfect shimming, or local signal
    # dropout, is missing."  Both were absent: v2 replaced v1's global polynomial entirely with
    # local susceptibility sources, and it only warped geometry (mass conservation 0.998-0.9998),
    # never destroyed signal.
    #
    # shim residual — a real scanner shims to a low-order polynomial and leaves a smooth remainder
    #   across the whole FOV. Expressed as a fraction of the local source amplitude.
    global_shim_fraction: float = 0.25
    shim_coarse_divisor: int = 32
    # dropout — intravoxel dephasing near a strong gradient destroys magnitude, it does not move
    #   it. Scales with |grad(field)|, which is where real EPI dropout sits (sinus, temporal bone).
    dropout_enabled: bool = True
    # 1.5, recalibrated when the reference below changed from a per-volume percentile to a physical
    # unit. 0.55 was tuned against the percentile, which had the severity divided out of it, so the
    # same number means something different now.
    #
    # Calibrated ON AN EPI SEQUENCE, which is the only place this matters: _sequence_scale gives a
    # structural scan 15% of the field, so a value tuned on "structural" is ~6.7x off for the
    # sequence the samples and the review actually look at. Doing exactly that produced 9.0 and put
    # a third of the signal on the floor (conservation 0.75 / 0.65) before the mistake was caught.
    # Signal conservation (and tissue losing >=30%) at 2 / 5 / 8 voxels on dwi_epi:
    #     0.55 -> 0.992 / 0.976 / 0.969   (0.3% / 1.5% / 2.7%)
    #     1.5  -> 0.975 / 0.946 / 0.910   (0.7% / 3.0% / 5.7%)   local, and it scales
    #     4.0  -> 0.932 / 0.886 / 0.789   (1.8% / 4.6% / 16.6%)  too much at the top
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

    # Morphological gradient finds both the outer body surface and internal
    # low-signal cavities.  A dilated body envelope upweights interfaces whose
    # air side is enclosed by anatomy (sinuses, mastoid cells, bowel gas).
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


def _estimated_field(
    true_field: torch.Tensor,
    sampled_max_shift: float,
    cfg: B0AnatomyConfig,
) -> torch.Tensor:
    estimated = _smooth3d(true_field.float(), cfg.estimation_smoothing_kernel)
    shape = tuple(int(v) for v in true_field.shape)
    if cfg.estimation_low_freq_scale > 0.0:
        coarse_shape = tuple(max(2, int(v) // 16) for v in shape)
        coarse = torch.randn((1, 1, *coarse_shape), device=true_field.device)
        low = F.interpolate(coarse, size=shape, mode="trilinear", align_corners=False)[0, 0]
        low = low / low.abs().amax().clamp_min(1e-6)
        estimated = estimated + low * float(sampled_max_shift) * cfg.estimation_low_freq_scale
    if cfg.estimation_iid_scale > 0.0:
        estimated = estimated + torch.randn_like(estimated) * float(sampled_max_shift) * cfg.estimation_iid_scale
    if cfg.estimation_patch_prob > 0.0 and random.random() < cfg.estimation_patch_prob:
        center = [random.randrange(int(v)) for v in shape]
        half = [max(1, int(v) // 10) for v in shape]
        region = tuple(
            slice(max(0, c - r), min(size, c + r + 1))
            for c, r, size in zip(center, half, shape)
        )
        estimated[region] += (
            random.choice((-1.0, 1.0))
            * float(sampled_max_shift)
            * cfg.estimation_patch_magnitude_scale
        )
    return estimated.to(true_field.dtype)


@torch.no_grad()
def _global_shim_residual(
    shape: tuple[int, int, int],
    amplitude: float,
    cfg: B0AnatomyConfig,
    device: torch.device,
) -> torch.Tensor:
    """Smooth whole-FOV remainder left by an imperfect shim, zero-mean so it adds no net shift."""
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
    """Magnitude attenuation from intravoxel dephasing: strong where the field gradient is steep.

    Returns a multiplier in (0, 1]. Unlike the geometric warp this REMOVES signal, which is why
    mass conservation stops being ~1 once it is on — that is the intended physics, not a defect."""
    if not cfg.dropout_enabled or cfg.dropout_strength <= 0.0:
        return torch.ones_like(field)
    g = torch.zeros_like(field)
    for axis in (0, 1, 2):
        d = torch.gradient(field, dim=axis)[0]
        g = g + d * d
    grad = g.sqrt()
    # The reference is FIXED, not a percentile of this volume's own gradient. Normalising by the
    # volume's p99 divides the severity straight back out: doubling the off-resonance doubles both
    # grad and ref, so the dropout came out identical at 2, 5 and 8 voxels of displacement --
    # measured mass conservation 0.933 / 0.932 / 0.932, flat where it should fall. Real dephasing
    # gets worse as the field gets steeper, so the unit has to be physical. A gradient of one voxel
    # of displacement per voxel is total intravoxel cancellation, which is the natural reference.
    #
    # (Dividing by the max instead is worse still: the max sits on a single voxel at the centre of
    # the strongest source, so every other voxel goes to ~0 and the exponential returns ~1 --
    # measured as 1.4% total signal loss, i.e. no visible dropout at all.)
    scale = grad.clamp(0.0, 3.0)
    return torch.exp(-float(cfg.dropout_strength) * scale)


def sample_b0_inhomogeneity_cache_v2(
    volume: torch.Tensor,
    shift_range: tuple[float, float],
    phase_encoding_dims: tuple[int, ...],
    *,
    sequence_type: str = "structural",
    nufft_eps: float = 1e-6,
    estimation_error_enabled: bool = True,
    cfg: B0AnatomyConfig = B0AnatomyConfig(),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not phase_encoding_dims:
        raise ValueError("phase_encoding_dims must not be empty")
    shift_min, shift_max = sorted(max(0.0, float(v)) for v in shift_range)
    sampled = random.uniform(shift_min, shift_max)
    phase_dim = int(random.choice(tuple(int(v) for v in phase_encoding_dims)))
    true_field, _ = sample_anatomy_conditioned_b0_field(
        volume, sampled, sequence_type=sequence_type, cfg=cfg
    )
    # Local susceptibility sources set the location; the shim residual restores the weak whole-FOV
    # component that v1 had and v2 dropped. Amplitude is tied to the local field so the two scale
    # together instead of the global term dominating at small shifts.
    true_field = true_field + _global_shim_residual(
        tuple(int(v) for v in volume.shape),
        float(true_field.abs().amax().item()),
        cfg,
        volume.device,
    )
    observed = apply_b0_inhomogeneity_forward_model(
        volume, true_field, phase_dim=phase_dim, nufft_eps=nufft_eps
    ).clamp(0.0, 1.0)
    observed = (observed * _dephasing_dropout(true_field, cfg)).clamp(0.0, 1.0)
    effective_sampled = sampled * _sequence_scale(
        sequence_type, cfg.structural_shift_scale
    )
    if estimation_error_enabled:
        estimated = _estimated_field(true_field, effective_sampled, cfg)
    else:
        estimated = true_field
    normalizer = max(abs(float(shift_min)), abs(float(shift_max)), 1e-6)
    condition = (estimated / normalizer).clamp(-1.0, 1.0)
    return observed.contiguous(), condition.contiguous(), torch.tensor(
        phase_dim, device=volume.device, dtype=torch.long
    )


@torch.no_grad()
def build_b0_inhomogeneity_observation_batch_v2(
    dense_vol: torch.Tensor,
    shift_range: tuple[float, float],
    phase_encoding_dims: tuple[int, ...],
    *,
    sequence_types: Sequence[str] | None = None,
    nufft_eps: float = 1e-6,
    estimation_error_enabled: bool = True,
    cfg: B0AnatomyConfig = B0AnatomyConfig(),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if dense_vol.ndim != 5 or dense_vol.shape[1] != 1:
        raise ValueError(f"expected one-channel [B,1,D,H,W], got {tuple(dense_vol.shape)}")
    sequences = list(sequence_types or ("structural",) * dense_vol.shape[0])
    if len(sequences) != dense_vol.shape[0]:
        raise ValueError(f"expected {dense_vol.shape[0]} sequence types, got {len(sequences)}")
    observed = torch.empty_like(dense_vol)
    condition = torch.empty_like(dense_vol)
    phase_dims = torch.empty(dense_vol.shape[0], device=dense_vol.device, dtype=torch.long)
    for i, sequence in enumerate(sequences):
        obs_i, cond_i, phase_i = sample_b0_inhomogeneity_cache_v2(
            dense_vol[i, 0],
            shift_range,
            phase_encoding_dims,
            sequence_type=sequence,
            nufft_eps=nufft_eps,
            estimation_error_enabled=estimation_error_enabled,
            cfg=cfg,
        )
        observed[i, 0] = obs_i
        condition[i, 0] = cond_i
        phase_dims[i] = phase_i
    return observed, condition, phase_dims


__all__ = [
    "B0AnatomyConfig",
    "build_b0_inhomogeneity_observation_batch_v2",
    "infer_tissue_and_interface",
    "sample_anatomy_conditioned_b0_field",
    "sample_b0_inhomogeneity_cache_v2",
]
