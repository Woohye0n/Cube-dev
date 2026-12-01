"""B1 inhomogeneity synthesis: signal = SPGR(alpha * B1+, T1) * B1-, transmit and receive fields together."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class B1FlipAngleConfig:
    nominal_flip_angle_deg: float = 9.0
    repetition_time_s: float = 0.008
    csf_t1_s: float = 4.0
    gray_matter_t1_s: float = 1.30
    white_matter_t1_s: float = 0.85
    tissue_threshold: float = 0.06
    field_coarse_divisor: int = 16
    receive_bias_range: tuple[float, float] = (0.85, 1.15)
    receive_field_coarse_divisor: int = 32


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


def infer_b1_tissue_mask(
    volume: torch.Tensor,
    *,
    threshold: float = 0.06,
) -> torch.Tensor:
    if volume.ndim != 3:
        raise ValueError(f"expected [D,H,W], got {tuple(volume.shape)}")
    work = _smooth3d(volume.float().clamp(0.0, 1.0), 3)
    level = max(float(threshold), 0.08 * float(work.amax().item()))
    mask = torch.sigmoid((work - level) / 0.025)
    return _smooth3d(mask, 5).clamp(0.0, 1.0).to(volume.dtype)


def _radial_basis(
    shape: tuple[int, int, int],
    device: torch.device,
) -> torch.Tensor:
    d, h, w = shape
    z = torch.linspace(-1.0, 1.0, d, device=device).view(d, 1, 1)
    y = torch.linspace(-1.0, 1.0, h, device=device).view(1, h, 1)
    x = torch.linspace(-1.0, 1.0, w, device=device).view(1, 1, w)
    return 1.0 - (z.square() + y.square() + x.square()) / 3.0


def sample_tissue_normalized_b1_field(
    volume: torch.Tensor,
    bias_range: tuple[float, float],
    *,
    cfg: B1FlipAngleConfig = B1FlipAngleConfig(),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return relative B1+ and tissue mask, normalized within tissue."""
    if volume.ndim != 3:
        raise ValueError(f"expected [D,H,W], got {tuple(volume.shape)}")
    bias_min, bias_max = sorted(float(v) for v in bias_range)
    if bias_min <= 0.0:
        raise ValueError(f"bias_range must be positive, got {bias_range}")
    shape = tuple(int(v) for v in volume.shape)
    tissue = infer_b1_tissue_mask(volume, threshold=cfg.tissue_threshold).float()
    divisor = max(2, int(cfg.field_coarse_divisor))
    coarse_shape = tuple(max(2, int(v) // divisor) for v in shape)
    coarse = torch.randn((1, 1, *coarse_shape), device=volume.device)
    raw = F.interpolate(coarse, size=shape, mode="trilinear", align_corners=False)[0, 0]
    radial = _radial_basis(shape, volume.device)
    raw = raw + torch.empty((), device=volume.device).uniform_(0.25, 0.75) * radial

    values = raw[tissue > 0.25]
    if values.numel() >= 16:
        low, high = torch.quantile(values, torch.tensor([0.01, 0.99], device=volume.device))
    else:
        low, high = raw.amin(), raw.amax()
    unit = ((raw - low) / (high - low).clamp_min(1e-6)).clamp(0.0, 1.0)
    field = bias_min + (bias_max - bias_min) * unit
    return field.to(volume.dtype).contiguous(), tissue.to(volume.dtype).contiguous()


@torch.no_grad()
def sample_receive_sensitivity_field(
    volume: torch.Tensor,
    tissue: torch.Tensor,
    *,
    cfg: B1FlipAngleConfig = B1FlipAngleConfig(),
) -> torch.Tensor:
    """Smooth multiplicative receive-coil sensitivity (B1-), normalised inside the tissue mask."""
    lo, hi = sorted(float(v) for v in cfg.receive_bias_range)
    if lo == hi:
        return torch.ones_like(volume, dtype=torch.float32)
    shape = volume.shape[-3:]
    div = max(2, int(cfg.receive_field_coarse_divisor))
    coarse = torch.rand(
        (1, 1, *(max(2, int(s) // div) for s in shape)),
        device=volume.device, dtype=torch.float32,
    )
    field = F.interpolate(coarse, size=tuple(int(s) for s in shape),
                          mode="trilinear", align_corners=False)
    field = field.reshape(volume.shape[-3:])
    while field.ndim < volume.ndim:
        field = field.unsqueeze(0)
    m = tissue.bool()
    if m.any():
        vals = field[m]
        f_min, f_max = vals.min(), vals.max()
    else:
        f_min, f_max = field.min(), field.max()
    span = (f_max - f_min).clamp_min(1e-6)
    return lo + (field - f_min) / span * (hi - lo)


def estimate_t1_map(
    volume: torch.Tensor,
    tissue_mask: torch.Tensor,
    *,
    cfg: B1FlipAngleConfig = B1FlipAngleConfig(),
) -> torch.Tensor:
    """Estimate a soft CSF/GM/WM T1 map from normalized T1-weighted intensity."""
    work = _smooth3d(volume.float().clamp(0.0, 1.0), 3)
    selected = work[tissue_mask.float() > 0.25]
    if selected.numel() >= 16:
        low, high = torch.quantile(selected, torch.tensor([0.05, 0.95], device=volume.device))
    else:
        low, high = work.amin(), work.amax()
    normalized = ((work - low) / (high - low).clamp_min(1e-6)).clamp(0.0, 1.0)
    centers = torch.tensor([0.15, 0.52, 0.85], device=volume.device).view(3, 1, 1, 1)
    weights = torch.exp(-0.5 * ((normalized[None] - centers) / 0.22).square())
    weights = weights / weights.sum(dim=0, keepdim=True).clamp_min(1e-6)
    t1_values = torch.tensor(
        [cfg.csf_t1_s, cfg.gray_matter_t1_s, cfg.white_matter_t1_s],
        device=volume.device,
    ).view(3, 1, 1, 1)
    return (weights * t1_values).sum(dim=0).contiguous()


def spoiled_gre_signal_ratio(
    b1_relative: torch.Tensor,
    t1_map_s: torch.Tensor,
    *,
    nominal_flip_angle_deg: float,
    repetition_time_s: float,
) -> torch.Tensor:
    """Signal(B1 * alpha) / Signal(alpha) under the SPGR equation."""
    alpha = torch.deg2rad(
        torch.as_tensor(float(nominal_flip_angle_deg), device=b1_relative.device)
    )
    e1 = torch.exp(-float(repetition_time_s) / t1_map_s.float().clamp_min(1e-4))
    local_alpha = alpha * b1_relative.float()
    local = torch.sin(local_alpha) * (1.0 - e1) / (
        1.0 - torch.cos(local_alpha) * e1
    ).clamp_min(1e-6)
    nominal = torch.sin(alpha) * (1.0 - e1) / (
        1.0 - torch.cos(alpha) * e1
    ).clamp_min(1e-6)
    return (local / nominal.clamp_min(1e-6)).clamp(0.0, 3.0)


def _sequence_parameters(
    sequence_type: str,
    cfg: B1FlipAngleConfig,
) -> tuple[float, float]:
    seq = str(sequence_type).strip().lower()
    if any(token in seq for token in ("epi", "dwi", "diff", "bold", "fmri")):
        return 90.0, max(0.050, cfg.repetition_time_s)
    return cfg.nominal_flip_angle_deg, cfg.repetition_time_s


@torch.no_grad()
def sample_b1_inhomogeneity(
    volume: torch.Tensor,
    bias_range: tuple[float, float],
    *,
    sequence_type: str = "spgr_t1w",
    cfg: B1FlipAngleConfig = B1FlipAngleConfig(),
) -> torch.Tensor:
    """One [D,H,W] MRI volume through random transmit (flip angle) and receive B1 fields; returns [D,H,W]."""
    field, tissue = sample_tissue_normalized_b1_field(volume, bias_range, cfg=cfg)
    t1_map = estimate_t1_map(volume, tissue, cfg=cfg)
    flip_angle, repetition_time = _sequence_parameters(sequence_type, cfg)
    signal_ratio = spoiled_gre_signal_ratio(
        field,
        t1_map,
        nominal_flip_angle_deg=flip_angle,
        repetition_time_s=repetition_time,
    )
    receive = sample_receive_sensitivity_field(volume, tissue, cfg=cfg)
    observed = (volume.float() * signal_ratio * receive).clamp(0.0, 1.0).to(volume.dtype)
    return observed.contiguous()


@torch.no_grad()
def build_b1_inhomogeneity_observation_batch(
    dense_vol: torch.Tensor,
    bias_range: tuple[float, float],
    *,
    sequence_types: Sequence[str] | None = None,
    cfg: B1FlipAngleConfig | None = None,
) -> torch.Tensor:
    """B1 inhomogeneity on a [B,1,D,H,W] MRI batch, one sequence type per item; returns the degraded batch."""
    if dense_vol.ndim != 5 or dense_vol.shape[1] != 1:
        raise ValueError(f"expected one-channel [B,1,D,H,W], got {tuple(dense_vol.shape)}")
    sequences = list(sequence_types or ("spgr_t1w",) * dense_vol.shape[0])
    if len(sequences) != dense_vol.shape[0]:
        raise ValueError(f"expected {dense_vol.shape[0]} sequence types, got {len(sequences)}")
    base = cfg or B1FlipAngleConfig()
    observed = torch.empty_like(dense_vol)
    for i, sequence in enumerate(sequences):
        observed[i, 0] = sample_b1_inhomogeneity(dense_vol[i, 0], bias_range, sequence_type=sequence, cfg=base)
    return observed


__all__ = [
    "B1FlipAngleConfig",
    "build_b1_inhomogeneity_observation_batch",
    "estimate_t1_map",
    "infer_b1_tissue_mask",
    "sample_b1_inhomogeneity",
    "sample_tissue_normalized_b1_field",
    "spoiled_gre_signal_ratio",
]
