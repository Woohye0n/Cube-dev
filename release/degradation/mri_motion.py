"""MRI motion-artifact simulation: a smooth 6-DOF rigid trajectory over the k-space acquisition (NUFFT)."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np
import torch

from ._kspace import get_center_square_mask, torchkbnufft_motion_corrupt

__all__ = [
    "MotionConfig",
    "apply_continuous_motion",
    "build_motion_artifact_observation_batch",
    "sample_motion_artifact_batch",
]


@dataclass
class MotionConfig:
    translation_std: float = 9.0
    rotation_std_deg: float = 2.0
    n_traj_components: int = 6
    n_events: int = 2
    event_translation_std: float = 3.0
    event_rotation_std_deg: float = 1.2
    ordering: str = "centric"
    preserve_center_pct: float = 0.07
    freq_encoding_dims: tuple[int, ...] = (0, 1, 2)
    motion_onset_frac: float = 0.15
    axis_amp_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)


def _acquisition_time(phase_shape: tuple[int, int], ordering: str) -> np.ndarray:
    """Map each phase-encode position -> acquisition time t in [0,1] (shape phase_shape)."""
    p0, p1 = int(phase_shape[0]), int(phase_shape[1])
    n = p0 * p1
    if ordering == "linear":
        rank = np.arange(n)
    elif ordering == "centric":
        yy, xx = np.meshgrid(np.arange(p0) - p0 / 2.0, np.arange(p1) - p1 / 2.0, indexing="ij")
        radius = np.sqrt(yy ** 2 + xx ** 2).ravel()
        rank = np.empty(n, dtype=np.int64)
        rank[np.argsort(radius, kind="stable")] = np.arange(n)
    else:
        raise ValueError(f"Unsupported ordering: {ordering!r}")
    t = rank.astype(np.float64) / max(n - 1, 1)
    return t.reshape(p0, p1)


def _smooth_signal(t: np.ndarray, amp: float, n_components: int) -> np.ndarray:
    """Smooth low-frequency signal over t, std≈amp, starting near 0 at t=0."""
    flat = t.ravel()
    sig = np.zeros_like(flat)
    for k in range(1, int(n_components) + 1):
        a = np.random.normal(0.0, 1.0) / k
        phase = np.random.uniform(0.0, 2.0 * math.pi)
        sig += a * np.sin(2.0 * math.pi * k * flat + phase)
    sig -= sig[np.argmin(flat)]
    s = sig.std()
    if s > 1e-8:
        sig = sig / s * float(amp)
    return sig.reshape(t.shape)


def _add_events(t: np.ndarray, n_events: int, amp: float) -> np.ndarray:
    out = np.zeros_like(t)
    for _ in range(int(n_events)):
        t_evt = np.random.uniform(0.1, 0.95)
        step = np.random.normal(0.0, float(amp))
        out += step * (t >= t_evt).astype(np.float64)
    return out


def _build_continuous_pose(phase_shape, cfg: MotionConfig):
    """Return per-phase-line pose arrays: translations_pe[3], rotations_pe[3] (each phase_shape)."""
    t = _acquisition_time(phase_shape, cfg.ordering)
    active = np.clip((t - cfg.motion_onset_frac) / max(1e-6, 1.0 - cfg.motion_onset_frac), 0.0, 1.0)
    trans_pe, rot_pe = [], []
    for _ in range(3):
        tr = _smooth_signal(t, cfg.translation_std, cfg.n_traj_components)
        if cfg.n_events > 0:
            tr = tr + _add_events(t, cfg.n_events, cfg.event_translation_std)
        trans_pe.append(tr * active)
    for _ in range(3):
        ro = _smooth_signal(t, cfg.rotation_std_deg, cfg.n_traj_components)
        if cfg.n_events > 0:
            ro = ro + _add_events(t, cfg.n_events, cfg.event_rotation_std_deg)
        rot_pe.append(ro * active)
    sc = cfg.axis_amp_scale
    trans_pe = [c * float(sc[i]) for i, c in enumerate(trans_pe)]
    rot_pe = [c * float(sc[i]) for i, c in enumerate(rot_pe)]
    center = get_center_square_mask(phase_shape, pct=float(cfg.preserve_center_pct))
    keep = (center == 0).astype(np.float64)
    trans_pe = [c * keep for c in trans_pe]
    rot_pe = [c * keep for c in rot_pe]
    return trans_pe, rot_pe


def apply_continuous_motion(vol: torch.Tensor, cfg: MotionConfig = MotionConfig()) -> torch.Tensor:
    """Corrupt one [D,H,W] volume with continuous-trajectory motion; returns [D,H,W]."""
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume [D, H, W], got {tuple(vol.shape)}")
    vol_shape = tuple(int(v) for v in vol.shape)
    freq_dim = int(np.random.choice(cfg.freq_encoding_dims))
    phase_dims = tuple(d for d in range(3) if d != freq_dim)
    phase_shape = (vol_shape[phase_dims[0]], vol_shape[phase_dims[1]])

    trans_pe, rot_pe = _build_continuous_pose(phase_shape, cfg)
    translations = (torch.as_tensor(np.stack(trans_pe), device=vol.device, dtype=torch.float32)
                    .unsqueeze(1 + freq_dim).expand(3, *vol_shape).reshape(3, -1))
    rotations_pe = torch.as_tensor(np.stack(rot_pe) * (math.pi / 180.0), device=vol.device,
                                   dtype=torch.float32)

    return torchkbnufft_motion_corrupt(
        vol=vol, translations=translations, rotations=rotations_pe,
        freq_dim=freq_dim, phase_shape=phase_shape, rotations_per_line=True)


def build_motion_artifact_observation_batch(dense_vol: torch.Tensor,
                                            cfg: MotionConfig = MotionConfig()) -> torch.Tensor:
    """Motion artifacts on a [B,1,D,H,W] batch, one trajectory per item; returns the degraded batch."""
    observed = torch.empty_like(dense_vol)
    for b in range(dense_vol.shape[0]):
        observed[b, 0] = apply_continuous_motion(dense_vol[b, 0], cfg)
    return observed


def _U(a, b):
    return float(np.random.uniform(a, b))


def _sample_cfg() -> MotionConfig:
    ax = [0.4, 0.4, 0.4]; ax[np.random.randint(3)] = float(np.random.uniform(1.3, 1.9))
    return MotionConfig(translation_std=_U(3, 8), rotation_std_deg=_U(0.6, 1.6),
                        n_traj_components=int(np.random.randint(4, 10)), motion_onset_frac=_U(0.15, 0.45),
                        n_events=int(np.random.randint(0, 3)), event_translation_std=_U(1.0, 3.0),
                        event_rotation_std_deg=_U(0.5, 1.2),
                        ordering=str(np.random.choice(["centric", "linear"])),
                        axis_amp_scale=tuple(ax))


def sample_motion_artifact_batch(dense_vol: torch.Tensor, voxel_scale: float = 1.0) -> torch.Tensor:
    """Motion artifacts with trajectory parameters drawn once for the batch; voxel_scale scales the translations."""
    voxel_scale = float(voxel_scale)
    cfg = _sample_cfg()
    if voxel_scale != 1.0:
        cfg = dataclasses.replace(cfg, translation_std=cfg.translation_std * voxel_scale,
                                  event_translation_std=cfg.event_translation_std * voxel_scale)
    return build_motion_artifact_observation_batch(dense_vol, cfg)
