"""Motion-artifact simulation v2 — coherent continuous-trajectory model.

Why v2 (see weekly-meeting analysis): the v1 model (``motion_artifact.py``) assigns an
**independent** random rigid pose to each k-space segment (``piecewise_constant`` /
``piecewise_transient``). Recombining these temporally-incoherent poses causes destructive
interference, so v1 strongly attenuates the mid-band magnitude spectrum (≈ −26%). Real
MR-ART motion instead **preserves the magnitude spectrum** (mid-band loss ≈ 2–4%) because
the head moves along a *smooth continuous trajectory*; the energy is redistributed into
coherent ghosts rather than lost. A frozen model trained on v1 therefore treats real motion
as already-clean (≈ zero predicted velocity).

v2 fixes the *signature*, not the engine:
  1. Generate a smooth, low-frequency 6-DOF motion **trajectory** over acquisition time.
  2. Map it onto the k-space lines via a realistic **acquisition ordering** (centric / linear),
     keeping the central k-space (acquired first, at rest) clean.
  3. Reuse v1's NUFFT corruption engine (``torchkbnufft_motion_corrupt``) which already
     accepts an arbitrary per-sample pose — so the physics is identical, only the pose
     field changes.
  4. Amplitudes are small and calibratable (severity presets) to match MR-ART.

Public API mirrors v1 so it is a drop-in:
  ``build_motion_artifact_observation_batch_v2(dense_vol, **cfg)``
      -> (observed, spectrum_guidance_mask, guidance_spectrum)   [same contract as v1]
  ``apply_continuous_motion(vol, **cfg)``                    [single volume]
Conditioning is unchanged: reuse ``motion_lowfreq_conditioning`` from v1.

NOTE: severity presets (MRART_HM1 / MRART_HM2) are sensible starting points; tune them with
``calibrate_to_reference`` against rigidly-registered MR-ART headmotion1/headmotion2 spectra.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import torch

# Reuse v1's low-level pieces (engine + k-space helpers + conditioning). v1 is left untouched.
from cube.data.motion_artifact import (
    fft3_centered,
    get_center_square_mask,
    get_center_rect_mask,
    build_kspace_line_mask_from_tensor,
    torchkbnufft_motion_corrupt,
    translation_only_motion_corrupt_torch,
    motion_lowfreq_conditioning,  # re-exported for callers
)

__all__ = [
    "MotionV2Config",
    "MRART_HM1",
    "MRART_HM2",
    "apply_continuous_motion",
    "apply_segmented_nufft_motion_v2",
    "build_motion_artifact_observation_batch_v2",
    "motion_lowfreq_conditioning",
]


@dataclass
class MotionV2Config:
    # trajectory amplitude. translation in voxels, rotation in degrees. NOTE: because the
    # trajectory is coherent, the mid-band spectral loss saturates and is governed mainly by
    # trajectory ROUGHNESS (n_traj_components) and onset, not raw amplitude (which mostly sets
    # ghost displacement). Calibrated to MR-ART below.
    translation_std: float = 9.0
    rotation_std_deg: float = 2.0
    # smoothness: number of low-frequency sinusoidal components of the trajectory.
    # small -> smooth slow drift (mild artifact). large -> jerkier motion (stronger artifact).
    n_traj_components: int = 6
    # optional sudden "movement events" (MR-ART subjects were cued to move): step changes.
    n_events: int = 2
    event_translation_std: float = 3.0
    event_rotation_std_deg: float = 1.2
    # k-space acquisition order mapped to time. "centric" (center first, ~MPRAGE) keeps the
    # central k-space at rest; "linear" raster; "random".
    ordering: str = "centric"
    # central k-space kept motion-free (acquired while still). matches v1 guidance contract.
    preserve_center_pct: float = 0.07
    # which axis is the (uncorrupted) frequency-encoding readout; chosen randomly per sample.
    freq_encoding_dims: tuple[int, ...] = (0, 1, 2)
    # fraction of acquisition that is still (at rest) before motion starts, in [0,1].
    # lower -> more of k-space corrupted -> larger mid-band loss. Calibrated ~0.15.
    motion_onset_frac: float = 0.15
    # per-axis (D,H,W) amplitude scaling of the trajectory -> anisotropic/directional ghosting
    # (real PE-direction ghosting). (1,1,1) = isotropic.
    axis_amp_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    nufft_eps: float = 1e-6


# Presets calibrated to real MR-ART (registration-invariant mid-band k-space loss r30..80):
#   real hm1 ≈ 0.043, real hm2 ≈ 0.045  (v1 strong was 0.199 — over-destructive).
#   MRART_HM1 -> midband_loss ≈ 0.043 ; MRART_HM2 -> ≈ 0.049.
# (SSIM/MAD to standard stay high because real MR-ART scans also carry an inter-acquisition
#  bulk-pose offset — a registration confound, not a motion artifact, so it is NOT simulated.)
MRART_HM1 = MotionV2Config(translation_std=8.0, rotation_std_deg=1.6, n_traj_components=4,
                           motion_onset_frac=0.18, n_events=2,
                           event_translation_std=2.5, event_rotation_std_deg=1.0)

# MRART_HM2 and MRART_SEVERE, recalibrated 2026-09-07 against the RIGIDLY REGISTERED MR-ART pairs.
#
# The reference pairs are separate acquisitions and were misaligned by up to 13 degrees; measuring
# against them unregistered scattered the real mid-band loss over 0.006-0.074 and hid where our
# presets actually sat. Registered, the real values are hm1 0.015/0.029/0.071 (mean 0.038) and
# hm2 0.066/0.076/0.128 (mean 0.090), and the old presets measured 0.0351 (HM1) and 0.0350 (HM2):
# HM2 was reproducing hm1, because severity here is set by WHEN the k-space centre is sampled and
# the two presets' motion_onset_frac differed only 0.18 vs 0.13.
#
# What actually moves the metric, measured on the three reference subjects:
#     ordering centric -> linear        0.070 -> 0.610   (the dominant term)
#     motion_onset_frac 0.13 -> 0.0     0.035 -> 0.047
#     amplitude x1.5                    0.070 -> 0.077
#     n_events 3 -> 12                  0.070 -> 0.056   (goes DOWN)
# Under centric ordering the ceiling is ~0.077, which covers only the bottom of the real hm2 range.
# preserve_center_pct is what bridges the gap: it does nothing under centric ordering (the centre
# is sampled at t~0, where the trajectory is zero by construction) but under linear ordering it is
# continuous and strong -- 0.30 -> 0.076, 0.26 -> 0.106, 0.22 -> 0.165. So HM2 is linear ordering
# with a wide preserved centre, which lands on the real hm2 mean, and SEVERE is deliberately past
# the real range for robustness rather than realism.
MRART_HM2 = MotionV2Config(translation_std=14.0, rotation_std_deg=3.2, n_traj_components=20,
                           motion_onset_frac=0.0, n_events=6,
                           event_translation_std=6.0, event_rotation_std_deg=2.5,
                           ordering="linear", preserve_center_pct=0.26)   # -> mid 0.106

# Past the real range on purpose: the strongest registered MR-ART scan measures 0.128 and this is
# 0.165. Kept as a robustness case, not as a claim about what a scanner produces.
MRART_SEVERE = MotionV2Config(translation_std=14.0, rotation_std_deg=3.2, n_traj_components=20,
                              motion_onset_frac=0.0, n_events=6,
                              event_translation_std=6.0, event_rotation_std_deg=2.5,
                              ordering="linear", preserve_center_pct=0.22)  # -> mid 0.165


# ---------------------------------------------------------------------------
def _acquisition_time(phase_shape: tuple[int, int], ordering: str) -> np.ndarray:
    """Map each phase-encode position -> acquisition time t in [0,1] (shape phase_shape)."""
    p0, p1 = int(phase_shape[0]), int(phase_shape[1])
    n = p0 * p1
    if ordering == "linear":
        rank = np.arange(n)
    elif ordering == "random":
        rank = np.random.permutation(n)
    elif ordering == "centric":
        yy, xx = np.meshgrid(np.arange(p0) - p0 / 2.0, np.arange(p1) - p1 / 2.0, indexing="ij")
        radius = np.sqrt(yy ** 2 + xx ** 2).ravel()
        rank = np.empty(n, dtype=np.int64)
        rank[np.argsort(radius, kind="stable")] = np.arange(n)  # smallest radius -> t=0
    else:
        raise ValueError(f"Unsupported ordering: {ordering!r}")
    t = rank.astype(np.float64) / max(n - 1, 1)
    return t.reshape(p0, p1)


def _smooth_signal(t: np.ndarray, amp: float, n_components: int) -> np.ndarray:
    """Smooth low-frequency signal over t, std≈amp, starting near 0 at t=0."""
    flat = t.ravel()
    sig = np.zeros_like(flat)
    for k in range(1, int(n_components) + 1):
        a = np.random.normal(0.0, 1.0) / k          # 1/k spectrum -> low-freq dominant
        phase = np.random.uniform(0.0, 2.0 * math.pi)
        sig += a * np.sin(2.0 * math.pi * k * flat + phase)
    sig -= sig[np.argmin(flat)]                       # start at rest
    s = sig.std()
    if s > 1e-8:
        sig = sig / s * float(amp)
    return sig.reshape(t.shape)


def _add_events(t: np.ndarray, n_events: int, amp: float) -> np.ndarray:
    """Sum of random step changes at random onset times (sudden movements)."""
    out = np.zeros_like(t)
    for _ in range(int(n_events)):
        t_evt = np.random.uniform(0.1, 0.95)
        step = np.random.normal(0.0, float(amp))
        out += step * (t >= t_evt).astype(np.float64)
    return out


def _build_continuous_pose(phase_shape, cfg: MotionV2Config):
    """Return per-phase-line pose arrays: translations_pe[3], rotations_pe[3] (each phase_shape)."""
    t = _acquisition_time(phase_shape, cfg.ordering)
    # gate: head is still until motion onset, then moves.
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
    # anisotropic/directional ghosting: scale per-axis trajectory amplitude
    sc = cfg.axis_amp_scale
    trans_pe = [c * float(sc[i]) for i, c in enumerate(trans_pe)]
    rot_pe = [c * float(sc[i]) for i, c in enumerate(rot_pe)]
    # keep central k-space motion-free (consistency with the low-freq guidance / data-consistency)
    center = get_center_square_mask(phase_shape, pct=float(cfg.preserve_center_pct))
    keep = (center == 0).astype(np.float64)
    trans_pe = [c * keep for c in trans_pe]
    rot_pe = [c * keep for c in rot_pe]
    return trans_pe, rot_pe


def apply_continuous_motion(vol: torch.Tensor, cfg: MotionV2Config = MotionV2Config()):
    """Corrupt a single [D,H,W] volume with a coherent continuous-trajectory motion.

    Returns (observed, reliable_phase_mask, freq_dim_tensor) — same shape contract as v1's
    ``sample_motion_artifact_cache``.
    """
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume [D, H, W], got {tuple(vol.shape)}")
    vol_shape = tuple(int(v) for v in vol.shape)
    freq_dim = int(np.random.choice(cfg.freq_encoding_dims))
    phase_dims = tuple(d for d in range(3) if d != freq_dim)
    phase_shape = (vol_shape[phase_dims[0]], vol_shape[phase_dims[1]])

    trans_pe, rot_pe = _build_continuous_pose(phase_shape, cfg)
    # The pose is constant along the frequency-encode axis: build it per phase-encode line and
    # broadcast on the GPU. Expanding it on the CPU first (np.broadcast_to -> float64
    # [3, D*H*W], twice) cost ~0.2 s of single-threaded numpy plus an 800 MB host->device copy per
    # volume, with the GPU idle and the other DDP ranks waiting on it (2026-10-08). Same float64
    # values, cast to float32 at the same point, so translations/omega are bitwise identical.
    translations = (torch.as_tensor(np.stack(trans_pe), device=vol.device, dtype=torch.float32)
                    .unsqueeze(1 + freq_dim).expand(3, *vol_shape).reshape(3, -1))
    rotations_pe = torch.as_tensor(np.stack(rot_pe) * (math.pi / 180.0), device=vol.device,
                                   dtype=torch.float32)

    if float(cfg.rotation_std_deg) > 0.0 or float(cfg.event_rotation_std_deg) > 0.0:
        observed, _ = torchkbnufft_motion_corrupt(
            vol=vol, translations=translations, rotations=rotations_pe,
            freq_dim=freq_dim, phase_shape=phase_shape, nufft_eps=cfg.nufft_eps,
            rotations_per_line=True)
    else:
        observed, _ = translation_only_motion_corrupt_torch(vol=vol, translations=translations)

    # reliable phase mask = which phase lines stayed at rest (pose ≈ 0), as a deployable hint
    moved = (np.abs(np.stack(trans_pe)).sum(0) + np.abs(np.stack(rot_pe)).sum(0)) > 1e-6
    reliable_phase_mask = torch.from_numpy((~moved).astype(np.float32)).to(vol.device, vol.dtype)
    return observed, reliable_phase_mask, torch.tensor(freq_dim, device=vol.device, dtype=torch.long)


def apply_segmented_nufft_motion_v2(vol: torch.Tensor, cfg: MotionV2Config = MotionV2Config()):
    """Single-volume corruption + the central-cube guidance pair (drop-in for v1's
    ``apply_segmented_nufft_motion``)."""
    observed, _reliable_phase, freq_dim_tensor = apply_continuous_motion(vol, cfg)
    vol_shape = tuple(int(v) for v in vol.shape)
    freq_dim = int(freq_dim_tensor.item())
    phase_dims = tuple(d for d in range(3) if d != freq_dim)
    phase_shape = (vol_shape[phase_dims[0]], vol_shape[phase_dims[1]])
    center_phase = torch.from_numpy(get_center_square_mask(phase_shape, pct=float(cfg.preserve_center_pct))).to(vol.device, vol.dtype)
    reliable_mask = build_kspace_line_mask_from_tensor(center_phase, vol_shape, freq_dim).to(vol.device, vol.dtype)
    guidance_spectrum = fft3_centered(observed).to(torch.complex64)
    return observed, reliable_mask, guidance_spectrum


def build_motion_artifact_observation_batch_v2(dense_vol: torch.Tensor,
                                               cfg: MotionV2Config = MotionV2Config()):
    """Batch version. Returns (observed, spectrum_guidance_mask, guidance_spectrum) — same
    contract as v1's ``build_motion_artifact_observation_batch``."""
    observed = torch.empty_like(dense_vol)
    spectrum_guidance_mask = torch.zeros_like(dense_vol)
    guidance_spectrum = torch.zeros(dense_vol.shape, device=dense_vol.device, dtype=torch.complex64)
    for b in range(dense_vol.shape[0]):
        obs_i, rel_i, gk_i = apply_segmented_nufft_motion_v2(dense_vol[b, 0], cfg)
        observed[b, 0] = obs_i
        spectrum_guidance_mask[b, 0] = rel_i
        guidance_spectrum[b, 0] = gk_i
    return observed, spectrum_guidance_mask, guidance_spectrum


if __name__ == "__main__":
    # shape smoke (random volume; just checks the trajectory + engine run and produce finite output)
    torch.manual_seed(0); np.random.seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v = torch.rand(1, 1, 64, 64, 64, device=dev)
    obs, mask, gk = build_motion_artifact_observation_batch_v2(v, MRART_HM2)
    print("observed", tuple(obs.shape), "range", float(obs.min()), float(obs.max()),
          "MAD(obs,clean)=", float((obs - v).abs().mean()))
